#!/usr/bin/env python3
"""
validate_bids_eeg.py
====================
Script de validación cruzada para comprobar la integridad de la transformación
CSV : BIDS-EEG realizada por convert_to_bids.py.

Selecciona aleatoriamente un participante+condición, carga los datos originales
(eeg_data.csv + psychopymarkers_data.csv) y los archivos BIDS resultantes
(*_eeg.vhdr / *_eeg.eeg / *_eeg.vmrk / *_eeg.json / *_channels.tsv /
*_events.tsv), y ejecuta 6 baterías de pruebas:

  1. Existencia de archivos BIDS   — los 6 ficheros obligatorios están presentes
  2. Integridad de muestras        — sample count = rejilla del reloj común
                                     (CSV + muestras perdidas interpoladas)
  3. Preservación de señal         — cada muestra del CSV en su posición de
                                     la rejilla (µV↔V)
  4. Integridad de eventos         — marcadores de PsychoPy vs *_events.tsv,
                                     onset = tiempo LSL del marcador

Desde 2026-10-20 la conversión usa los timestamps LSL de lsl_stream.log
(lsl_clock.py); las posiciones esperadas se calculan con el mismo módulo.
  5. Metadatos del amplificador    — sidecar JSON contiene campos BIDS correctos
  6. Estructura de canales         — *_channels.tsv tiene los 22 electrodos 10-20

Uso:
    python validate_bids_eeg.py
    python validate_bids_eeg.py --raw-dir ./data/raw --bids-dir ./data/raw_bids
    python validate_bids_eeg.py --participant participant_03 --condition Neutral
    python validate_bids_eeg.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import sys
import io

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lsl_clock import SessionClock  # noqa: E402

# Caché de los timestamps LSL (la misma que usan los convertidores)
CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "_cache_lsl_clock"
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN  (debe coincidir exactamente con convert_to_bids.py)
# ──────────────────────────────────────────────────────────────────────────────

CONDITION_MAP: dict[str, str] = {
    "Neutral":   "ses-neutral",
    "Ecologico": "ses-ecologico",
}

TASK_LABEL = "nback"
SFREQ      = 256          # Hz — Bitbrain Versatile EEG
CHANS_DROP = {"chann_20", "chann_24"}

CHAN_NAMES_22: list[str] = [
    "Fp1", "Fp2", "F7",  "F3",  "Fz",  "F4",  "F8",
    "T7",  "C3",  "Cz",  "C4",  "T8",
    "P7",  "P3",  "Pz",  "P4",  "P8",
    "O1",  "O2",
    "AF7", "Fpz", "AF8",
]

# Campos obligatorios del sidecar *_eeg.json y sus valores esperados
REQUIRED_JSON_FIELDS: dict[str, object] = {
    "Manufacturer":           "Bitbrain",
    "ManufacturersModelName": "Bitbrain Versatile EEG",
    "EEGReference":           "A1",
    "EEGGround":              "AFz",
    "SamplingFrequency":      SFREQ,
    "TaskName":               TASK_LABEL,
    "PowerLineFrequency":     50,
}

# Columnas obligatorias en *_channels.tsv (BIDS-EEG spec)
REQUIRED_CHANNELS_COLS = {"name", "type", "units"}

# Número de puntos aleatorios para la prueba de fidelidad de señal
N_SAMPLE_POINTS = 10

# Tolerancia numérica para np.isclose (trabajamos en Voltios)
RTOL = 1e-5
ATOL = 1e-12


# ──────────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ──────────────────────────────────────────────────────────────────────────────

class ValidationResult:
    """Acumula resultados de todas las pruebas."""

    def __init__(self) -> None:
        self.passed:   int       = 0
        self.failed:   int       = 0
        self.warnings: int       = 0
        self.details:  list[str] = []

    def ok(self, msg: str) -> None:
        self.passed += 1
        self.details.append(f"  [PASS] {msg}")

    def fail(self, msg: str) -> None:
        self.failed += 1
        self.details.append(f"  [FAIL] {msg}")

    def warn(self, msg: str) -> None:
        self.warnings += 1
        self.details.append(f"  [WARN] {msg}")

    def info(self, msg: str) -> None:
        self.details.append(f"     {msg}")

    def print_report(self) -> None:
        for line in self.details:
            print(line)

    @property
    def all_passed(self) -> bool:
        return self.failed == 0


def extract_participant_number(folder_name: str) -> str:
    """participant_01 : '01'"""
    match = re.search(r"(\d+)", folder_name)
    if match is None:
        raise ValueError(f"No se pudo extraer número de '{folder_name}'")
    return match.group(1).zfill(2)


def load_raw_eeg_csv(
    filepath: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Carga eeg_data.csv, elimina canales no conectados y devuelve:
      data_uv   : (n_ch=22, n_samples) en µV
      timestamps: (n_samples,) UNIX
      chan_names : lista de 22 nombres 10-20
    """
    df = pd.read_csv(filepath)
    df.drop(columns=list(CHANS_DROP), inplace=True, errors="ignore")
    timestamps = df["timestamp"].to_numpy(dtype=np.float64)
    df.drop(columns=["timestamp"], inplace=True)
    df.columns = CHAN_NAMES_22
    data_uv = df.to_numpy(dtype=np.float64).T   # (n_ch, n_samples)
    return data_uv, timestamps, CHAN_NAMES_22


def load_markers_csv(filepath: Path) -> pd.DataFrame:
    """Carga psychopymarkers_data.csv eliminando filas con marcador nulo."""
    df = pd.read_csv(filepath)
    df = df.dropna(subset=["marker"]).reset_index(drop=True)
    df["marker"] = df["marker"].astype(str)
    return df


def discover_subjects(raw_dir: Path) -> list[tuple[str, str, Path]]:
    """Devuelve lista de (condition_name, ses_label, participant_dir)."""
    subjects: list[tuple[str, str, Path]] = []
    for condition_name, ses_label in CONDITION_MAP.items():
        cond_dir = raw_dir / condition_name
        if not cond_dir.is_dir():
            continue
        for p_dir in sorted(cond_dir.iterdir()):
            if p_dir.is_dir():
                subjects.append((condition_name, ses_label, p_dir))
    return subjects


def locate_bids_files(
    bids_dir: Path, sub_id: str, ses_label: str
) -> dict[str, Path]:
    """
    Construye las rutas esperadas para los archivos BIDS-EEG de un sujeto.
    ses_label ya tiene el prefijo 'ses-' (ej. 'ses-neutral').
    """
    eeg_dir  = bids_dir / f"sub-{sub_id}" / ses_label / "eeg"
    stem_eeg = f"sub-{sub_id}_{ses_label}_task-{TASK_LABEL}_eeg"
    stem_ch  = f"sub-{sub_id}_{ses_label}_task-{TASK_LABEL}"
    return {
        "vhdr":         eeg_dir / f"{stem_eeg}.vhdr",
        "eeg":          eeg_dir / f"{stem_eeg}.eeg",
        "vmrk":         eeg_dir / f"{stem_eeg}.vmrk",
        "json":         eeg_dir / f"{stem_eeg}.json",
        "channels_tsv": eeg_dir / f"{stem_ch}_channels.tsv",
        "events_tsv":   eeg_dir / f"{stem_ch}_events.tsv",
    }


# ──────────────────────────────────────────────────────────────────────────────
# PRUEBAS
# ──────────────────────────────────────────────────────────────────────────────

def test_file_existence(
    bids_files: dict[str, Path], result: ValidationResult
) -> bool:
    """
    Prueba 1 — Los 6 ficheros BIDS-EEG obligatorios deben existir.
    Devuelve False si alguno falta (las pruebas siguientes dependen de ellos).
    """
    print("\n─── Prueba 1: Existencia de archivos BIDS ───")

    all_ok = True
    for key, path in bids_files.items():
        if path.exists():
            result.ok(f"Encontrado : {path.name}")
        else:
            result.fail(f"FALTANTE   : {path.name}   ({path})")
            all_ok = False

    return all_ok


def test_sample_count(
    bids_files: dict[str, Path],
    raw_timestamps: np.ndarray,
    grid,
    result: ValidationResult,
) -> np.ndarray | None:
    """
    Prueba 2 — El número de muestras en BrainVision debe coincidir
    con el número de filas del CSV original. También verifica sfreq.

    Devuelve la matriz de datos (n_ch, n_samples) en V para reutilizar
    en la prueba 3, o None si la lectura falla.
    """
    print("\n─── Prueba 2: Integridad de muestras (Sample Count) ───")

    try:
        import mne
        raw = mne.io.read_raw_brainvision(
            str(bids_files["vhdr"]), preload=True, verbose=False
        )
    except Exception as exc:
        result.fail(f"No se pudo leer el archivo BrainVision con MNE: {exc}")
        return None

    bids_n = raw.n_times
    raw_n  = len(raw_timestamps)

    result.info(f"Muestras en eeg_data.csv     : {raw_n}")
    result.info(f"Muestras en archivo BIDS     : {bids_n}")
    result.info(f"Rejilla del reloj común      : {grid.n_grid} "
                f"({grid.n_grid - raw_n} interpoladas)")
    result.info(f"sfreq en archivo BIDS        : {raw.info['sfreq']} Hz")

    if bids_n == grid.n_grid:
        result.ok(f"Conteo de muestras = rejilla ({bids_n} muestras)")
    else:
        result.fail(
            f"Discrepancia de muestras: rejilla={grid.n_grid}, BIDS={bids_n} "
            f"(diferencia={abs(bids_n - grid.n_grid)})"
        )

    if raw.info["sfreq"] == SFREQ:
        result.ok(f"Frecuencia de muestreo correcta ({SFREQ} Hz)")
    else:
        result.fail(
            f"sfreq incorrecta: esperada={SFREQ} Hz, "
            f"encontrada={raw.info['sfreq']} Hz"
        )

    return raw.get_data()   # (n_ch, n_samples) en V


def test_signal_fidelity(
    bids_data_v: np.ndarray,
    raw_data_uv: np.ndarray,
    chan_names: list[str],
    grid,
    result: ValidationResult,
    n_samples: int = N_SAMPLE_POINTS,
) -> None:
    """
    Prueba 3 — Compara N puntos aleatorios entre CSV original (µV)
    y datos BIDS (V). Verifica que la escala 1e-6 se aplicó correctamente.

    bids_data_v : (n_ch, n_samples) leído con MNE, en Voltios
    raw_data_uv : (n_ch, n_samples) del CSV, en µV
    """
    print(f"\n─── Prueba 3: Preservación de señal ({n_samples} puntos aleatorios) ───")

    if bids_data_v.shape != (raw_data_uv.shape[0], grid.n_grid):
        result.fail(
            f"Shape mismatch: rejilla=({raw_data_uv.shape[0]}, {grid.n_grid}), "
            f"BIDS={bids_data_v.shape} — comparación punto a punto imposible"
        )
        return

    n_ch, n_total = raw_data_uv.shape
    sample_idxs   = random.sample(range(n_total), min(n_samples, n_total))
    errors        = []

    for s_idx in sample_idxs:
        for ch_idx, ch_name in enumerate(chan_names):
            expected_v = raw_data_uv[ch_idx, s_idx] * 1e-6   # µV : V
            actual_v   = bids_data_v[ch_idx, grid.k[s_idx]]

            if not np.isclose(expected_v, actual_v, rtol=RTOL, atol=ATOL):
                errors.append(
                    f"    muestra={s_idx} canal={ch_name}: "
                    f"CSV:V={expected_v:.6e}  BIDS={actual_v:.6e}"
                )

    if not errors:
        result.ok(
            f"{n_samples} puntos × {n_ch} canales matemáticamente equivalentes "
            f"(np.isclose | escala µV:V correcta)"
        )
    else:
        result.fail(
            f"Se detectaron {len(errors)} discrepancias en la señal:"
        )
        for e in errors[:10]:   # mostrar máximo 10 líneas
            result.info(e)
        if len(errors) > 10:
            result.info(f"    ... y {len(errors)-10} más")


def test_events_integrity(
    bids_files: dict[str, Path],
    marker_df: pd.DataFrame,
    clock: SessionClock,
    grid,
    result: ValidationResult,
) -> None:
    """
    Prueba 4 — Verifica que todos los marcadores de PsychoPy aparecen
    en *_events.tsv con el onset correcto (tolerancia ±1 muestra):
    onset = tiempo LSL del marcador - primera muestra de la rejilla EEG.

    Columnas esperadas en events.tsv: onset (s), duration, trial_type.
    Las filas 'acq_gap' y las de marcadores reconstruidos (columna source)
    no proceden del CSV y no se cuentan.
    """
    print("\n─── Prueba 4: Integridad de eventos ───")

    events_path = bids_files["events_tsv"]
    if not events_path.exists():
        result.fail("*_events.tsv no encontrado, prueba omitida")
        return

    events_df = pd.read_csv(events_path, sep="\t")
    if "source" in events_df.columns:
        n_gap = int((events_df["source"] == "acquisition").sum())
        n_rec = int((events_df["source"] == "reconstructed").sum())
        result.info(f"Filas acq_gap: {n_gap} | marcadores reconstruidos: {n_rec}")
        events_df = events_df[events_df["source"] == "psychopy"].reset_index(drop=True)

    # Columnas mínimas
    required_cols = {"onset", "duration", "trial_type"}
    missing_cols  = required_cols - set(events_df.columns)
    if missing_cols:
        result.fail(f"Columnas faltantes en events.tsv: {missing_cols}")
        return

    result.info(f"Marcadores en psychopymarkers_data.csv : {len(marker_df)}")
    result.info(f"Eventos en *_events.tsv                : {len(events_df)}")

    # ── Conteo total ──
    if len(events_df) == len(marker_df):
        result.ok(f"Número de eventos idéntico ({len(events_df)})")
    else:
        result.fail(
            f"Discrepancia: CSV={len(marker_df)}, "
            f"TSV={len(events_df)} "
            f"(Δ={abs(len(events_df) - len(marker_df))})"
        )

    # ── Tipos de marcador ──
    raw_types  = set(marker_df["marker"].unique())
    bids_types = set(events_df["trial_type"].astype(str).unique())
    missing_in_bids = raw_types - bids_types

    if missing_in_bids:
        result.fail(f"Tipos de marcador ausentes en BIDS: {missing_in_bids}")
    else:
        result.ok(f"Todos los tipos de marcador presentes ({len(raw_types)} tipos)")
        result.info(f"  {sorted(raw_types)}")

    # ── Verificación de onset de todos los eventos ──
    tol_s   = 1.0 / SFREQ   # ±1 muestra
    t_mk, _ = clock.marker_times(marker_df["timestamp"].to_numpy(dtype=np.float64))
    expected = np.clip(np.round((t_mk - grid.t0) * SFREQ), 0, grid.n_grid - 1) / SFREQ
    n_check = min(len(marker_df), len(events_df))
    onset_errors = 0

    for i in range(n_check):
        expected_onset  = float(expected[i])
        actual_onset    = float(events_df.iloc[i]["onset"])
        delta_ms        = abs(actual_onset - expected_onset) * 1000

        if i < 5:
            result.info(
                f"  Evento {i+1}: '{marker_df.iloc[i]['marker']}'  "
                f"esperado={expected_onset:.4f}s  "
                f"BIDS={actual_onset:.4f}s  "
                f"Δ={delta_ms:.2f}ms"
            )

        if abs(actual_onset - expected_onset) > tol_s + 1e-9:
            onset_errors += 1

    if onset_errors == 0:
        result.ok(
            f"Onsets correctos en {n_check} eventos "
            f"(tolerancia ±{tol_s*1000:.2f}ms = 1 muestra)"
        )
    else:
        result.fail(
            f"{onset_errors}/{n_check} eventos fuera de tolerancia de onset"
        )


def test_json_metadata(
    bids_files: dict[str, Path], result: ValidationResult
) -> None:
    """
    Prueba 5 — El sidecar *_eeg.json debe contener los metadatos del
    amplificador Bitbrain, referencia A1, tierra AFz y resto de campos BIDS.
    """
    print("\n─── Prueba 5: Metadatos del amplificador (sidecar JSON) ───")

    json_path = bids_files["json"]
    if not json_path.exists():
        result.fail("Sidecar JSON no encontrado, prueba omitida")
        return

    with open(json_path, encoding="utf-8") as fh:
        meta = json.load(fh)

    all_ok = True
    for field, expected in REQUIRED_JSON_FIELDS.items():
        actual = meta.get(field)
        if actual is None:
            result.fail(f"Campo ausente   : '{field}'")
            all_ok = False
        elif actual != expected:
            result.fail(
                f"Valor incorrecto: '{field}' "
                f"esperado={expected!r}  encontrado={actual!r}"
            )
            all_ok = False
        else:
            result.info(f"  {field:30s}: {actual!r}  ✓")

    if all_ok:
        result.ok(
            f"Todos los {len(REQUIRED_JSON_FIELDS)} campos de metadatos son correctos "
            f"(Bitbrain Versatile EEG | ref=A1 | ground=AFz)"
        )


def test_channel_structure(
    bids_files: dict[str, Path], result: ValidationResult
) -> None:
    """
    Prueba 6 — *_channels.tsv debe listar exactamente los 22 electrodos
    con type=EEG y units=µV, y NO debe contener los canales eliminados.
    """
    print("\n─── Prueba 6: Estructura de canales (channels.tsv) ───")

    ch_path = bids_files["channels_tsv"]
    if not ch_path.exists():
        result.fail("*_channels.tsv no encontrado, prueba omitida")
        return

    ch_df = pd.read_csv(ch_path, sep="\t")

    # Columnas mínimas
    missing_cols = REQUIRED_CHANNELS_COLS - set(ch_df.columns)
    if missing_cols:
        result.fail(f"Columnas faltantes en channels.tsv: {missing_cols}")
        return

    result.info(f"Canales en channels.tsv : {len(ch_df)}")
    result.info(f"Canales esperados       : {len(CHAN_NAMES_22)}")

    # Conteo
    if len(ch_df) == len(CHAN_NAMES_22):
        result.ok(f"Número de canales correcto ({len(CHAN_NAMES_22)})")
    else:
        result.fail(
            f"Discrepancia: esperados={len(CHAN_NAMES_22)}, "
            f"encontrados={len(ch_df)}"
        )

    # Nombres presentes
    bids_ch_set    = set(ch_df["name"].astype(str))
    expected_set   = set(CHAN_NAMES_22)
    missing_ch     = expected_set - bids_ch_set
    extra_ch       = bids_ch_set  - expected_set

    if missing_ch:
        result.fail(f"Electrodos faltantes: {sorted(missing_ch)}")
    else:
        result.ok(f"Los 22 electrodos 10-20 están presentes")

    if extra_ch:
        result.warn(f"Canales inesperados detectados: {sorted(extra_ch)}")

    # Canales eliminados no deben aparecer
    for dropped in CHANS_DROP:
        if dropped in bids_ch_set:
            result.fail(
                f"Canal eliminado '{dropped}' sigue presente en channels.tsv"
            )

    # Tipo debe ser EEG
    if "type" in ch_df.columns:
        non_eeg = ch_df[ch_df["type"].str.upper() != "EEG"]["name"].tolist()
        if non_eeg:
            result.warn(f"Canales con type ≠ EEG: {non_eeg}")
        else:
            result.ok("Todos los canales tienen type=EEG")

    # Unidades deben ser µV / uV
    if "units" in ch_df.columns:
        valid_units = {"µV", "uV", "microV"}
        bad_units   = ch_df[~ch_df["units"].isin(valid_units)][["name","units"]]
        if len(bad_units) > 0:
            result.warn(
                f"Canales con unidades inesperadas: "
                f"{bad_units.to_dict('records')}"
            )
        else:
            result.ok("Unidades correctas (µV) en todos los canales")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validación cruzada del pipeline CSV : BIDS-EEG"
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=Path(__file__).parent.parent.parent / "data" / "raw",
        help="Directorio raíz de datos crudos (default: ./data/raw)",
    )
    parser.add_argument(
        "--bids-dir", type=Path, default=Path(__file__).parent.parent.parent / "data" / "raw_bids",
        help="Directorio raíz BIDS de salida (default: ./data/raw_bids)",
    )
    parser.add_argument(
        "--participant", type=str, default=None,
        help="Forzar un participante concreto (ej. participant_03)",
    )
    parser.add_argument(
        "--condition", type=str, default=None,
        help="Forzar una condición (Neutral o Ecologico)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Semilla aleatoria para reproducibilidad",
    )
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    # ── Descubrir sujetos ──
    subjects = discover_subjects(args.raw_dir)
    if not subjects:
        print(f"Error: no se encontraron participantes en '{args.raw_dir}'")
        sys.exit(1)

    # ── Seleccionar sujeto ──
    if args.participant or args.condition:
        filtered = subjects
        if args.condition:
            filtered = [s for s in filtered if s[0] == args.condition]
        if args.participant:
            filtered = [s for s in filtered if s[2].name == args.participant]
        if not filtered:
            print(
                f"Error: combinación no encontrada — "
                f"participant='{args.participant}'  condition='{args.condition}'"
            )
            sys.exit(1)
        chosen = random.choice(filtered)
    else:
        chosen = random.choice(subjects)

    condition_name, ses_label, raw_participant_dir = chosen
    sub_id = extract_participant_number(raw_participant_dir.name)

    # ── Localizar archivos BIDS ──
    bids_files = locate_bids_files(args.bids_dir, sub_id, ses_label)

    print("=" * 65)
    print("  VALIDACIÓN CRUZADA DEL PIPELINE CSV: BIDS-EEG")
    print("=" * 65)
    print(f"  Participante : {raw_participant_dir.name}  (sub-{sub_id})")
    print(f"  Condición    : {condition_name}  ({ses_label})")
    print(f"  Raw dir      : {raw_participant_dir}")
    print(f"  BIDS dir     : {args.bids_dir / f'sub-{sub_id}' / ses_label / 'eeg'}")
    print("=" * 65)

    # ── Cargar datos crudos ──
    eeg_path    = raw_participant_dir / "eeg_data.csv"
    marker_path = raw_participant_dir / "psychopymarkers_data.csv"

    for p in [eeg_path, marker_path]:
        if not p.exists():
            print(f"\nError: no se encontró el archivo crudo '{p}'")
            sys.exit(1)

    raw_data_uv, raw_timestamps, chan_names = load_raw_eeg_csv(eeg_path)
    marker_df = load_markers_csv(marker_path)

    # ── Ejecutar baterías de pruebas ──
    result = ValidationResult()

    files_ok = test_file_existence(bids_files, result)

    if not files_ok:
        print(
            "\n  ⛔ Archivos BIDS incompletos — "
            "pruebas 2-6 omitidas.\n"
            "     Asegúrate de haber ejecutado convert_to_bids.py primero."
        )
    else:
        clock = SessionClock(raw_participant_dir, CACHE_DIR)
        grid = clock.grid("eeg", raw_timestamps, SFREQ)
        bids_data_v = test_sample_count(bids_files, raw_timestamps, grid, result)

        if bids_data_v is not None:
            test_signal_fidelity(bids_data_v, raw_data_uv, chan_names, grid, result)
        else:
            result.warn("Prueba 3 omitida (no se pudo leer la señal BIDS con MNE)")

        test_events_integrity(bids_files, marker_df, clock, grid, result)
        test_json_metadata(bids_files, result)
        test_channel_structure(bids_files, result)

    # ── Reporte final ──
    print("\n" + "=" * 65)
    print("  RESULTADOS")
    print("=" * 65)
    result.print_report()
    print()
    print(
        f"  Total: {result.passed} pasadas | "
        f"{result.failed} fallidas | "
        f"{result.warnings} avisos"
    )

    if result.all_passed:
        print("\n VALIDACIÓN SUPERADA — Pipeline CSV : BIDS-EEG íntegro")
    else:
        print("\n VALIDACIÓN FALLIDA — Revisa los errores indicados arriba")

    print("=" * 65)
    sys.exit(0 if result.all_passed else 1)


if __name__ == "__main__":
    main()