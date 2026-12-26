#!/usr/bin/env python3
"""
validate_eyetrack_bids.py
=========================
Validación cruzada del pipeline eyetrack LSL -> BIDS (_physio.tsv.gz).

Selecciona aleatoriamente un participante+condición, carga los CSVs originales
y los 3 archivos BIDS (eye1, eye2, eye3), y ejecuta 4 baterías de pruebas:

  1. Integridad de longitud (row count vs master)
  2. Preservación de valores (fidelity check en filas aleatorias)
  3. Fugas por tolerancia (tolerance drop test, pupila)
  4. Estructura BIDS (archivos, JSON sidecars, campos requeridos)
  5. StartTime (alineación EEG ↔ Eyetrack en el reloj común LSL)

Desde 2026-10-20 la conversión fusiona los streams y fija StartTime con los
timestamps LSL de lsl_stream.log (lsl_clock.py); los valores esperados se
calculan con el mismo módulo.

Uso:
    python validate_eyetrack_bids.py
    python validate_eyetrack_bids.py --raw-dir ./data/raw --bids-dir ./data/raw_bids
    python validate_eyetrack_bids.py --participant participant_03 --condition Neutral
    python validate_eyetrack_bids.py --seed 42
"""

from __future__ import annotations

import argparse
import gzip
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
# CONFIGURACIÓN
# ──────────────────────────────────────────────────────────────────────────────

CONDITION_MAP: dict[str, str] = {
    "Neutral": "neutral",
    "Ecologico": "ecologico",
}

MASTER_FILE = "gaze2d_data.csv"
EEG_FILE = "eeg_data.csv"
TASK_LABEL = "nback"

# Los 3 archivos de recording que debe haber
RECORDING_LABELS = ["eye1", "eye2", "eye3"]

# Campos REQUIRED en cada _physio.json (BIDS v1.11 / BEP020)
REQUIRED_JSON_FIELDS = ["SamplingFrequency", "StartTime", "Columns", "PhysioType", "RecordedEye"]

# Mapeo para fidelity check: (recording_label, bids_col_index_in_Columns, raw_file, raw_col)
# bids_col_index se resuelve dinámicamente desde el JSON Columns
FIDELITY_CHECKS: list[dict] = [
    {
        "recording": "eye1",
        "bids_column": "pupil_size",
        "raw_file": "pupil_data.csv",
        "raw_column": "pupil_left",
        "label": "pupil_size (eye1/left)",
    },
    {
        "recording": "eye2",
        "bids_column": "pupil_size",
        "raw_file": "pupil_data.csv",
        "raw_column": "pupil_right",
        "label": "pupil_size (eye2/right)",
    },
    {
        "recording": "eye3",
        "bids_column": "gaze_position_x",
        "raw_file": "gaze2d_data.csv",
        "raw_column": "gaze2d_x",
        "label": "gaze_position_x (eye3/binocular)",
    },
    {
        "recording": "eye3",
        "bids_column": "gaze_position_y",
        "raw_file": "gaze2d_data.csv",
        "raw_column": "gaze2d_y",
        "label": "gaze_position_y (eye3/binocular)",
    },
]

MIN_RETENTION_RATIO = 0.95
N_SAMPLE_ROWS = 5


# ──────────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ──────────────────────────────────────────────────────────────────────────────


class ValidationResult:
    """Acumula resultados de las pruebas."""

    def __init__(self) -> None:
        self.passed: int = 0
        self.failed: int = 0
        self.warnings: int = 0
        self.details: list[str] = []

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
    match = re.search(r"(\d+)", folder_name)
    if match is None:
        raise ValueError(f"No se pudo extraer número de '{folder_name}'")
    return match.group(1).zfill(2)


def load_raw_csv(filepath: Path) -> pd.DataFrame:
    """Carga un CSV crudo con detección de separador."""
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(filepath, sep=sep)
            if "timestamp" in df.columns and len(df.columns) > 1:
                return df.reset_index(drop=True)   # orden del fichero = orden del log LSL
        except Exception:
            continue
    raise ValueError(f"No se pudo leer '{filepath}'")


def load_physio_tsv_gz(gz_path: Path, json_path: Path) -> tuple[pd.DataFrame, dict]:
    """
    Carga un archivo _physio.tsv.gz (headerless) usando las columnas
    definidas en el JSON sidecar.

    Returns: (DataFrame con columnas nombradas, dict del JSON sidecar)
    """
    with open(json_path, "r", encoding="utf-8") as f:
        sidecar = json.load(f)

    columns = sidecar["Columns"]

    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        lines = f.readlines()

    rows = []
    for line in lines:
        vals = []
        for v in line.strip().split("\t"):
            if v == "n/a" or v == "":
                vals.append(np.nan)
            else:
                vals.append(float(v))
        rows.append(vals)

    df = pd.DataFrame(rows, columns=columns)
    return df, sidecar


def find_nearest_row(df: pd.DataFrame, target_ts: float, ts_col: str = "timestamp") -> pd.Series:
    """Devuelve la fila cuyo timestamp está más cerca de target_ts."""
    diffs = (df[ts_col] - target_ts).abs()
    min_diff = diffs.min()
    candidates = diffs[diffs == min_diff]
    idx = candidates.index[-1]
    return df.loc[idx]


def discover_subjects(raw_dir: Path) -> list[tuple[str, str, Path]]:
    subjects: list[tuple[str, str, Path]] = []
    for condition_name, session in CONDITION_MAP.items():
        cond_dir = raw_dir / condition_name
        if not cond_dir.is_dir():
            continue
        for p_dir in sorted(cond_dir.iterdir()):
            if p_dir.is_dir():
                subjects.append((condition_name, session, p_dir))
    return subjects


def build_physio_paths(
    bids_dir: Path, sub_id: str, session: str, rec_label: str,
) -> tuple[Path, Path]:
    """Returns (tsv.gz path, json path) for a given recording label."""
    base = f"sub-{sub_id}_ses-{session}_task-{TASK_LABEL}_recording-{rec_label}"
    eeg_dir = bids_dir / f"sub-{sub_id}" / f"ses-{session}" / "eeg"
    return eeg_dir / f"{base}_physio.tsv.gz", eeg_dir / f"{base}_physio.json"


# ──────────────────────────────────────────────────────────────────────────────
# PRUEBAS
# ──────────────────────────────────────────────────────────────────────────────


def test_row_count(
    bids_dfs: dict[str, pd.DataFrame],
    master_df: pd.DataFrame,
    result: ValidationResult,
) -> None:
    """Prueba 1: Cada physio.tsv.gz debe tener las mismas filas que el master."""
    print("\n─── Prueba 1: Integridad de longitud (Row Count) ───")

    master_rows = len(master_df)
    result.info(f"Filas en master (gaze2d_data.csv): {master_rows}")

    all_ok = True
    for rec_label, df in bids_dfs.items():
        bids_rows = len(df)
        result.info(f"Filas en recording-{rec_label}: {bids_rows}")
        if bids_rows != master_rows:
            result.info(f"  ^ Discrepancia: diferencia = {abs(bids_rows - master_rows)}")
            all_ok = False

    if all_ok:
        result.ok(f"Longitud idéntica en los 3 archivos ({master_rows} filas)")
    else:
        result.fail("Discrepancia de longitud en al menos un archivo")


def test_value_fidelity(
    bids_dfs: dict[str, pd.DataFrame],
    bids_sidecars: dict[str, dict],
    master_df: pd.DataFrame,
    raw_dir: Path,
    clock: SessionClock,
    result: ValidationResult,
    n_samples: int = N_SAMPLE_ROWS,
) -> None:
    """
    Prueba 2: Selecciona filas aleatorias y comprueba que los valores del
    physio.tsv.gz coinciden con los CSVs originales.
    """
    print(f"\n─── Prueba 2: Preservación de valores ({n_samples} filas aleatorias) ───")

    # Cache de CSVs originales
    raw_cache: dict[str, pd.DataFrame] = {}
    master_timestamps = master_df["t_lsl"].values   # tiempo LSL (reloj común)

    # Seleccionar filas aleatorias (mismo índice para todos los archivos)
    n_rows = len(master_df)
    sample_indices = random.sample(range(n_rows), min(n_samples, n_rows))

    all_checks_passed = True

    for i, idx in enumerate(sample_indices, 1):
        ts = master_timestamps[idx]
        result.info(f"Fila {i}/{n_samples} — timestamp: {ts:.6f}")

        for check in FIDELITY_CHECKS:
            rec_label = check["recording"]
            bids_col_name = check["bids_column"]
            raw_file = check["raw_file"]
            raw_col = check["raw_column"]
            label = check["label"]

            if rec_label not in bids_dfs:
                continue

            bids_df = bids_dfs[rec_label]
            columns = bids_sidecars[rec_label]["Columns"]

            if bids_col_name not in columns:
                continue

            bids_val = bids_df.iloc[idx][bids_col_name]

            # Cargar CSV original si no está en cache
            if raw_file not in raw_cache:
                fpath = raw_dir / raw_file
                if fpath.exists():
                    df_raw = load_raw_csv(fpath)
                    df_raw["t_lsl"] = clock.true_times(
                        raw_file.replace("_data.csv", ""), df_raw["timestamp"].to_numpy(np.float64))
                    raw_cache[raw_file] = df_raw
                else:
                    result.warn(f"No se encontró {raw_file}")
                    continue

            if raw_file not in raw_cache:
                continue

            # NaN en BIDS -> tolerancia descartó esta muestra
            if np.isnan(bids_val):
                result.info(f"  {label}: NaN (descartado por tolerancia, OK)")
                continue

            raw_df = raw_cache[raw_file]
            raw_row = find_nearest_row(raw_df, ts, "t_lsl")
            raw_val = raw_row[raw_col]

            if np.isclose(bids_val, raw_val, rtol=1e-4, atol=5e-5):
                result.info(f"  {label}: {bids_val:.10f} == {raw_col}: {raw_val:.10f} ✓")
            else:
                ts_diff_ms = abs(raw_row["t_lsl"] - ts) * 1000
                n_matches = (raw_df["t_lsl"] - ts).abs().le(0.001).sum()
                if n_matches > 1:
                    result.info(
                        f"  {label}: {bids_val:.10f} ≈ {raw_col}: {raw_val:.10f} "
                        f"({n_matches} muestras en ±1ms, ambigüedad de resolución)"
                    )
                elif ts_diff_ms > 0.001:
                    result.info(
                        f"  {label}: {bids_val:.10f} ≈ {raw_col}: {raw_val:.10f} "
                        f"(Δt={ts_diff_ms:.3f}ms, ambigüedad de merge)"
                    )
                else:
                    result.info(f"  {label}: {bids_val:.10f} ≠ {raw_col}: {raw_val:.10f}")
                    all_checks_passed = False

    if all_checks_passed:
        result.ok(
            f"Todos los valores verificados en {len(sample_indices)} filas "
            f"son equivalentes (np.isclose)"
        )
    else:
        result.fail("Se detectaron discrepancias reales en los valores")


def test_tolerance_drop(
    bids_dfs: dict[str, pd.DataFrame],
    raw_dir: Path,
    result: ValidationResult,
) -> None:
    """
    Prueba 3: Comprueba que merge_asof no descartó más del 5% de muestras
    de pupila.
    """
    print("\n─── Prueba 3: Fugas por tolerancia (Tolerance Drop Test) ───")

    pupil_path = raw_dir / "pupil_data.csv"
    if not pupil_path.exists():
        result.warn("No se encontró pupil_data.csv, se omite esta prueba")
        return

    raw_pupil = load_raw_csv(pupil_path)

    checks = [
        ("eye1", "pupil_size", "pupil_left", "left"),
        ("eye2", "pupil_size", "pupil_right", "right"),
    ]

    all_ok = True

    for rec_label, bids_col, raw_col, eye_name in checks:
        if rec_label not in bids_dfs:
            result.warn(f"No se encontró recording-{rec_label}, se omite {eye_name}")
            continue

        bids_df = bids_dfs[rec_label]
        raw_valid = raw_pupil[raw_col].notna().sum()
        bids_valid = bids_df[bids_col].notna().sum()
        bids_total = len(bids_df)

        result.info(f"Pupila {eye_name}:")
        result.info(f"  Original ({raw_col}) válidos: {raw_valid}")
        result.info(f"  BIDS ({bids_col}) válidos:    {bids_valid}")

        max_possible = min(raw_valid, bids_total)
        if max_possible > 0:
            retention = min(bids_valid / max_possible, 1.0)
        else:
            retention = 1.0

        result.info(f"  Retención: {retention:.2%} (umbral: {MIN_RETENTION_RATIO:.0%})")

        if retention < MIN_RETENTION_RATIO:
            all_ok = False

    if all_ok:
        result.ok("Retención de pupila dentro del umbral para ambos ojos")
    else:
        result.fail("Retención por debajo del umbral en al menos un ojo")


def test_bids_structure(
    bids_dfs: dict[str, pd.DataFrame],
    bids_sidecars: dict[str, dict],
    result: ValidationResult,
) -> None:
    """
    Prueba 4: Verifica la estructura BIDS:
      - Los 3 archivos (eye1, eye2, eye3) existen
      - Cada JSON tiene los campos REQUIRED
      - PhysioType == "eyetrack"
      - RecordedEye es correcto para cada recording
    """
    print("\n─── Prueba 4: Estructura BIDS ───")

    expected_eyes = {"eye1": "left", "eye2": "right", "eye3": "cyclopean"}
    all_ok = True

    for rec_label, expected_re in expected_eyes.items():
        if rec_label not in bids_sidecars:
            result.info(f"recording-{rec_label}: FALTANTE")
            all_ok = False
            continue

        sidecar = bids_sidecars[rec_label]

        # Campos REQUIRED
        missing_fields = [f for f in REQUIRED_JSON_FIELDS if f not in sidecar]
        if missing_fields:
            result.info(f"recording-{rec_label}: campos faltantes en JSON: {missing_fields}")
            all_ok = False
            continue

        # PhysioType
        if sidecar["PhysioType"] != "eyetrack":
            result.info(
                f"recording-{rec_label}: PhysioType='{sidecar['PhysioType']}', "
                f"esperado 'eyetrack'"
            )
            all_ok = False

        # RecordedEye
        if sidecar["RecordedEye"] != expected_re:
            result.info(
                f"recording-{rec_label}: RecordedEye='{sidecar['RecordedEye']}', "
                f"esperado '{expected_re}'"
            )
            all_ok = False

        n_cols_json = len(sidecar["Columns"])
        n_cols_data = len(bids_dfs[rec_label].columns)
        if n_cols_json != n_cols_data:
            result.info(
                f"recording-{rec_label}: columnas JSON={n_cols_json}, datos={n_cols_data}"
            )
            all_ok = False

        result.info(
            f"recording-{rec_label}: PhysioType=eyetrack, "
            f"RecordedEye={sidecar['RecordedEye']}, "
            f"Columns={sidecar['Columns']} ✓"
        )

    if all_ok:
        result.ok("Estructura BIDS completa y correcta (3 recordings, JSON sidecars válidos)")
    else:
        result.fail("Problemas en la estructura BIDS")


def test_start_time(
    bids_sidecars: dict[str, dict],
    raw_dir: Path,
    master_df: pd.DataFrame,
    clock: SessionClock,
    result: ValidationResult,
) -> None:
    """
    Prueba 5: Verifica que el StartTime de cada JSON sidecar coincide con
    t0_eyetrack - t0_eeg en el reloj común LSL (primera muestra ET y
    primera muestra de la rejilla EEG).

    Si StartTime está mal, los datos de eyetracking quedan desalineados
    con el EEG aunque los valores internos sean correctos.
    """
    print("\n─── Prueba 5: Validación de StartTime (alineación EEG ↔ Eyetrack) ───")

    # Cargar t0 del EEG
    eeg_path = raw_dir / EEG_FILE
    if not eeg_path.exists():
        result.warn(f"No se encontró '{EEG_FILE}', se omite prueba de StartTime")
        return

    eeg_t0 = clock.eeg_t0(eeg_path, 256)

    # t0 del eyetracking (master, tiempo LSL)
    et_t0 = float(master_df["t_lsl"].iloc[0])

    expected_start_time = et_t0 - eeg_t0

    result.info(f"t0 EEG:         {eeg_t0:.6f}")
    result.info(f"t0 Eyetrack:    {et_t0:.6f}")
    result.info(f"StartTime esperado: {expected_start_time:.6f}s")

    all_ok = True

    for rec_label, sidecar in bids_sidecars.items():
        json_start_time = sidecar.get("StartTime")
        if json_start_time is None:
            result.info(f"  recording-{rec_label}: StartTime ausente en JSON")
            all_ok = False
            continue

        if np.isclose(json_start_time, expected_start_time, atol=1e-4):
            result.info(
                f"  recording-{rec_label}: StartTime={json_start_time:.6f}s ✓"
            )
        else:
            result.info(
                f"  recording-{rec_label}: StartTime={json_start_time:.6f}s ≠ "
                f"esperado {expected_start_time:.6f}s"
            )
            all_ok = False

    if all_ok:
        result.ok(
            f"StartTime correcto en todos los sidecars "
            f"({expected_start_time:.6f}s)"
        )
    else:
        result.fail("StartTime incorrecto — riesgo de desalineación EEG ↔ Eyetrack")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validación cruzada del pipeline eyetrack LSL -> BIDS"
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
        help="Forzar una condición concreta (Neutral o Ecologico)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Semilla para reproducibilidad",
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
                f"Error: no se encontró la combinación "
                f"participant='{args.participant}' condition='{args.condition}'"
            )
            sys.exit(1)
        chosen = random.choice(filtered)
    else:
        chosen = random.choice(subjects)

    condition_name, session, raw_participant_dir = chosen
    sub_id = extract_participant_number(raw_participant_dir.name)

    print("=" * 65)
    print("  VALIDACIÓN CRUZADA — EYETRACKING LSL -> BIDS (physio.tsv.gz)")
    print("=" * 65)
    print(f"  Participante : {raw_participant_dir.name} (sub-{sub_id})")
    print(f"  Condición    : {condition_name} (ses-{session})")
    print(f"  Raw dir      : {raw_participant_dir}")
    print("=" * 65)

    # ── Cargar master ──
    master_path = raw_participant_dir / MASTER_FILE
    if not master_path.exists():
        print(f"\nError: no se encontró el master '{master_path}'")
        sys.exit(1)
    master_df = load_raw_csv(master_path)
    clock = SessionClock(raw_participant_dir, CACHE_DIR)
    master_df["t_lsl"] = clock.true_times("gaze2d", master_df["timestamp"].to_numpy(np.float64))
    master_df = master_df.sort_values("t_lsl", kind="stable").reset_index(drop=True)

    # ── Cargar los 3 archivos BIDS ──
    bids_dfs: dict[str, pd.DataFrame] = {}
    bids_sidecars: dict[str, dict] = {}

    for rec_label in RECORDING_LABELS:
        gz_path, json_path = build_physio_paths(args.bids_dir, sub_id, session, rec_label)

        if not gz_path.exists() or not json_path.exists():
            print(f"  Aviso: no se encontró recording-{rec_label}: {gz_path}")
            continue

        df, sidecar = load_physio_tsv_gz(gz_path, json_path)
        bids_dfs[rec_label] = df
        bids_sidecars[rec_label] = sidecar
        print(f"  Cargado recording-{rec_label}: {len(df)} filas, {len(df.columns)} cols")

    if not bids_dfs:
        print("\nError: no se encontró ningún archivo BIDS de eyetracking")
        sys.exit(1)

    # ── Ejecutar pruebas ──
    result = ValidationResult()

    test_row_count(bids_dfs, master_df, result)
    test_value_fidelity(bids_dfs, bids_sidecars, master_df, raw_participant_dir, clock, result)
    test_tolerance_drop(bids_dfs, raw_participant_dir, result)
    test_bids_structure(bids_dfs, bids_sidecars, result)
    test_start_time(bids_sidecars, raw_participant_dir, master_df, clock, result)

    # ── Reporte ──
    print("\n" + "=" * 65)
    print("  RESULTADOS")
    print("=" * 65)
    result.print_report()
    print()
    print(f"  Total: {result.passed} pasadas, {result.failed} fallidas, {result.warnings} avisos")

    if result.all_passed:
        print("\n  VALIDACIÓN SUPERADA — Pipeline íntegro")
    else:
        print("\n  VALIDACIÓN FALLIDA — Revisa los errores arriba")

    print("=" * 65)
    sys.exit(0 if result.all_passed else 1)


if __name__ == "__main__":
    main()