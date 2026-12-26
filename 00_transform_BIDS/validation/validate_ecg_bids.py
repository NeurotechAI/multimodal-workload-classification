#!/usr/bin/env python3
"""
validate_bids.py
====================
Validación cruzada del pipeline ECG LSL -> BIDS (_physio.tsv.gz).

Selecciona aleatoriamente un participante+condición y ejecuta 4 pruebas:

  1. Integridad de longitud (filas = rejilla de 256 Hz del reloj común:
     muestras del CSV + muestras perdidas, que son n/a)
  2. Preservación de valores (cada fila del CSV en su posición de la rejilla)
  3. Validación de StartTime (alineación EEG ↔ ECG en el reloj común LSL)

Desde 2026-10-20 la conversión usa los timestamps LSL de lsl_stream.log
(lsl_clock.py); las posiciones esperadas se calculan con el mismo módulo.
  4. Estructura BIDS (archivo, JSON sidecar, campos requeridos)

Uso:
    python validate_ecg_bids.py
    python validate_ecg_bids.py --seed 42
    python validate_ecg_bids.py --participant participant_01 --condition Neutral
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

TASK_LABEL = "nback"
RECORDING_LABEL = "ecg"
SFREQ = 256

EEG_FILE = "eeg_data.csv"
EXG_FILE = "exg_data.csv"

# Canales conectados en el CSV original -> columna BIDS
CHANNEL_MAP = {
    "chann_1": "ecg_lead_I",
    "chann_2": "ecg_lead_II",
}

SCALE_FACTOR = 1e-6  # µV -> V

# Campos REQUIRED en el _physio.json
REQUIRED_JSON_FIELDS = ["SamplingFrequency", "StartTime", "Columns"]

N_SAMPLE_ROWS = 5


# ──────────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ──────────────────────────────────────────────────────────────────────────────


class ValidationResult:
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
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(filepath, sep=sep)
            if "timestamp" in df.columns and len(df.columns) > 1:
                return df.reset_index(drop=True)   # orden del fichero = orden del log LSL
        except Exception:
            continue
    raise ValueError(f"No se pudo leer '{filepath}'")


def load_physio_tsv_gz(gz_path: Path, json_path: Path) -> tuple[pd.DataFrame, dict]:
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


# ──────────────────────────────────────────────────────────────────────────────
# PRUEBAS
# ──────────────────────────────────────────────────────────────────────────────


def test_row_count(
    bids_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    grid,
    result: ValidationResult,
) -> None:
    """Prueba 1: filas del physio = rejilla; n/a exactamente en las muestras perdidas."""
    print("\n─── Prueba 1: Integridad de longitud (Row Count) ───")

    bids_rows = len(bids_df)
    raw_rows = len(raw_df)

    result.info(f"Filas en CSV original (exg_data.csv): {raw_rows}")
    result.info(f"Filas en physio.tsv.gz BIDS:          {bids_rows}")
    result.info(f"Rejilla del reloj común:              {grid.n_grid} "
                f"({grid.n_grid - raw_rows} muestras perdidas)")

    if bids_rows == grid.n_grid:
        result.ok(f"Longitud = rejilla ({bids_rows} filas)")
    else:
        result.fail(f"Discrepancia: rejilla={grid.n_grid}, BIDS={bids_rows}")

    na_rows = bids_df.isna().all(axis=1).to_numpy()
    if bids_rows == grid.n_grid and np.array_equal(na_rows, grid.missing_mask):
        result.ok(f"n/a exactamente en las {int(na_rows.sum())} muestras perdidas")
    else:
        result.fail("Las filas n/a no coinciden con las muestras perdidas")


def test_value_fidelity(
    bids_df: pd.DataFrame,
    sidecar: dict,
    raw_df: pd.DataFrame,
    grid,
    result: ValidationResult,
    n_samples: int = N_SAMPLE_ROWS,
) -> None:
    """
    Prueba 2: Comprueba que los valores del physio.tsv.gz (en V) coinciden
    con los del CSV original (en µV) tras aplicar el factor de escala.
    """
    print(f"\n─── Prueba 2: Preservación de valores ({n_samples} filas aleatorias) ───")

    columns = sidecar["Columns"]
    sample_indices = random.sample(range(len(raw_df)), min(n_samples, len(raw_df)))

    all_ok = True

    for i, idx in enumerate(sample_indices, 1):
        k = int(grid.k[idx])
        result.info(f"Fila {i}/{n_samples} (CSV {idx} → rejilla {k}):")

        for raw_col, bids_col in CHANNEL_MAP.items():
            if bids_col not in columns:
                continue

            bids_val = bids_df.iloc[k][bids_col]
            raw_val = raw_df.iloc[idx][raw_col]

            # El valor BIDS está en V, el original en µV
            expected_val = raw_val * SCALE_FACTOR

            if np.isclose(bids_val, expected_val, rtol=1e-4, atol=5e-5):
                result.info(
                    f"  {bids_col}: {bids_val:.10f} V == "
                    f"{raw_col}: {raw_val:.4f} µV × 1e-6 ✓"
                )
            else:
                result.info(
                    f"  {bids_col}: {bids_val:.10f} V ≠ "
                    f"{raw_col}: {raw_val:.4f} µV × 1e-6 = {expected_val:.10f}"
                )
                all_ok = False

    if all_ok:
        result.ok(f"Valores correctos tras escala µV -> V en {len(sample_indices)} filas")
    else:
        result.fail("Discrepancias en la escala de valores")


def test_start_time(
    sidecar: dict,
    raw_dir: Path,
    clock: SessionClock,
    grid,
    result: ValidationResult,
) -> None:
    """
    Prueba 3: Verifica que StartTime en el JSON coincide con
    t0_ecg - t0_eeg en el reloj común (primeras muestras de ambas rejillas).
    """
    print("\n─── Prueba 3: Validación de StartTime (alineación EEG ↔ ECG) ───")

    eeg_path = raw_dir / EEG_FILE
    exg_path = raw_dir / EXG_FILE

    if not eeg_path.exists():
        result.warn(f"No se encontró '{EEG_FILE}', se omite prueba de StartTime")
        return
    if not exg_path.exists():
        result.warn(f"No se encontró '{EXG_FILE}', se omite prueba de StartTime")
        return

    eeg_t0 = clock.eeg_t0(eeg_path, SFREQ)
    ecg_t0 = grid.t0
    expected_start_time = ecg_t0 - eeg_t0

    json_start_time = sidecar.get("StartTime")

    result.info(f"t0 EEG:             {eeg_t0:.6f}")
    result.info(f"t0 ECG:             {ecg_t0:.6f}")
    result.info(f"StartTime esperado: {expected_start_time:.6f}s")
    result.info(f"StartTime en JSON:  {json_start_time}s")

    if json_start_time is None:
        result.fail("StartTime ausente en JSON sidecar")
    elif np.isclose(json_start_time, expected_start_time, atol=1e-4):
        result.ok(f"StartTime correcto ({json_start_time:.6f}s)")
    else:
        result.fail(
            f"StartTime incorrecto: JSON={json_start_time:.6f}s, "
            f"esperado={expected_start_time:.6f}s — "
            f"riesgo de desalineación EEG ↔ ECG"
        )


def test_bids_structure(
    sidecar: dict,
    gz_path: Path,
    result: ValidationResult,
) -> None:
    """Prueba 4: Verifica la estructura BIDS del archivo ECG."""
    print("\n─── Prueba 4: Estructura BIDS ───")

    all_ok = True

    # Archivo existe
    if not gz_path.exists():
        result.fail(f"Archivo no encontrado: {gz_path}")
        return

    # Campos REQUIRED
    missing = [f for f in REQUIRED_JSON_FIELDS if f not in sidecar]
    if missing:
        result.info(f"Campos faltantes en JSON: {missing}")
        all_ok = False

    # SamplingFrequency
    sf = sidecar.get("SamplingFrequency")
    if sf != SFREQ:
        result.info(f"SamplingFrequency={sf}, esperado {SFREQ}")
        all_ok = False
    else:
        result.info(f"SamplingFrequency: {sf} Hz ✓")

    # Columns
    cols = sidecar.get("Columns", [])
    expected_cols = list(CHANNEL_MAP.values())
    if cols == expected_cols:
        result.info(f"Columns: {cols} ✓")
    else:
        result.info(f"Columns: {cols}, esperado {expected_cols}")
        all_ok = False

    # Headerless check
    with gzip.open(gz_path, "rt") as f:
        first_line = f.readline().strip()
    first_vals = first_line.split("\t")
    try:
        float(first_vals[0])
        result.info("Headerless: ✓")
    except ValueError:
        result.info(f"Primera línea parece un header: {first_line[:60]}")
        all_ok = False

    if all_ok:
        result.ok("Estructura BIDS correcta (JSON sidecar, headerless, campos válidos)")
    else:
        result.fail("Problemas en la estructura BIDS")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validación cruzada del pipeline ECG LSL -> BIDS"
    )
    parser.add_argument("--raw-dir", type=Path, default=Path(__file__).parent.parent.parent / "data" / "raw")
    parser.add_argument("--bids-dir", type=Path, default=Path(__file__).parent.parent.parent / "data" / "raw_bids")
    parser.add_argument("--participant", type=str, default=None)
    parser.add_argument("--condition", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)

    subjects = discover_subjects(args.raw_dir)
    if not subjects:
        print(f"Error: no se encontraron participantes en '{args.raw_dir}'")
        sys.exit(1)

    # Seleccionar sujeto
    if args.participant or args.condition:
        filtered = subjects
        if args.condition:
            filtered = [s for s in filtered if s[0] == args.condition]
        if args.participant:
            filtered = [s for s in filtered if s[2].name == args.participant]
        if not filtered:
            print(f"Error: no se encontró la combinación solicitada")
            sys.exit(1)
        chosen = random.choice(filtered)
    else:
        chosen = random.choice(subjects)

    condition_name, session, raw_participant_dir = chosen
    sub_id = extract_participant_number(raw_participant_dir.name)

    # Localizar archivos BIDS
    base = f"sub-{sub_id}_ses-{session}_task-{TASK_LABEL}_recording-{RECORDING_LABEL}"
    eeg_dir = args.bids_dir / f"sub-{sub_id}" / f"ses-{session}" / "eeg"
    gz_path = eeg_dir / f"{base}_physio.tsv.gz"
    json_path = eeg_dir / f"{base}_physio.json"

    print("=" * 65)
    print("  VALIDACIÓN CRUZADA — ECG LSL -> BIDS (physio.tsv.gz)")
    print("=" * 65)
    print(f"  Participante : {raw_participant_dir.name} (sub-{sub_id})")
    print(f"  Condición    : {condition_name} (ses-{session})")
    print(f"  Raw dir      : {raw_participant_dir}")
    print(f"  BIDS file    : {gz_path}")
    print("=" * 65)

    # Cargar datos
    if not gz_path.exists() or not json_path.exists():
        print(f"\nError: no se encontró el archivo BIDS ECG '{gz_path}'")
        sys.exit(1)

    bids_df, sidecar = load_physio_tsv_gz(gz_path, json_path)
    print(f"  Cargado: {len(bids_df)} filas, {len(bids_df.columns)} cols")

    exg_path = raw_participant_dir / EXG_FILE
    if not exg_path.exists():
        print(f"\nError: no se encontró '{EXG_FILE}' en {raw_participant_dir}")
        sys.exit(1)
    raw_df = load_raw_csv(exg_path)
    clock = SessionClock(raw_participant_dir, CACHE_DIR)
    grid = clock.grid("exg", raw_df["timestamp"].to_numpy(dtype=np.float64), SFREQ)

    # Ejecutar pruebas
    result = ValidationResult()

    test_row_count(bids_df, raw_df, grid, result)
    test_value_fidelity(bids_df, sidecar, raw_df, grid, result)
    test_start_time(sidecar, raw_participant_dir, clock, grid, result)
    test_bids_structure(sidecar, gz_path, result)

    # Reporte
    print("\n" + "=" * 65)
    print("  RESULTADOS")
    print("=" * 65)
    result.print_report()
    print()
    print(f"  Total: {result.passed} pasadas, {result.failed} fallidas, {result.warnings} avisos")

    if result.all_passed:
        print("\n  VALIDACIÓN SUPERADA — Pipeline ECG íntegro")
    else:
        print("\n  VALIDACIÓN FALLIDA — Revisa los errores arriba")

    print("=" * 65)
    sys.exit(0 if result.all_passed else 1)


if __name__ == "__main__":
    main()