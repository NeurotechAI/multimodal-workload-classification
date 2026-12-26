#!/usr/bin/env python3
"""
validate_events_bids.py
=======================
Validación cruzada de la conversión de marcadores PsychoPy -> BIDS _events.tsv.

Selecciona aleatoriamente un participante+condición y ejecuta 3 pruebas:

  1. Conteo de marcadores (CSV original vs events.tsv)
  2. Preservación de trial_type (nombres de marcadores íntegros)
  3. Consistencia sample↔onset (sample / sfreq == onset)

Las pruebas 1-2 comparan solo las filas con source = 'psychopy': las filas
'acq_gap' (huecos de adquisición del EEG) y los marcadores reconstruidos
(sub-06 / Ecologico) no están en el CSV.  La prueba 3 cubre todas las filas.

Uso:
    python validate_events_bids.py
    python validate_events_bids.py --seed 42
    python validate_events_bids.py --participant participant_01 --condition Neutral
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sys
import io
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
SFREQ = 256  # Hz

EEG_FILE = "eeg_data.csv"
MARKERS_FILE = "psychopymarkers_data.csv"

# Número de filas aleatorias para la prueba de precisión temporal
N_SAMPLE_ROWS = 10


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
                return df
        except Exception:
            continue
    raise ValueError(f"No se pudo leer '{filepath}'")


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


def test_marker_count(
    events_df: pd.DataFrame,
    markers_df: pd.DataFrame,
    result: ValidationResult,
) -> None:
    """Prueba 1: Mismo número de marcadores en el CSV original y en events.tsv."""
    print("\n─── Prueba 1: Conteo de marcadores ───")

    # Filtrar marcadores nulos del original (igual que hace el script de conversión)
    markers_valid = markers_df.dropna(subset=["marker"])
    raw_count = len(markers_valid)
    bids_count = len(events_df)

    result.info(f"Marcadores en CSV original (sin NaN): {raw_count}")
    result.info(f"Filas en _events.tsv:                 {bids_count}")

    if raw_count == bids_count:
        result.ok(f"Conteo idéntico ({bids_count} marcadores)")
    else:
        diff = abs(raw_count - bids_count)
        result.fail(
            f"Discrepancia: original={raw_count}, BIDS={bids_count} "
            f"(diferencia={diff})"
        )


def test_trial_type_preservation(
    events_df: pd.DataFrame,
    markers_df: pd.DataFrame,
    result: ValidationResult,
) -> None:
    """Prueba 2: Los nombres de marcadores se copiaron íntegros a trial_type."""
    print("\n─── Prueba 2: Preservación de trial_type ───")

    markers_valid = markers_df.dropna(subset=["marker"]).reset_index(drop=True)
    raw_markers = markers_valid["marker"].astype(str).tolist()
    bids_markers = events_df["trial_type"].astype(str).tolist()

    # Comparar longitudes primero
    min_len = min(len(raw_markers), len(bids_markers))
    if len(raw_markers) != len(bids_markers):
        result.warn(
            f"Longitudes diferentes ({len(raw_markers)} vs {len(bids_markers)}), "
            f"se comparan las primeras {min_len}"
        )

    mismatches = []
    for i in range(min_len):
        if raw_markers[i] != bids_markers[i]:
            mismatches.append((i, raw_markers[i], bids_markers[i]))

    if not mismatches:
        # Contar tipos únicos
        raw_unique = set(raw_markers)
        bids_unique = set(bids_markers)
        result.info(f"Tipos únicos en original: {len(raw_unique)}")
        result.info(f"Tipos únicos en BIDS:     {len(bids_unique)}")
        result.ok(f"Todos los trial_type coinciden ({min_len}/{min_len})")
    else:
        result.info(f"Primeras discrepancias (máx 5):")
        for i, raw_m, bids_m in mismatches[:5]:
            result.info(f"  Fila {i}: original='{raw_m}' -> BIDS='{bids_m}'")
        result.fail(f"{len(mismatches)} marcadores no coinciden")


def test_sample_onset_consistency(
    events_df: pd.DataFrame,
    result: ValidationResult,
) -> None:
    """
    Prueba 3: Verifica que sample / sfreq == onset para cada fila.
    Esto comprueba la consistencia interna del _events.tsv.
    """
    print("\n─── Prueba 3: Consistencia sample ↔ onset ───")

    if "sample" not in events_df.columns:
        result.warn("Columna 'sample' no encontrada en _events.tsv, se omite")
        return

    onsets = events_df["onset"].values.astype(np.float64)
    samples = events_df["sample"].values.astype(np.float64)
    computed_onsets = samples / SFREQ

    errors = np.abs(onsets - computed_onsets)
    max_error = errors.max()
    max_error_idx = int(errors.argmax())
    n_mismatches = int((errors > 1e-9).sum())

    result.info(f"Total eventos: {len(events_df)}")
    result.info(f"Error máximo:  {max_error:.10f}s (fila {max_error_idx})")

    if max_error_idx < len(events_df):
        row = events_df.iloc[max_error_idx]
        result.info(
            f"  Peor caso: onset={row['onset']}, sample={row['sample']}, "
            f"sample/256={row['sample']/SFREQ:.10f}"
        )

    if max_error < 1e-6:
        result.ok(
            f"Consistencia perfecta: sample/{SFREQ} == onset "
            f"en las {len(events_df)} filas"
        )
    elif n_mismatches == 0:
        result.ok(f"Consistencia correcta (error máximo: {max_error:.10f}s, despreciable)")
    else:
        result.fail(
            f"{n_mismatches} filas con inconsistencia sample↔onset "
            f"(error máx: {max_error:.6f}s)"
        )


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validación cruzada de marcadores PsychoPy -> BIDS _events.tsv"
    )
    parser.add_argument("--raw-dir", type=Path, default=Path(__file__).parent.parent.parent / "data" / "raw")
    parser.add_argument("--bids-dir", type=Path, default=Path(__file__).parent.parent.parent / "data" / "raw_bids")
    parser.add_argument("--participant", type=str, default=None)
    parser.add_argument("--condition", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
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

    # Localizar archivos
    markers_path = raw_participant_dir / MARKERS_FILE
    eeg_path = raw_participant_dir / EEG_FILE
    events_path = (
        args.bids_dir / f"sub-{sub_id}" / f"ses-{session}" / "eeg"
        / f"sub-{sub_id}_ses-{session}_task-{TASK_LABEL}_events.tsv"
    )

    print("=" * 65)
    print("  VALIDACIÓN CRUZADA — MARCADORES PsychoPy -> BIDS _events.tsv")
    print("=" * 65)
    print(f"  Participante : {raw_participant_dir.name} (sub-{sub_id})")
    print(f"  Condición    : {condition_name} (ses-{session})")
    print(f"  Markers CSV  : {markers_path}")
    print(f"  Events TSV   : {events_path}")
    print("=" * 65)

    # Cargar datos
    if not markers_path.exists():
        print(f"\nError: no se encontró '{markers_path}'")
        sys.exit(1)
    if not events_path.exists():
        print(f"\nError: no se encontró '{events_path}'")
        sys.exit(1)
    if not eeg_path.exists():
        print(f"\nError: no se encontró '{eeg_path}'")
        sys.exit(1)

    markers_df = load_raw_csv(markers_path)
    events_all = pd.read_csv(events_path, sep="\t")
    if "source" in events_all.columns:
        events_df = events_all[events_all["source"] == "psychopy"].reset_index(drop=True)
        print(f"  Filas no procedentes del CSV: "
              f"{int((events_all['source'] == 'acquisition').sum())} acq_gap, "
              f"{int((events_all['source'] == 'reconstructed').sum())} reconstruidas")
    else:
        events_df = events_all
    eeg_df = load_raw_csv(eeg_path)
    eeg_t0 = float(eeg_df["timestamp"].iloc[0])

    print(f"  Marcadores originales: {len(markers_df)}")
    print(f"  Eventos BIDS:         {len(events_df)}")
    print(f"  t0 EEG:               {eeg_t0:.6f}")

    # Ejecutar pruebas
    result = ValidationResult()

    test_marker_count(events_df, markers_df, result)
    test_trial_type_preservation(events_df, markers_df, result)
    test_sample_onset_consistency(events_all, result)

    # Reporte
    print("\n" + "=" * 65)
    print("  RESULTADOS")
    print("=" * 65)
    result.print_report()
    print()
    print(f"  Total: {result.passed} pasadas, {result.failed} fallidas, {result.warnings} avisos")

    if result.all_passed:
        print("\n  VALIDACIÓN SUPERADA — Marcadores íntegros")
    else:
        print("\n  VALIDACIÓN FALLIDA — Revisa los errores arriba")

    print("=" * 65)
    sys.exit(0 if result.all_passed else 1)


if __name__ == "__main__":
    main()