#!/usr/bin/env python3
"""
lsl_to_bids.py
===================
Convierte datos de eyetracking del Tobii Pro Glasses 3 (grabados vía LSL)
al estándar BIDS v1.11 (BEP020) como _physio.tsv.gz + _physio.json
dentro de la carpeta eeg/.

Formato BIDS para eyetracking:
  - Suffix: _physio.tsv.gz (headerless, comprimido con gzip)
  - Sidecar: _physio.json con PhysioType: "eyetrack"
  - Separación REQUIRED por ojo: recording-eye1 (left), recording-eye2 (right)
  - Señal binocular combinada: recording-eye3 (cyclopean)
  - RecordedEye REQUIRED en cada JSON sidecar

Estructura esperada de entrada:
    ./data/raw/
        Neutral/
            participant_01/
                eeg_data.csv              (para obtener t0)
                gaze2d_data.csv           (binocular combinada)
                pupil_data.csv            (pupil_left, pupil_right)
                gaze3d_data.csv           (binocular combinada)
                gazedirection_data.csv    (left + right)
                gazeorigin_data.csv       (left + right)
            ...
        Ecologico/
            ...

Estructura de salida (se integra en el BIDS ya existente):
    ./data/raw_bids/
        sub-01/ses-neutral/eeg/
            sub-01_ses-neutral_task-nback_recording-eye1_physio.tsv.gz
            sub-01_ses-neutral_task-nback_recording-eye1_physio.json
            sub-01_ses-neutral_task-nback_recording-eye2_physio.tsv.gz
            sub-01_ses-neutral_task-nback_recording-eye2_physio.json
            sub-01_ses-neutral_task-nback_recording-eye3_physio.tsv.gz
            sub-01_ses-neutral_task-nback_recording-eye3_physio.json

Requisitos:
    pip install pandas numpy scipy tqdm

Reloj común (2026-10-20)
------------------------
Cada muestra lleva su timestamp LSL (lsl_stream.log, lsl_clock.py), en el
mismo reloj que el EEG y el ECG.  Antes se usaba el tiempo de recepción del
CSV y StartTime = primera recepción ET - primera recepción EEG; las pérdidas
de muestras del EEG y el retardo de transporte del eye-tracker (0.1-1 s
mayor que el del EEG) dejaban el eye-tracking desalineado con los eventos
hasta 48 s.  Ahora:
  * la columna timestamp es el tiempo LSL desde la primera muestra ET;
  * StartTime = primera muestra ET - primera muestra de la rejilla EEG, en
    el reloj común, que es el tiempo cero de *_events.tsv;
  * los cinco streams de Tobii se fusionan por timestamp LSL (todos llevan
    el mismo para una misma muestra), no por tiempo de recepción, que en
    ráfagas de recepción emparejaba muestras distintas.

Uso:
    python lsl_to_bids.py                         # todos los participantes
    python lsl_to_bids.py --only Neutral:06       # una sesión
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lsl_clock import SessionClock  # noqa: E402

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ──────────────────────────────────────────────────────────────────────────────

RAW_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
BIDS_DIR = Path(__file__).parent.parent.parent / "data" / "raw_bids"
CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "_cache_lsl_clock"
QC_REPORT = Path(__file__).parent.parent / "clock_qc_et.tsv"

CONDITION_MAP: dict[str, str] = {
    "Neutral": "neutral",
    "Ecologico": "ecologico",
}

TASK_LABEL = "nback"
SFREQ = 50  # Hz — Tobii Pro Glasses 3
EEG_SFREQ = 256  # Hz — rejilla EEG que define el tiempo cero de los eventos

# Archivos de entrada
EEG_FILE = "eeg_data.csv"
MASTER_FILE = "gaze2d_data.csv"

EYETRACK_FILES = [
    "gaze2d_data.csv",
    "pupil_data.csv",
    "gaze3d_data.csv",
    "gazedirection_data.csv",
    "gazeorigin_data.csv",
]

# Stream del log LSL de cada CSV
CSV_STREAM = {
    "gaze2d_data.csv": "gaze2d",
    "pupil_data.csv": "pupil",
    "gaze3d_data.csv": "gaze3d",
    "gazedirection_data.csv": "gazedirection",
    "gazeorigin_data.csv": "gazeorigin",
}

# Tolerancia para merge_asof sobre el tiempo LSL (en segundos).  Los cinco
# streams de Tobii llevan el mismo timestamp (±1 µs) para una misma muestra;
# las muestras están separadas 20 ms.
MERGE_TOLERANCE = 0.005  # 5 ms

# Hardware metadata
MANUFACTURER = "Tobii"
MANUFACTURER_MODEL = "Tobii Pro Glasses 3"
ET_METHOD = "InfraredReflection"

# Decimales para redondeo de datos
DATA_DECIMALS = 4

# ──────────────────────────────────────────────────────────────────────────────
# Definición de los 3 archivos de salida (eye1, eye2, eye3)
#
# Cada entrada define:
#   recording_label : valor de recording-<label>
#   recorded_eye    : valor BIDS de RecordedEye
#   columns         : mapeo de columna_merged → nombre_BIDS en el physio
# ──────────────────────────────────────────────────────────────────────────────

EYE1_COLUMNS: dict[str, dict] = {
    "left_direction_gaze_x": {
        "bids_name": "x_coordinate",
        "Description": "X component of the left eye gaze direction unit vector",
        "Units": "arbitrary",
    },
    "left_direction_gaze_y": {
        "bids_name": "y_coordinate",
        "Description": "Y component of the left eye gaze direction unit vector",
        "Units": "arbitrary",
    },
    "pupil_left": {
        "bids_name": "pupil_size",
        "Description": "Pupil diameter of the left eye",
        "Units": "mm",
    },
    "left_direction_gaze_z": {
        "bids_name": "gaze_direction_z",
        "Description": "Z component of the left eye gaze direction unit vector",
        "Units": "arbitrary",
    },
    "left_origin_gaze_x": {
        "bids_name": "gaze_origin_x",
        "Description": "X coordinate of the left eye gaze origin in 3D space",
        "Units": "mm",
    },
    "left_origin_gaze_y": {
        "bids_name": "gaze_origin_y",
        "Description": "Y coordinate of the left eye gaze origin in 3D space",
        "Units": "mm",
    },
    "left_origin_gaze_z": {
        "bids_name": "gaze_origin_z",
        "Description": "Z coordinate of the left eye gaze origin in 3D space",
        "Units": "mm",
    },
}

EYE2_COLUMNS: dict[str, dict] = {
    "right_direction_gaze_x": {
        "bids_name": "x_coordinate",
        "Description": "X component of the right eye gaze direction unit vector",
        "Units": "arbitrary",
    },
    "right_direction_gaze_y": {
        "bids_name": "y_coordinate",
        "Description": "Y component of the right eye gaze direction unit vector",
        "Units": "arbitrary",
    },
    "pupil_right": {
        "bids_name": "pupil_size",
        "Description": "Pupil diameter of the right eye",
        "Units": "mm",
    },
    "right_direction_gaze_z": {
        "bids_name": "gaze_direction_z",
        "Description": "Z component of the right eye gaze direction unit vector",
        "Units": "arbitrary",
    },
    "right_origin_gaze_x": {
        "bids_name": "gaze_origin_x",
        "Description": "X coordinate of the right eye gaze origin in 3D space",
        "Units": "mm",
    },
    "right_origin_gaze_y": {
        "bids_name": "gaze_origin_y",
        "Description": "Y coordinate of the right eye gaze origin in 3D space",
        "Units": "mm",
    },
    "right_origin_gaze_z": {
        "bids_name": "gaze_origin_z",
        "Description": "Z coordinate of the right eye gaze origin in 3D space",
        "Units": "mm",
    },
}

EYE3_COLUMNS: dict[str, dict] = {
    "gaze2d_x": {
        "bids_name": "x_coordinate",
        "Description": "Horizontal gaze position on the scene camera (binocular average)",
        "Units": "normalized",
    },
    "gaze2d_y": {
        "bids_name": "y_coordinate",
        "Description": "Vertical gaze position on the scene camera (binocular average)",
        "Units": "normalized",
    },
    "gaze3d_x": {
        "bids_name": "gaze_point_3d_x",
        "Description": "X coordinate of 3D gaze point (binocular average)",
        "Units": "mm",
    },
    "gaze3d_y": {
        "bids_name": "gaze_point_3d_y",
        "Description": "Y coordinate of 3D gaze point (binocular average)",
        "Units": "mm",
    },
    "gaze3d_z": {
        "bids_name": "gaze_point_3d_z",
        "Description": "Z coordinate of 3D gaze point (binocular average)",
        "Units": "mm",
    },
}

RECORDING_DEFS: list[dict] = [
    {
        "recording_label": "eye1",
        "recorded_eye": "left",
        "columns": EYE1_COLUMNS,
    },
    {
        "recording_label": "eye2",
        "recorded_eye": "right",
        "columns": EYE2_COLUMNS,
    },
    {
        "recording_label": "eye3",
        "recorded_eye": "cyclopean",
        "columns": EYE3_COLUMNS,
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# FUNCIONES AUXILIARES
# ──────────────────────────────────────────────────────────────────────────────


def extract_participant_number(folder_name: str) -> str:
    """participant_01 → '01'"""
    match = re.search(r"(\d+)", folder_name)
    if match is None:
        raise ValueError(f"No se pudo extraer número de '{folder_name}'")
    return match.group(1).zfill(2)


def load_csv(filepath: Path) -> pd.DataFrame:
    """Carga un CSV con detección de separador y valida timestamp.

    Las filas se mantienen en el orden del fichero: es el orden del log LSL,
    con el que se emparejan (lsl_clock.match_lsl).
    """
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(filepath, sep=sep)
            if "timestamp" in df.columns and len(df.columns) > 1:
                return df.reset_index(drop=True)
        except Exception:
            continue
    raise ValueError(f"No se pudo leer correctamente '{filepath}'")


def load_stream(fpath: Path, clock: SessionClock) -> pd.DataFrame:
    """CSV de un stream de Tobii con su tiempo en el reloj común ('t_lsl')."""
    df = load_csv(fpath)
    df["t_lsl"] = clock.true_times(CSV_STREAM[fpath.name], df["timestamp"].to_numpy(np.float64))
    df = df.drop(columns=["timestamp"])
    return df.sort_values("t_lsl", kind="stable").reset_index(drop=True)


def merge_eyetrack_streams(
    participant_dir: Path,
    clock: SessionClock,
    qc: dict | None = None,
) -> pd.DataFrame | None:
    """
    Carga los CSVs de eyetracking y los fusiona usando merge_asof sobre el
    tiempo LSL, con gaze2d_data.csv como eje temporal maestro.

    Retorna el DataFrame fusionado (columna 't_lsl' = tiempo en el reloj
    común) o None si falta el master.
    """
    master_path = participant_dir / MASTER_FILE
    if not master_path.exists():
        return None

    merged = load_stream(master_path, clock)

    for fname in EYETRACK_FILES:
        if fname == MASTER_FILE:
            continue

        fpath = participant_dir / fname
        if not fpath.exists():
            continue

        try:
            sec_df = load_stream(fpath, clock)
        except Exception as exc:
            print(f"  ⚠  {fpath}: {exc}, se omite")
            continue

        # Evitar columnas duplicadas
        overlapping = set(merged.columns) & set(sec_df.columns) - {"t_lsl"}
        if overlapping:
            sec_df = sec_df.drop(columns=list(overlapping))

        sec_df["_matched"] = True
        merged = pd.merge_asof(
            merged,
            sec_df,
            on="t_lsl",
            tolerance=MERGE_TOLERANCE,
            direction="nearest",
        )
        if qc is not None:
            # filas maestras con muestra de este stream a <= 5 ms
            qc[f"{CSV_STREAM[fname]}_rows"] = len(sec_df)
            qc[f"{CSV_STREAM[fname]}_rows_merged"] = int(merged["_matched"].notna().sum())
        merged = merged.drop(columns="_matched")

    return merged


def export_physio_tsv_gz(data: np.ndarray, out_path: Path, decimals: int = 4) -> None:
    """Exporta datos como TSV headerless comprimido con gzip."""
    fmt = f"%.{decimals}f"
    lines = []
    for row in data:
        line = "\t".join(
            "n/a" if np.isnan(v) else (fmt % v) for v in row
        )
        lines.append(line)

    content = "\n".join(lines) + "\n"

    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        f.write(content)


def build_physio_json(
    start_time: float,
    bids_columns: list[str],
    column_metadata: dict[str, dict],
    recorded_eye: str,
    sample_coordinate_system: str,
) -> dict:
    """
    Construye el sidecar _physio.json según BIDS v1.11 (BEP020).

    REQUIRED: SamplingFrequency, StartTime, Columns
    REQUIRED (eyetrack): PhysioType, RecordedEye, SampleCoordinateSystem
    """
    # timestamp is always the first column in BIDS physio TSV
    all_columns = ["timestamp"] + bids_columns

    sidecar = {
        "SamplingFrequency": SFREQ,
        "StartTime": round(start_time, 6),
        "Columns": all_columns,
        "PhysioType": "eyetrack",
        "RecordedEye": recorded_eye,
        "SampleCoordinateSystem": sample_coordinate_system,
        "Manufacturer": MANUFACTURER,
        "ManufacturersModelName": MANUFACTURER_MODEL,
        "EyeTrackingMethod": ET_METHOD,
        "timestamp": {
            "Description": ("LSL time stamp of each sample relative to the first "
                            "eye-tracking sample, on the session's common LSL clock "
                            "(StartTime places that sample relative to the first EEG "
                            "sample, the time zero of *_events.tsv)"),
            "Units": "s",
        },
    }

    # Descripción de cada columna
    for bids_name, meta in column_metadata.items():
        sidecar[bids_name] = {
            "Description": meta["Description"],
            "Units": meta["Units"],
        }

    return sidecar


def process_eyetrack_participant(
    participant_dir: Path,
    sub_id: str,
    session: str,
    bids_dir: Path = BIDS_DIR,
    cache_dir: Path | None = CACHE_DIR,
    qc: dict | None = None,
) -> bool:
    """
    Procesa el eyetracking de un participante:
      1. Fusiona los CSVs de eyetracking (merge_asof)
      2. Separa en eye1 (left), eye2 (right), eye3 (binocular)
      3. Exporta cada uno como _physio.tsv.gz + _physio.json

    Returns True si se exportó correctamente, False si se omitió.
    """
    qc = {} if qc is None else qc
    if not (participant_dir / MASTER_FILE).exists():
        print(
            f"  ⚠  sub-{sub_id} / ses-{session}: "
            f"no se encontró '{MASTER_FILE}', se omite eyetracking"
        )
        return False
    if not (participant_dir / EEG_FILE).exists():
        print(f"  ⚠  sub-{sub_id} / ses-{session}: no se encontró '{EEG_FILE}', se omite eyetracking")
        return False

    # Reloj común de la sesión y fusión de streams
    clock = SessionClock(participant_dir, cache_dir)
    merged = merge_eyetrack_streams(participant_dir, clock, qc)

    # Tiempo cero de los eventos = primera muestra de la rejilla EEG
    eeg_t0 = clock.eeg_t0(participant_dir / EEG_FILE, EEG_SFREQ)

    t_lsl = merged["t_lsl"].to_numpy(dtype=np.float64)
    et_t0 = float(t_lsl[0])
    start_time = et_t0 - eeg_t0
    qc.update({"n_rows": len(merged), "StartTime": round(start_time, 6),
               "nonmonotonic": int((np.diff(t_lsl) <= 0).sum())})
    qc.update({k: v for k, v in clock.qc.items()
               if k.split("_")[0] in set(CSV_STREAM.values()) | {"eeg"}})

    # Directorio de salida — dentro de eeg/
    out_dir = bids_dir / f"sub-{sub_id}" / f"ses-{session}" / "eeg"
    out_dir.mkdir(parents=True, exist_ok=True)

    base = f"sub-{sub_id}_ses-{session}_task-{TASK_LABEL}"
    files_exported = 0

    for rec_def in RECORDING_DEFS:
        rec_label = rec_def["recording_label"]
        recorded_eye = rec_def["recorded_eye"]
        col_defs = rec_def["columns"]

        # Comprobar qué columnas existen en el merged
        available_src_cols = [c for c in col_defs if c in merged.columns]
        if not available_src_cols:
            print(
                f"  ⚠  sub-{sub_id} / ses-{session} / {rec_label}: "
                f"ninguna columna disponible, se omite"
            )
            continue

        # Extraer datos y construir mapeo BIDS
        data_array = merged[available_src_cols].to_numpy(dtype=np.float64)
        data_array = np.round(data_array, DATA_DECIMALS)

        # Prepend timestamp column (LSL time relative to the first ET sample, s)
        timestamps = t_lsl - et_t0
        timestamps = np.round(timestamps, 6)
        data_array = np.column_stack([timestamps, data_array])

        bids_col_names = [col_defs[c]["bids_name"] for c in available_src_cols]
        col_metadata = {
            col_defs[c]["bids_name"]: col_defs[c] for c in available_src_cols
        }

        # Determine SampleCoordinateSystem per recording type
        # eye3 = binocular gaze on scene camera → gaze-in-world (Tobii Glasses 3)
        # eye1/eye2 = monocular direction/origin → eye-in-head
        if rec_label == "eye3":
            sample_coord_sys = "gaze-in-world"
        else:
            sample_coord_sys = "eye-in-head"

        # Exportar _physio.tsv.gz
        tsv_gz_path = out_dir / f"{base}_recording-{rec_label}_physio.tsv.gz"
        export_physio_tsv_gz(data_array, tsv_gz_path, decimals=DATA_DECIMALS)

        # Exportar _physio.json
        json_path = out_dir / f"{base}_recording-{rec_label}_physio.json"
        sidecar = build_physio_json(
            start_time, bids_col_names, col_metadata, recorded_eye,
            sample_coord_sys,
        )
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(sidecar, f, indent=4, ensure_ascii=False)

        files_exported += 1

    # NOTE: _events.tsv is NOT exported here. The canonical events file is
    # generated by the EEG conversion (mne-bids write_raw_bids), with sample
    # indices referencing the EEG at 256 Hz. Physio files align to those events
    # via StartTime in their JSON sidecar:
    #   physio_time = onset - StartTime

    return files_exported > 0


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description="Eye-tracking (CSV + LSL log) → BIDS")
    ap.add_argument("--raw-root", type=Path, default=RAW_DIR)
    ap.add_argument("--bids-root", type=Path, default=BIDS_DIR)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--only", nargs="*", default=None, metavar="COND:NN",
                    help="Solo estas sesiones, p. ej. Neutral:06 Ecologico:06")
    args = ap.parse_args()
    raw_dir, bids_dir = args.raw_root, args.bids_root
    only = {tuple(o.split(":")) for o in args.only} if args.only else None

    if not raw_dir.exists():
        print(f"Error: no se encuentra el directorio de entrada '{raw_dir}'")
        sys.exit(1)

    # Descubrir participantes
    jobs: list[tuple[str, str, Path]] = []

    for condition_name, session in CONDITION_MAP.items():
        condition_dir = raw_dir / condition_name
        if not condition_dir.is_dir():
            print(f"Aviso: no existe la carpeta de condición '{condition_dir}', se omite.")
            continue
        for p_dir in sorted(condition_dir.iterdir()):
            if p_dir.is_dir():
                if only and (condition_name, p_dir.name[-2:]) not in only:
                    continue
                jobs.append((condition_name, session, p_dir))

    if not jobs:
        print("No se encontraron participantes para procesar.")
        sys.exit(1)

    print(f"Encontrados {len(jobs)} bloques participante×condición para procesar.\n")

    success_count = 0
    skip_count = 0
    error_count = 0
    qc_rows = []

    for condition_name, session, p_dir in tqdm(jobs, desc="Eyetrack → BIDS", unit="bloque"):
        sub_id = extract_participant_number(p_dir.name)
        qc = {"condition": condition_name, "sub": sub_id, "ses": session}

        try:
            ok = process_eyetrack_participant(p_dir, sub_id, session, bids_dir,
                                              args.cache_dir, qc)
        except Exception as exc:
            print(f"  [ERROR] sub-{sub_id} / ses-{session}: {exc}")
            error_count += 1
            ok = False
        if ok:
            success_count += 1
            qc_rows.append(qc)
        else:
            skip_count += 1

    if qc_rows:
        qc_df = pd.DataFrame(qc_rows)
        if only and QC_REPORT.exists() and bids_dir == BIDS_DIR:
            old = pd.read_csv(QC_REPORT, sep="\t", dtype=str)
            keep = ~(old["condition"] + ":" + old["sub"]).isin(qc_df["condition"] + ":" + qc_df["sub"])
            qc_df = pd.concat([old[keep], qc_df], ignore_index=True)
        out = QC_REPORT if bids_dir == BIDS_DIR else bids_dir.parent / f"{bids_dir.name}_clock_qc_et.tsv"
        qc_df.to_csv(out, sep="\t", index=False)

    print(f"\n{'='*60}")
    print(f"  Conversión eyetracking completada")
    print(f"  Exportados correctamente : {success_count}")
    print(f"  Omitidos (faltan datos)  : {skip_count - error_count}")
    print(f"  Errores                  : {error_count}")
    print(f"  Directorio de salida     : {bids_dir.resolve()}")
    print(f"{'='*60}")
    if error_count:
        sys.exit(1)   # una sesión que falla no debe pasar desapercibida


if __name__ == "__main__":
    main()
