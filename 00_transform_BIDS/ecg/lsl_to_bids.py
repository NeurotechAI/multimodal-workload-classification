#!/usr/bin/env python3
"""
lsl_to_bids.py
==============
Convierte datos ECG del Bitbrain Versatile Bio (2 leads, grabados vía LSL)
al estándar BIDS como _physio.tsv.gz + _physio.json dentro de la carpeta eeg/.

Formato BIDS para señales fisiológicas continuas:
  - physio.tsv.gz: headerless, comprimido con gzip
  - physio.json:   sidecar con SamplingFrequency, StartTime, Columns y
                   descripción de cada columna

Estructura esperada de entrada:
    ./data/raw/
        Neutral/
            participant_01/
                eeg_data.csv          (para obtener t0 del EEG)
                exg_data.csv          (ECG, 10 canales, solo 2 conectados)
            ...
        Ecologico/
            ...

Estructura de salida (se integra en el BIDS ya existente):
    ./data/raw_bids/
        sub-01/
            ses-neutral/
                eeg/
                    sub-01_ses-neutral_task-nback_recording-ecg_physio.tsv.gz
                    sub-01_ses-neutral_task-nback_recording-ecg_physio.json

Requisitos:
    pip install pandas numpy scipy tqdm

Reloj común (2026-10-20)
------------------------
Las muestras se colocan con sus timestamps LSL (lsl_stream.log, lsl_clock.py)
sobre una rejilla uniforme de 256 Hz en tiempo real, en el mismo reloj que el
EEG y el eye-tracking.  Antes se escribían seguidas, como si el amplificador
no hubiera perdido ninguna (perdió hasta 16 s en una sesión), y StartTime se
calculaba con tiempos de recepción; el ECG quedaba desalineado con los
eventos hasta 33 s.  Ahora:
  * las muestras perdidas quedan como n/a en el physio (Step 02 las
    interpola y marca como artefacto los latidos que las rodean);
  * StartTime = primera muestra ECG - primera muestra EEG, en el reloj común,
    que es el tiempo cero de *_events.tsv.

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
from lsl_clock import SessionClock, fill_on_grid  # noqa: E402

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ──────────────────────────────────────────────────────────────────────────────

RAW_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
BIDS_DIR = Path(__file__).parent.parent.parent / "data" / "raw_bids"
CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "_cache_lsl_clock"
QC_REPORT = Path(__file__).parent.parent / "clock_qc_ecg.tsv"

CONDITION_MAP: dict[str, str] = {
    "Neutral": "neutral",
    "Ecologico": "ecologico",
}

TASK_LABEL = "nback"
RECORDING_LABEL = "ecg"

# Archivos de entrada
EXG_FILE = "exg_data.csv"
EEG_FILE = "eeg_data.csv"  # Para obtener t0 del EEG

# Parámetros del amplificador
SFREQ = 256  # Hz
MANUFACTURER = "Bitbrain"
MANUFACTURER_MODEL = "Bitbrain Versatile Bio"

# Canales conectados (índice 0-based en el CSV, excluyendo timestamp)
# chann_1 = Lead I, chann_2 = Lead II
CONNECTED_CHANNELS = ["chann_1", "chann_2"]
BIDS_COLUMN_NAMES = ["ecg_lead_I", "ecg_lead_II"]

# Unidades — Bitbrain Versatile Bio exporta en µV vía LSL
# Se almacenan en V (SI) para BIDS
OUTPUT_UNITS = "V"
SCALE_FACTOR = 1e-6  # µV → V


# ──────────────────────────────────────────────────────────────────────────────
# FUNCIONES
# ──────────────────────────────────────────────────────────────────────────────


def extract_participant_number(folder_name: str) -> str:
    """participant_01 → '01'"""
    match = re.search(r"(\d+)", folder_name)
    if match is None:
        raise ValueError(f"No se pudo extraer número de participante de '{folder_name}'")
    return match.group(1).zfill(2)


def load_csv(filepath: Path) -> pd.DataFrame:
    """Carga un CSV con detección de separador y valida columna timestamp.

    Las filas se mantienen en el orden del fichero: es el orden del log LSL,
    con el que se emparejan (lsl_clock.match_lsl).  ~55 % de las filas
    comparten tiempo de recepción con otras (llegan en bloques), así que
    reordenar por ese tiempo no garantiza el orden de las muestras.
    """
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(filepath, sep=sep)
            if "timestamp" in df.columns and len(df.columns) > 1:
                return df.reset_index(drop=True)
        except Exception:
            continue
    raise ValueError(f"No se pudo leer correctamente '{filepath}'")


def build_physio_json(
    start_time: float,
    columns: list[str],
) -> dict:
    """
    Construye el contenido del sidecar _physio.json según BIDS.

    Campos REQUIRED: SamplingFrequency, StartTime, Columns
    Campos RECOMMENDED/OPTIONAL: Manufacturer, descripción de columnas, etc.
    """
    sidecar = {
        "SamplingFrequency": SFREQ,
        "StartTime": round(start_time, 6),
        "Columns": columns,
        "Manufacturer": MANUFACTURER,
        "ManufacturersModelName": MANUFACTURER_MODEL,
        "PhysioType": "generic",
    }

    # Descripción de cada columna
    for col_name in columns:
        sidecar[col_name] = {
            "Description": (f"Electrocardiogram {col_name.replace('ecg_lead_', 'Lead ')}; "
                            "n/a = sample lost by the amplifier (the rows are a uniform "
                            "256 Hz grid on the session's common LSL clock)"),
            "Units": OUTPUT_UNITS,
        }

    return sidecar


def export_physio_tsv_gz(
    data: np.ndarray,
    out_path: Path,
) -> None:
    """
    Exporta los datos como TSV headerless comprimido con gzip.
    Formato BIDS: sin cabecera, valores separados por tabuladores.
    """
    lines = []
    for row in data:
        line = "\t".join("n/a" if np.isnan(val) else f"{val:.6f}" for val in row)
        lines.append(line)

    content = "\n".join(lines) + "\n"

    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        f.write(content)


def process_ecg_participant(
    participant_dir: Path,
    sub_id: str,
    session: str,
    bids_dir: Path = BIDS_DIR,
    cache_dir: Path | None = CACHE_DIR,
    qc: dict | None = None,
) -> bool:
    """
    Procesa el ECG de un participante:
      1. Carga exg_data.csv
      2. Extrae los 2 canales conectados
      3. Escala µV → V
      4. Coloca las muestras en la rejilla de 256 Hz del reloj común (n/a
         donde faltan) y calcula StartTime relativo al EEG en ese reloj
      5. Exporta _physio.tsv.gz + _physio.json

    Returns True si se exportó correctamente, False si se omitió.
    """
    exg_path = participant_dir / EXG_FILE

    if not exg_path.exists():
        print(f"  ⚠  sub-{sub_id} / ses-{session}: no se encontró '{EXG_FILE}', se omite")
        return False

    # Cargar datos
    exg_df = load_csv(exg_path)

    # Validar que los canales conectados existen
    missing_chans = [ch for ch in CONNECTED_CHANNELS if ch not in exg_df.columns]
    if missing_chans:
        print(
            f"  ⚠  sub-{sub_id} / ses-{session}: "
            f"faltan canales {missing_chans} en '{EXG_FILE}', se omite"
        )
        return False

    if not (participant_dir / EEG_FILE).exists():
        print(f"  ⚠  sub-{sub_id} / ses-{session}: no se encontró '{EEG_FILE}', se omite")
        return False

    # Reloj común: rejilla de 256 Hz del ECG y tiempo cero del EEG
    qc = {} if qc is None else qc
    clock = SessionClock(participant_dir, cache_dir)
    grid = clock.grid("exg", exg_df["timestamp"].to_numpy(dtype=np.float64), SFREQ)
    eeg_t0 = clock.eeg_t0(participant_dir / EEG_FILE, SFREQ)
    start_time = grid.t0 - eeg_t0  # Puede ser negativo si ECG empezó antes
    qc.update({"StartTime": round(start_time, 6)})
    qc.update({k: v for k, v in clock.qc.items() if k.startswith(("exg_", "eeg_"))})

    # Extraer canales conectados, escalar a V y colocar en la rejilla
    ecg_data = exg_df[CONNECTED_CHANNELS].to_numpy(dtype=np.float64) * SCALE_FACTOR
    ecg_data = fill_on_grid(ecg_data, grid, how="nan")

    # Ruta de salida — dentro de eeg/ del BIDS existente
    out_dir = bids_dir / f"sub-{sub_id}" / f"ses-{session}" / "eeg"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_name = f"sub-{sub_id}_ses-{session}_task-{TASK_LABEL}_recording-{RECORDING_LABEL}"

    # Exportar _physio.tsv.gz (headerless, gzip)
    tsv_gz_path = out_dir / f"{base_name}_physio.tsv.gz"
    export_physio_tsv_gz(ecg_data, tsv_gz_path)

    # Exportar _physio.json
    json_path = out_dir / f"{base_name}_physio.json"
    sidecar = build_physio_json(start_time, BIDS_COLUMN_NAMES)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=4, ensure_ascii=False)

    return True


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description="ECG (CSV + LSL log) → BIDS")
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

    for condition_name, session, p_dir in tqdm(jobs, desc="ECG → BIDS", unit="bloque"):
        sub_id = extract_participant_number(p_dir.name)
        qc = {"condition": condition_name, "sub": sub_id, "ses": session}

        try:
            ok = process_ecg_participant(p_dir, sub_id, session, bids_dir,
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
        out = QC_REPORT if bids_dir == BIDS_DIR else bids_dir.parent / f"{bids_dir.name}_clock_qc_ecg.tsv"
        qc_df.to_csv(out, sep="\t", index=False)

    print(f"\n{'='*60}")
    print(f"  Conversión ECG completada")
    print(f"  Exportados correctamente : {success_count}")
    print(f"  Omitidos (faltan datos)  : {skip_count - error_count}")
    print(f"  Errores                  : {error_count}")
    print(f"  Directorio de salida     : {bids_dir.resolve()}")
    print(f"{'='*60}")
    if error_count:
        sys.exit(1)   # una sesión que falla no debe pasar desapercibida


if __name__ == "__main__":
    main()
