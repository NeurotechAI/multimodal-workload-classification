"""
convert_to_bids.py
==================
Convierte datos EEG del amplificador Bitbrain Versatile (recogidos vía LSL,
almacenados en CSV) al estándar BIDS-EEG usando MNE y MNE-BIDS.

Estructura esperada de entrada:
    ./data/raw/
    ├── Neutral/
    │   ├── participant_01/
    │   │   ├── eeg_data.csv
    │   │   └── psychopymarkers_data.csv
    │   └── participant_02/ ...
    └── Ecologico/
        ├── participant_01/ ...
        └── ...

Estructura de salida:
    ./data/raw_bids/   (árbol BIDS estándar generado por mne-bids)

Requisitos:
    pip install mne mne-bids pandas numpy scipy

Reloj común (2026-10-20)
------------------------
Las muestras se colocan en el tiempo con los timestamps LSL de
lsl_stream.log (lsl_clock.py), no con el tiempo de recepción del CSV:

  * El EEG se escribe sobre una rejilla uniforme de 256 Hz en tiempo real.
    Las muestras que el amplificador perdió (hasta 48 s en una sesión) dejan
    huecos en esa rejilla; se rellenan por interpolación lineal y cada hueco
    se lista en *_events.tsv como trial_type 'acq_gap' (value = número de
    muestras que faltan).  Antes se concatenaban las muestras como si no
    faltara ninguna, y todo lo posterior a una pérdida quedaba adelantado.
  * Cada marcador se coloca en su tiempo LSL (reloj de PsychoPy llevado al
    reloj común), no en la muestra EEG recibida más cerca.
  * Los marcadores perdidos en la grabación se reconstruyen desde la
    temporización del protocolo (RECONSTRUCTED_MARKERS) y se marcan en la
    columna 'source' de *_events.tsv.

Así onset (s) de *_events.tsv y StartTime de los physio de eye-tracking y ECG
están en el mismo reloj.  Calidad del reloj por sesión: clock_qc_eeg.tsv.

Uso:
    python lsl_to_bids.py                         # todos los participantes
    python lsl_to_bids.py --only Neutral:06       # una sesión
    python lsl_to_bids.py --bids-root <otra ruta> # p. ej. para pruebas

Autor: generado para Pablo / NeuroTechAI
"""

import argparse
import json
import sys
import warnings
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import mne
from mne_bids import BIDSPath, write_raw_bids, update_sidecar_json

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lsl_clock import SessionClock, fill_on_grid  # noqa: E402

# ---------------------------------------------------------------------------
# Silenciar advertencias rutinarias de Pandas y MNE durante la conversión
# ---------------------------------------------------------------------------
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
logging.getLogger("mne").setLevel(logging.ERROR)

# ===========================================================================
# CONFIGURACIÓN GLOBAL
# ===========================================================================

RAW_ROOT   = Path(__file__).parent.parent.parent / "data" / "raw"
BIDS_ROOT  = Path(__file__).parent.parent.parent / "data" / "raw_bids"
CACHE_DIR  = Path(__file__).parent.parent.parent / "data" / "_cache_lsl_clock"
QC_REPORT  = Path(__file__).parent.parent / "clock_qc_eeg.tsv"

SFREQ      = 256          # Hz — Bitbrain Versatile EEG
TASK       = "nback"
DATATYPE   = "eeg"
FORMAT     = "BrainVision" # Formato de salida BIDS

# Canales a eliminar (no conectados)
CHANS_DROP = ["chann_20", "chann_24"]

# Renombrado secuencial de los 22 canales restantes (sistema 10-20)
CHAN_NAMES = [
    "Fp1", "Fp2", "F7",  "F3",  "Fz",  "F4",  "F8",
    "T7",  "C3",  "Cz",  "C4",  "T8",
    "P7",  "P3",  "Pz",  "P4",  "P8",
    "O1",  "O2",
    "AF7", "Fpz", "AF8",
]

# Metadatos del amplificador
MANUFACTURER       = "Bitbrain"
MANUFACTURER_MODEL = "Bitbrain Versatile EEG"
EEG_REFERENCE      = "A1"   # oreja izquierda
EEG_GROUND         = "AFz"

# Mapeo de nombre de condición → sesión BIDS (sin caracteres especiales)
CONDITION_SESSION = {
    "Neutral":   "neutral",
    "Ecologico": "ecologico",
}

# Huecos de adquisición en *_events.tsv: se agrupan los separados por menos de
# GAP_MERGE_S de datos y se listan los grupos con >= GAP_MIN_SAMPLES muestras
# perdidas.  Los huecos de 1 muestra son en su mayoría la corrección de la
# deriva entre el reloj del amplificador y el del PC (una muestra cada ~1 min).
GAP_MERGE_S     = 0.5
GAP_MIN_SAMPLES = 2

# Marcadores perdidos en la grabación, reconstruidos desde la temporización
# del protocolo.  sub-06 / Ecologico: el stream de marcadores (CSV y log LSL)
# no tiene nada entre el tercer 3_BACK_START (t = 1349 s desde el primer
# marcador) y el REST_1_END ~305 s después.  El
# protocolo es fijo y su temporización se repite con <0.05 s de dispersión en
# todos los participantes (06_paper_analyses/results/protocol): bloque 60 s,
# descanso 45 s, 5 s hasta OpenMATB, OpenMATB 85 s, 5 s hasta el siguiente
# bloque.  La cadena reconstruida predice REST_1_END a +305.00 s del ancla; el
# marcador grabado está a +305.05 s.  No se reconstruyen las valoraciones
# Bedford ni las respuestas del bloque 1-Back perdido (no hay datos).
RECONSTRUCTED_MARKERS = {
    ("Ecologico", "participant_06"): {
        "anchor": ("3_BACK_START", 2),        # (marcador, índice de aparición, base 0)
        "check": "REST_1_END",                # primer marcador grabado tras el hueco
        "check_offset_s": 305.0,
        "markers": [                          # (marcador, segundos desde el ancla)
            ("3_BACK_END",      60.0),
            ("REST_3_START",    60.0),
            ("REST_3_END",     105.0),
            ("OPENMATB_START", 110.0),
            ("OPENMATB_END",   195.0),
            ("1_BACK_START",   200.0),
            ("1_BACK_END",     260.0),
            ("REST_1_START",   260.0),
        ],
    },
}


# ===========================================================================
# FUNCIONES MODULARES
# ===========================================================================

def load_eeg_csv(filepath: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Carga eeg_data.csv, limpia canales no conectados, renombra y escala a V.

    Returns
    -------
    data : np.ndarray, shape (n_channels, n_samples)
        Datos en Voltios.
    timestamps : np.ndarray, shape (n_samples,)
        Timestamps UNIX.
    chan_names : list[str]
        Nombres de los 22 canales tras el renombrado.
    """
    df = pd.read_csv(filepath)

    # Eliminar canales no conectados
    df.drop(columns=CHANS_DROP, inplace=True, errors="ignore")

    # Separar timestamps y datos
    timestamps = df["timestamp"].to_numpy(dtype=np.float64)
    df.drop(columns=["timestamp"], inplace=True)

    # Validar número de canales resultante
    n_chans = df.shape[1]
    if n_chans != len(CHAN_NAMES):
        raise ValueError(
            f"{filepath}: se esperaban {len(CHAN_NAMES)} canales tras el "
            f"drop, pero hay {n_chans}. Revisa CHANS_DROP o CHAN_NAMES."
        )

    # Renombrar
    df.columns = CHAN_NAMES

    # Escalar µV → V
    data = df.to_numpy(dtype=np.float64).T * 1e-6  # shape: (n_ch, n_samples)

    return data, timestamps, CHAN_NAMES


def load_markers_csv(filepath: Path) -> pd.DataFrame:
    """
    Carga psychopymarkers_data.csv.

    Returns
    -------
    DataFrame con al menos las columnas 'timestamp' y 'marker'.
    """
    df = pd.read_csv(filepath)

    required = {"timestamp", "marker"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{filepath}: faltan columnas requeridas: {missing}. "
            f"Columnas encontradas: {list(df.columns)}"
        )

    # Eliminar filas con marcador nulo
    df = df.dropna(subset=["marker"]).reset_index(drop=True)
    return df


def reconstruct_lost_markers(
    names: np.ndarray,
    t_true: np.ndarray,
    key: tuple[str, str],
    qc: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Añade los marcadores de RECONSTRUCTED_MARKERS[key] (si los hay).

    Returns
    -------
    names, t_true, reconstructed : arrays ordenados por tiempo; reconstructed
    es True en las filas añadidas.
    """
    recon = np.zeros(len(names), dtype=bool)
    spec = RECONSTRUCTED_MARKERS.get(key)
    if spec is None:
        return names, t_true, recon

    anchor_name, occurrence = spec["anchor"]
    hits = np.flatnonzero(names == anchor_name)
    if len(hits) <= occurrence:
        raise ValueError(f"{key}: ancla {anchor_name}#{occurrence} no encontrada")
    t_anchor = t_true[hits[occurrence]]

    later = np.flatnonzero((names == spec["check"]) & (t_true > t_anchor))
    if len(later) == 0:
        raise ValueError(f"{key}: marcador de control {spec['check']} no encontrado")
    check_err = t_true[later[0]] - (t_anchor + spec["check_offset_s"])
    if abs(check_err) > 0.5:
        raise ValueError(f"{key}: la temporización reconstruida no cuadra "
                         f"con {spec['check']} ({check_err:+.3f} s)")
    qc["reconstructed_check_err_s"] = round(float(check_err), 3)
    qc["n_reconstructed"] = len(spec["markers"])

    add_names = np.array([m for m, _ in spec["markers"]], dtype=object)
    add_t = np.array([t_anchor + dt for _, dt in spec["markers"]])
    names = np.concatenate([names, add_names])
    t_true = np.concatenate([t_true, add_t])
    recon = np.concatenate([recon, np.ones(len(add_names), dtype=bool)])
    order = np.argsort(t_true, kind="stable")
    return names[order], t_true[order], recon[order]


def markers_to_events(
    names: np.ndarray,
    t_true: np.ndarray,
    t0: float,
    n_samples: int,
    qc: dict,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Coloca cada marcador en la muestra EEG de su tiempo real.

    t_true y t0 están en el reloj común (lsl_clock): onset = t_true - t0.
    Los marcadores fuera del registro EEG se llevan a la primera/última
    muestra (como hacía la búsqueda por proximidad anterior) y se cuentan
    en el QC.

    Returns
    -------
    events : np.ndarray, shape (n_events, 3)
        Columna 0 = sample index, 1 = 0, 2 = event_id numérico.
    event_id : dict[str, int]
        Mapa string → ID numérico.
    """
    # Construir mapa string → ID numérico (orden de aparición)
    unique_markers = list(dict.fromkeys(str(m) for m in names))
    event_id = {name: idx + 1 for idx, name in enumerate(unique_markers)}

    raw_idx = np.round((t_true - t0) * SFREQ).astype(np.int64)
    sample_idx = np.clip(raw_idx, 0, n_samples - 1)
    clamped = raw_idx != sample_idx
    qc["n_events_clamped"] = int(clamped.sum())
    qc["max_clamp_s"] = round(float(np.max(np.abs(raw_idx - sample_idx)) / SFREQ), 3) if len(raw_idx) else 0.0

    events = np.column_stack([
        sample_idx,
        np.zeros(len(sample_idx), dtype=np.int64),
        [event_id[str(m)] for m in names],
    ]).astype(np.int64)
    return events, event_id


def acquisition_gap_rows(grid) -> pd.DataFrame:
    """Filas 'acq_gap' de *_events.tsv (ver GAP_MERGE_S / GAP_MIN_SAMPLES)."""
    rows, cur = [], None
    for k0, n in grid.gaps():
        if cur is not None and k0 - (cur[0] + cur[1]) < GAP_MERGE_S * SFREQ:
            cur = [cur[0], k0 + n - cur[0], cur[2] + n]
        else:
            if cur is not None:
                rows.append(cur)
            cur = [k0, n, n]
    if cur is not None:
        rows.append(cur)
    rows = [r for r in rows if r[2] >= GAP_MIN_SAMPLES]
    return pd.DataFrame({
        "onset": [r[0] / SFREQ for r in rows],
        "duration": [r[1] / SFREQ for r in rows],
        "trial_type": "acq_gap",
        "value": [r[2] for r in rows],
        "sample": [r[0] for r in rows],
        "source": "acquisition",
    })


def finalize_events_tsv(
    bids_path: BIDSPath,
    recon_pairs: set[tuple[int, str]],
    gap_rows: pd.DataFrame,
) -> None:
    """
    Completa el *_events.tsv que escribe mne-bids: columna 'source' y filas
    'acq_gap', y documenta ambas en *_events.json.
    """
    tsv = bids_path.copy().update(suffix="events", extension=".tsv").fpath
    ev = pd.read_csv(tsv, sep="\t", keep_default_na=False)
    ev["source"] = [
        "reconstructed" if (int(s), str(t)) in recon_pairs else "psychopy"
        for s, t in zip(ev["sample"], ev["trial_type"])
    ]
    if len(gap_rows):
        ev = pd.concat([ev, gap_rows[ev.columns]], ignore_index=True)
    ev = ev.iloc[np.argsort(ev["onset"].astype(float).to_numpy(), kind="stable")]
    ev.to_csv(tsv, sep="\t", index=False)

    js = tsv.with_suffix(".json")
    meta = json.loads(js.read_text(encoding="utf-8")) if js.exists() else {}
    meta.setdefault("trial_type", {})["Description"] = (
        "Name of the PsychoPy marker, or 'acq_gap' for an interval in which "
        "the EEG amplifier lost samples (linearly interpolated in the EEG "
        "file; gaps separated by less than "
        f"{GAP_MERGE_S:g} s are merged)."
    )
    meta.setdefault("value", {})["Description"] = (
        "Event code of the marker; for 'acq_gap' rows, the number of missing "
        "(interpolated) EEG samples in the interval."
    )
    meta["source"] = {
        "Description": "Origin of the row.",
        "Levels": {
            "psychopy": "Marker recorded from the PsychoPy LSL stream.",
            "reconstructed": ("Marker lost during the recording and placed "
                              "from the fixed protocol timing (see "
                              "00_transform_BIDS/eeg/lsl_to_bids.py)."),
            "acquisition": "Acquisition gap of the EEG amplifier.",
        },
    }
    meta["onset"] = {
        "Description": ("Onset (in seconds) from the first EEG sample, on the "
                        "common LSL clock of the session."),
        "Units": "s",
    }
    js.write_text(json.dumps(meta, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


def build_raw_array(
    data: np.ndarray,
    chan_names: list[str],
    sfreq: float,
) -> mne.io.RawArray:
    """
    Construye el objeto mne.io.RawArray con montaje 10-20.

    Los eventos NO se añaden como Annotations aquí: se pasan directamente
    a write_raw_bids() para evitar la duplicación en *_events.tsv que
    ocurre cuando ambos mecanismos (Annotations + parámetro events) coexisten.

    Parameters
    ----------
    data : (n_channels, n_samples) en Voltios
    chan_names : nombres de los 22 canales
    sfreq : frecuencia de muestreo en Hz

    Returns
    -------
    raw : mne.io.RawArray  (sin Annotations)
    """
    info = mne.create_info(
        ch_names=chan_names,
        sfreq=sfreq,
        ch_types=["eeg"] * len(chan_names),
    )

    montage = mne.channels.make_standard_montage("standard_1020")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(montage, match_case=False, on_missing="warn", verbose=False)

    return raw


def build_bids_path(
    subject: str,
    session: str,
    bids_root: Path,
) -> BIDSPath:
    """Construye el BIDSPath para un participante y sesión."""
    return BIDSPath(
        subject=subject,
        session=session,
        task=TASK,
        datatype=DATATYPE,
        root=bids_root,
    )


def export_to_bids(
    raw: mne.io.RawArray,
    bids_path: BIDSPath,
    events: np.ndarray,
    event_id: dict[str, int],
) -> None:
    """
    Exporta el RawArray a BIDS en dos pasos:

    1. write_raw_bids  — genera la estructura de archivos estándar.
    2. update_sidecar_json — inyecta metadatos del amplificador Bitbrain en el
       sidecar *_eeg.json (API correcta en mne-bids >= 0.10; extra_params no existe).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_raw_bids(
            raw=raw,
            bids_path=bids_path,
            events=events,
            event_id=event_id,
            format=FORMAT,
            allow_preload=True,
            overwrite=True,
            verbose=False,
        )

    # Inyectar metadatos del amplificador en el sidecar *_eeg.json
    sidecar_path = bids_path.copy().update(suffix="eeg", extension=".json")
    amplifier_metadata = {
        "Manufacturer":           MANUFACTURER,
        "ManufacturersModelName": MANUFACTURER_MODEL,
        "EEGReference":           EEG_REFERENCE,
        "EEGGround":              EEG_GROUND,
        "PowerLineFrequency":     50,
        "SoftwareFilters":        "n/a",
        "HardwareFilters":        "n/a",
        "RecordingType":          "continuous",
    }
    update_sidecar_json(sidecar_path, amplifier_metadata, verbose=False)


# ===========================================================================
# ORQUESTADOR PRINCIPAL
# ===========================================================================

def process_participant(
    condition_dir: Path,
    participant_dir: Path,
    session: str,
    bids_root: Path = BIDS_ROOT,
    cache_dir: Path | None = CACHE_DIR,
) -> dict | None:
    """
    Pipeline completo para un participante en una condición/sesión.
    Devuelve una fila de QC del reloj, o None si se omite.
    """
    subject_id = participant_dir.name  # ej. "participant_01"
    # BIDS exige solo alfanumérico para subject; extraemos el número
    subject_label = subject_id.replace("participant_", "").lstrip("0") or "0"
    subject_label = subject_label.zfill(2)  # → "01", "02", …

    eeg_file     = participant_dir / "eeg_data.csv"
    marker_file  = participant_dir / "psychopymarkers_data.csv"

    # Comprobación de existencia
    for f in [eeg_file, marker_file]:
        if not f.exists():
            print(f"  [SKIP] No encontrado: {f}")
            return None

    print(f"\n  → subject={subject_label}  session={session}")
    qc = {"condition": condition_dir.name, "participant": subject_id,
          "sub": subject_label, "ses": session}

    # 1. Cargar EEG y colocarlo en la rejilla de 256 Hz del reloj común
    data, timestamps, chan_names = load_eeg_csv(eeg_file)
    clock = SessionClock(participant_dir, cache_dir)
    grid = clock.grid("eeg", timestamps, SFREQ)
    data = fill_on_grid(data.T, grid, how="linear").T
    print(f"     EEG: {len(timestamps)} muestras grabadas → {grid.n_grid} en la rejilla "
          f"({grid.qc['missing_s']:.2f} s interpoladas, {grid.qc['n_gaps']} huecos) | "
          f"{data.shape[0]} canales")

    # 2. Marcadores en el reloj común (+ reconstruidos)
    marker_df = load_markers_csv(marker_file)
    names = marker_df["marker"].astype(str).to_numpy(dtype=object)
    t_mk, from_log = clock.marker_times(marker_df["timestamp"].to_numpy(dtype=np.float64))
    qc["markers_from_log"] = int(from_log.sum())
    qc["markers_total"] = len(from_log)
    names, t_mk, recon = reconstruct_lost_markers(
        names, t_mk, (condition_dir.name, subject_id), qc)
    events, event_id = markers_to_events(names, t_mk, grid.t0, grid.n_grid, qc)
    recon_pairs = {(int(events[i, 0]), str(names[i])) for i in np.flatnonzero(recon)}
    print(f"     Eventos: {len(events)} ({len(event_id)} tipos únicos, "
          f"{int(recon.sum())} reconstruidos, {qc['n_events_clamped']} fuera del registro)")

    # 3. Construir RawArray  (sin Annotations — los eventos van a write_raw_bids)
    raw = build_raw_array(data, chan_names, SFREQ)

    # 4. Configurar BIDSPath
    bids_path = build_bids_path(
        subject=subject_label,
        session=session,
        bids_root=bids_root,
    )

    # 5. Exportar
    export_to_bids(raw, bids_path, events, event_id)
    gap_rows = acquisition_gap_rows(grid)
    finalize_events_tsv(bids_path, recon_pairs, gap_rows)
    print(f"     ✓  Guardado en: {bids_path.directory}  ({len(gap_rows)} filas acq_gap)")

    qc.update(clock.qc)
    qc["n_acq_gap_rows"] = len(gap_rows)
    return qc


def main() -> None:
    ap = argparse.ArgumentParser(description="EEG (CSV + LSL log) → BIDS")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--bids-root", type=Path, default=BIDS_ROOT)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR,
                    help="Caché de los timestamps LSL parseados (se puede borrar)")
    ap.add_argument("--only", nargs="*", default=None, metavar="COND:NN",
                    help="Solo estas sesiones, p. ej. Neutral:06 Ecologico:06")
    args = ap.parse_args()

    raw_root, bids_root = args.raw_root, args.bids_root
    bids_root.mkdir(parents=True, exist_ok=True)

    if not raw_root.exists():
        raise FileNotFoundError(f"No se encuentra el directorio de datos: {raw_root}")
    only = {tuple(o.split(":")) for o in args.only} if args.only else None

    total_ok = 0
    total_err = 0
    qc_rows = []

    for condition_dir in sorted(raw_root.iterdir()):
        if not condition_dir.is_dir():
            continue

        condition_name = condition_dir.name
        session = CONDITION_SESSION.get(condition_name)

        if session is None:
            print(f"[WARN] Condición desconocida '{condition_name}', se omite.")
            continue

        print(f"\n{'='*60}")
        print(f"  CONDICIÓN: {condition_name}  (session='{session}')")
        print(f"{'='*60}")

        for participant_dir in sorted(condition_dir.iterdir()):
            if not participant_dir.is_dir():
                continue
            if only and (condition_name, participant_dir.name[-2:]) not in only:
                continue
            try:
                row = process_participant(condition_dir, participant_dir, session,
                                          bids_root, args.cache_dir)
                if row is not None:
                    qc_rows.append(row)
                total_ok += 1
            except Exception as exc:
                total_err += 1
                print(f"  [ERROR] {participant_dir.name}: {exc}")

    if qc_rows:
        qc_df = pd.DataFrame(qc_rows)
        if only and QC_REPORT.exists() and bids_root == BIDS_ROOT:
            old = pd.read_csv(QC_REPORT, sep="\t", dtype=str)
            keep = ~(old["condition"] + ":" + old["sub"]).isin(qc_df["condition"] + ":" + qc_df["sub"])
            qc_df = pd.concat([old[keep], qc_df], ignore_index=True)
        out = QC_REPORT if bids_root == BIDS_ROOT else bids_root.parent / f"{bids_root.name}_clock_qc_eeg.tsv"
        qc_df.to_csv(out, sep="\t", index=False)
        print(f"  QC del reloj → {out}")

    print(f"\n{'='*60}")
    print(f"  Conversión completada → {total_ok} OK | {total_err} errores")
    print(f"  BIDS root: {bids_root.resolve()}")
    print(f"{'='*60}\n")
    if total_err:
        sys.exit(1)   # una sesión que falla no debe pasar desapercibida


if __name__ == "__main__":
    main()
