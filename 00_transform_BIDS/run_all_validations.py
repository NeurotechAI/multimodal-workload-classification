#!/usr/bin/env python3
"""
run_all_validations.py
======================
Ejecuta los validadores (Events, Eyetracking, ECG, EEG) sobre TODOS los
participantes x condiciones EN PARALELO y genera un reporte en tabla.

Salida:
    - Consola: tabla con resultados por participante
    - 00_transform_BIDS/validation_report.tsv

Uso:
    cd 00_transform_BIDS
    python run_all_validations.py              # 8 workers por defecto
    python run_all_validations.py --workers 4  # limitar workers
"""

import argparse
import subprocess
import sys
import os
import re
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURACION
# ──────────────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.resolve()
RAW_DIR = BASE_DIR.parent / "data" / "raw"
BIDS_DIR = BASE_DIR.parent / "data" / "raw_bids"

CONDITION_MAP = {
    "Neutral": "neutral",
    "Ecologico": "ecologico",
}

VALIDATORS = [
    {
        "name": "EEG",
        "script": str(BASE_DIR / "validation" / "validate_eeg_bids.py"),
    },
    {
        "name": "Events",
        "script": str(BASE_DIR / "validation" / "validate_events_bids.py"),
    },
    {
        "name": "Eyetracking",
        "script": str(BASE_DIR / "validation" / "validate_eyetracking_bids.py"),
    },
    {
        "name": "ECG",
        "script": str(BASE_DIR / "validation" / "validate_ecg_bids.py"),
    },
]

REPORT_PATH = BASE_DIR / "validation_report.tsv"
DEFAULT_WORKERS = 8


# ──────────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ──────────────────────────────────────────────────────────────────────────────


def extract_participant_number(folder_name: str) -> str:
    match = re.search(r"(\d+)", folder_name)
    if match is None:
        return folder_name
    return match.group(1).zfill(2)


def discover_subjects() -> list[tuple[str, str, str]]:
    """Descubre todos los (condicion, sesion, nombre_carpeta_participante)."""
    subjects = []
    for condition_name, session in CONDITION_MAP.items():
        cond_dir = RAW_DIR / condition_name
        if not cond_dir.is_dir():
            continue
        for p_dir in sorted(cond_dir.iterdir()):
            if p_dir.is_dir():
                subjects.append((condition_name, session, p_dir.name))
    return subjects


def run_single_validation(job: dict) -> dict:
    """
    Ejecuta un validador para un participante+condicion.
    Funcion top-level (requerida por ProcessPoolExecutor).
    """
    validator_script = job["script"]
    participant = job["participant"]
    condition = job["condition"]
    val_name = job["validator_name"]
    sub_id = job["sub_id"]
    session = job["session"]
    raw_dir = job["raw_dir"]
    bids_dir = job["bids_dir"]

    if not Path(validator_script).exists():
        return {
            "sub_id": sub_id,
            "session": f"ses-{session}",
            "validator": val_name,
            "status": "FAIL",
            "details": "Script no encontrado",
        }

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [
        sys.executable, validator_script,
        "--raw-dir", raw_dir,
        "--bids-dir", bids_dir,
        "--participant", participant,
        "--condition", condition,
        "--seed", "42",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return {
            "sub_id": sub_id,
            "session": f"ses-{session}",
            "validator": val_name,
            "status": "FAIL",
            "details": "Timeout (>120s)",
        }

    # Extraer lineas [PASS]/[FAIL]/[WARN]
    detail_lines = []
    for line in result.stdout.split("\n"):
        stripped = line.strip()
        if any(stripped.startswith(tag) for tag in ["[PASS]", "[FAIL]", "[WARN]"]):
            detail_lines.append(stripped)

    details = " | ".join(detail_lines) if detail_lines else "(sin detalle)"

    # Si no hay detalle pero stderr tiene algo, capturar el error
    if details == "(sin detalle)" and result.stderr:
        stderr_lines = [l.strip() for l in result.stderr.strip().split("\n") if l.strip()]
        if stderr_lines:
            details = f"ERROR: {stderr_lines[-1][:100]}"

    return {
        "sub_id": sub_id,
        "session": f"ses-{session}",
        "validator": val_name,
        "status": "PASS" if result.returncode == 0 else "FAIL",
        "details": details,
    }


def generate_report(results: list[dict], report_path: Path) -> None:
    """Genera TSV y tabla en consola."""
    headers = ["sub_id", "session", "validator", "status", "details"]

    # Ordenar por sub_id, session, validator
    results.sort(key=lambda r: (r["sub_id"], r["session"], r["validator"]))

    # TSV
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers, delimiter="\t")
        writer.writeheader()
        writer.writerows(results)

    # Consola
    col_w = {
        "sub_id": max(6, max((len(r["sub_id"]) for r in results), default=6)),
        "session": max(7, max((len(r["session"]) for r in results), default=7)),
        "validator": max(11, max((len(r["validator"]) for r in results), default=11)),
        "status": 6,
    }

    header_line = (
        f"{'sub_id'.ljust(col_w['sub_id'])}  "
        f"{'session'.ljust(col_w['session'])}  "
        f"{'validator'.ljust(col_w['validator'])}  "
        f"{'status'.ljust(col_w['status'])}  "
        f"details"
    )

    print(f"\n{'='*90}")
    print("  REPORTE DE VALIDACION")
    print(f"{'='*90}")
    print(f"\n  {header_line}")
    print(f"  {'-' * len(header_line)}")

    for row in results:
        icon = "OK" if row["status"] == "PASS" else "XX"
        detail_short = row["details"][:80]
        print(
            f"  {row['sub_id'].ljust(col_w['sub_id'])}  "
            f"{row['session'].ljust(col_w['session'])}  "
            f"{row['validator'].ljust(col_w['validator'])}  "
            f"{icon} {row['status'].ljust(col_w['status'] - 2)}  "
            f"{detail_short}"
        )

    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = total - passed

    print(f"\n  {'-' * len(header_line)}")
    print(f"  Total: {passed}/{total} validaciones superadas, {failed} fallidas")
    print(f"  Reporte guardado en: {report_path}")
    print(f"{'='*90}\n")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Validacion completa BIDS")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help=f"Numero de workers paralelos (default: {DEFAULT_WORKERS})",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  VALIDACION COMPLETA -- TODOS LOS PARTICIPANTES")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Workers: {args.workers}")
    print("=" * 60)

    subjects = discover_subjects()
    if not subjects:
        print(f"\nError: no se encontraron participantes en '{RAW_DIR}'")
        sys.exit(1)

    # Construir lista de jobs (todo serializable para multiprocessing)
    jobs: list[dict] = []
    for condition_name, session, p_folder in subjects:
        sub_id = f"sub-{extract_participant_number(p_folder)}"
        for val in VALIDATORS:
            jobs.append({
                "script": val["script"],
                "participant": p_folder,
                "condition": condition_name,
                "validator_name": val["name"],
                "sub_id": sub_id,
                "session": session,
                "raw_dir": str(RAW_DIR),
                "bids_dir": str(BIDS_DIR),
            })

    n_total = len(jobs)
    print(f"\n  {len(subjects)} participantes x {len(VALIDATORS)} validadores = {n_total} validaciones\n")

    # Ejecutar en paralelo
    all_results: list[dict] = []
    completed = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_single_validation, job): job for job in jobs}

        for future in as_completed(futures):
            completed += 1
            result = future.result()
            all_results.append(result)

            status = "OK" if result["status"] == "PASS" else "XX"
            print(
                f"\r  [{completed}/{n_total}] "
                f"{result['sub_id']} / ses-{result['session'].replace('ses-','')} / "
                f"{result['validator']} -> {status}          ",
                end="", flush=True,
            )

    print()

    generate_report(all_results, REPORT_PATH)

    all_passed = all(r["status"] == "PASS" for r in all_results)
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()