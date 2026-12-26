#!/usr/bin/env python3
"""
run_all_bids.py
===============
Orquestador que ejecuta los 3 scripts de transformación a BIDS en orden:

  1. EEG   (convert_to_bids.py)  → genera estructura base + t0 de referencia
  2. Eyetrack (lsl_to_bids.py)   → physio.tsv.gz con PhysioType: eyetrack
  3. ECG   (lsl_to_bids.py)      → physio.tsv.gz con recording-ecg

Estructura de carpetas:
    00_transform_BIDS/
        run_all_bids.py           ← este script
        eeg/
            lsl_to_bids.py
        eyetracking/
            lsl_to_bids.py
        ecg/
            lsl_to_bids.py
        validation/
            validate_eyetracking_bids.py
            validate_eeg_bids.py
            validate_ecg_bids.py

Uso:
    cd 00_transform_BIDS
    python run_all_bids.py
"""

import subprocess
import sys
import time
from pathlib import Path

# Directorio base (donde está este script)
BASE_DIR = Path(__file__).parent.resolve()

# Scripts en orden de ejecución
PIPELINE = [
    {
        "name": "EEG",
        "script": BASE_DIR / "eeg" / "lsl_to_bids.py",
        "description": "EEG → BIDS (BrainVision via MNE-BIDS)",
    },
    {
        "name": "Patch BIDS metadata",
        "script": BASE_DIR / "patch_bids_metadata.py",
        "description": "Add recommended fields to dataset_description + coordsystem JSONs",
    },
    {
        "name": "Eyetracking",
        "script": BASE_DIR / "eyetracking" / "lsl_to_bids.py",
        "description": "Eyetracking → BIDS (physio.tsv.gz, BEP020)",
    },
    {
        "name": "ECG",
        "script": BASE_DIR / "ecg" / "lsl_to_bids.py",
        "description": "ECG → BIDS (physio.tsv.gz, recording-ecg)",
    },
]

# Validadores opcionales
VALIDATORS = [
    {
        "name": "EEG",
        "script": BASE_DIR / "validation" / "validate_eeg_bids.py",
    },
    {
        "name": "Eyetracking",
        "script": BASE_DIR / "validation" / "validate_eyetracking_bids.py",
    },
    {
        "name": "ECG",
        "script": BASE_DIR / "validation" / "validate_ecg_bids.py",
    },
    {
        "name": "Events",
        "script": BASE_DIR / "validation" / "validate_events_bids.py",
    },
]


def run_step(name: str, script: Path, description: str) -> bool:
    """Ejecuta un script y devuelve True si terminó con éxito."""
    print(f"\n{'─'*60}")
    print(f"  [{name}] {description}")
    print(f"  Script: {script}")
    print(f"{'─'*60}\n")

    if not script.exists():
        print(f"  ✗ No se encontró el script: {script}")
        return False

    start = time.time()
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=script.parent,
    )
    elapsed = time.time() - start

    if result.returncode == 0:
        print(f"\n  ✓ {name} completado en {elapsed:.1f}s")
        return True
    else:
        print(f"\n  ✗ {name} falló (exit code {result.returncode}) tras {elapsed:.1f}s")
        return False


def main() -> None:
    print("=" * 60)
    print("  PIPELINE COMPLETO: LSL → BIDS")
    print("=" * 60)

    results: dict[str, bool] = {}

    # ── Transformaciones ──
    for step in PIPELINE:
        success = run_step(step["name"], step["script"], step["description"])
        results[step["name"]] = success

        if not success:
            print(f"\n  ⚠ {step['name']} falló. ¿Continuar con el siguiente? (s/n): ", end="")
            try:
                resp = input().strip().lower()
            except EOFError:
                resp = "n"
            if resp != "s":
                break

    # ── Validaciones (opcionales) ──
    print(f"\n{'='*60}")
    print("  VALIDACIONES")
    print(f"{'='*60}")

    for val in VALIDATORS:
        if not val["script"].exists():
            print(f"\n  ⚠ Validador no encontrado: {val['script']}")
            continue

        success = run_step(
            f"Validar {val['name']}",
            val["script"],
            f"Validación cruzada de {val['name']}",
        )
        results[f"Validar {val['name']}"] = success

    # ── Resumen ──
    print(f"\n{'='*60}")
    print("  RESUMEN FINAL")
    print(f"{'='*60}")

    for name, success in results.items():
        icon = "✓" if success else "✗"
        print(f"  {icon}  {name}")

    n_ok = sum(results.values())
    n_total = len(results)
    print(f"\n  {n_ok}/{n_total} pasos completados correctamente")
    print(f"{'='*60}\n")

    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()