#!/usr/bin/env python3
"""run_step05_k.py -- run 05_models/run_step05.py with a different top-k.

Sensitivity analysis only (Q1 revision): the paper's k stays 40, fixed before
any result was seen.  Nothing in 05_models is edited: TOP_N_FEATURES is
patched in config_models before run_step05 imports it.  Must be launched from
05_models/ (PRIMARY_RANKING_PATH is relative).

Usage (from 05_models/):
  python ..\\09_revision_q1\\run_step05_k.py --top-k 20 --features ... --output ... --model lr --case 3
"""
import runpy
import sys
from pathlib import Path

S05 = Path(__file__).resolve().parent.parent / "05_models"


def main():
    argv = sys.argv[1:]
    if "--top-k" not in argv:
        sys.exit("--top-k K is required")
    i = argv.index("--top-k")
    k = int(argv[i + 1])
    rest = argv[:i] + argv[i + 2:]
    sys.path.insert(0, str(S05))
    import config_models
    config_models.TOP_N_FEATURES = k
    print(f"[run_step05_k] TOP_N_FEATURES patched to {k}", flush=True)
    sys.argv = [str(S05 / "run_step05.py")] + rest
    runpy.run_path(str(S05 / "run_step05.py"), run_name="__main__")


if __name__ == "__main__":
    main()
