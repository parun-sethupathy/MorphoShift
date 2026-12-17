"""Run 119: check every file in run 108 and run 118 frozen.json (SHA-256). Read-only."""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
for run in ("108_lib_r4_v2_freeze", "118_phase_f_freeze"):
    files = json.loads((ROOT / "MorphoShift_Master/med_acceptance/runs" / run / "frozen.json").read_text())["files"]
    bad = [r for r, h in files.items() if hashlib.sha256((ROOT / r).read_bytes()).hexdigest() != h]
    print(f"run {run[:3]} frozen {len(files) - len(bad)}/{len(files)}", bad)
    if bad:
        sys.exit(1)
