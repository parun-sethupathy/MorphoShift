#!/usr/bin/env bash
# Run 103 chain: clean cache -> noise03 cache -> baseline gate -> ablation -> report.
# Every stage resumes from its saved chunks / folds. Any failure (including a failed gate) stops the chain.
set -eu
cd "$(dirname "$0")"
PY=../../../prelock/.venv/Scripts/python.exe
mkdir -p work
stage() {
  name=$1; shift
  echo "$(date +%H:%M:%S) START $name"
  if ! "$PY" -I -B "$@" > "work/stage_$name.log" 2>&1; then
    echo "$(date +%H:%M:%S) FAILED $name"; tail -c 2000 "work/stage_$name.log"; exit 1
  fi
  echo "$(date +%H:%M:%S) DONE $name"
}
stage cache_clean library_v3.py --cache clean
stage cache_noise03 library_v3.py --cache noise03
stage gate run.py gate
stage ablate run.py ablate
stage report run.py report
