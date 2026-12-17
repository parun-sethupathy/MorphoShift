#!/usr/bin/env bash
# Run 105 chain: gate -> G8 equivalents -> G1-G4 -> G5 -> G8 swap -> saliency -> G6/G7/G9 -> combination.
# One job at a time; every stage resumes from saved chunks / folds. Any failure (including a failed gate) stops it.
set -eu
cd "$(dirname "$0")"
PY=../../../prelock/.venv/Scripts/python.exe
mkdir -p work
stage() {
  name=$1; shift
  echo "$(date +%H:%M:%S) START $name"
  if ! "$PY" -I -B "$@" > "work/stage_$name.log" 2>&1; then
    echo "$(date +%H:%M:%S) FAILED $name"; tail -c 3000 "work/stage_$name.log"; exit 1
  fi
  echo "$(date +%H:%M:%S) DONE $name"
}
stage gate run.py gate
stage equiv_clean equiv.py clean
stage equiv_noise03 equiv.py noise03
stage acc run.py acc
stage nam run.py nam
stage corr run.py corr
stage saliency run.py saliency
stage desc run.py desc
stage combine run.py combine
