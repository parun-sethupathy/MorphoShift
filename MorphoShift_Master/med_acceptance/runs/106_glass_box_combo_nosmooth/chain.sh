#!/usr/bin/env bash
# Run 106 chain: setup -> gate -> combo_ns -> report. Each stage resumes from saved folds; any failure stops it.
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
stage setup run.py setup
stage gate run.py gate
stage combo run.py combo
stage report run.py report
