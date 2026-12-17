#!/usr/bin/env bash
# Run 107 chain: wait for run 106 -> gate -> pairs20 -> inner -> outer -> nonnested -> report.
# Each stage resumes from saved files; any failure stops the chain.
set -eu
cd "$(dirname "$0")"
PY=../../../prelock/.venv/Scripts/python.exe
mkdir -p work
waited=0
until [ -f ../106_glass_box_combo_nosmooth/REPORT.md ]; do
  if [ "$waited" -ge 10800 ]; then echo "FAILED: run 106 REPORT.md not there after 3 h"; exit 1; fi
  sleep 60; waited=$((waited + 60))
done
echo "$(date +%H:%M:%S) run 106 REPORT.md present"
stage() {
  echo "$(date +%H:%M:%S) START $1"
  if ! "$PY" -I -B run.py "$1" > "work/stage_$1.log" 2>&1; then
    echo "$(date +%H:%M:%S) FAILED $1"; tail -c 3000 "work/stage_$1.log"; exit 1
  fi
  echo "$(date +%H:%M:%S) DONE $1"
}
stage gate
stage pairs20
stage inner
stage outer
stage nonnested
stage report
