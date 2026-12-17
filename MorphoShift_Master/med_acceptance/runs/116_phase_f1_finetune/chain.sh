#!/bin/bash
# Run 116 chain (resumable; each stage skips finished work). Runs after the fold 0 sanity step passed (sanity.json).
cd "$(dirname "$0")"
PY=../../../prelock/.venv/Scripts/python.exe
for spec in "glass 1" "glass 2" "twin 0" "twin 1" "twin 2"; do $PY -I -B run.py backbone $spec || exit 1; done
$PY -I -B run.py features glass || exit 1
$PY -I -B run.py features twin || exit 1
$PY -I -B run.py fits || exit 1
$PY -I -B run.py score || exit 1
echo chain-done
