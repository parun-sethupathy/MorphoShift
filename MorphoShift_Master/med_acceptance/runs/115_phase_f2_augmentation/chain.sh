#!/bin/bash
# Run 115 chain (resumable: each stage skips finished work). Gate already passed (gate.json).
cd "$(dirname "$0")"
PY=../../../prelock/.venv/Scripts/python.exe
for v in noise_tr blur_tr defocus motion; do $PY -I -B run.py view $v || exit 1; done
$PY -I -B run.py f2 || exit 1
$PY -I -B run.py score || exit 1
echo chain-done
