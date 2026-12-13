#!/usr/bin/env bash
# Reproduces every number, table and figure in the manuscript (about 1 minute).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
python3 -I src/run.py results
python3 -I src/extra.py results
python3 -I src/figures.py .
python3 -I src/s1_table.py .
