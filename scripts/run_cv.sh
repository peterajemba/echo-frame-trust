#!/bin/bash
# Five-fold CAMUS rotation, then pooling and figures. Run from the repository root:
#   bash scripts/run_cv.sh data/camus results/camus_cv
# Each fold trains five U-Nets on CPU (about an hour per fold on one machine) and resumes from saved weights.
set -e
DATA=${1:-data/camus}; OUT=${2:-results/camus_cv}
for f in 0 1 2 3 4; do
  mkdir -p "$OUT/fold$f"
  [ -f "$OUT/fold$f/results.json" ] && continue
  python3 -I scripts/run_camus.py "$DATA" "$OUT/fold$f" $f >> "$OUT/fold$f/log.txt" 2>&1
done
python3 -I scripts/camus_cv.py "$OUT" "$DATA"
python3 -I scripts/make_tmi_figures.py "$OUT" "$DATA" figures
