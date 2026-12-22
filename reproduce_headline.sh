#!/usr/bin/env bash
# One command that regenerates the fixed-capacity headline result (day 25 and day 50; reported in the text and Supplementary Materials).
# Usage:  OULAD_DATA_DIR=/path/to/oulad bash reproduce_headline.sh [quick]
#   OULAD_DATA_DIR must contain studentInfo.csv, studentRegistration.csv, studentAssessment.csv, assessments.csv and
#   courses.csv (public OULAD, https://analyse.kmi.open.ac.uk/open_dataset).
#   "quick" = one retraining seed and 20 tie-break draws (smoke test, ~5 min); default = 5 seeds, 1,000 draws.
set -euo pipefail
cd "$(dirname "$0")/src"
export OULAD_DATA_DIR="${OULAD_DATA_DIR:-$(cd .. && pwd)/data/oulad}"
for f in studentInfo studentRegistration studentAssessment assessments courses; do
  [ -f "$OULAD_DATA_DIR/$f.csv" ] || { echo "MISSING $OULAD_DATA_DIR/$f.csv (set OULAD_DATA_DIR=...)"; exit 1; }
done
SEEDS=5; DRAWS=1000; OUT=../results_repro
[ "${1:-}" = "quick" ] && { SEEDS=1; DRAWS=20; OUT=../results_repro_quick; }
mkdir -p "$OUT"
python tiebreak_fixedcap.py   --cutoffs 25,50 --draws "$DRAWS" --out "$OUT/oulad_tiebreak"
python fixedcap_seeds.py      --cutoffs 25,50 --seeds "$SEEDS" --draws 200 --out "$OUT/oulad_fixedcap_seeds"
python - <<P
import pandas as pd
d = pd.read_csv("$OUT/oulad_fixedcap_seeds/fixedcap_seeds.csv")
d = d[(d.cutoff == 50) & (d.method == "threshold_eo[gender]")]
print(d[["seed", "d_own", "d_fixed_roworder", "d_fixed_randmed"]].round(3).to_string(index=False))
P
echo "Day-50 gender-targeted threshold optimisation: own rule vs equal capacity. Outputs in $OUT"
