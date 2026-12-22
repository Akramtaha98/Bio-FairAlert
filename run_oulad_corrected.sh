#!/usr/bin/env bash
# Re-runs every OULAD analysis of the manuscript with the corrected eligibility rule (registered on or before the checkpoint;
# enrolments without a registration date excluded; src/features.py, OULAD_REQUIRE_REGISTRATION=1 is the default).
# Writes to ../results_corrected so the earlier archived results stay untouched for comparison.
# Usage (from the repository folder, ideally on the GPU server):  bash run_oulad_corrected.sh [NJ]
set -euo pipefail
cd "$(dirname "$0")/src"
NJ="${1:-$(nproc)}"
export OULAD_DATA_DIR="${OULAD_DATA_DIR:-$(cd .. && pwd)/data/oulad}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=../results_corrected; mkdir -p "$R" ../logs
DEV=cpu; python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null && DEV=cuda || true
echo "workers=$NJ device=$DEV data=$OULAD_DATA_DIR"
# 1. held-out: primary-seed audit (B=20000), per-seed audits (B=2000), fixed-capacity audit, group tables
python oulad_audit.py --mode heldout --cutoffs 25,50 --out $R/oulad_heldout --B 20000 --seed_B 2000 --seeds 5 --n_jobs "$NJ" --device "$DEV" 2>&1 | tee ../logs/c_heldout.log
# 2. same-day random-split CV
python oulad_audit.py --mode cv --cv_thr 1 --cutoffs 25,50,75 --repeats 5 --out $R/oulad_cv_sameday --cv_targets gender --n_jobs "$NJ" --B 5000 --device "$DEV" 2>&1 | tee ../logs/c_cv_sameday.log
# 3. gender-targeted day-75 CV (common gender comparison)
python oulad_audit.py --mode cv --cutoffs 75 --repeats 5 --out $R/oulad_cv_gender --B 20000 --cv_targets gender --n_jobs "$NJ" --device "$DEV" 2>&1 | tee ../logs/c_cv_gender.log
# 4. robustness: no score features; known IMD only
python oulad_audit.py --mode heldout --cutoffs 25,50 --out $R/oulad_heldout_noscores --no_scores 1 --B 5000 --seed_B 0 --seeds 3 --n_jobs "$NJ" --device "$DEV"
python oulad_audit.py --mode heldout --cutoffs 25,50 --out $R/oulad_heldout_knownimd --known_imd 1 --B 5000 --seed_B 0 --seeds 3 --n_jobs "$NJ" --device "$DEV"
# 5. fixed-capacity extras: tie-break sensitivity and five-seed analysis (students counted once)
python tiebreak_fixedcap.py --cutoffs 25,50 --draws 1000 --out $R/oulad_tiebreak
python fixedcap_seeds.py --cutoffs 25,50 --seeds 5 --draws 200 --out $R/oulad_fixedcap_seeds
# 6. tables
python make_tables_oulad.py --res $R --out ../results_corrected/tables 2>/dev/null || true
python make_tables_review4.py --res $R --out $R/tables
echo "ALL DONE -> $R"

# Equal-alert-budget analysis (manuscript Table 7, Supplementary Tables S11-S13)
# python src/fixedcap_budgets.py --cutoffs 25 50 --seeds 42 43 44 45 46 --out results_corrected/oulad_fixedcap_budgets
# python src/make_tables_budgets.py
# Equal-budget analysis without score features (Supplementary Tables S15, S16)
# python src/fixedcap_budgets.py --cutoffs 25,50 --seeds 5 --no_scores 1 --out results_corrected/oulad_fixedcap_budgets_noscores
# python src/make_tables_budgets.py --res ../results_corrected/oulad_fixedcap_budgets_noscores

# Review-round analyses (quota comparator, second chronological split, per-seed bootstrap, UCI-697 ablation): see run_extra_budgets.sh
