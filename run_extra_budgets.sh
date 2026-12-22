#!/usr/bin/env bash
# Review-round analyses (manuscript Figure 1 and Table 2 text; Supplementary Tables S17-S21, S24, Figure S2).
# Usage: bash run_extra_budgets.sh   (about 25 minutes on 4 cores). Each fixedcap_budgets.py call writes a part folder p<cutoff>_<seed>;
# merge_parts.py concatenates them. The primary seed (42) carries the B = 2,000 bootstrap; seeds 43-46 are run twice-per-call without it,
# except the per-seed bootstrap folder, which repeats the bootstrap for every seed 43-46.
set -euo pipefail
cd "$(dirname "$0")/src"
R=../results_corrected
runset () {  # $1 = folder, remaining args = extra arguments for fixedcap_budgets.py
  local D=$1; shift; mkdir -p $D
  for c in 25 50; do
    python fixedcap_budgets.py --cutoffs $c --seed 42 --seeds 1 --B 2000 "$@" --out $D/p${c}_42 &
    python fixedcap_budgets.py --cutoffs $c --seed 43 --seeds 2 --B 0 "$@" --out $D/p${c}_43 &
    python fixedcap_budgets.py --cutoffs $c --seed 45 --seeds 2 --B 0 "$@" --out $D/p${c}_45 &
    wait
  done
  python merge_parts.py $D
}
runset $R/oulad_fixedcap_budgets_quota                                   # quota comparator, main features (includes the three mitigations again)
runset $R/oulad_fixedcap_budgets_noscores_quota --no_scores 1            # quota comparator without score features
runset $R/oulad_fixedcap_budgets_split2 --train_pres 2013B --val_pres 2013J --test_pres 2014B   # second chronological split
mkdir -p $R/oulad_fixedcap_budgets_seedboot                              # bootstrap for every retraining seed
for c in 25 50; do
  for s in 43 44 45 46; do python fixedcap_budgets.py --cutoffs $c --seed $s --seeds 1 --B 2000 --out $R/oulad_fixedcap_budgets_seedboot/p${c}_$s & done
  wait
done
python merge_parts.py $R/oulad_fixedcap_budgets_seedboot
python make_review_tables.py                                             # table_quota.csv, table_split2.csv, Figure 1 / Figure S2
python uci_attr_ablation.py --out ../results/uci697_ablation             # Supplementary Table S24 (downloads UCI-697 if absent)
