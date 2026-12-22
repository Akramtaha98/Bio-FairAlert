#!/usr/bin/env python3
"""Tables for the multi-budget fixed-capacity analysis (reads fixedcap_budgets_*.csv and threshold_diagnostics.json).

Writes into the same folder:
  table_budgets_gender.json  rows of the manuscript table (gender-targeted methods, both checkpoints)
  table_budgets_full.csv     every method x budget x checkpoint (primary-seed bootstrap + five-seed medians)
  table_budgets_secondary.csv  secondary tie rule (ties broken by baseline probability), median over seeds
  table_diag_imd_threshold.csv  tie blocks and group rates of IMD-targeted threshold optimisation
Run from src/:  python make_tables_budgets.py --res ../results_corrected/oulad_fixedcap_budgets
"""
import argparse, json
import numpy as np, pandas as pd

BUD = ["f10", "f20", "f30", "f40", "base"]
LAB = {"f10": "10%", "f20": "20%", "f30": "30%", "f40": "40%", "base": "Base k"}
MET = {"reweigh": "Reweighing", "expgrad_eo": "Exp. gradient", "threshold_eo": "Threshold opt."}
M = lambda x: f"{(0.0 if abs(x) < 0.0005 else x):+.3f}".replace("-", "−")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="../results_corrected/oulad_fixedcap_budgets")
    a = ap.parse_args()
    s = pd.read_csv(f"{a.res}/fixedcap_budgets_seeds.csv")
    b = pd.read_csv(f"{a.res}/fixedcap_budgets_bootstrap.csv")
    r = s[s.rule == "random"].copy()
    r["d_rec"] = r.rec_method - r.rec_base
    r["d_prec"] = r.prec_method - r.prec_base
    med = r.groupby(["cutoff", "method", "budget"]).agg(
        k_median=("k", "median"), d_eo_median=("d_eo", "median"), seeds_narrow=("d_eo", lambda v: int((v < 0).sum())),
        d_tpr_gap=("d_tpr_gap", "median"), d_fpr_gap=("d_fpr_gap", "median"), d_prec=("d_prec", "median"),
        d_rec=("d_rec", "median")).reset_index()
    full = b.merge(med, on=["cutoff", "method", "budget"])
    full["method_name"] = full.method.str.replace(r"\[.*", "", regex=True)
    full["sig"] = (full.d_eo_lo > 0) | (full.d_eo_hi < 0)
    full["bo"] = full.budget.map({k: i for i, k in enumerate(BUD)})
    full = full.sort_values(["cutoff", "target", "method_name", "bo"]).drop(columns=["bo"])
    full.to_csv(f"{a.res}/table_budgets_full.csv", index=False)
    # manuscript table: gender-targeted, rows = day x budget, columns = methods
    rows = []
    for ck in (25, 50):
        for bd in BUD:
            row = [f"Day {ck}, {LAB[bd]}"]
            for mn in ("reweigh", "expgrad_eo", "threshold_eo"):
                x = full[(full.cutoff == ck) & (full.method == f"{mn}[gender]") & (full.budget == bd)].iloc[0]
                row.append(f"{M(x.d_eo_mean)}{'*' if x.sig else ''} ({x.seeds_narrow})")
            rows.append(row)
    json.dump(rows, open(f"{a.res}/table_budgets_gender.json", "w"), ensure_ascii=False, indent=1)
    # secondary rule
    sec = s[s.rule == "baseline_rank"].groupby(["cutoff", "method", "budget"]).agg(
        d_eo_median=("d_eo", "median"), seeds_narrow=("d_eo", lambda v: int((v < 0).sum()))).reset_index()
    sec.to_csv(f"{a.res}/table_budgets_secondary.csv", index=False)
    # diagnostics
    d = json.load(open(f"{a.res}/threshold_diagnostics.json"))
    out = []
    for x in d:
        if x["method"] != "threshold_eo[imd_band]":
            continue
        tb = [g for g, v in x["groups"].items() if v["tied_rows"] > 0]
        ext = {g: v for g, v in x["groups"].items()
               if (v["tpr_fixed"] is not None and (v["tpr_fixed"] >= 0.9 or v["tpr_fixed"] <= 0.02))}
        out.append(dict(cutoff=x["cutoff"], seed=x["seed"], k=x["k"], distinct_scores=x["distinct_scores"],
                        tied_rows=x["tied_rows"], bands_in_tie_block=";".join(tb),
                        extreme_bands=";".join(f"{g}(TPR own {v['tpr_own']:.2f} -> fixed {v['tpr_fixed']:.2f})"
                                               for g, v in ext.items())))
    pd.DataFrame(out).to_csv(f"{a.res}/table_diag_imd_threshold.csv", index=False)
    print("tables written to", a.res)


if __name__ == "__main__":
    main()
