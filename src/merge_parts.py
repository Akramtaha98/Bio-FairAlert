#!/usr/bin/env python3
"""Merge the part directories (p<cutoff>_<seed>) of a fixedcap_budgets run into one folder. Usage: python merge_parts.py DIR"""
import sys, glob, json, pandas as pd
d = sys.argv[1]
for name in ("fixedcap_budgets_seeds", "fixedcap_budgets_bootstrap"):
    fs = sorted(glob.glob(f"{d}/p*_*/{name}.csv"))
    if fs: pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).to_csv(f"{d}/{name}.csv", index=False)
dg = []
for f in sorted(glob.glob(f"{d}/p*_*/threshold_diagnostics.json")): dg += json.load(open(f))
json.dump(dg, open(f"{d}/threshold_diagnostics.json", "w"), indent=1)
print("merged", d)
