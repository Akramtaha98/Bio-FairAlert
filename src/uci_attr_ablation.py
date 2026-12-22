#!/usr/bin/env python3
"""Protected-attribute ablation on UCI-697 (reviewer request). Conditions, applied to the candidate pool BEFORE
MI feature selection (selection is recomputed inside every training fold, as in the main pipeline):
  A all features | B drop Gender | C drop Scholarship holder | D drop both | E drop all audited/protected columns
Same folds, model and 0.5 threshold as the baseline arm of uci697_external_validation.py (5x5 stratified CV, seed 2026,
75% training subset, LightGBM 300 trees). Metrics per repeat on pooled out-of-fold predictions, then mean over repeats.
Run from src/:  python uci_attr_ablation.py --out ../results/uci697_ablation"""
import argparse, json, os, sys, types
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
import uci697_external_validation as U

COND = {"A": [], "B": ["Gender"], "C": ["Scholarship holder"], "D": ["Gender", "Scholarship holder"], "E": U.PROTECTED_COLS}


def tpr(y, p, m):
    pos = m & (y == 1)
    return p[pos].mean() if pos.sum() >= 5 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results/uci697_ablation")
    ap.add_argument("--data_dir", default="../data/uci697")
    ap.add_argument("--data", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = U.load_data(a.data, a.data_dir)
    feat = [c for c in df.columns if c != "Target"]
    y3 = df["Target"].map(U.LABELS).values.astype(int)
    yb = (y3 == 0).astype(int)
    X = df[feat].values.astype(float)
    g = U.build_groups(df)
    cks = U.build_checkpoints(feat)
    mp = types.SimpleNamespace(n_estimators=300, gpu=False)
    rows = []
    for ck in ("C0", "C2"):
        cols_all = [feat.index(c) for c in cks[ck]]
        for cname, drop in COND.items():
            cols = np.array([c for c in cols_all if feat[c] not in drop])
            for r in range(5):
                P = np.zeros(len(yb)); H = np.zeros(len(yb), int)
                for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=a.seed + r).split(X, y3)):
                    seed = a.seed + 100 * r + k
                    tr_i, _ = train_test_split(tr, test_size=0.25, stratify=yb[tr], random_state=seed)
                    sel = U.select_features(X[tr_i][:, cols], yb[tr_i], 12, "mi", seed)
                    c = cols[sel]
                    m = U.fit_lgbm(X[tr_i][:, c], yb[tr_i], seed, mp)
                    P[te] = m.predict_proba(X[te][:, c])[:, 1]
                H = (P >= 0.5).astype(int)
                f1 = U.macro_f1_bin(yb, H)
                auc = roc_auc_score(yb, P)
                gs, sc = g["gender"], g["scholarship"]
                t_sch = tpr(yb, H, sc == 0) - tpr(yb, H, sc == 1)
                tg = abs(tpr(yb, H, gs == 0) - tpr(yb, H, gs == 1))
                fpr = lambda m_: H[m_ & (yb == 0)].mean()
                fg = abs(fpr(gs == 0) - fpr(gs == 1))
                cells = [tpr(yb, H, (gs == a_) & (sc == b_)) for a_ in (0, 1) for b_ in (0, 1)]
                rows.append(dict(checkpoint=ck, cond=cname, repeat=r, macro_f1=f1, auroc=auc, schol_tpr_gap=t_sch,
                                 gender_tpr_gap=tg, gender_eo=max(tg, fg), cell_range=np.nanmax(cells) - np.nanmin(cells),
                                 n_feat=len(c)))
            U.log(f"{ck} {cname} done")
    d = pd.DataFrame(rows)
    d.to_csv(f"{a.out}/ablation_per_repeat.csv", index=False)
    s = d.groupby(["checkpoint", "cond"]).agg(["mean", "std"]).drop(columns=["repeat"]).round(4)
    s.columns = ["_".join(c) for c in s.columns]
    s.to_csv(f"{a.out}/ablation_summary.csv")
    json.dump(dict(COND=COND, seed=a.seed, note="threshold 0.5, 75% training subset, MI top-12 within fold"), open(f"{a.out}/config.json", "w"), indent=1)
    print(s.to_string())


if __name__ == "__main__":
    main()
