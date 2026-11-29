#!/usr/bin/env python3
"""Tie-break sensitivity of the fixed-alert-capacity audit (held-out OULAD, primary seed).

Fixed-capacity rule (as in oulad_audit.py): every method flags the top-k test rows by its own score,
k = number of rows flagged by the baseline. Post-processed scores (ThresholdOptimizer / ExponentiatedGradient
probabilities) are discrete, so many rows tie at the cutoff and the original lexsort breaks ties by row index.
This script reports, per checkpoint and method:
  k, score at the cutoff, number of rows tied at the cutoff, number of tied rows that fit inside the budget,
  and the range (min / median / max, plus 2.5-97.5 percentiles) of the change in gender- and IMD-targeted
  equalized-odds difference (method minus baseline) over D random tie-break draws.
Point estimates only (the student-level bootstrap is reported in the main audit).

Run from src/:  python tiebreak_fixedcap.py --cutoffs 25,50 --draws 1000 --out ../results/oulad_tiebreak
"""
import argparse, json, os
import numpy as np, pandas as pd
import oulad_audit as oa


def eo(y, p, g):
    tp, fp = [], []
    for v in np.unique(g):
        m = g == v
        pos, neg = (m & (y == 1)).sum(), (m & (y == 0)).sum()
        if m.sum() < 20:
            continue
        if pos >= 5:
            tp.append(p[m & (y == 1)].mean())
        if neg >= 5:
            fp.append(p[m & (y == 0)].mean())
    tg = max(tp) - min(tp) if len(tp) > 1 else np.nan
    fg = max(fp) - min(fp) if len(fp) > 1 else np.nan
    return float(np.nanmax([tg, fg]))


def topk_random(sc, k, rng):
    """Top-k by score; ties at the cutoff broken uniformly at random."""
    kth = np.partition(sc, len(sc) - k)[len(sc) - k]
    above = np.flatnonzero(sc > kth)
    tied = np.flatnonzero(sc == kth)
    pick = rng.choice(tied, size=k - len(above), replace=False)
    p = np.zeros(len(sc), np.int8)
    p[above] = 1
    p[pick] = 1
    return p, kth, len(tied), len(pick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoffs", default="25,50")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--out", default="../results/oulad_tiebreak")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--eg_iter", type=int, default=30)
    ap.add_argument("--inproc", type=int, default=1)
    ap.add_argument("--cv_thr", type=int, default=0)
    ap.add_argument("--train_pres", default="2013B,2013J")
    ap.add_argument("--val_pres", default="2014B")
    ap.add_argument("--test_pres", default="2014J")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for ck in [int(c) for c in a.cutoffs.split(",")]:
        df, y = oa.load_table(ck)
        pres = df["code_presentation"].astype(str)
        te_m, va_m = pres == a.test_pres, pres == a.val_pres
        tr_m = pres.isin(a.train_pres.split(","))
        te_ids, va_ids = set(df.loc[te_m, "id_student"]), set(df.loc[va_m, "id_student"])
        tr_m &= ~df["id_student"].isin(te_ids | va_ids)
        va_m &= ~df["id_student"].isin(te_ids)
        tr, va, te = [np.flatnonzero(m.values) for m in (tr_m, va_m, te_m)]
        cols = oa.CAT + oa.NUM
        X = oa.encode(df, tr, cols)
        g, _ = oa.groupings(df)
        res = oa.fit_methods(X, y, g, tr, va, va, te, cols, oa.TARGETS, a, a.seed, True)
        yt = y[te]
        gt = {k: v[te] for k, v in g.items()}
        k = int(res["baseline"][0].sum())
        oa.log(f"[C{ck}] test rows={len(te)} baseline alert budget k={k}")
        rng = np.random.default_rng(a.seed)
        base_draws = [topk_random(res["baseline"][1].astype(np.float64), k, rng)[0] for _ in range(a.draws)]
        base_eo = {gn: np.array([eo(yt, p, gt[gn]) for p in base_draws]) for gn in ("gender", "imd_band")}
        for m, (_, pr) in res.items():
            sc = pr.astype(np.float64)
            draws, info = [], None
            for _ in range(a.draws):
                p, kth, nt, npk = topk_random(sc, k, rng)
                draws.append(p)
                info = (kth, nt, npk)
            for gn in ("gender", "imd_band"):
                e = np.array([eo(yt, p, gt[gn]) for p in draws])
                d = e - base_eo[gn]
                orig = np.lexsort((np.arange(len(sc)), -sc))
                po = np.zeros(len(sc), np.int8); po[orig[:k]] = 1
                rows.append(dict(cutoff=ck, method=m, grouping=gn, k=k, n_test=len(te),
                                 cutoff_score=info[0], n_tied_at_cutoff=info[1], n_tied_selected=info[2],
                                 eo_original_tiebreak=eo(yt, po, gt[gn]),
                                 eo_base_median=float(np.median(base_eo[gn])),
                                 eo_median=float(np.median(e)), eo_min=float(e.min()), eo_max=float(e.max()),
                                 delta_median=float(np.median(d)), delta_p025=float(np.percentile(d, 2.5)),
                                 delta_p975=float(np.percentile(d, 97.5)), delta_min=float(d.min()), delta_max=float(d.max()),
                                 draws=a.draws))
        pd.DataFrame(rows).to_csv(f"{a.out}/tiebreak_fixedcap.csv", index=False)
    json.dump(vars(a), open(f"{a.out}/tiebreak_config.json", "w"), indent=2)
    oa.log("done -> " + a.out)


if __name__ == "__main__":
    main()
