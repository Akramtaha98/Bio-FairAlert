#!/usr/bin/env python3
"""Fixed-capacity audit across retraining seeds, with students counted once (held-out OULAD).

For each retraining seed, checkpoint and targeted method (reweighing, threshold optimisation, exponentiated gradient;
gender and IMD-band targets) this reports the change in the targeted equalized-odds (EO) difference, method minus baseline:
  own      : each method uses its own decision rule (rows flagged by its predictions)
  fixed    : every method flags the top-k test ROWS by its own score, k = rows flagged by the baseline
             (row-order tie-break, and the median over random tie-breaks)
  fixed_st : STUDENT-level budget. Test enrolments are collapsed to students (score = max over the student's
             enrolments, at-risk = any enrolment at risk); every method flags the top-k_s students, k_s = students
             the baseline flags (a student is flagged if any enrolment is flagged).
It also reports test rows, unique test students, and unique students among the selected rows.
Point estimates (no bootstrap).

Run from src/:  python fixedcap_seeds.py --cutoffs 25,50 --seeds 5 --out ../results/oulad_fixedcap_seeds
"""
import argparse, json, os
import numpy as np, pandas as pd
import oulad_audit as oa
from tiebreak_fixedcap import eo, topk_random

TG = ["gender", "imd_band"]


def top_rowtie(sc, k):
    o = np.lexsort((np.arange(len(sc)), -sc))
    p = np.zeros(len(sc), np.int8)
    p[o[:k]] = 1
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoffs", default="25,50")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--out", default="../results/oulad_fixedcap_seeds")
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
        yt = y[te]
        gt = {k: v[te] for k, v in g.items()}
        sid = df["id_student"].values[te]
        ustu, first, inv = np.unique(sid, return_index=True, return_inverse=True)
        ns = len(ustu)
        ys = np.zeros(ns, int); np.maximum.at(ys, inv, yt)
        gs = {n: gt[n][first] for n in TG}
        for s in range(a.seed, a.seed + a.seeds):
            res = oa.fit_methods(X, y, g, tr, va, va, te, cols, TG, a, s, True)
            rng = np.random.default_rng(s)
            base_pred, base_sc = res["baseline"]
            k = int(base_pred.sum())
            bs = np.zeros(ns, np.int8); np.maximum.at(bs, inv, base_pred)
            ks = int(bs.sum())
            oa.log(f"[C{ck} seed {s}] rows={len(te)} students={ns} k_rows={k} k_students={ks}")

            def student_score(sc):
                m = np.full(ns, -np.inf); np.maximum.at(m, inv, sc.astype(np.float64)); return m

            base_row = {n: eo(yt, top_rowtie(base_sc.astype(np.float64), k), gt[n]) for n in TG}
            bsc_s = student_score(base_sc)
            base_stu = {n: eo(ys, top_rowtie(bsc_s, ks), gs[n]) for n in TG}
            base_own = {n: eo(yt, base_pred, gt[n]) for n in TG}
            base_rnd = {n: np.array([eo(yt, topk_random(base_sc.astype(np.float64), k, rng)[0], gt[n]) for _ in range(a.draws)]) for n in TG}
            base_rnd_s = {n: np.array([eo(ys, topk_random(bsc_s, ks, rng)[0], gs[n]) for _ in range(a.draws)]) for n in TG}
            for m, (pred, sc) in res.items():
                if m in ("baseline", "exclude_protected"):
                    continue
                tgt = m[m.index("[") + 1:-1]
                if tgt not in TG:
                    continue
                sc = sc.astype(np.float64)
                pr = top_rowtie(sc, k)
                ssc = student_score(sc)
                sel_students = np.zeros(ns, np.int8); np.maximum.at(sel_students, inv, pr)
                rnd = np.array([eo(yt, topk_random(sc, k, rng)[0], gt[tgt]) for _ in range(a.draws)])
                rnd_s = np.array([eo(ys, topk_random(ssc, ks, rng)[0], gs[tgt]) for _ in range(a.draws)])
                rows.append(dict(
                    cutoff=ck, seed=s, method=m, target=tgt, n_rows=len(te), n_students=ns, k_rows=k, k_students=ks,
                    baseline_unique_students_flagged=int(bs.sum()), selected_unique_students=int(sel_students.sum()),
                    d_own=eo(yt, pred, gt[tgt]) - base_own[tgt],
                    d_fixed_roworder=eo(yt, pr, gt[tgt]) - base_row[tgt],
                    d_fixed_randmed=float(np.median(rnd) - np.median(base_rnd[tgt])),
                    d_fixed_student_roworder=eo(ys, top_rowtie(ssc, ks), gs[tgt]) - base_stu[tgt],
                    d_fixed_student_randmed=float(np.median(rnd_s) - np.median(base_rnd_s[tgt]))))
            pd.DataFrame(rows).to_csv(f"{a.out}/fixedcap_seeds.csv", index=False)
    json.dump(vars(a), open(f"{a.out}/fixedcap_seeds_config.json", "w"), indent=2)
    oa.log("done -> " + a.out)


if __name__ == "__main__":
    main()
