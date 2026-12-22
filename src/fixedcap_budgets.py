#!/usr/bin/env python3
"""Fixed-alert-capacity audit at several common budgets (held-out OULAD, corrected cohort).

Extends fixedcap_seeds.py / tiebreak_fixedcap.py. Every method flags the top-k test rows by the score it ranks:
  baseline / reweigh : LightGBM positive-class probability
  threshold_eo       : Fairlearn ThresholdOptimizer probability of a positive prediction given the group (discrete)
  expgrad_eo         : ExponentiatedGradient mixture probability of a positive prediction (discrete)
Budgets: 10, 20, 30 and 40% of the test rows, and k = rows flagged by the baseline's own rule ("base").
Tie rules: "random" (primary; ties at the cutoff broken uniformly at random, median over --draws paired draws) and
"baseline_rank" (secondary, prespecified; ties broken by the baseline probability).
For every seed/checkpoint/method/budget it reports the change (method - baseline) in the targeted equalized-odds (EO)
difference, its TPR and FPR parts, precision and recall.
For the primary seed it also reports a student-level paired bootstrap (--B replicates) in which the selection is
recomputed inside every replicate (k scales with the replicate size; random tie-breaking inside the replicate).
It also writes diagnostics of the threshold-optimisation selections (tie blocks and group TPR/FPR).

Run from src/:  python fixedcap_budgets.py --cutoffs 25,50 --seeds 5 --B 2000 --out ../results_corrected/oulad_fixedcap_budgets
"""
import argparse, json, os, warnings
import numpy as np, pandas as pd
import oulad_audit as oa

warnings.filterwarnings("ignore")
TG = ["gender", "imd_band"]
FRACS = [0.10, 0.20, 0.30, 0.40]
BUD = ["f10", "f20", "f30", "f40", "base"]


def eo_parts(y, flag, code, ng):
    n = np.bincount(code, minlength=ng)
    pos = np.bincount(code[y == 1], minlength=ng)
    neg = n - pos
    tp = np.bincount(code[(y == 1) & (flag == 1)], minlength=ng)
    fp = np.bincount(code[(y == 0) & (flag == 1)], minlength=ng)
    okp, okn = (n >= 20) & (pos >= 5), (n >= 20) & (neg >= 5)
    tpr, fpr = tp[okp] / pos[okp], fp[okn] / neg[okn]
    tg = tpr.max() - tpr.min() if len(tpr) > 1 else np.nan
    fg = fpr.max() - fpr.min() if len(fpr) > 1 else np.nan
    return tg, fg, float(np.nanmax([tg, fg]))


def sel(score, k, key):
    o = np.lexsort((key, -score))
    f = np.zeros(len(score), np.int8)
    f[o[:k]] = 1
    return f


def quota_sel(score, k, code, ng):
    """Capacity-aware comparator: split the k alerts across groups in proportion to each group's expected positives
    (sum of the baseline probabilities) and flag the highest-scoring rows inside every group. Label-free, no ties."""
    mass = np.bincount(code, weights=score, minlength=ng)
    size = np.bincount(code, minlength=ng)
    al = mass / mass.sum() * k
    q = np.minimum(np.floor(al).astype(int), size)
    rem = k - q.sum()
    for g_ in np.argsort(-(al - np.floor(al))):
        if rem <= 0:
            break
        if q[g_] < size[g_]:
            q[g_] += 1; rem -= 1
    f = np.zeros(len(score), np.int8)
    for g_ in range(ng):
        if q[g_] == 0:
            continue
        idx = np.flatnonzero(code == g_)
        f[idx[np.argsort(-score[idx], kind="stable")[:q[g_]]]] = 1
    return f


def pr_rc(y, f):
    tp = float(((y == 1) & (f == 1)).sum())
    return tp / max(f.sum(), 1), tp / max((y == 1).sum(), 1)


def budgets(n, kbase):
    return {"f10": int(round(.10 * n)), "f20": int(round(.20 * n)), "f30": int(round(.30 * n)),
            "f40": int(round(.40 * n)), "base": int(kbase)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoffs", default="25,50")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default="../results_corrected/oulad_fixedcap_budgets")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--eg_iter", type=int, default=30)
    ap.add_argument("--inproc", type=int, default=1)
    ap.add_argument("--cv_thr", type=int, default=0)
    ap.add_argument("--train_pres", default="2013B,2013J")
    ap.add_argument("--val_pres", default="2014B")
    ap.add_argument("--test_pres", default="2014J")
    ap.add_argument("--no_scores", type=int, default=0, help="1 = drop score features (mean_score, weighted_mean_score)")
    a = ap.parse_args()
    if a.no_scores:
        oa.NUM[:] = [c for c in oa.NUM if c not in oa.SCORE_COLS]
    os.makedirs(a.out, exist_ok=True)
    seed_rows, boot_rows, diag = [], [], []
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
        n = len(te)
        gt = {t: g[t][te] for t in TG}
        codes, ngs, labels = {}, {}, {}
        for t in TG:
            labels[t], codes[t] = np.unique(gt[t].astype(str), return_inverse=True)
            ngs[t] = len(labels[t])
        sid = df["id_student"].values[te]
        ustu, inv = np.unique(sid, return_inverse=True)
        rows_of = [[] for _ in range(len(ustu))]
        for r, s_ in enumerate(inv):
            rows_of[s_].append(r)
        rows_of = [np.array(r) for r in rows_of]
        for s in range(a.seed, a.seed + a.seeds):
            res = oa.fit_methods(X, y, g, tr, va, va, te, cols, TG, a, s, True)
            rng = np.random.default_rng(s)
            bpred, bsc = res["baseline"]
            bsc = bsc.astype(np.float64)
            kb = budgets(n, bpred.sum())
            oa.log(f"[C{ck} seed {s}] n={n} budgets={kb}")
            meths = {m: v for m, v in res.items() if m not in ("baseline", "exclude_protected")
                     and m[m.index("[") + 1:-1] in TG}
            for m, (pred, sc) in meths.items():
                t = m[m.index("[") + 1:-1]
                sc = sc.astype(np.float64)
                code, ng = codes[t], ngs[t]
                for b, k in kb.items():
                    # secondary: ties broken by baseline probability
                    fm = sel(sc, k, -bsc)
                    fb = sel(bsc, k, -bsc)
                    em, eb = eo_parts(yt, fm, code, ng), eo_parts(yt, fb, code, ng)
                    pm, rm = pr_rc(yt, fm); pb, rb = pr_rc(yt, fb)
                    seed_rows.append(dict(cutoff=ck, seed=s, method=m, target=t, budget=b, k=k, rule="baseline_rank",
                                          d_eo=em[2] - eb[2], d_tpr_gap=em[0] - eb[0], d_fpr_gap=em[1] - eb[1],
                                          eo_method=em[2], eo_base=eb[2], prec_method=pm, prec_base=pb,
                                          rec_method=rm, rec_base=rb, tied_at_cutoff=np.nan))
                    # primary: random tie-breaking, paired draws
                    acc = []
                    kth = np.partition(sc, n - k)[n - k]
                    ntie = int((sc == kth).sum())
                    for _ in range(a.draws):
                        key = rng.random(n)
                        fm, fb = sel(sc, k, key), sel(bsc, k, key)
                        em, eb = eo_parts(yt, fm, code, ng), eo_parts(yt, fb, code, ng)
                        pm, rm = pr_rc(yt, fm); pb, rb = pr_rc(yt, fb)
                        acc.append([em[2] - eb[2], em[0] - eb[0], em[1] - eb[1], em[2], eb[2], pm, pb, rm, rb])
                    v = np.median(np.array(acc), axis=0)
                    seed_rows.append(dict(cutoff=ck, seed=s, method=m, target=t, budget=b, k=k, rule="random",
                                          d_eo=v[0], d_tpr_gap=v[1], d_fpr_gap=v[2], eo_method=v[3], eo_base=v[4],
                                          prec_method=v[5], prec_base=v[6], rec_method=v[7], rec_base=v[8],
                                          tied_at_cutoff=ntie))
                # diagnostics for threshold optimisation (tie block at the baseline-k cutoff, group rates)
                if m.startswith("threshold_eo"):
                    k = kb["base"]
                    kth = float(np.partition(sc, n - k)[n - k])
                    tied = sc == kth
                    own = pred
                    fixed = np.mean([sel(sc, k, rng.random(n)) for _ in range(50)], axis=0)
                    base_f = np.mean([sel(bsc, k, rng.random(n)) for _ in range(50)], axis=0)
                    lab = labels[t]
                    grp = {}
                    for gi, name in enumerate(lab):
                        mm = code == gi
                        pos, neg = (mm & (yt == 1)), (mm & (yt == 0))
                        grp[str(name)] = dict(n=int(mm.sum()), pos=int(pos.sum()), neg=int(neg.sum()),
                                              tied_rows=int((mm & tied).sum()),
                                              tpr_own=float(own[pos].mean()) if pos.sum() else None,
                                              fpr_own=float(own[neg].mean()) if neg.sum() else None,
                                              tpr_fixed=float(fixed[pos].mean()) if pos.sum() else None,
                                              fpr_fixed=float(fixed[neg].mean()) if neg.sum() else None,
                                              tpr_base_fixed=float(base_f[pos].mean()) if pos.sum() else None,
                                              fpr_base_fixed=float(base_f[neg].mean()) if neg.sum() else None)
                    diag.append(dict(cutoff=ck, seed=s, method=m, k=int(k), distinct_scores=int(len(np.unique(sc))),
                                     cutoff_score=kth, tied_rows=int(tied.sum()),
                                     rows_above_cutoff=int((sc > kth).sum()), groups=grp))
            for t in TG:
                code, ng = codes[t], ngs[t]
                for b, k in kb.items():
                    fm = quota_sel(bsc, k, code, ng); fb = sel(bsc, k, -bsc)
                    em, eb = eo_parts(yt, fm, code, ng), eo_parts(yt, fb, code, ng)
                    pm, rm = pr_rc(yt, fm); pb, rb = pr_rc(yt, fb)
                    for rule in ("random", "baseline_rank"):
                        seed_rows.append(dict(cutoff=ck, seed=s, method=f"quota[{t}]", target=t, budget=b, k=k, rule=rule,
                                              d_eo=em[2] - eb[2], d_tpr_gap=em[0] - eb[0], d_fpr_gap=em[1] - eb[1],
                                              eo_method=em[2], eo_base=eb[2], prec_method=pm, prec_base=pb,
                                              rec_method=rm, rec_base=rb, tied_at_cutoff=np.nan))
            pd.DataFrame(seed_rows).to_csv(f"{a.out}/fixedcap_budgets_seeds.csv", index=False)
            json.dump(diag, open(f"{a.out}/threshold_diagnostics.json", "w"), indent=1)
            # ---- paired student-level bootstrap, primary seed only
            if s == a.seed and a.B > 0:
                names = list(meths) + [f"quota[{t_}]" for t_ in TG]
                S = {m: meths[m][1].astype(np.float64) for m in meths}
                nb = len(ustu)
                out = {(m, b): [] for m in names for b in BUD}
                brng = np.random.default_rng(1000 + ck)
                for r in range(a.B):
                    idx = np.concatenate([rows_of[j] for j in brng.integers(0, nb, nb)])
                    nr = len(idx)
                    yr = yt[idx]
                    key = brng.random(nr)
                    bs_r = bsc[idx]
                    kbr = budgets(nr, bpred[idx].sum())
                    ob = np.lexsort((key, -bs_r))
                    for m in names:
                        t = m[m.index("[") + 1:-1]
                        code_r, ng = codes[t][idx], ngs[t]
                        isq = m.startswith("quota")
                        om = None if isq else np.lexsort((key, -S[m][idx]))
                        for b, k in kbr.items():
                            if isq:
                                fm = quota_sel(bs_r, k, code_r, ng)
                            else:
                                fm = np.zeros(nr, np.int8); fm[om[:k]] = 1
                            fb = np.zeros(nr, np.int8); fb[ob[:k]] = 1
                            em, eb = eo_parts(yr, fm, code_r, ng), eo_parts(yr, fb, code_r, ng)
                            _, rm = pr_rc(yr, fm); _, rb = pr_rc(yr, fb)
                            out[(m, b)].append((em[2] - eb[2], rm - rb))
                for (m, b), v in out.items():
                    v = np.array(v)
                    d, dr = v[:, 0], v[:, 1]
                    boot_rows.append(dict(cutoff=ck, seed=s, method=m, target=m[m.index("[") + 1:-1], budget=b,
                                          d_eo_mean=np.nanmean(d), d_eo_lo=np.nanpercentile(d, 2.5),
                                          d_eo_hi=np.nanpercentile(d, 97.5), p_narrow=float(np.nanmean(d < 0)),
                                          d_rec_mean=np.nanmean(dr), d_rec_lo=np.nanpercentile(dr, 2.5),
                                          d_rec_hi=np.nanpercentile(dr, 97.5), B=a.B))
                pd.DataFrame(boot_rows).to_csv(f"{a.out}/fixedcap_budgets_bootstrap.csv", index=False)
                oa.log(f"[C{ck}] bootstrap done")
    json.dump(vars(a), open(f"{a.out}/fixedcap_budgets_config.json", "w"), indent=2)
    oa.log("done -> " + a.out)


if __name__ == "__main__":
    main()
