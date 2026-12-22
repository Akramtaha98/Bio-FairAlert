#!/usr/bin/env python3
"""Tables and figures added after the review round: capacity-aware comparator ("quota"), second chronological split,
per-seed bootstrap intervals, and Figure 1 / Figure S1. Reads the merged result folders under ../results_corrected.
Run from src/: python make_review_tables.py"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "../results_corrected/"
BUD = ["f10", "f20", "f30", "f40", "base"]
LAB = ["10%", "20%", "30%", "40%", "Base k"]


def full(d, extra_boot=None):
    s = pd.read_csv(f"{R}{d}/fixedcap_budgets_seeds.csv"); b = pd.read_csv(f"{R}{d}/fixedcap_budgets_bootstrap.csv")
    r = s[s.rule == "random"].copy(); r["d_rec"] = r.rec_method - r.rec_base
    med = r.groupby(["cutoff", "method", "budget"]).agg(
        d_eo_median=("d_eo", "median"), d_eo_min=("d_eo", "min"), d_eo_max=("d_eo", "max"),
        seeds_narrow=("d_eo", lambda v: int((v < 0).sum())), n_seeds=("d_eo", "size"), k_median=("k", "median")).reset_index()
    f = b.merge(med, on=["cutoff", "method", "budget"])
    f["target"] = f.method.str.extract(r"\[(.*)\]")
    f["method_name"] = f.method.str.replace(r"\[.*", "", regex=True)
    return f


def main():
    out = {}
    for tag, d in [("full", "oulad_fixedcap_budgets"), ("full_q", "oulad_fixedcap_budgets_quota"),
                   ("ns", "oulad_fixedcap_budgets_noscores"), ("ns_q", "oulad_fixedcap_budgets_noscores_quota"),
                   ("split2", "oulad_fixedcap_budgets_split2")]:
        out[tag] = full(d)
    # comparator table: quota rows with and without score features
    rows = []
    for fs, tag in (("with scores", "full_q"), ("without scores", "ns_q")):
        f = out[tag]
        for _, x in f[f.method_name == "quota"].iterrows():
            rows.append(dict(features=fs, cutoff=x.cutoff, target=x.target, budget=x.budget, d_eo=x.d_eo_mean, lo=x.d_eo_lo,
                             hi=x.d_eo_hi, seed_median=x.d_eo_median, seeds_narrow=x.seeds_narrow, d_rec=x.d_rec_mean))
    q = pd.DataFrame(rows); q["bo"] = q.budget.map({k: i for i, k in enumerate(BUD)})
    q.sort_values(["features", "target", "cutoff", "bo"]).drop(columns="bo").to_csv(f"{R}table_quota.csv", index=False)
    # second split
    f = out["split2"]; f = f.assign(bo=f.budget.map({k: i for i, k in enumerate(BUD)})).sort_values(["target", "cutoff", "method_name", "bo"])
    f.drop(columns="bo").to_csv(f"{R}table_split2.csv", index=False)
    # per-seed bootstrap
    a = pd.read_csv(f"{R}oulad_fixedcap_budgets_seedboot/bootstrap_all_seeds.csv")
    a["sig"] = np.where(a.d_eo_lo > 0, "wider", np.where(a.d_eo_hi < 0, "narrower", "zero"))
    a.to_csv(f"{R}table_seedboot_all.csv", index=False)
    # figure
    st = {"reweigh": ("#0072B2", "o", "Reweighing"), "expgrad_eo": ("#009E73", "s", "Exp. gradient"),
          "threshold_eo": ("#D55E00", "^", "Threshold opt."), "quota": ("#000000", "D", "Quota comparator")}

    def panel(ax, f, fq, ck, title):
        g = pd.concat([f[(f.target == "gender") & (f.cutoff == ck)], fq[(fq.target == "gender") & (fq.cutoff == ck) & (fq.method_name == "quota")]])
        for i, (m, (c, mk, nm)) in enumerate(st.items()):
            h = g[g.method_name == m].set_index("budget").loc[BUD]
            x = np.arange(5) + (i - 1.5) * 0.12
            ax.errorbar(x, h.d_eo_mean, yerr=[h.d_eo_mean - h.d_eo_lo, h.d_eo_hi - h.d_eo_mean], fmt=mk + "-", color=c, ms=3.5,
                        lw=0.9, capsize=1.5, elinewidth=0.7, label=nm)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_xticks(range(5)); ax.set_xticklabels(LAB, fontsize=7); ax.tick_params(axis="y", labelsize=7)
        ax.set_title(title, fontsize=7.5, loc="left"); ax.set_ylabel("Change in gender EO diff.", fontsize=7)
    for ck in (50, 25):
        fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=True)
        panel(axs[0], out["full"], out["full_q"], ck, f"(a) Day {ck}, all features")
        panel(axs[1], out["ns"], out["ns_q"], ck, f"(b) Day {ck}, without score features")
        axs[1].set_xlabel("Alert budget (Base k = baseline’s own count)", fontsize=7)
        axs[0].legend(fontsize=6, frameon=False, ncol=2, loc="upper right")
        fig.tight_layout(pad=0.4)
        fig.savefig(f"{R}tables/fig_budget_gender_day{ck}.png", dpi=300)
        plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
