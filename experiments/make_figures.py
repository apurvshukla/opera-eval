#!/usr/bin/env python3
"""Build paper figures + summary tables from completed OPERA runs."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/opera")
RES = os.path.join(BASE, "results")
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, os.path.join(BASE, "code"))

# colorblind-safe palette
C = {"point-mass": "#888888", "uniform": "#88CCEE", "minimax": "#CC6677",
     "cvar90": "#DDCC77", "OPERA": "#117733", "R-OPERA": "#332288"}
ORDER = ["point-mass", "uniform", "minimax", "cvar90", "OPERA", "R-OPERA"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})

summary = {}

# ---------------------------------------------------------------- fig 1:
# crossing envelope profiles (MIMIC, one representative rep) + frontier
def fig_profiles_frontier():
    from mimic_opera_experiment import (load_registry, make_candidates,
                                        class_conditional_rates,
                                        envelope_profile, lou_weights,
                                        lipschitz, C_RATIO)
    from sklearn.model_selection import train_test_split
    X, y, env, yg, feat = load_registry()
    a, b = 0.02, 0.25
    pi_grid = 1 / (1 + np.exp(-np.linspace(np.log(a/(1-a)),
                                           np.log(b/(1-b)), 60)))
    idx = np.where(env == "MICU")[0]
    tr, rest = train_test_split(idx, test_size=0.5, stratify=y[idx],
                                random_state=0)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest],
                              random_state=0)
    profs, names = [], []
    for name, m in make_candidates(0).items():
        m.fit(X[tr], y[tr])
        s = m.predict_proba(X[va])[:, 1]
        taus, fpr, fnr = class_conditional_rates(s, y[va])
        p, _ = envelope_profile(fpr, fnr, C_RATIO, pi_grid)
        profs.append(p)
        names.append(name)
    P = np.array(profs)
    w = lou_weights(pi_grid, a, b)
    opera = P @ w
    lips = np.array([lipschitz(p, pi_grid) for p in P])

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    ax = axes[0]
    cmap = plt.get_cmap("tab10")
    for i, (n, p) in enumerate(zip(names, P)):
        ax.plot(pi_grid, p * 1000, lw=1.4, color=cmap(i), label=n)
    for pi_u, lab in [(0.038, "CVICU"), (0.152, "MICU (train)")]:
        ax.axvline(pi_u, ls=":", c="k", lw=0.8)
        ax.text(pi_u, ax.get_ylim()[1]*0.02 + P.max()*1000*0.97, lab,
                rotation=90, va="top", ha="right", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel(r"deployment prevalence $\pi$")
    ax.set_ylabel(r"envelope risk $r_s(\pi)\times 10^3$")
    ax.legend(fontsize=6, ncol=2, frameon=False)
    ax.set_title("(a) Candidate risk profiles cross (MIMIC-IV, MICU)",
                 fontsize=9)

    ax = axes[1]
    ax.scatter(opera * 1000, lips * 1000, s=28, c=[cmap(i) for i in
               range(len(names))], zorder=3)
    for n, x0, y0 in zip(names, opera * 1000, lips * 1000):
        ax.annotate(n, (x0, y0), textcoords="offset points",
                    xytext=(4, 3), fontsize=6)
    # lower-left convex hull path (selection path of R-OPERA)
    pts = sorted(zip(opera, lips))
    hull = []
    for x0, y0 in pts:
        while hull and hull[-1][1] <= y0:
            break
        hull.append((x0, y0))
    # simple Pareto frontier: increasing x, keep decreasing min y
    par = []
    best_y = np.inf
    for x0, y0 in pts:
        if y0 < best_y:
            par.append((x0, y0)); best_y = y0
    if len(par) > 1:
        px, py = zip(*par)
        ax.plot(np.array(px) * 1000, np.array(py) * 1000, "-",
                c="#117733", lw=1, zorder=2, label="deployment frontier")
        ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel(r"integrated risk $\Phi_0(s)\times 10^3$")
    ax.set_ylabel(r"sensitivity $\mathrm{Lip}(r_s)\times 10^3$")
    ax.set_title("(b) Deployment signatures and frontier", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_profiles_frontier.pdf"),
                bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_profiles_frontier.png"),
                bbox_inches="tight")
    plt.close(fig)
    print("fig 1 done")


# ---------------------------------------------------------------- fig 2:
# regret vs deployment unit (careunit) + safety regret vs prevalence
def fig_regret(careunit_csv, safety_csv):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))

    df = pd.read_csv(careunit_csv)
    summary["careunit_reps"] = int(df.rep.nunique())
    piv = df.groupby(["deploy", "criterion"])["regret"].mean().unstack()
    pi_by_unit = df.groupby("deploy")["pi_deploy"].mean().sort_values()
    units = pi_by_unit.index.tolist()
    ax = axes[0]
    xs = np.arange(len(units))
    wdt = 0.13
    for i, crit in enumerate(ORDER):
        if crit not in piv.columns:
            continue
        ax.bar(xs + (i - 2.5) * wdt, piv.loc[units, crit] * 1000, wdt,
               color=C[crit], label=crit)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{u}\n$\\pi$={pi_by_unit[u]:.3f}" for u in units],
                       fontsize=6.5)
    ax.set_ylabel(r"deployment regret $\times 10^3$")
    ax.set_title("(a) MIMIC-IV: select on MICU, deploy across units",
                 fontsize=9)
    ax.legend(fontsize=6, ncol=2, frameon=False)
    summary["careunit_table"] = (piv * 1000).round(3).to_dict()

    ax = axes[1]
    if os.path.exists(safety_csv):
        ds = pd.read_csv(safety_csv)
        summary["safety_reps"] = int(ds.rep.nunique())
        piv2 = ds.groupby(["pi_deploy", "criterion"])["regret"].mean().unstack()
        for crit in ORDER:
            if crit not in piv2.columns:
                continue
            ax.plot(piv2.index, piv2[crit] * 1000, "o-", ms=4, lw=1.3,
                    color=C[crit], label=crit)
        ax.set_xscale("log")
        ax.set_xlabel(r"deployment harmful-content rate $\pi_d$")
        ax.set_ylabel(r"deployment regret $\times 10^3$")
        ax.set_title("(b) Moderation: dev $\\pi=0.35$, deploy at real "
                     "traffic rates", fontsize=9)
        ax.legend(fontsize=6, frameon=False)
        summary["safety_table"] = (piv2 * 1000).round(3).to_dict()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_regret.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_regret.png"), bbox_inches="tight")
    plt.close(fig)
    print("fig 2 done")


# ---------------------------------------------------------------- fig 3:
# 6x6 transfer heatmap (if matrix run done)
def fig_heatmap(matrix_csv):
    if not os.path.exists(matrix_csv):
        print("matrix not done; skipping heatmap")
        return
    df = pd.read_csv(matrix_csv)
    imp = {}
    for (src, dep), g in df.groupby(["source", "deploy"]):
        p = g[g.criterion == "point-mass"].regret.mean()
        o = g[g.criterion == "OPERA"].regret.mean()
        imp[(src, dep)] = (p - o) * 1000
    units = sorted(df.source.unique())
    M = np.array([[imp.get((s, d), np.nan) for d in units] for s in units])
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    v = np.nanmax(np.abs(M))
    im = ax.imshow(M, cmap="RdBu", vmin=-v, vmax=v)
    ax.set_xticks(range(len(units)), units, rotation=45, ha="right",
                  fontsize=7)
    ax.set_yticks(range(len(units)), units, fontsize=7)
    ax.set_xlabel("deployment unit"); ax.set_ylabel("selection unit")
    for i in range(len(units)):
        for j in range(len(units)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                        fontsize=6)
    fig.colorbar(im, ax=ax, label=r"point-mass $-$ OPERA regret $\times 10^3$")
    ax.set_title("Unit-transfer: OPERA advantage (blue = OPERA better)",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_heatmap.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_heatmap.png"), bbox_inches="tight")
    plt.close(fig)
    summary["matrix_reps"] = int(df.rep.nunique())
    print("fig 3 done")


if __name__ == "__main__":
    fig_regret(os.path.join(RES, "mimic_careunit.csv"),
               os.path.join(RES, "llm_safety.csv"))
    fig_heatmap(os.path.join(RES, "mimic_matrix.csv"))
    fig_profiles_frontier()
    with open(os.path.join(RES, "figure_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in summary.items()
                      if not k.endswith("table")}, indent=1))
