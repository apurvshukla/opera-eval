#!/usr/bin/env python3
"""
OPERA LLM experiment 1: model selection under deployment task-mixture uncertainty.

Operating condition: omega = task-mixture weights on the 5-simplex over the six
Open LLM Leaderboard v2 tasks (IFEval, BBH, MATH Lvl 5, GPQA, MUSR, MMLU-PRO).
Risk of model s at mixture omega: r_s(omega) = sum_t omega_t * (1 - score_t(s)/100).

The leaderboard's headline ranking ("Average") is exactly a POINT-MASS criterion
at the uniform mixture omega_0. OPERA integrates risk over a measure on the
simplex (Dirichlet); R-OPERA adds a Lipschitz penalty (mixture sensitivity).

Protocol per replication:
  - sample a shortlist of K candidate models from a realistic pool
  - selection criteria: point-mass (leaderboard average), OPERA-Dir(1),
    OPERA-Jeffreys Dir(1/2), minimax (worst task), CVaR(0.9), R-OPERA
  - deployment mixtures: (a) persona mixtures (coder / assistant / researcher /
    tutor), (b) Dirichlet(1) draws
  - regret at each deployment mixture vs oracle-best in shortlist
"""
import json
import os

import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/opera")
RES = os.path.join(BASE, "results")
TASKS = ["IFEval Raw", "BBH Raw", "MATH Lvl 5 Raw", "GPQA Raw", "MUSR Raw", "MMLU-PRO Raw"]
TASK_NAMES = ["IFEval", "BBH", "MATH", "GPQA", "MUSR", "MMLU-PRO"]

# Approximate eval-set sizes for finite-sample noise (public benchmark sizes)
TASK_N = {"IFEval": 541, "BBH": 6511, "MATH": 1324, "GPQA": 1192, "MUSR": 756, "MMLU-PRO": 12032}

PERSONAS = {
    "coding-agent":   np.array([0.15, 0.35, 0.30, 0.05, 0.05, 0.10]),
    "chat-assistant": np.array([0.45, 0.15, 0.05, 0.05, 0.10, 0.20]),
    "research-analyst": np.array([0.10, 0.15, 0.05, 0.35, 0.05, 0.30]),
    "math-tutor":     np.array([0.15, 0.10, 0.45, 0.05, 0.05, 0.20]),
}


def load_pool():
    path = os.path.join(BASE, "data", "llm_leaderboard.parquet")
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "llm_leaderboard.parquet")
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        import shutil
        p = hf_hub_download("open-llm-leaderboard/contents",
                            "data/train-00000-of-00001.parquet",
                            repo_type="dataset")
        shutil.copy(p, path)
    df = pd.read_parquet(path)
    df = df[(~df["Flagged"]) & (df["Available on the hub"]) & (~df["Merged"])]
    df = df[df["#Params (B)"].between(6.5, 80)]
    df = df[df["Average ⬆️"] > 25]  # plausible shortlist floor
    df = df.dropna(subset=TASKS)
    # raw scores are fractions in [0,1] for some columns, percents for others; normalize
    S = df[TASKS].values.astype(float)
    if S.max() > 1.5:
        S = S / 100.0
    losses = 1.0 - S  # (M, 6)
    names = df["fullname"].values
    return names, losses, df


def sample_simplex(rng, n, alpha=1.0):
    return rng.dirichlet([alpha] * 6, size=n)


def criteria_select(L, persona_est, rng, kappa=10.0, eps=0.1, n_samp=2000):
    """L: (K, 6) observed losses. persona_est: noisy estimate of deployment mixture.

    Scenario: the team knows roughly what its deployment looks like
    (persona_est) but not exactly. Criteria differ in how they use it.
    """
    unif = np.full(6, 1 / 6)
    # measure over operating conditions: Dirichlet centered on persona_est
    mix = rng.dirichlet(kappa * persona_est + 1e-9, size=n_samp)
    risks = L @ mix.T                                   # (K, S)
    opera = risks.mean(axis=1)
    q = np.quantile(risks, 0.9, axis=1)
    cvar = np.array([r[r >= qi].mean() for r, qi in zip(risks, q)])
    lip = (L.max(axis=1) - L.min(axis=1)) / 2           # Lipschitz wrt W1 on simplex
    return {
        "point: leaderboard avg": int((L @ unif).argmin()),
        "point: plug-in persona": int((L @ persona_est).argmin()),
        "OPERA": int(opera.argmin()),
        "R-OPERA": int((opera + eps * lip).argmin()),
        "cvar90": int(cvar.argmin()),
        "minimax (worst task)": int(L.max(axis=1).argmin()),
    }


def main(n_reps=500, K=10, seed0=0, noisy=True, kappa_true=8.0, kappa_mis=15.0):
    names, losses, df = load_pool()
    M = len(names)
    print(f"pool: {M} models")
    ns = np.array([TASK_N[t] for t in TASK_NAMES])

    rows = []
    rank_flips = []
    for rep in range(n_reps):
        rng = np.random.RandomState(seed0 + rep)
        idx = rng.choice(M, size=K, replace=False)
        L_true = losses[idx]
        if noisy:  # finite-sample benchmark noise
            acc = 1 - L_true
            acc_hat = np.clip(rng.binomial((ns[None, :]).repeat(K, 0),
                                           np.clip(acc, 0, 1)) / ns[None, :], 0, 1)
            L_obs = 1 - acc_hat
        else:
            L_obs = L_true

        persona_name = list(PERSONAS)[rep % len(PERSONAS)]
        persona = PERSONAS[persona_name]
        # what the team believes (misspecified estimate of its own deployment)
        persona_est = rng.dirichlet(kappa_mis * persona)
        sel = criteria_select(L_obs, persona_est, rng)

        # true deployment mixtures: uncertainty around the TRUE persona
        for j in range(10):
            w_true = rng.dirichlet(kappa_true * persona)
            r_all = L_true @ w_true
            best, best_idx = r_all.min(), int(r_all.argmin())
            for crit, k in sel.items():
                rows.append({"rep": rep, "persona": persona_name, "draw": j,
                             "criterion": crit,
                             "regret": float(r_all[k] - best),
                             "picked_best": int(k == best_idx)})
        # rank instability: leaderboard rank vs deployment rank
        lb_rank = (L_true @ np.full(6, 1 / 6)).argsort().argsort()
        dep_rank = (L_true @ persona).argsort().argsort()
        rank_flips.append(np.corrcoef(lb_rank, dep_rank)[0, 1])

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "llm_mixture.csv"), index=False)

    summ = out.groupby("criterion").agg(
        regret=("regret", "mean"), top1=("picked_best", "mean")).round(5)
    print(summ.sort_values("regret"))
    print("\nper persona (mean regret x1000):")
    print((out.pivot_table(index="persona", columns="criterion",
                           values="regret") * 1000).round(2))
    pm = out[out.criterion == "point: leaderboard avg"]
    print("\nleaderboard-average pick deployment-suboptimal in "
          f"{100 * (1 - pm.picked_best.mean()):.1f}% of cases; "
          f"mean shortlist rank corr (leaderboard vs deployment) = {np.mean(rank_flips):.3f}")
    return out


if __name__ == "__main__":
    main()
