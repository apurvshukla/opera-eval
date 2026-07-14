#!/usr/bin/env python3
"""
Live-gatekeeper experiment: LMArena (Chatbot Arena) category rankings.

The Arena's headline ranking is a single Elo computed on the arena's own
traffic mixture -- a point-mass reading of the model's category profile at
one operating condition (arena traffic), which is nobody's deployment.
Per-category style-controlled Elo gives each model a profile over the
6-simplex of deployment category mixtures.

Risk of model m at mixture w: r_m(w) = -sum_c w_c Elo_c(m) (regret reported
in Elo points, which map to head-to-head win probability).
"""
import os
import pickle

import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/opera")
RES = os.path.join(BASE, "results")
CATS = ["coding", "math", "if", "creative_writing", "hard_6", "long_user"]
SC = [c + "_style_control" for c in CATS]

PERSONAS = {
    "coding-agent":    np.array([0.45, 0.15, 0.15, 0.03, 0.12, 0.10]),
    "writing-assistant": np.array([0.05, 0.03, 0.22, 0.45, 0.10, 0.15]),
    "math-tutor":      np.array([0.10, 0.50, 0.15, 0.05, 0.15, 0.05]),
    "enterprise-chat": np.array([0.15, 0.05, 0.30, 0.10, 0.15, 0.25]),
}


def load_arena(pkl="elo_results_20250829.pkl"):
    d = pickle.load(open(os.path.join(BASE, "data", pkl), "rb"))["text"]
    tables = {}
    for c in SC + ["full_style_control"]:
        t = d[c]["leaderboard_table_df"][["rating", "variance",
                                          "num_battles"]]
        tables[c] = t
    common = set.intersection(*[set(t.index) for t in tables.values()])
    common = sorted(common)
    elo = pd.DataFrame({c: tables[c]["rating"].loc[common] for c in SC})
    var = pd.DataFrame({c: tables[c]["variance"].loc[common] for c in SC})
    overall = tables["full_style_control"]["rating"].loc[common]
    battles = tables["full_style_control"]["num_battles"].loc[common]
    keep = battles >= 2000
    return elo[keep], var[keep], overall[keep]


def select(elo_obs, overall_obs, persona_est, rng, kappa=10.0, eps=0.15,
           n_samp=1500):
    """elo_obs: (K,6) observed category elos. Returns {criterion: idx}."""
    E = elo_obs
    mix = rng.dirichlet(kappa * persona_est + 1e-9, size=n_samp)
    vals = E @ mix.T                                  # (K, S) mixture elos
    opera = vals.mean(axis=1)
    q = np.quantile(vals, 0.1, axis=1)
    cvar = np.array([v[v <= qi].mean() for v, qi in zip(vals, q)])
    lip = (E.max(axis=1) - E.min(axis=1)) / 2
    return {
        "point: overall Elo": int(np.argmax(overall_obs)),
        "point: plug-in persona": int(np.argmax(E @ persona_est)),
        "OPERA": int(np.argmax(opera)),
        "R-OPERA": int(np.argmax(opera - eps * lip)),
        "cvar90": int(np.argmax(cvar)),
        "minimax (worst cat)": int(np.argmax(E.min(axis=1))),
    }


def main(n_reps=500, K=10, kappa_true=8.0, kappa_mis=15.0):
    elo, var, overall = load_arena()
    M = len(elo)
    print(f"pool: {M} models with >=2000 battles, full category coverage")
    E_true = elo.values                                # (M, 6)

    # Arena-wide headline: is the overall #1 the mixture #1?
    top_overall = overall.idxmax()
    flips = {}
    for pname, w in PERSONAS.items():
        top_mix = elo.index[np.argmax(E_true @ w)]
        flips[pname] = (top_overall, top_mix, top_overall != top_mix)
    print("overall #1:", top_overall)
    for p, (a, b, f) in flips.items():
        print(f"  {p}: mixture #1 = {b}  {'*FLIP*' if f else '(same)'}")

    rows = []
    for rep in range(n_reps):
        rng = np.random.RandomState(rep)
        idx = rng.choice(M, K, replace=False)
        E = E_true[idx]
        sd = np.sqrt(var.values[idx])
        E_obs = E + rng.randn(*E.shape) * sd           # rating uncertainty
        ov_obs = overall.values[idx] + rng.randn(K) * np.sqrt(
            var.values[idx].mean(axis=1))
        persona_name = list(PERSONAS)[rep % len(PERSONAS)]
        persona = PERSONAS[persona_name]
        persona_est = rng.dirichlet(kappa_mis * persona)
        sel = select(E_obs, ov_obs, persona_est, rng)
        for j in range(10):
            w = rng.dirichlet(kappa_true * persona)
            v = E @ w
            best, bidx = v.max(), int(v.argmax())
            for crit, k in sel.items():
                rows.append({"rep": rep, "persona": persona_name,
                             "criterion": crit,
                             "regret_elo": float(best - v[k]),
                             "picked_best": int(k == bidx)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "lmarena.csv"), index=False)
    summ = out.groupby("criterion").agg(regret_elo=("regret_elo", "mean"),
                                        top1=("picked_best", "mean")).round(3)
    print(summ.sort_values("regret_elo"))
    pm = out[out.criterion == "point: overall Elo"]
    print(f"\noverall-Elo pick deployment-suboptimal in "
          f"{100 * (1 - pm.picked_best.mean()):.1f}% of cases; "
          f"mean regret {pm.regret_elo.mean():.1f} Elo")
    return out


if __name__ == "__main__":
    main()
