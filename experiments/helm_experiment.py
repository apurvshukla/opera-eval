#!/usr/bin/env python3
"""
Live-gatekeeper experiment: HELM Lite (v1.13.0 release).

HELM's headline "Mean win rate" averages per-scenario win rates with equal
weights -- a point-mass reading at the uniform scenario mixture. Converting
each scenario column to a win rate (fraction of pool beaten, HELM's own
aggregation semantics) gives each model a profile over the 9-simplex of
deployment scenario mixtures.
"""
import json
import os

import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/opera")
RES = os.path.join(BASE, "results")

SCEN = ["NarrativeQA", "NQ-open", "NQ-closed", "OpenbookQA", "MMLU",
        "MATH", "GSM8K", "LegalBench", "MedQA", "WMT14"]

PERSONAS = {
    "legal-assistant": np.array([.05, .08, .05, .02, .15, .02, .03, .45, .05, .10]),
    "clinical-qa":     np.array([.05, .08, .05, .02, .20, .02, .03, .05, .45, .05]),
    "math-tutor":      np.array([.02, .03, .02, .03, .10, .40, .30, .02, .03, .05]),
    "knowledge-qa":    np.array([.15, .25, .20, .15, .15, .02, .03, .02, .02, .01]),
}


def load_helm():
    d = json.load(open(os.path.join(BASE, "data", "helm_lite_core.json")))
    acc = d[0]
    names, mwr, S = [], [], []
    for row in acc["rows"]:
        vals = [c.get("value") for c in row[1:]]
        if any(v is None for v in vals):
            continue
        names.append(row[0]["value"])
        mwr.append(vals[0])
        S.append(vals[1:])
    S = np.array(S, float)                       # (M, 10) raw scores
    # per-scenario win rate: fraction of other models strictly beaten (+ half ties)
    M = len(names)
    W = np.zeros_like(S)
    for j in range(S.shape[1]):
        col = S[:, j]
        W[:, j] = (np.sum(col[None, :] < col[:, None], axis=1)
                   + 0.5 * (np.sum(col[None, :] == col[:, None], axis=1) - 1)) / (M - 1)
    return names, W, np.array(mwr)


def main(n_reps=500, K=10, kappa_true=8.0, kappa_mis=15.0, noise_sd=0.02):
    names, W, mwr = load_helm()
    M = len(names)
    print(f"pool: {M} models x {W.shape[1]} scenarios")

    unif = np.full(10, 0.1)
    top_head = names[int(np.argmax(mwr))]
    print("headline #1 (mean win rate):", top_head)
    for p, w in PERSONAS.items():
        print(f"  {p}: mixture #1 = {names[int(np.argmax(W @ w))]}"
              f"{'  *FLIP*' if names[int(np.argmax(W @ w))] != top_head else '  (same)'}")

    rows = []
    for rep in range(n_reps):
        rng = np.random.RandomState(rep)
        idx = rng.choice(M, K, replace=False)
        Wk = W[idx]
        W_obs = np.clip(Wk + rng.randn(*Wk.shape) * noise_sd, 0, 1)
        persona_name = list(PERSONAS)[rep % len(PERSONAS)]
        persona = PERSONAS[persona_name]
        persona_est = rng.dirichlet(kappa_mis * persona)
        mix = rng.dirichlet(10.0 * persona_est + 1e-9, size=1500)
        vals = W_obs @ mix.T
        opera = vals.mean(axis=1)
        lip = (W_obs.max(axis=1) - W_obs.min(axis=1)) / 2
        q = np.quantile(vals, 0.1, axis=1)
        cvar = np.array([v[v <= qi].mean() for v, qi in zip(vals, q)])
        sel = {
            "point: mean win rate": int(np.argmax(W_obs @ unif)),
            "point: plug-in persona": int(np.argmax(W_obs @ persona_est)),
            "OPERA": int(np.argmax(opera)),
            "R-OPERA": int(np.argmax(opera - 0.1 * lip)),
            "cvar90": int(np.argmax(cvar)),
            "minimax (worst scen.)": int(np.argmax(W_obs.min(axis=1))),
        }
        for j in range(10):
            w = rng.dirichlet(kappa_true * persona)
            v = Wk @ w
            best, bidx = v.max(), int(v.argmax())
            for crit, k in sel.items():
                rows.append({"rep": rep, "persona": persona_name,
                             "criterion": crit,
                             "regret": float(best - v[k]),
                             "picked_best": int(k == bidx)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "helm.csv"), index=False)
    print(out.groupby("criterion").agg(regret=("regret", "mean"),
                                       top1=("picked_best", "mean"))
          .round(4).sort_values("regret"))
    pm = out[out.criterion == "point: mean win rate"]
    print(f"\nmean-win-rate pick deployment-suboptimal in "
          f"{100 * (1 - pm.picked_best.mean()):.1f}% of cases")
    return out


if __name__ == "__main__":
    main()
