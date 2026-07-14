#!/usr/bin/env python3
"""
OPERA flagship experiment: MIMIC-IV care-unit deployment shift.

Task: in-hospital mortality prediction from first-24h labs/vitals + demographics.
Design:
  - Source (selection) environment: one care unit (default MICU, pi ~ 0.152)
  - Deployment environments: the other 5 care units (CVICU pi ~ 0.038 headline)
  - K modern candidate models (LR / XGBoost / RF variants with different
    class-weighting -> naturally crossing envelope risk profiles)
  - Selection criteria compared: point-mass CV (training prevalence), uniform,
    minimax, CVaR(0.9), OPERA (log-odds uniform), R-OPERA (Wasserstein-robust)
  - Deployment: threshold re-optimized at deployment condition (c, pi_d) from
    source validation class-conditionals; realized risk measured on the
    deployment unit's held-out data. Regret vs oracle-best candidate.

Also runs temporal shift (2008-2010 -> 2020-2022) and a 6x6 unit-transfer matrix.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE = os.path.expanduser("~/opera")
DATA = os.environ.get("MIMIC_REGISTRY",
                      os.path.join(BASE, "data", "mimic_iv_registry.csv"))
if not os.path.exists(DATA):
    _local = os.path.expanduser("~/Desktop/research/MIMIC-IV/mimic_iv_registry.csv")
    if os.path.exists(_local):
        DATA = _local
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

C_RATIO = 0.3  # cost ratio c = C_FP / (C_FP + C_FN), consistent with paper

# ---------------------------------------------------------------- data prep

NUM_FEATURES = None  # filled at load

def load_registry():
    df = pd.read_csv(DATA)
    lab_cols = [c for c in df.columns if c.startswith("lab_")]
    vital_cols = [c for c in df.columns if c.startswith("vital_")]
    num_cols = ["anchor_age"] + lab_cols + vital_cols
    X = df[num_cols].copy()
    # missingness indicators for high-missing labs, median impute all
    for c in lab_cols:
        if df[c].isna().mean() > 0.05:
            X[c + "_missing"] = df[c].isna().astype(int)
    X = X.fillna(X.median(numeric_only=True))
    X["male"] = (df["gender"] == "M").astype(int)
    X["admission_urgent"] = df["admission_type"].isin(
        ["URGENT", "EW EMER.", "DIRECT EMER."]).astype(int)
    y = df["hospital_expire_flag"].values.astype(int)
    env = df["env"].values
    yeargrp = df["anchor_year_group"].values
    return X.values.astype(np.float64), y, env, yeargrp, list(X.columns)


def make_candidates(seed):
    """8 modern candidates spanning the sensitivity/specificity trade-off."""
    return {
        "LR": Pipeline([("sc", StandardScaler()),
                        ("m", LogisticRegression(C=1.0, max_iter=2000))]),
        "LR-bal": Pipeline([("sc", StandardScaler()),
                            ("m", LogisticRegression(C=1.0, max_iter=2000,
                                                     class_weight="balanced"))]),
        "LR-reg": Pipeline([("sc", StandardScaler()),
                            ("m", LogisticRegression(C=0.01, max_iter=2000))]),
        "XGB": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             random_state=seed, n_jobs=-1, verbosity=0),
        "XGB-bal": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 scale_pos_weight=6.0,
                                 random_state=seed, n_jobs=-1, verbosity=0),
        "XGB-shallow": XGBClassifier(n_estimators=200, max_depth=2,
                                     learning_rate=0.1, random_state=seed,
                                     n_jobs=-1, verbosity=0),
        "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=seed, n_jobs=-1),
        "RF-bal": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                         class_weight="balanced_subsample",
                                         random_state=seed, n_jobs=-1),
    }

# ------------------------------------------------- envelope machinery

def class_conditional_rates(scores, y, n_thresh=300):
    """FPR(tau), FNR(tau) on a common threshold grid."""
    taus = np.unique(np.quantile(scores, np.linspace(0, 1, n_thresh)))
    taus = np.concatenate([[-np.inf], taus, [np.inf]])
    pos, neg = scores[y == 1], scores[y == 0]
    fpr = np.array([(neg >= t).mean() if len(neg) else 0.0 for t in taus])
    fnr = np.array([(pos < t).mean() if len(pos) else 0.0 for t in taus])
    return taus, fpr, fnr


def envelope_profile(fpr, fnr, c, pi_grid):
    """r_s(pi) = min_tau c(1-pi)FPR + (1-c)pi FNR  -- vectorized (T,P)."""
    risk = (c * (1 - pi_grid)[None, :] * fpr[:, None]
            + (1 - c) * pi_grid[None, :] * fnr[:, None])
    return risk.min(axis=0), risk.argmin(axis=0)


def lou_weights(pi_grid, a, b):
    w = 1.0 / (pi_grid * (1 - pi_grid))
    w = w * ((pi_grid >= a) & (pi_grid <= b))
    return w / w.sum()


def lipschitz(profile, pi_grid):
    d = np.abs(profile[:, None] - profile[None, :])
    p = np.abs(pi_grid[:, None] - pi_grid[None, :])
    np.fill_diagonal(p, np.inf)
    return (d / p).max()


def select_all(profiles, pi_grid, a, b, pi_source, eps):
    """Return {criterion: selected index}."""
    P = np.array(profiles)  # (K, P)
    w_lou = lou_weights(pi_grid, a, b)
    mask = (pi_grid >= a) & (pi_grid <= b)
    w_unif = mask / mask.sum()
    opera = P @ w_lou
    lips = np.array([lipschitz(p[mask], pi_grid[mask]) for p in P])
    sel = {
        "point-mass": int(np.argmin(P[:, np.argmin(np.abs(pi_grid - pi_source))])),
        "uniform": int(np.argmin(P @ w_unif)),
        "minimax": int(np.argmin(P[:, mask].max(axis=1))),
        "cvar90": int(np.argmin([np.mean(np.sort(p[mask])[-max(1, int(0.1 * mask.sum())):])
                                 for p in P])),
        "OPERA": int(np.argmin(opera)),
        "R-OPERA": int(np.argmin(opera + eps * lips)),
    }
    return sel


def realized_risk(scores_dep, y_dep, tau, c, pi_d):
    """Deployment risk with prevalence as known coefficient (label-shift form)."""
    pos, neg = scores_dep[y_dep == 1], scores_dep[y_dep == 0]
    fpr = (neg >= tau).mean() if len(neg) else 0.0
    fnr = (pos < tau).mean() if len(pos) else 0.0
    return c * (1 - pi_d) * fpr + (1 - c) * pi_d * fnr

# ------------------------------------------------------------------ one rep

def run_rep(X, y, groups, source, deploy_list, seed, a, b, pi_grid, eps):
    rng = np.random.RandomState(seed)
    src = groups == source
    idx = np.where(src)[0]
    tr, rest = train_test_split(idx, test_size=0.5, stratify=y[idx], random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    src_test = set(te)

    models = make_candidates(seed)
    names = list(models.keys())
    val_rates, profiles = {}, []
    dep_scores = {d: {} for d in deploy_list}

    for name, m in models.items():
        m.fit(X[tr], y[tr])
        s_va = m.predict_proba(X[va])[:, 1]
        taus, fpr, fnr = class_conditional_rates(s_va, y[va])
        val_rates[name] = (taus, fpr, fnr)
        prof, _ = envelope_profile(fpr, fnr, C_RATIO, pi_grid)
        profiles.append(prof)
        for d in deploy_list:
            if d == source:
                didx = np.array(sorted(src_test))  # held-out only: no leakage
            else:
                didx = np.where(groups == d)[0]
            sub = rng.choice(didx, size=int(0.8 * len(didx)), replace=False)
            dep_scores[d][name] = (m.predict_proba(X[sub])[:, 1], y[sub])

    pi_source = y[tr].mean()
    sel = select_all(profiles, pi_grid, a, b, pi_source, eps)

    out = []
    for d in deploy_list:
        pi_d = float(np.mean(dep_scores[d][names[0]][1]))
        # deployment-aware threshold per model, chosen from SOURCE val rates at pi_d
        risks = {}
        for k, name in enumerate(names):
            taus, fpr, fnr = val_rates[name]
            r = C_RATIO * (1 - pi_d) * fpr + (1 - C_RATIO) * pi_d * fnr
            tau_star = taus[int(np.argmin(r))]
            s_dep, y_dep = dep_scores[d][name]
            risks[name] = realized_risk(s_dep, y_dep, tau_star, C_RATIO, pi_d)
        best = min(risks.values())
        for crit, k in sel.items():
            out.append({"rep": seed, "source": source, "deploy": d,
                        "pi_deploy": pi_d, "criterion": crit,
                        "selected": names[k],
                        "risk": risks[names[k]], "regret": risks[names[k]] - best})
    return out

# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--source", default="MICU")
    ap.add_argument("--mode", default="careunit", choices=["careunit", "temporal", "matrix"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    X, y, env, yeargrp, feat = load_registry()
    a, b = 0.02, 0.25
    pi_grid = 1 / (1 + np.exp(-np.linspace(np.log(a / (1 - a)), np.log(b / (1 - b)), 60)))
    eps = (b - a) / 4

    rows = []
    t0 = time.time()
    if args.mode == "careunit":
        deploys = [u for u in np.unique(env)]
        for rep in range(args.reps):
            rows += run_rep(X, y, env, args.source, deploys, rep, a, b, pi_grid, eps)
            if (rep + 1) % 5 == 0:
                print(f"rep {rep+1}/{args.reps}  {time.time()-t0:.0f}s", flush=True)
    elif args.mode == "temporal":
        for rep in range(args.reps):
            rows += run_rep(X, y, yeargrp, "2008 - 2010",
                            list(np.unique(yeargrp)), rep, a, b, pi_grid, eps)
            if (rep + 1) % 5 == 0:
                print(f"rep {rep+1}/{args.reps}  {time.time()-t0:.0f}s", flush=True)
    elif args.mode == "matrix":
        units = list(np.unique(env))
        for rep in range(args.reps):
            for src in units:
                rows += run_rep(X, y, env, src, units, rep + 1000, a, b, pi_grid, eps)
            print(f"rep {rep+1}/{args.reps}  {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    out = os.path.join(RES, f"mimic_{args.mode}{args.tag}.csv")
    df.to_csv(out, index=False)
    print("saved", out)
    piv = df.groupby(["deploy", "criterion"])["regret"].mean().unstack()
    print((piv * 1000).round(3))


if __name__ == "__main__":
    main()
