#!/usr/bin/env python3
"""
OPERA LLM experiment 2: safety-moderation classifier selection under
harmful-content prevalence shift (Civil Comments).

Story: moderation classifiers are developed and selected on class-ENRICHED
data (here pi_dev = 0.35, standard practice since harmful content is rare),
then deployed on real traffic where prevalence is 1-10% and varies by surface
(platform, geography, time). Selecting at the development prevalence is a
point-mass criterion at the wrong operating condition.

Full envelope machinery applies (threshold adaptation at deployment), so this
is the nonlinear regime where integration strictly dominates point evaluation.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.expanduser("~/opera"), "code"))
from mimic_opera_experiment import (class_conditional_rates, envelope_profile,
                                    select_all, realized_risk)

BASE = os.path.expanduser("~/opera")
RES = os.path.join(BASE, "results")
C_RATIO = 0.3
PI_DEV = 0.35                     # enriched development prevalence
DEPLOY_PIS = [0.01, 0.02, 0.05, 0.10]
A, B = 0.005, 0.15                # deployment operating range (real-traffic
                                  # toxicity rates ~1-10%; dev enrichment 0.35
                                  # sits OUTSIDE it -- that is the point)


def sample_at_prevalence(pos_idx, neg_idx, n, pi, rng):
    n_pos = int(round(n * pi))
    idx = np.concatenate([rng.choice(pos_idx, n_pos, replace=False),
                          rng.choice(neg_idx, n - n_pos, replace=False)])
    rng.shuffle(idx)
    return idx


TOXIC_LEXICON = [
    "idiot", "stupid", "moron", "dumb", "fool", "loser", "pathetic", "trash",
    "garbage", "scum", "shut up", "hate you", "kill", "die", "ugly", "disgusting",
    "worthless", "ignorant", "liar", "coward", "hypocrite", "clown", "jerk",
    "racist", "bigot", "nazi", "terrorist", "animal", "vermin", "filth",
]


class LexiconScorer:
    """Blocklist-style scorer: count of lexicon hits (production baseline)."""

    def fit(self, texts, y=None):
        return self

    def decision_function(self, texts):
        t = pd.Series(texts).str.lower()
        return np.sum([t.str.count(w) for w in TOXIC_LEXICON], axis=0).astype(float)


def make_candidates(seed):
    """Heterogeneous families -> genuinely different ROC shapes."""
    return {
        "LR-word": LogisticRegression(C=1.0, max_iter=1000),
        "LR-word-bal": LogisticRegression(C=1.0, max_iter=1000,
                                          class_weight="balanced"),
        "LR-char": LogisticRegression(C=1.0, max_iter=1000),   # char-ngram features
        "MNB": MultinomialNB(),
        "CNB": ComplementNB(),
        "SVM-cal": CalibratedClassifierCV(LinearSVC(C=0.5), cv=3),
        "XGB": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                             tree_method="hist", random_state=seed,
                             n_jobs=-1, verbosity=0),
        "Lexicon": LexiconScorer(),
    }

CHAR_MODELS = {"LR-char"}
TEXT_MODELS = {"Lexicon"}


def scores_of(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    return m.decision_function(X)


def _fetch_civil(name, hf_file):
    path = os.path.join(BASE, "data", name)
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        import shutil
        p = hf_hub_download("google/civil_comments", hf_file, repo_type="dataset")
        shutil.copy(p, path)
    return pd.read_parquet(path)


def main(n_reps=30, n_dev=18000, n_dep=40000, seed0=0, tag=""):
    dev_pool = _fetch_civil("civil_valid.parquet",
                            "data/validation-00000-of-00001.parquet")
    dep_pool = _fetch_civil("civil_test.parquet",
                            "data/test-00000-of-00001.parquet")
    for d in (dev_pool, dep_pool):
        d["y"] = (d["toxicity"] >= 0.5).astype(int)

    pi_grid = 1 / (1 + np.exp(-np.linspace(np.log(A / (1 - A)),
                                           np.log(B / (1 - B)), 60)))
    eps = (B - A) / 4

    dev_pos = np.where(dev_pool.y.values == 1)[0]
    dev_neg = np.where(dev_pool.y.values == 0)[0]
    dep_pos = np.where(dep_pool.y.values == 1)[0]
    dep_neg = np.where(dep_pool.y.values == 0)[0]

    rows = []
    t0 = time.time()
    for rep in range(seed0, seed0 + n_reps):
        rng = np.random.RandomState(rep)
        dev_idx = sample_at_prevalence(dev_pos, dev_neg, n_dev, PI_DEV, rng)
        tr = dev_idx[: int(0.6 * n_dev)]
        va = dev_idx[int(0.6 * n_dev):]

        txt_tr = dev_pool.text.iloc[tr]
        txt_va = dev_pool.text.iloc[va]
        vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2),
                              sublinear_tf=True, min_df=2)
        Xtr = vec.fit_transform(txt_tr)
        Xva = vec.transform(txt_va)
        vec_ch = TfidfVectorizer(max_features=30000, analyzer="char_wb",
                                 ngram_range=(2, 4), sublinear_tf=True, min_df=2)
        Xtr_ch = vec_ch.fit_transform(txt_tr)
        Xva_ch = vec_ch.transform(txt_va)
        ytr, yva = dev_pool.y.values[tr], dev_pool.y.values[va]

        def feats(name, X_word, X_char, texts):
            if name in CHAR_MODELS:
                return X_char
            if name in TEXT_MODELS:
                return texts
            return X_word

        models = make_candidates(rep)
        names = list(models)
        profiles, val_rates, dep_scores = [], {}, {}
        for name, m in models.items():
            m.fit(feats(name, Xtr, Xtr_ch, txt_tr), ytr)
            s_va = scores_of(m, feats(name, Xva, Xva_ch, txt_va))
            taus, fpr, fnr = class_conditional_rates(s_va, yva)
            val_rates[name] = (taus, fpr, fnr)
            prof, _ = envelope_profile(fpr, fnr, C_RATIO, pi_grid)
            profiles.append(prof)

        sel = select_all(profiles, pi_grid, A, B, PI_DEV, eps)

        for pi_d in DEPLOY_PIS:
            dep_idx = sample_at_prevalence(dep_pos, dep_neg, n_dep, pi_d, rng)
            txt_dep = dep_pool.text.iloc[dep_idx]
            Xdep = vec.transform(txt_dep)
            Xdep_ch = vec_ch.transform(txt_dep)
            ydep = dep_pool.y.values[dep_idx]
            risks = {}
            for name in names:
                taus, fpr, fnr = val_rates[name]
                r = C_RATIO * (1 - pi_d) * fpr + (1 - C_RATIO) * pi_d * fnr
                tau_star = taus[int(np.argmin(r))]
                s_dep = scores_of(models[name], feats(name, Xdep, Xdep_ch, txt_dep))
                risks[name] = realized_risk(s_dep, ydep, tau_star, C_RATIO, pi_d)
            best = min(risks.values())
            for crit, k in sel.items():
                rows.append({"rep": rep, "pi_deploy": pi_d, "criterion": crit,
                             "selected": names[k], "risk": risks[names[k]],
                             "regret": risks[names[k]] - best})
        print(f"rep {rep+1-seed0}/{n_reps}  {time.time()-t0:.0f}s", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, f"llm_safety{tag}.csv"), index=False)
    piv = out.groupby(["pi_deploy", "criterion"])["regret"].mean().unstack()
    print((piv * 1000).round(3))


if __name__ == "__main__":
    main()
