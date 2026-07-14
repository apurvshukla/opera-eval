"""Adapters: build profiles from the outputs the ecosystem already emits.

Currently supported:
  * lm-evaluation-harness ``results.json`` files (one per model)
  * plain per-task score tables (dict or DataFrame-like)

Each adapter returns per-task scores; combine with ``TaskMixtureEvaluator``
to select under deployment task-mixture uncertainty.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional, Sequence

import numpy as np

from .core import Signature, pareto_frontier

__all__ = ["load_lm_eval_results", "TaskMixtureEvaluator"]

_PREFERRED_METRICS = ("acc_norm,none", "acc,none", "exact_match,none",
                      "acc_norm", "acc", "exact_match", "f1", "bleu")


def load_lm_eval_results(path: str,
                         metric: Optional[str] = None) -> Dict[str, float]:
    """Extract per-task scores from an lm-evaluation-harness results.json.

    Parameters
    ----------
    path : path to a harness ``results.json`` (v0.4+ format: top-level
        ``results`` mapping task -> {metric: value}).
    metric : metric key to extract; if None, the first available of
        ``acc_norm``, ``acc``, ``exact_match``, ``f1``, ``bleu``.

    Returns
    -------
    {task_name: score} for every task where the metric is present.
    """
    with open(os.path.expanduser(path)) as f:
        data = json.load(f)
    results = data.get("results", data)
    out: Dict[str, float] = {}
    for task, metrics in results.items():
        if not isinstance(metrics, dict):
            continue
        if metric is not None:
            if metric in metrics:
                out[task] = float(metrics[metric])
            continue
        for key in _PREFERRED_METRICS:
            if key in metrics and isinstance(metrics[key], (int, float)):
                out[task] = float(metrics[key])
                break
    if not out:
        raise ValueError(f"no usable metrics found in {path}")
    return out


class TaskMixtureEvaluator:
    """Deployment-aware selection over task mixtures (LLM setting).

    The headline average of a leaderboard or eval suite is a point-mass
    reading at one task mixture. This evaluator keeps the full per-task
    profile and selects for YOUR deployment mixture, with uncertainty.

    Example
    -------
    >>> ev = TaskMixtureEvaluator()
    >>> for name, path in results_files.items():
    ...     ev.add(name, load_lm_eval_results(path))
    >>> ev.select(deployment_mixture={"gsm8k": .5, "mmlu": .3, "ifeval": .2},
    ...           concentration=10)
    """

    def __init__(self, higher_is_better: bool = True, seed: int = 0):
        self.higher = higher_is_better
        self.names: list = []
        self.scores: list = []          # list of dicts
        self._rng = np.random.RandomState(seed)

    def add(self, name: str, task_scores: Dict[str, float]):
        self.names.append(name)
        self.scores.append(dict(task_scores))
        return self

    # ------------------------------------------------------------ internals

    def _matrix(self):
        tasks = sorted(set.intersection(*[set(s) for s in self.scores]))
        if not tasks:
            raise ValueError("candidates share no common tasks")
        S = np.array([[s[t] for t in tasks] for s in self.scores], float)
        L = (1.0 - S) if self.higher else S
        return tasks, L

    def _mixture_vec(self, tasks, mixture: Optional[Dict[str, float]]):
        if mixture is None:
            return np.full(len(tasks), 1.0 / len(tasks))
        w = np.array([float(mixture.get(t, 0.0)) for t in tasks])
        if w.sum() <= 0:
            raise ValueError("deployment mixture has no mass on shared "
                             f"tasks {tasks}")
        return w / w.sum()

    # -------------------------------------------------------------- results

    def select(self, deployment_mixture: Optional[Dict[str, float]] = None,
               concentration: float = 10.0, epsilon: float = 0.1,
               n_samples: int = 2000) -> Dict[str, object]:
        """Select for a deployment mixture under uncertainty.

        Returns the selections of: the uniform point mass (the leaderboard
        headline), the plug-in mixture, OPERA (Dirichlet-integrated around
        the mixture), and R-OPERA. Also reports the headline pick's regret
        at the stated mixture, in loss units.
        """
        tasks, L = self._matrix()
        w = self._mixture_vec(tasks, deployment_mixture)
        unif = np.full(len(tasks), 1.0 / len(tasks))
        mix = self._rng.dirichlet(concentration * w + 1e-9, size=n_samples)
        vals = L @ mix.T
        opera = vals.mean(axis=1)
        lip = (L.max(axis=1) - L.min(axis=1)) / 2
        picks = {
            "headline (uniform avg)": int(np.argmin(L @ unif)),
            "plug-in mixture": int(np.argmin(L @ w)),
            "opera": int(np.argmin(opera)),
            "ropera": int(np.argmin(opera + epsilon * lip)),
        }
        at_w = L @ w
        best = int(np.argmin(at_w))
        return {
            "tasks": tasks,
            "selections": {k: self.names[v] for k, v in picks.items()},
            "headline_regret_at_mixture":
                float(at_w[picks["headline (uniform avg)"]] - at_w[best]),
            "headline_is_deployment_best":
                picks["headline (uniform avg)"] == best,
        }

    def signatures(self, deployment_mixture=None, concentration=10.0,
                   n_samples: int = 2000) -> Sequence[Signature]:
        tasks, L = self._matrix()
        w = self._mixture_vec(tasks, deployment_mixture)
        mix = self._rng.dirichlet(concentration * w + 1e-9,
                                  size=n_samples)
        vals = L @ mix.T
        lips = (L.max(axis=1) - L.min(axis=1)) / 2
        return [Signature(float(v), float(l), n) for n, v, l in
                zip(self.names, vals.mean(axis=1), lips)]

    def frontier(self, **kw) -> Sequence[str]:
        return [self.names[i]
                for i in pareto_frontier(self.signatures(**kw))]
