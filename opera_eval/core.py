"""opera-eval core: risk profiles, deployment signatures, and readings.

The central object is the *risk profile* r_s(omega): a decision system's
best achievable risk at every operating condition it may meet. This module
computes profiles from standard evaluation output, summarizes them as
deployment signatures (integrated risk, sensitivity), and selects among
candidates with full-profile readings (OPERA / R-OPERA) instead of
point-mass criteria.

Reference: "Decision Systems Should Be Evaluated by Profiles, Not Points:
A Theory of Deployment-Aware Evaluation."
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

__all__ = [
    "binary_profile", "mixture_profile", "lou_grid", "lou_weights",
    "lipschitz", "Signature", "signature", "opera_score", "ropera_score",
    "select", "pareto_frontier",
]


# --------------------------------------------------------------------- grids

def lou_grid(a: float = 0.01, b: float = 0.5, n: int = 60) -> np.ndarray:
    """Log-odds-spaced prevalence grid on [a, b].

    Matches the log-odds-uniform (Jeffreys) measure, the unique
    logit-translation-invariant measure on a prevalence interval.
    """
    lo, hi = np.log(a / (1 - a)), np.log(b / (1 - b))
    return 1.0 / (1.0 + np.exp(-np.linspace(lo, hi, n)))


def lou_weights(pi_grid: np.ndarray) -> np.ndarray:
    """Quadrature weights of the log-odds-uniform measure on a grid."""
    w = 1.0 / (pi_grid * (1.0 - pi_grid))
    return w / w.sum()


# ------------------------------------------------------------------ profiles

def binary_profile(scores: np.ndarray, y_true: np.ndarray,
                   pi_grid: Optional[np.ndarray] = None,
                   cost_ratio: float = 0.5,
                   max_thresholds: int = 512) -> np.ndarray:
    """Envelope risk profile of a scorer over deployment prevalence.

    r_s(pi) = min_tau [ c(1-pi) FPR(tau) + (1-c) pi FNR(tau) ]

    computed from class-conditional rates, so no importance weighting is
    needed and sample complexity does not depend on the deployment/eval
    prevalence ratio.

    Parameters
    ----------
    scores : (n,) real-valued scores (higher = more positive).
    y_true : (n,) binary labels.
    pi_grid : deployment prevalence grid; defaults to ``lou_grid()``.
    cost_ratio : c = C_FP / (C_FP + C_FN).

    Returns
    -------
    (len(pi_grid),) envelope risk profile.
    """
    scores = np.asarray(scores, float)
    y_true = np.asarray(y_true, int)
    if pi_grid is None:
        pi_grid = lou_grid()
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("both classes required to compute a profile")
    taus = np.unique(np.quantile(scores, np.linspace(0, 1,
                                                     max_thresholds)))
    taus = np.concatenate([[-np.inf], taus, [np.inf]])
    fpr = (neg[None, :] >= taus[:, None]).mean(axis=1)
    fnr = (pos[None, :] < taus[:, None]).mean(axis=1)
    c = cost_ratio
    risk = (c * (1 - pi_grid)[None, :] * fpr[:, None]
            + (1 - c) * pi_grid[None, :] * fnr[:, None])
    return risk.min(axis=0)


def mixture_profile(task_scores: np.ndarray,
                    mixtures: np.ndarray,
                    higher_is_better: bool = True) -> np.ndarray:
    """Profile of a system over task/scenario mixtures.

    task_scores : (T,) per-task scores. mixtures : (M, T) mixture weights.
    Returns (M,) risk values (1 - score convention when
    higher_is_better).
    """
    task_scores = np.asarray(task_scores, float)
    vals = np.asarray(mixtures, float) @ task_scores
    return (1.0 - vals) if higher_is_better else vals


# ------------------------------------------------ signatures and frontiers

def lipschitz(profile: np.ndarray, grid: np.ndarray) -> float:
    """Empirical Lipschitz constant of a profile (sensitivity)."""
    profile, grid = np.asarray(profile, float), np.asarray(grid, float)
    d = np.abs(profile[:, None] - profile[None, :])
    g = np.abs(grid[:, None] - grid[None, :])
    np.fill_diagonal(g, np.inf)
    return float((d / g).max())


@dataclass
class Signature:
    """Deployment signature Gamma(s) = (integrated risk, sensitivity)."""
    integrated_risk: float
    sensitivity: float
    name: Optional[str] = None

    def robust_value(self, epsilon: float) -> float:
        """First-order robust value Phi_eps = Phi_0 + eps * Lip."""
        return self.integrated_risk + epsilon * self.sensitivity


def signature(profile: np.ndarray, grid: np.ndarray,
              weights: Optional[np.ndarray] = None,
              name: Optional[str] = None) -> Signature:
    """Compute a system's deployment signature from its profile."""
    profile = np.asarray(profile, float)
    w = lou_weights(np.asarray(grid)) if weights is None else \
        np.asarray(weights, float) / np.sum(weights)
    return Signature(float(profile @ w), lipschitz(profile, grid), name)


def pareto_frontier(signatures: Sequence[Signature]) -> list:
    """Indices of the lower-left Pareto frontier in signature space.

    These are exactly the systems selected by R-OPERA as the robustness
    radius sweeps [0, inf) (frontier-sweep proposition).
    """
    pts = [(s.integrated_risk, s.sensitivity, i)
           for i, s in enumerate(signatures)]
    pts.sort()
    frontier, best = [], np.inf
    for x, ysens, i in pts:
        if ysens < best:
            frontier.append(i)
            best = ysens
    return frontier


# ------------------------------------------------------------------ readings

def opera_score(profiles: np.ndarray, grid: np.ndarray,
                weights: Optional[np.ndarray] = None) -> np.ndarray:
    """OPERA: integrate each profile against a full-support measure."""
    P = np.asarray(profiles, float)
    w = lou_weights(np.asarray(grid)) if weights is None else \
        np.asarray(weights, float) / np.sum(weights)
    return P @ w


def ropera_score(profiles: np.ndarray, grid: np.ndarray,
                 epsilon: float,
                 weights: Optional[np.ndarray] = None) -> np.ndarray:
    """R-OPERA: OPERA plus epsilon times the Lipschitz sensitivity."""
    base = opera_score(profiles, grid, weights)
    lips = np.array([lipschitz(p, grid) for p in np.asarray(profiles)])
    return base + epsilon * lips


def select(profiles: np.ndarray, grid: np.ndarray,
           epsilon: Optional[float] = None,
           weights: Optional[np.ndarray] = None) -> Dict[str, int]:
    """Select among candidates with the standard readings.

    Returns {"opera": idx, "ropera": idx, "minimax": idx,
    "agreement": bool}. ``agreement`` is the epsilon-diagnostic: when the
    OPERA and near-minimax selections coincide, the selection does not
    depend on the reading and point evaluation would also have been safe.
    """
    P = np.asarray(profiles, float)
    grid = np.asarray(grid, float)
    if epsilon is None:
        epsilon = (grid.max() - grid.min()) / 4
    op = int(np.argmin(opera_score(P, grid, weights)))
    rop = int(np.argmin(ropera_score(P, grid, epsilon, weights)))
    mm = int(np.argmin(P.max(axis=1)))
    return {"opera": op, "ropera": rop, "minimax": mm,
            "agreement": op == mm}
