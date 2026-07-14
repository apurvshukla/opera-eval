"""OperaEvaluator: sklearn-style deployment-aware model selection."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .core import (Signature, binary_profile, lou_grid, lou_weights,
                   opera_score, pareto_frontier, ropera_score, select,
                   signature)

__all__ = ["OperaEvaluator"]


class OperaEvaluator:
    """Deployment-aware evaluation of binary decision systems.

    Drop-in companion to standard cross-validation: feed it each
    candidate's out-of-fold scores and labels; get profiles, deployment
    signatures, the deployment frontier, and full-profile selections.

    Example
    -------
    >>> ev = OperaEvaluator(prevalence_range=(0.01, 0.25), cost_ratio=0.3)
    >>> for name, model in candidates.items():
    ...     s = cross_val_predict(model, X, y, method="predict_proba")[:, 1]
    ...     ev.add(name, s, y)
    >>> ev.summary()          # signatures + selections per reading
    >>> ev.plot_frontier()    # the deployment-frontier plot
    """

    def __init__(self, prevalence_range=(0.01, 0.5), cost_ratio: float = 0.5,
                 grid_size: int = 60, epsilon: Optional[float] = None):
        a, b = prevalence_range
        if not (0 < a < b < 1):
            raise ValueError("prevalence_range must satisfy 0 < a < b < 1")
        self.grid = lou_grid(a, b, grid_size)
        self.weights = lou_weights(self.grid)
        self.cost_ratio = cost_ratio
        self.epsilon = (b - a) / 4 if epsilon is None else epsilon
        self.names: list = []
        self.profiles: list = []

    # ------------------------------------------------------------- build

    def add(self, name: str, scores: np.ndarray, y_true: np.ndarray):
        """Add a candidate from its (cross-validated) scores and labels."""
        prof = binary_profile(scores, y_true, self.grid, self.cost_ratio)
        self.names.append(name)
        self.profiles.append(prof)
        return self

    def add_profile(self, name: str, profile: np.ndarray):
        """Add a candidate from a precomputed profile on this grid."""
        profile = np.asarray(profile, float)
        if profile.shape != self.grid.shape:
            raise ValueError("profile length must match the grid")
        self.names.append(name)
        self.profiles.append(profile)
        return self

    # ----------------------------------------------------------- results

    def signatures(self) -> Sequence[Signature]:
        return [signature(p, self.grid, self.weights, n)
                for n, p in zip(self.names, self.profiles)]

    def scores(self) -> Dict[str, Dict[str, float]]:
        P = np.asarray(self.profiles)
        op = opera_score(P, self.grid, self.weights)
        rop = ropera_score(P, self.grid, self.epsilon, self.weights)
        return {n: {"opera": float(o), "ropera": float(r),
                    "point_mass_at": None}
                for n, o, r in zip(self.names, op, rop)}

    def selection(self) -> Dict[str, str]:
        sel = select(np.asarray(self.profiles), self.grid, self.epsilon,
                     self.weights)
        out = {k: self.names[v] for k, v in sel.items()
               if isinstance(v, (int, np.integer))}
        out["agreement"] = sel["agreement"]
        return out

    def frontier(self) -> Sequence[str]:
        """Names on the deployment frontier (R-OPERA selection path)."""
        return [self.names[i] for i in pareto_frontier(self.signatures())]

    def summary(self) -> str:
        sigs = self.signatures()
        sel = self.selection()
        front = set(self.frontier())
        lines = [f"{'candidate':<24} {'integrated':>11} {'sensitivity':>12} "
                 f"{'frontier':>9}"]
        for s in sorted(sigs, key=lambda s: s.integrated_risk):
            lines.append(f"{s.name:<24} {s.integrated_risk:>11.5f} "
                         f"{s.sensitivity:>12.4f} "
                         f"{'*' if s.name in front else '':>9}")
        lines.append("")
        lines.append(f"OPERA selection:   {sel['opera']}")
        lines.append(f"R-OPERA selection: {sel['ropera']} "
                     f"(epsilon={self.epsilon:.3g})")
        lines.append(f"minimax selection: {sel['minimax']}")
        lines.append("epsilon-diagnostic: selections "
                     + ("AGREE -- reading-insensitive; point evaluation "
                        "would also be safe"
                        if sel["agreement"] else
                        "DISAGREE -- selection depends on deployment "
                        "uncertainty; do not trust a single number"))
        return "\n".join(lines)

    # -------------------------------------------------------------- plot

    def plot_profiles(self, ax=None):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        for n, p in zip(self.names, self.profiles):
            ax.plot(self.grid, p, label=n, lw=1.4)
        ax.set_xscale("log")
        ax.set_xlabel(r"deployment prevalence $\pi$")
        ax.set_ylabel(r"envelope risk $r_s(\pi)$")
        ax.legend(fontsize=8, frameon=False)
        return ax

    def plot_frontier(self, ax=None, annotate: bool = True):
        """The deployment-frontier plot: candidates in signature space."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 4))
        sigs = self.signatures()
        xs = [s.integrated_risk for s in sigs]
        ys = [s.sensitivity for s in sigs]
        front_idx = pareto_frontier(sigs)
        ax.scatter(xs, ys, s=30, zorder=3)
        fx = sorted([(xs[i], ys[i]) for i in front_idx])
        if len(fx) > 1:
            ax.plot(*zip(*fx), "-", lw=1.2, zorder=2,
                    label="deployment frontier")
            ax.legend(fontsize=8, frameon=False)
        if annotate:
            for s, x, y in zip(sigs, xs, ys):
                ax.annotate(s.name, (x, y), textcoords="offset points",
                            xytext=(4, 3), fontsize=7)
        ax.set_xlabel(r"integrated risk $\Phi_0(s)$")
        ax.set_ylabel(r"sensitivity $\mathrm{Lip}(r_s)$")
        return ax
