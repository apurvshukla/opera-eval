"""opera-eval: deployment-aware evaluation by profiles, not points.

Every headline evaluation number -- a leaderboard average, cross-validated
cost at one prevalence, F1 on an enriched eval set -- is a point-mass
reading of a richer object: the risk profile r_s(omega), the system's best
achievable risk at every operating condition it may meet. This package
computes profiles from output you already have, summarizes each system as
a deployment signature (integrated risk, sensitivity), draws the
deployment frontier, and selects with full-profile readings (OPERA,
R-OPERA) that provably avoid the blind spots of point evaluation.

Quick start (binary classifier under prevalence shift)::

    from opera_eval import OperaEvaluator
    ev = OperaEvaluator(prevalence_range=(0.01, 0.25), cost_ratio=0.3)
    for name, scores in cv_scores.items():   # out-of-fold scores per model
        ev.add(name, scores, y)
    print(ev.summary())
    ev.plot_frontier()

Quick start (LLM selection from lm-evaluation-harness output)::

    from opera_eval import TaskMixtureEvaluator, load_lm_eval_results
    ev = TaskMixtureEvaluator()
    for name, path in results_json_paths.items():
        ev.add(name, load_lm_eval_results(path))
    ev.select(deployment_mixture={"gsm8k": .5, "mmlu": .5})
"""
from .core import (Signature, binary_profile, lipschitz, lou_grid,
                   lou_weights, mixture_profile, opera_score,
                   pareto_frontier, ropera_score, select, signature)
from .evaluator import OperaEvaluator
from .adapters import TaskMixtureEvaluator, load_lm_eval_results

__version__ = "0.1.0"
__all__ = [
    "OperaEvaluator", "TaskMixtureEvaluator", "load_lm_eval_results",
    "Signature", "binary_profile", "mixture_profile", "lou_grid",
    "lou_weights", "lipschitz", "signature", "opera_score",
    "ropera_score", "select", "pareto_frontier",
]
