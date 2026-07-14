import json
import numpy as np
import pytest

from opera_eval import (OperaEvaluator, TaskMixtureEvaluator,
                        binary_profile, lou_grid, load_lm_eval_results,
                        pareto_frontier, select, signature)


def _synthetic_scores(rng, n, pi, sharpness):
    """Beta-mixture scorer with controllable ROC shape."""
    n_pos = int(n * pi)
    y = np.r_[np.ones(n_pos), np.zeros(n - n_pos)]
    s = np.r_[rng.beta(sharpness, 1, n_pos), rng.beta(1, 1, n - n_pos)]
    return s, y


def test_binary_profile_shapes_and_bounds():
    rng = np.random.RandomState(0)
    s, y = _synthetic_scores(rng, 4000, 0.3, 3.0)
    grid = lou_grid(0.02, 0.4, 40)
    prof = binary_profile(s, y, grid, cost_ratio=0.3)
    assert prof.shape == grid.shape
    assert (prof >= 0).all()
    # envelope is bounded by the trivial classifiers
    trivial = np.minimum(0.3 * (1 - grid), 0.7 * grid)
    assert (prof <= trivial + 1e-9).all()


def test_profile_concavity_in_pi():
    rng = np.random.RandomState(1)
    s, y = _synthetic_scores(rng, 6000, 0.3, 3.0)
    grid = np.linspace(0.05, 0.4, 30)
    prof = binary_profile(s, y, grid, cost_ratio=0.5)
    # midpoint concavity check (envelope of affine functions is concave)
    mid = 0.5 * (prof[:-2] + prof[2:])
    assert (prof[1:-1] >= mid - 1e-6).all()


def test_selection_and_agreement_diagnostic():
    rng = np.random.RandomState(2)
    grid = lou_grid(0.02, 0.4, 40)
    profs = []
    for sharp in (2.0, 3.0, 5.0):
        s, y = _synthetic_scores(rng, 4000, 0.3, sharp)
        profs.append(binary_profile(s, y, grid, cost_ratio=0.3))
    sel = select(np.array(profs), grid)
    assert set(sel) == {"opera", "ropera", "minimax", "agreement"}
    assert 0 <= sel["opera"] < 3


def test_evaluator_end_to_end():
    rng = np.random.RandomState(3)
    ev = OperaEvaluator(prevalence_range=(0.02, 0.3), cost_ratio=0.3)
    for name, sharp in [("weak", 1.5), ("mid", 3.0), ("strong", 6.0)]:
        s, y = _synthetic_scores(rng, 4000, 0.25, sharp)
        ev.add(name, s, y)
    txt = ev.summary()
    assert "OPERA selection" in txt and "epsilon-diagnostic" in txt
    sigs = ev.signatures()
    assert len(sigs) == 3
    # the dominant model should be on the frontier
    assert "strong" in ev.frontier()
    # stronger scorer => lower integrated risk
    by_name = {s.name: s.integrated_risk for s in sigs}
    assert by_name["strong"] < by_name["weak"]


def test_frontier_matches_ropera_sweep():
    """Frontier-sweep proposition: R-OPERA selections over eps trace the
    lower-left hull... here the weaker Pareto version: every selection at
    any eps lies on the Pareto frontier."""
    rng = np.random.RandomState(4)
    grid = lou_grid(0.02, 0.4, 40)
    ev = OperaEvaluator(prevalence_range=(0.02, 0.4), cost_ratio=0.3)
    for name, sharp in [("a", 1.5), ("b", 2.5), ("c", 4.0), ("d", 8.0)]:
        s, y = _synthetic_scores(rng, 5000, 0.25, sharp)
        ev.add(name, s, y)
    sigs = ev.signatures()
    front = set(pareto_frontier(sigs))
    for eps in np.linspace(0, 1.0, 21):
        vals = [s.robust_value(eps) for s in sigs]
        assert int(np.argmin(vals)) in front


def test_lm_eval_adapter(tmp_path):
    results = {"results": {
        "gsm8k": {"exact_match,none": 0.61, "alias": "gsm8k"},
        "mmlu": {"acc,none": 0.72},
        "ifeval": {"acc_norm,none": 0.55},
    }}
    p = tmp_path / "results.json"
    p.write_text(json.dumps(results))
    scores = load_lm_eval_results(str(p))
    assert scores == {"gsm8k": 0.61, "mmlu": 0.72, "ifeval": 0.55}


def test_task_mixture_evaluator():
    ev = TaskMixtureEvaluator()
    ev.add("generalist", {"gsm8k": 0.60, "mmlu": 0.75, "ifeval": 0.65})
    ev.add("math-specialist", {"gsm8k": 0.80, "mmlu": 0.60, "ifeval": 0.55})
    out = ev.select(deployment_mixture={"gsm8k": 0.8, "mmlu": 0.2},
                    concentration=20)
    assert out["selections"]["plug-in mixture"] == "math-specialist"
    # headline (uniform) prefers the generalist -> positive regret
    assert out["selections"]["headline (uniform avg)"] == "generalist"
    assert out["headline_regret_at_mixture"] > 0
    assert not out["headline_is_deployment_best"]


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
