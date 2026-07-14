# opera-eval

**Deployment-aware evaluation by profiles, not points.**

Every headline evaluation number — a leaderboard average, cross-validated
cost at your training prevalence, F1 on an enriched eval set — scores your
system at *one operating condition*. Your deployment runs at another. On
public LLM leaderboards, the top-ranked model is the wrong choice for a
realistic deployment task mixture in roughly one case in six to one in
three — and the information needed to pick correctly was in the per-task
scores the average discards.

`opera-eval` keeps the whole object: the **risk profile** r_s(ω), your
system's best achievable risk at every operating condition it may meet.
From output you already have, it computes:

- **profiles** — from cross-validated scores (binary classifiers under
  prevalence/cost shift) or per-task scores (LLMs under task-mixture
  shift), no importance weighting, no retraining;
- **deployment signatures** Γ(s) = (integrated risk, sensitivity) — a
  two-number summary of deployment behavior;
- **the deployment frontier** — one plot; the Pareto-extreme points are
  exactly the models selected as robustness varies;
- **full-profile selections** (OPERA / R-OPERA) with an
  **agreement diagnostic** that tells you when the selection doesn't
  depend on any of this and a single number would have been safe.

## Install

```bash
pip install -e .          # from this directory; PyPI release pending
```

Only dependency: numpy (matplotlib optional, for plots).

## Binary classifier under prevalence shift

```python
from sklearn.model_selection import cross_val_predict
from opera_eval import OperaEvaluator

ev = OperaEvaluator(prevalence_range=(0.01, 0.25), cost_ratio=0.3)
for name, model in candidates.items():
    scores = cross_val_predict(model, X, y, cv=5,
                               method="predict_proba")[:, 1]
    ev.add(name, scores, y)

print(ev.summary())    # signatures, selections, agreement diagnostic
ev.plot_frontier()     # the deployment-frontier plot
ev.plot_profiles()     # crossing risk profiles
```

## LLM selection from lm-evaluation-harness output

```python
from opera_eval import TaskMixtureEvaluator, load_lm_eval_results

ev = TaskMixtureEvaluator()
for name, path in results_json_paths.items():   # harness results.json
    ev.add(name, load_lm_eval_results(path))

out = ev.select(
    deployment_mixture={"gsm8k": 0.5, "mmlu": 0.3, "ifeval": 0.2},
    concentration=10,        # how certain you are about the mixture
)
print(out["selections"])                    # headline vs profile-based
print(out["headline_regret_at_mixture"])    # what the average costs you
```

## Why trust this

Theory in the companion paper (*Decision Systems Should Be Evaluated by
Profiles, Not Points*): the profile is the **minimal sufficient
representation** of a decision system for deployment-aware evaluation;
**no evaluation that consults finitely many operating conditions can be
deployment-complete** (every fixed benchmark suite has provable blind
deployment regions); full-support integration is the unique escape, with
the default measure **forced by symmetry** rather than chosen; and when
your system cannot adapt at deployment, everything collapses to a point
evaluation — which the agreement diagnostic detects, so the package tells
you when you don't need it.

Validated on MIMIC-IV mortality prediction across ICU care units (−29%
selection regret at a real 4× prevalence shift), LMArena category ratings
(5× regret reduction over the overall-Elo pick), HELM Lite, and content
moderation under prevalence shift.

## API sketch

| you have | call | you get |
|---|---|---|
| CV scores + labels | `OperaEvaluator.add(name, scores, y)` | profile per model |
| harness results.json | `load_lm_eval_results(path)` | per-task scores |
| per-task scores | `TaskMixtureEvaluator.add(name, scores)` | mixture profile |
| profiles | `signature`, `pareto_frontier`, `select` | Γ(s), frontier, picks |

MIT license.
