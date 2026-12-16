"""Experiments fit by simulation-based inference.

The program is a normal mean with a normal prior, summarized by the sample
mean, which is sufficient; the exact posterior is normal with mean
``sum(y) / (n + 1)``. Each method must reach it from the experiment surface,
report its own diagnostics, refuse a missing summary, and be reused under
the point's hash.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from quivers.experiments import plan_experiment, run_experiment
from quivers.inference.simulation import SimulationRefusal
from quivers.qiec.serialization import JsonValue
from tests.experiments._support import items, obj, pin_of, store_of

Y = np.array([0.9, 1.4, 0.2, 1.1, 0.7, 1.9, 0.4, 1.2, 0.8, 1.6])
POSTERIOR_MEAN = float(Y.sum() / (len(Y) + 1))

_PROGRAM = """object Row : FinSet 10
object Out : Real 1

export program normal(y : Real[Fin Row]) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Normal(loc=mu, scale=1.0)
    report ybar = mean(y)
    return y

experiment simulated
    program normal
    data y <- "y.json" {pin}
    infer {infer}
    seed 5
"""


def _module(root: Path, infer: str) -> Path:
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    (root / "y.json").write_text(f"{Y.tolist()}\n")
    module = root / "model.qvr"
    module.write_text(_PROGRAM.format(pin=pin_of(root / "y.json"), infer=infer))
    return module


def _draws(record: JsonValue) -> np.ndarray:
    return np.asarray(items(record, "outputs", "draws", "mu"), dtype=float)


@pytest.mark.parametrize(
    ("infer", "scheme"),
    [
        ('abc(summary = "ybar", simulations = 50000, draws = 500)', "rejection"),
        ('abc_smc(summary = "ybar", particles = 1000, min_acceptance = 0.05)', "smc"),
    ],
)
def test_abc_methods_reach_the_conjugate_posterior(
    tmp_path: Path, infer: str, scheme: str
) -> None:
    module = _module(tmp_path, infer)
    store = store_of(tmp_path)
    plan = plan_experiment(module, "simulated")
    assert plan.kind == "fit"
    (run,) = run_experiment(plan, store=store)
    assert abs(_draws(run.record).mean() - POSTERIOR_MEAN) < 0.05
    diagnostics = obj(run.record, "outputs", "diagnostics")
    assert diagnostics["scheme"] == scheme
    assert diagnostics["summaries"] == ["ybar"]
    assert diagnostics["distance"] == "scaled"
    (again,) = run_experiment(plan_experiment(module, "simulated"), store=store)
    assert again.hit and again.record == run.record


def test_synthetic_likelihood_reaches_the_conjugate_posterior(tmp_path: Path) -> None:
    infer = (
        'synthetic_likelihood(summary = "ybar", simulations = 50, chains = 2, '
        "warmup = 300, draws = 600)"
    )
    (run,) = run_experiment(
        plan_experiment(_module(tmp_path, infer), "simulated"),
        store=store_of(tmp_path),
    )
    assert abs(_draws(run.record).mean() - POSTERIOR_MEAN) < 0.08


def test_a_missing_summary_is_refused(tmp_path: Path) -> None:
    plan = plan_experiment(_module(tmp_path, "abc"), "simulated")
    with pytest.raises(SimulationRefusal) as refused:
        run_experiment(plan, store=store_of(tmp_path))
    assert refused.value.code == "sbi-no-summary"


def test_a_summary_naming_no_report_is_refused(tmp_path: Path) -> None:
    plan = plan_experiment(_module(tmp_path, 'abc(summary = "mu")'), "simulated")
    with pytest.raises(SimulationRefusal) as refused:
        run_experiment(plan, store=store_of(tmp_path))
    assert refused.value.code == "sbi-unknown-summary"
