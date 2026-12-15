"""Experiments fit by the posterior mode, a Laplace approximation, or tempered SMC.

The regression fixture has a conjugate normal posterior: with prior
``a ~ N(0, s^2)`` and four observations ``y_i ~ N(a, 0.25)``, the posterior
of ``a`` is normal with precision ``1/s^2 + 16`` and mean ``16 ybar /
precision``, and the evidence is the density of ``y ~ N(0, 0.25 I + s^2
11')``. Each method's record is checked against those closed forms, stored
under the point's hash, and reused.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from quivers.experiments import ExperimentError, plan_experiment, run_experiment
from tests.experiments._support import items, obj, pin_of, store_of, write_program

Y = np.array([0.1, 0.2, 0.3, 0.4])
SCALE = 1.0


def _posterior() -> tuple[float, float]:
    precision = 1 / SCALE**2 + len(Y) / 0.25
    return float(Y.sum() / 0.25 / precision), 1 / precision


def _log_evidence() -> float:
    covariance = 0.25 * np.eye(len(Y)) + SCALE**2 * np.ones((len(Y), len(Y)))
    return float(stats.multivariate_normal(np.zeros(len(Y)), covariance).logpdf(Y))


def _experiment(root: Path, infer: str) -> Path:
    module = write_program(root)
    module.write_text(
        module.read_text()
        + "\nexperiment posterior\n    program regression\n"
        + '    data y <- "y.json" '
        + pin_of(root / "y.json")
        + "\n"
        + f"    fix scale = {SCALE}\n    infer {infer}\n    seed 5\n"
    )
    return module


def _number(value: object) -> float:
    assert isinstance(value, int | float)
    return float(value)


def test_map_reports_the_posterior_mode(tmp_path: Path) -> None:
    module = _experiment(tmp_path, "map(tolerance = 1e-9)")
    store = store_of(tmp_path)
    plan = plan_experiment(module, "posterior")
    assert plan.kind == "fit"
    (run,) = run_experiment(plan, store=store)
    mean, _ = _posterior()
    draws = items(run.record, "outputs", "draws", "a")
    assert len(draws) == 1 and len(items(draws, 0)) == 1
    assert _number(items(draws, 0)[0]) == pytest.approx(mean, abs=1e-6)
    diagnostics = obj(run.record, "outputs", "diagnostics")
    assert diagnostics["jacobian"] is False
    assert _number(diagnostics["gradient_max"]) <= 1e-9
    (again,) = run_experiment(plan_experiment(module, "posterior"), store=store)
    assert again.hit and again.record == run.record


def test_laplace_reports_the_exact_gaussian_and_evidence(tmp_path: Path) -> None:
    module = _experiment(tmp_path, "laplace(draws = 500, tolerance = 1e-9)")
    (run,) = run_experiment(
        plan_experiment(module, "posterior"), store=store_of(tmp_path)
    )
    mean, variance = _posterior()
    diagnostics = obj(run.record, "outputs", "diagnostics")
    # the posterior is Gaussian, so the expansion and its evidence are exact
    # up to the float32 data the fit reads
    assert _number(diagnostics["log_evidence"]) == pytest.approx(
        _log_evidence(), abs=1e-5
    )
    assert _number(items(diagnostics["covariance"], 0)[0]) == pytest.approx(
        variance, rel=1e-6
    )
    draws = np.array(items(run.record, "outputs", "draws", "a"), dtype=float)
    assert draws.shape == (1, 500)
    assert abs(draws.mean() - mean) < 5 * math.sqrt(variance / 500)


def test_smc_reports_particles_and_evidence(tmp_path: Path) -> None:
    module = _experiment(tmp_path, "smc(particles = 400, steps = 2, pilot = 10)")
    (run,) = run_experiment(
        plan_experiment(module, "posterior"), store=store_of(tmp_path)
    )
    mean, variance = _posterior()
    diagnostics = obj(run.record, "outputs", "diagnostics")
    assert diagnostics["num_particles"] == 400
    temperatures = items(diagnostics, "temperatures")
    assert temperatures[0] == 0 and temperatures[-1] == 1
    # 400 particles: the evidence estimate's spread is well under 0.1
    assert _number(diagnostics["log_evidence"]) == pytest.approx(
        _log_evidence(), abs=0.1
    )
    draws = np.array(items(run.record, "outputs", "draws", "a"), dtype=float)
    assert draws.shape == (1, 400)
    assert abs(draws.mean() - mean) < 6 * math.sqrt(variance / 400)


def test_options_enter_the_point_hash(tmp_path: Path) -> None:
    module = _experiment(tmp_path, "laplace(draws = 10)")
    first = plan_experiment(module, "posterior").points[0].hash
    module.write_text(module.read_text().replace("draws = 10", "draws = 11"))
    assert plan_experiment(module, "posterior").points[0].hash != first
    module.write_text(module.read_text().replace("laplace(draws = 11)", "laplace"))
    spelled = plan_experiment(module, "posterior").points[0].hash
    module.write_text(
        module.read_text().replace("infer laplace", "infer laplace(draws = 1000)")
    )
    # a default spelled out keeps the hash
    assert plan_experiment(module, "posterior").points[0].hash == spelled


@pytest.mark.parametrize(
    ("infer", "message"),
    [
        ("map(jacobian = 1)", "is a bool"),
        ("map(tolerance = 0)", "above 0"),
        ("smc(target_ess = 1.0)", r"is in \(0, 1\), not 1.0"),
        ("smc(particles = 1)", "at least 2"),
        ("laplace(jacobian = true)", "has no option 'jacobian'"),
    ],
)
def test_invalid_options_are_refused(tmp_path: Path, infer: str, message: str) -> None:
    module = _experiment(tmp_path, infer)
    with pytest.raises(ExperimentError, match=message) as caught:
        plan_experiment(module, "posterior")
    assert caught.value.code == "experiment-option"
    assert caught.value.line == 28
