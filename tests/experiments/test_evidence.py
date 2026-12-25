"""Evidence clauses and model comparison against closed forms.

The fixture is the conjugate regression of four observations,
``a ~ N(0, s^2)`` and ``y_i ~ N(a + shift, 0.25)``, whose evidence is the
density of ``y - shift ~ N(0, 0.25 I + s^2 11')``. The Laplace evidence is
exact for it; SMC and bridge sampling are checked within tolerances pinned
to their Monte Carlo error. Model comparison sweeps the prior scale, and
the random-effects comparison treats a shift sweep as the units; both are
checked against the closed-form evidence and an independent transcription
of the variational scheme of Stephan et al. (2009) and the omnibus risk of
Rigoux et al. (2014).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from scipy import special

from quivers.experiments import ExperimentError, plan_experiment, run_experiment
from quivers.experiments.comparison import (
    EvidenceComparison,
    _random_effects,
    compare_evidence,
    exceedance_probabilities,
)
from quivers.incremental.store import ArtifactStore
from quivers.qiec.serialization import JsonValue

Y = np.array([0.1, 0.2, 0.3, 0.4])

PROGRAM = """object Obs : FinSet 4

object Values : Real 1

export program regression(scale : Real, shift : Real) : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=scale)
    let m = a + shift
    observe y : Obs <- Normal(loc=m, scale=0.5)
    return a
"""


def _log_evidence(scale: float, shift: float = 0.0) -> float:
    covariance = 0.25 * np.eye(len(Y)) + scale**2 * np.ones((len(Y), len(Y)))
    residual = Y - shift
    _, log_det = np.linalg.slogdet(2 * np.pi * covariance)
    return float(-0.5 * (log_det + residual @ np.linalg.solve(covariance, residual)))


def _module(root: Path, clauses: str) -> Path:
    (root / ".qvr").mkdir(parents=True, exist_ok=True)
    (root / "y.json").write_text(str(Y.tolist()))
    module = root / "model.qvr"
    module.write_text(
        PROGRAM
        + "\nexperiment compared\n    program regression\n"
        + '    data y <- "y.json"\n    seed 5\n'
        + clauses
    )
    return module


def _evidence(run_record: JsonValue, estimator: str) -> dict[str, JsonValue]:
    assert isinstance(run_record, dict)
    outputs = run_record["outputs"]
    assert isinstance(outputs, dict)
    evidence = outputs["evidence"]
    assert isinstance(evidence, dict)
    entry = evidence[estimator]
    assert isinstance(entry, dict)
    return entry


def _number(value: JsonValue) -> float:
    assert isinstance(value, int | float)
    return float(value)


def test_laplace_evidence_is_exact_for_a_gaussian_posterior(tmp_path: Path) -> None:
    module = _module(
        tmp_path,
        "    fix scale = 1.0\n    fix shift = 0.0\n"
        "    infer map(tolerance = 1e-9, jacobian = true)\n"
        "    evidence laplace(tolerance = 1e-10)\n",
    )
    store = ArtifactStore.for_project(module)
    (run,) = run_experiment(plan_experiment(module), store=store)
    entry = _evidence(run.record, "laplace")
    # float32 data bound the agreement
    assert _number(entry["log_evidence"]) == pytest.approx(_log_evidence(1.0), abs=1e-5)
    diagnostics = entry["diagnostics"]
    assert isinstance(diagnostics, dict)
    assert diagnostics["reused_fit"] is False and diagnostics["dimension"] == 1
    (again,) = run_experiment(plan_experiment(module), store=store)
    assert again.hit and again.record == run.record


def test_laplace_evidence_reuses_a_laplace_fit(tmp_path: Path) -> None:
    module = _module(
        tmp_path,
        "    fix scale = 2.0\n    fix shift = 0.0\n"
        "    infer laplace(draws = 10, tolerance = 1e-10)\n"
        "    evidence laplace\n",
    )
    (run,) = run_experiment(
        plan_experiment(module), store=ArtifactStore.for_project(module)
    )
    entry = _evidence(run.record, "laplace")
    diagnostics = entry["diagnostics"]
    assert isinstance(diagnostics, dict) and diagnostics["reused_fit"] is True
    assert _number(entry["log_evidence"]) == pytest.approx(_log_evidence(2.0), abs=1e-5)


def test_smc_evidence_matches_the_closed_form(tmp_path: Path) -> None:
    module = _module(
        tmp_path,
        "    fix scale = 1.0\n    fix shift = 0.0\n"
        "    infer laplace(draws = 10)\n"
        "    evidence smc(particles = 400, steps = 2, pilot = 10, runs = 3)\n",
    )
    (run,) = run_experiment(
        plan_experiment(module), store=ArtifactStore.for_project(module)
    )
    entry = _evidence(run.record, "smc")
    # three runs of 400 particles: the spread of the log mean is near 0.03
    assert _number(entry["log_evidence"]) == pytest.approx(_log_evidence(1.0), abs=0.1)
    error = _number(entry["error"])
    assert 0.0 < error < 0.1


def test_bridge_evidence_matches_the_closed_form(tmp_path: Path) -> None:
    module = _module(
        tmp_path,
        "    fix scale = 1.0\n    fix shift = 0.0\n"
        "    infer nuts(warmup = 300, draws = 1000, chains = 2)\n"
        "    evidence bridge(repetitions = 3)\n",
    )
    (run,) = run_experiment(
        plan_experiment(module), store=ArtifactStore.for_project(module)
    )
    entry = _evidence(run.record, "bridge")
    # 2000 draws of a one-dimensional Gaussian posterior with a normal
    # proposal: the estimate's standard error is near 0.005
    assert _number(entry["log_evidence"]) == pytest.approx(_log_evidence(1.0), abs=0.03)
    assert _number(entry["error"]) < 0.03


def test_bridge_evidence_refuses_a_fit_without_chains(tmp_path: Path) -> None:
    module = _module(
        tmp_path,
        "    fix scale = 1.0\n    fix shift = 0.0\n"
        "    infer laplace(draws = 10)\n    evidence bridge\n",
    )
    with pytest.raises(ExperimentError, match="posterior MCMC draws") as caught:
        run_experiment(plan_experiment(module), store=ArtifactStore.for_project(module))
    assert caught.value.code == "experiment-evidence"


def test_evidence_options_enter_the_point_hash(tmp_path: Path) -> None:
    module = _module(
        tmp_path,
        "    fix scale = 1.0\n    fix shift = 0.0\n    infer laplace(draws = 10)\n",
    )
    bare = plan_experiment(module).points[0].hash
    text = module.read_text()
    module.write_text(text + "    evidence smc\n")
    default = plan_experiment(module).points[0].hash
    module.write_text(text + "    evidence smc(particles = 1024)\n")
    assert plan_experiment(module).points[0].hash == default
    module.write_text(text + "    evidence smc(particles = 512)\n")
    assert plan_experiment(module).points[0].hash not in (default, bare)
    assert default != bare


def test_fixed_effects_comparison_matches_the_closed_form(tmp_path: Path) -> None:
    module = _module(
        tmp_path,
        "    fix shift = 0.0\n"
        "    infer map(tolerance = 1e-9, jacobian = true)\n"
        "    sweep scale in [0.25, 1.0, 4.0]\n"
        "    evidence laplace(tolerance = 1e-10) [compare = scale, prior = [1, 2, 1]]\n",
    )
    plan = plan_experiment(module)
    runs = run_experiment(plan, store=ArtifactStore.for_project(module))
    (comparison,) = compare_evidence(plan, runs)
    exact = np.array([_log_evidence(s) for s in (0.25, 1.0, 4.0)])
    prior = np.array([0.25, 0.5, 0.25])
    posterior = prior * np.exp(exact - exact.max())
    posterior /= posterior.sum()
    assert comparison.models == ("0.25", "1.0", "4.0")
    assert comparison.random_effects is None
    assert comparison.log_bayes_factors == pytest.approx(
        (exact - exact[0]).tolist(), abs=1e-5
    )
    assert comparison.posterior == pytest.approx(posterior.tolist(), abs=1e-5)
    assert comparison.points == (tuple(point.hash for point in plan.points),)
    assert compare_evidence(plan, runs)[0].hash == comparison.hash


def test_random_effects_comparison_over_units(tmp_path: Path) -> None:
    shifts = (0.0, -1.5, 0.5, 2.0)
    module = _module(
        tmp_path,
        "    infer map(tolerance = 1e-9, jacobian = true)\n"
        "    sweep scale in [0.25, 3.0]\n"
        "    sweep shift in [0.0, -1.5, 0.5, 2.0]\n"
        "    evidence laplace(tolerance = 1e-10) [compare = scale, units = shift]\n",
    )
    plan = plan_experiment(module)
    runs = run_experiment(plan, store=ArtifactStore.for_project(module))
    (comparison,) = compare_evidence(plan, runs)
    exact = np.array([[_log_evidence(s, d) for s in (0.25, 3.0)] for d in shifts])
    assert np.array(comparison.log_evidence) == pytest.approx(exact, abs=1e-5)
    assert comparison.group_log_evidence == pytest.approx(
        exact.sum(axis=0).tolist(), abs=1e-4
    )
    effects = comparison.random_effects
    assert effects is not None
    reference = _reference_bms(np.array(comparison.log_evidence), np.ones(2))
    assert effects.alpha == pytest.approx(reference["alpha"], rel=1e-9)
    assert effects.free_energy == pytest.approx(reference["F1"], rel=1e-9)
    assert effects.null_free_energy == pytest.approx(reference["F0"], rel=1e-9)
    assert effects.omnibus_risk == pytest.approx(reference["bor"], rel=1e-8)
    xp = 1 - special.betainc(effects.alpha[0], effects.alpha[1], 0.5)
    assert effects.exceedance == pytest.approx([xp, 1 - xp], abs=1e-10)


def _reference_bms(
    lme: np.ndarray, alpha0: np.ndarray
) -> dict[str, np.ndarray | float]:
    """Random-effects BMS as SPM's spm_BMS computes it, written out in NumPy.

    Parameters
    ----------
    lme : numpy.ndarray
        Log model evidence, subjects by models.
    alpha0 : numpy.ndarray
        Prior Dirichlet counts.

    Returns
    -------
    dict[str, numpy.ndarray | float]
        ``alpha``, the free energies ``F1`` and ``F0``, and ``bor``.
    """
    alpha = alpha0.copy()
    for _ in range(100_000):
        prev = alpha.copy()
        log_u = lme + special.digamma(alpha) - special.digamma(alpha.sum())
        log_u -= log_u.max(axis=1, keepdims=True)
        g = np.exp(log_u)
        g /= g.sum(axis=1, keepdims=True)
        alpha = alpha0 + g.sum(axis=0)
        if np.abs(alpha - prev).max() < 1e-13:
            break
    elogr = special.digamma(alpha) - special.digamma(alpha.sum())
    log_u = lme + elogr
    log_u -= log_u.max(axis=1, keepdims=True)
    g = np.exp(log_u)
    g /= g.sum(axis=1, keepdims=True)
    sqm = -np.sum(g * np.log(g + 1e-300))
    elj = (
        special.gammaln(alpha0.sum())
        - special.gammaln(alpha0).sum()
        + np.sum((alpha0 - 1) * elogr)
    )
    elj += np.sum(g * (elogr + lme))
    sqf = (
        special.gammaln(alpha).sum()
        - special.gammaln(alpha.sum())
        - np.sum((alpha - 1) * elogr)
    )
    f1 = float(elj + sqf + sqm)
    n, k = lme.shape
    f0 = 0.0
    for i in range(n):
        tmp = lme[i] - lme[i].max()
        gi = np.exp(tmp) / np.exp(tmp).sum()
        f0 += float(np.sum(gi * (lme[i] - math.log(k) - np.log(gi + 1e-300))))
    return {"alpha": alpha, "F1": f1, "F0": f0, "bor": 1 / (1 + math.exp(f1 - f0))}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_effects_match_the_reference_scheme(seed: int) -> None:
    rng = np.random.default_rng(seed)
    lme = rng.normal(0.0, 3.0, (12, 4))
    lme[:, 1] += 2.0
    alpha0 = np.array([1.0, 1.0, 0.5, 2.0])
    effects = _random_effects(torch.tensor(lme), torch.tensor(alpha0))
    reference = _reference_bms(lme, alpha0)
    assert effects.alpha == pytest.approx(
        cast(np.ndarray, reference["alpha"]), rel=1e-9
    )
    assert effects.free_energy == pytest.approx(reference["F1"], rel=1e-9)
    assert effects.null_free_energy == pytest.approx(reference["F0"], rel=1e-9)
    assert effects.omnibus_risk == pytest.approx(reference["bor"], rel=1e-7, abs=1e-15)
    draws = np.random.default_rng(seed + 10).dirichlet(effects.alpha, 2_000_000)
    frequency = np.bincount(draws.argmax(axis=1), minlength=4) / len(draws)
    # two million draws: each frequency's standard error is below 4e-4
    assert effects.exceedance == pytest.approx(frequency.tolist(), abs=2e-3)
    assert sum(effects.exceedance) == pytest.approx(1.0, abs=1e-9)
    bor = effects.omnibus_risk
    assert effects.protected_exceedance == pytest.approx(
        [(1 - bor) * x + bor / 4 for x in effects.exceedance], abs=1e-12
    )


@pytest.mark.parametrize(
    "alpha", [(3.0, 5.0), (1.0, 1.0), (0.3, 0.7), (12.5, 9.25), (40.0, 41.0)]
)
def test_two_model_exceedance_is_a_beta_tail(alpha: tuple[float, float]) -> None:
    result = exceedance_probabilities(torch.tensor(alpha, dtype=torch.float64))
    xp = 1 - special.betainc(alpha[0], alpha[1], 0.5)
    assert result.tolist() == pytest.approx([xp, 1 - xp], abs=1e-7)


@pytest.mark.parametrize(
    ("clauses", "code", "message"),
    [
        (
            "    fix scale = 1.0\n    fix shift = 0.0\n    infer sample\n"
            "    evidence laplace\n",
            "experiment-evidence",
            "does not fit one",
        ),
        (
            "    fix scale = 1.0\n    fix shift = 0.0\n    infer laplace\n"
            "    evidence harmonic\n",
            "experiment-evidence",
            "no evidence estimator",
        ),
        (
            "    fix scale = 1.0\n    fix shift = 0.0\n    infer laplace\n"
            "    evidence laplace\n    evidence laplace(iterations = 5)\n",
            "experiment-evidence",
            "given twice",
        ),
        (
            "    fix shift = 0.0\n    infer laplace\n    sweep scale in [1.0, 2.0]\n"
            "    evidence laplace [compare = arm]\n",
            "experiment-evidence",
            "names a sweep",
        ),
        (
            "    fix shift = 0.0\n    infer laplace\n    sweep scale in [1.0, 2.0]\n"
            "    evidence laplace [units = scale]\n",
            "experiment-evidence",
            "name them with compare",
        ),
        (
            "    fix shift = 0.0\n    infer laplace\n    sweep scale in [1.0, 2.0]\n"
            "    evidence laplace [compare = scale, units = scale]\n",
            "experiment-evidence",
            "different sweeps",
        ),
        (
            "    fix shift = 0.0\n    infer laplace\n    sweep scale in [1.0, 2.0]\n"
            "    evidence laplace [compare = scale, prior = [1, 2, 3]]\n",
            "experiment-evidence",
            "list of 2 positive numbers",
        ),
        (
            "    fix shift = 0.0\n    infer laplace\n    sweep scale in [1.0, 2.0]\n"
            "    evidence laplace [compare = scale, prior = [1, 0]]\n",
            "experiment-evidence",
            "positive numbers",
        ),
        (
            "    fix shift = 0.0\n    infer laplace\n    sweep scale in [1.0, 2.0]\n"
            "    evidence laplace [compare = scale, weight = 2]\n",
            "experiment-evidence",
            "takes compare, units, and prior",
        ),
        (
            "    fix scale = 1.0\n    fix shift = 0.0\n    infer laplace\n"
            "    evidence smc(target_ess = 1.0)\n",
            "experiment-option",
            "target_ess",
        ),
        (
            "    fix scale = 1.0\n    fix shift = 0.0\n    infer laplace\n"
            '    evidence bridge(method = "warp2")\n',
            "experiment-option",
            "method",
        ),
    ],
)
def test_invalid_evidence_clauses_are_refused(
    tmp_path: Path, clauses: str, code: str, message: str
) -> None:
    module = _module(tmp_path, clauses)
    with pytest.raises(ExperimentError, match=message) as caught:
        plan_experiment(module)
    assert caught.value.code == code
    assert caught.value.line is not None and caught.value.line > 0


def test_a_comparison_reads_every_point(tmp_path: Path) -> None:
    module = _module(
        tmp_path,
        "    fix shift = 0.0\n    infer map(jacobian = true)\n"
        "    sweep scale in [0.5, 1.0]\n    evidence laplace [compare = scale]\n",
    )
    plan = plan_experiment(module)
    runs = run_experiment(plan, store=ArtifactStore.for_project(module))
    with pytest.raises(ExperimentError, match="one run of each") as caught:
        compare_evidence(plan, runs[:1])
    assert caught.value.code == "experiment-evidence"
    (comparison,) = compare_evidence(plan, runs)
    assert isinstance(comparison, EvidenceComparison)
    assert comparison.to_json()["models"] == [0.5, 1.0]
