"""Simulation-based inference against conjugate posteriors and exact likelihoods.

The fixture is a normal mean with a normal prior, ``mu ~ N(0, 1)`` and ten
observations ``y_i ~ N(mu, 1)``, summarized by their mean, which is
sufficient: the exact posterior is normal with mean ``10 ybar / 11`` and
variance ``1 / 11``, and the summary is exactly Gaussian, ``ybar ~ N(mu,
1/10)``, so the synthetic likelihood's target is the exact likelihood of the
summary. Every check runs at a fixed seed, so its tolerance is pinned.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from didactic.api import ValidationError
from scipy import stats
from scipy.spatial.distance import mahalanobis

from quivers.inference import MCMC, NUTSKernel
from quivers.inference.modes import observed_tensors
from quivers.inference.simulation import (
    ABCDraws,
    ABCRejection,
    ABCSMC,
    SimulationRefusal,
    Simulator,
    SyntheticLikelihood,
    distances,
    parse_summaries,
    synthetic_log_likelihood,
)
from quivers.modeling import MCMCMethod, Model


@pytest.fixture(autouse=True)
def _float64():
    """Build every literal tensor in float64, matching the references' inputs."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


_NORMAL = """object Row : FinSet _
object Out : Real 1
program normal(y : Real[Fin Row]) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Normal(loc=mu, scale=1.0)
    report ybar = mean(y)
    report constant = 1.0
    return y
export normal
"""

_Y = torch.tensor(
    [0.9, 1.4, 0.2, 1.1, 0.7, 1.9, 0.4, 1.2, 0.8, 1.6], dtype=torch.float64
)
_N = len(_Y)
_POSTERIOR_MEAN = float(_Y.sum()) / (_N + 1)
_POSTERIOR_VARIANCE = 1.0 / (_N + 1)


def _bound():
    bound = Model(_NORMAL).bind({"y": _Y})
    return (
        bound.require_tensor_program(),
        bound.input,
        observed_tensors(bound.tensor_data()),
    )


def _mu(draws: ABCDraws) -> np.ndarray:
    return draws.samples["mu"].reshape(-1).numpy()


def test_rejection_abc_recovers_the_conjugate_posterior() -> None:
    result = ABCRejection(
        summaries=("ybar",), simulations=200_000, draws=1000, batch=50_000, seed=3
    ).run(*_bound())
    mu = _mu(result)
    assert result.simulations == 200_000
    assert result.epsilon < 0.02
    # The tolerance is a few hundredths on a summary whose posterior sd is
    # 0.3, so the ABC posterior is the exact one up to Monte Carlo error.
    assert abs(mu.mean() - _POSTERIOR_MEAN) < 4 * math.sqrt(_POSTERIOR_VARIANCE / 1000)
    assert mu.var() == pytest.approx(_POSTERIOR_VARIANCE, rel=0.15)


def test_smc_abc_recovers_the_conjugate_posterior_and_agrees_with_nuts() -> None:
    result = ABCSMC(
        summaries=("ybar",),
        distance="euclidean",
        particles=2000,
        alpha=0.5,
        min_acceptance=0.05,
        seed=4,
    ).run(*_bound())
    mu = _mu(result)
    assert result.scheme == "smc"
    assert result.stopped_by == "acceptance"
    epsilons = result.epsilons.tolist()
    assert all(b <= a for a, b in zip(epsilons, epsilons[1:], strict=False))
    assert result.epsilon < 0.05
    assert abs(mu.mean() - _POSTERIOR_MEAN) < 0.03
    assert mu.var() == pytest.approx(_POSTERIOR_VARIANCE, rel=0.2)
    nuts = Model(_NORMAL).fit(
        {"y": _Y},
        method=MCMCMethod(
            sampler=MCMC(
                NUTSKernel(), num_warmup=300, num_samples=1000, num_chains=2, seed=5
            )
        ),
    )
    reference = nuts.draws()["mu"].reshape(-1).double().numpy()
    assert abs(mu.mean() - reference.mean()) < 0.04


def test_synthetic_likelihood_is_the_gaussian_density_of_the_simulations() -> None:
    generator = torch.Generator().manual_seed(0)
    simulated = torch.randn(3, 50, 2, generator=generator, dtype=torch.float64)
    observed = torch.tensor([0.3, -0.2], dtype=torch.float64)
    values = synthetic_log_likelihood(simulated, observed)
    for index in range(3):
        sample = simulated[index].numpy()
        expected = stats.multivariate_normal(
            sample.mean(axis=0), np.cov(sample.T, ddof=1)
        ).logpdf(observed.numpy())
        assert float(values[index]) == pytest.approx(expected, abs=1e-10)


def test_synthetic_likelihood_of_a_gaussian_summary_is_its_exact_likelihood() -> None:
    simulator = Simulator(*_bound(), ("ybar",))
    observed = float(simulator.observed_summary[0])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        for mu in (0.4, 0.9, 1.5):
            position = torch.full((40_000, 1), mu, dtype=torch.float64)
            simulated = simulator.simulate(position)[0].reshape(1, 40_000, 1)
            estimate = float(
                synthetic_log_likelihood(simulated, simulator.observed_summary)[0]
            )
            exact = float(stats.norm.logpdf(observed, mu, math.sqrt(1 / _N)))
            # Sampling error of the fitted mean and variance at 40000 draws.
            assert estimate == pytest.approx(exact, abs=0.02), mu


def test_synthetic_likelihood_mcmc_recovers_the_conjugate_posterior() -> None:
    result = SyntheticLikelihood(
        summaries=("ybar",), simulations=100, chains=4, warmup=500, draws=1500, seed=6
    ).run(*_bound())
    mu = result.samples["mu"].reshape(-1).numpy()
    assert result.samples["mu"].shape[:2] == (4, 1500)
    assert "synthetic_log_likelihood" in result.sample_stats
    assert 0.1 < float(result.acceptance_rates.mean()) < 0.6
    assert abs(mu.mean() - _POSTERIOR_MEAN) < 0.05
    assert mu.var() == pytest.approx(_POSTERIOR_VARIANCE, rel=0.25)


def test_each_particle_is_simulated_at_its_own_latents() -> None:
    simulator = Simulator(*_bound(), ("ybar",))
    positions = torch.tensor([[-2.0], [0.0], [3.0]], dtype=torch.float64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        summaries = torch.stack([simulator.simulate(positions)[0] for _ in range(400)])
    # Each particle's mean of ybar is its own mu, with sd sqrt(1/10/400).
    means = summaries.mean(dim=0).reshape(-1)
    torch.testing.assert_close(
        means, positions.reshape(-1), atol=4 * math.sqrt(1 / _N / 400), rtol=0
    )


def test_a_simulation_scores_the_prior_at_its_positions() -> None:
    simulator = Simulator(*_bound(), ("ybar",))
    positions = torch.tensor([[-2.0], [0.0], [0.5], [3.0]], dtype=torch.float64)
    _, log_prior = simulator.simulate(positions)
    # mu is real, so its bijector is the identity and adds no log Jacobian.
    expected = torch.distributions.Normal(0.0, 1.0).log_prob(positions.reshape(-1))
    torch.testing.assert_close(log_prior, expected, rtol=1e-12, atol=1e-12)


def test_the_scaled_and_mahalanobis_distances_match_their_definitions() -> None:
    generator = torch.Generator().manual_seed(2)
    reference = torch.randn(200, 3, generator=generator, dtype=torch.float64)
    reference[:, 1] *= 4.0
    simulated = torch.randn(5, 3, generator=generator, dtype=torch.float64)
    observed = torch.zeros(3, dtype=torch.float64)
    sample = reference.numpy()
    spread = np.median(np.abs(sample - np.median(sample, axis=0)), axis=0)
    scaled = distances("scaled", simulated, observed, reference).numpy()
    np.testing.assert_allclose(
        scaled, np.linalg.norm(simulated.numpy() / spread, axis=1), rtol=1e-12
    )
    inverse = np.linalg.inv(np.cov(sample.T))
    expected = [
        mahalanobis(row, observed.numpy(), inverse) for row in simulated.numpy()
    ]
    np.testing.assert_allclose(
        distances("mahalanobis", simulated, observed, reference).numpy(),
        expected,
        rtol=1e-10,
    )


def test_refusals_name_their_codes() -> None:
    with pytest.raises(SimulationRefusal) as empty:
        parse_summaries(" , ")
    assert empty.value.code == "sbi-no-summary"
    with pytest.raises(SimulationRefusal) as repeated:
        parse_summaries("ybar, ybar")
    assert repeated.value.code == "sbi-duplicate-summary"
    with pytest.raises(SimulationRefusal) as unknown:
        Simulator(*_bound(), ("mu",))
    assert unknown.value.code == "sbi-unknown-summary"
    with pytest.raises(SimulationRefusal) as degenerate:
        ABCRejection(summaries=("constant",), simulations=100, draws=10).run(*_bound())
    assert degenerate.value.code == "sbi-degenerate-summary"
    with pytest.raises(SimulationRefusal) as few:
        synthetic_log_likelihood(torch.zeros(2, 2), torch.zeros(2))
    assert few.value.code == "sbi-too-few-simulations"


@pytest.mark.parametrize(
    ("estimator", "options"),
    [
        (ABCRejection, {"distance": "cosine"}),
        (ABCRejection, {"simulations": 10, "draws": 20}),
        (ABCSMC, {"alpha": 1.0}),
        (ABCSMC, {"particles": 1}),
        (SyntheticLikelihood, {"simulations": 1}),
        (SyntheticLikelihood, {"target_acceptance": 0.0}),
    ],
)
def test_settings_out_of_range_are_refused(
    estimator: type[ABCRejection] | type[ABCSMC] | type[SyntheticLikelihood],
    options: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        estimator.model_validate({"summaries": ("ybar",), **options})
