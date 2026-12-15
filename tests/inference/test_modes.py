"""Posterior modes and Laplace approximations against closed forms."""

import math

import didactic.api as dx
import pytest
import torch
from scipy import special

from quivers.inference import (
    LaplaceCurvatureError,
    LaplaceDraws,
    ModeDraws,
    ModeNotFound,
    ModeSettings,
    PosteriorMode,
    laplace_approximation,
    observed_tensors,
    posterior_mode,
    program_potential,
)
from quivers.inference import SMC
from quivers.inference.mcmc import NUTSKernel
from quivers.modeling import (
    LaplaceMethod,
    Model,
    ModelFit,
    ModeMethod,
    SMCMethod,
    load_fit,
    save_fit,
)

NORMAL = """object Row:FinSet _
object Out:Real 1
program regression(y:Real[Fin Row]):Row->Out
    let mu <- sample Normal(loc=0.0,scale=1.0)
    observe y:Row <- Normal(loc=mu,scale=1.0)
    return mu
export regression
"""

POISSON = """object Row:FinSet _
object Out:Real 1
program counts(y:Int[Fin Row]):Row->Out
    let rate <- sample Gamma(concentration=3.0,rate=2.0)
    observe y:Row <- Poisson(rate=rate)
    return rate
export counts
"""

CAUCHY = """object Row:FinSet _
object Out:Real 1
program robust(y:Real[Fin Row]):Row->Out
    let mu <- sample Normal(loc=0.0,scale=10.0)
    observe y:Row <- Cauchy(loc=mu,scale=0.5)
    return mu
export robust
"""

Y = torch.tensor([-0.2, 0.7, 1.1], dtype=torch.float64)
COUNTS = torch.tensor([2, 0, 3, 1])
A, B = 3.0, 2.0


def _normal_log_evidence(y):
    n = len(y)
    # y ~ N(0, I + 11'), det(I + 11') = n + 1, inverse I - 11'/(n + 1)
    return -0.5 * (
        n * math.log(2 * math.pi)
        + math.log(n + 1)
        + float(y.square().sum() - y.sum().square() / (n + 1))
    )


def test_normal_mode_and_laplace_evidence_are_exact():
    fit = Model(NORMAL).fit({"y": Y}, method=ModeMethod())
    assert isinstance(fit.posterior, ModeDraws)
    n = len(Y)
    assert fit.posterior.mode.position.item() == pytest.approx(
        Y.sum().item() / (n + 1), abs=1e-9
    )
    assert fit.draws()["mu"].shape == (1, 1)

    laplace = Model(NORMAL).fit({"y": Y}, method=LaplaceMethod(draws=4000))
    assert isinstance(laplace.posterior, LaplaceDraws)
    approximation = laplace.posterior.approximation
    # the posterior is Gaussian, so the expansion is exact
    assert approximation.log_evidence == pytest.approx(
        _normal_log_evidence(Y), abs=1e-10
    )
    assert approximation.covariance.item() == pytest.approx(1 / (n + 1), abs=1e-10)
    draws = laplace.draws()["mu"].double().reshape(-1)
    assert draws.shape == (4000,)
    # 4000 independent draws: the mean is within 5 standard errors
    assert abs(draws.mean().item() - Y.sum().item() / (n + 1)) < 5 * math.sqrt(
        1 / (n + 1) / 4000
    )


def test_gamma_poisson_mode_with_and_without_jacobian():
    s, n = float(COUNTS.sum()), len(COUNTS)
    plain = Model(POISSON).fit({"y": COUNTS}, method=ModeMethod())
    assert plain.draws()["rate"].item() == pytest.approx(
        (A + s - 1) / (B + n), rel=1e-7
    )
    jacobian = Model(POISSON).fit(
        {"y": COUNTS}, method=ModeMethod(settings=ModeSettings(jacobian=True))
    )
    # the density of log(rate) is Gamma(a + s, b + n) times rate, whose
    # maximum is at rate = (a + s) / (b + n)
    assert jacobian.draws()["rate"].item() == pytest.approx((A + s) / (B + n), rel=1e-7)


def test_gamma_poisson_laplace_evidence_matches_its_closed_form():
    s, n = float(COUNTS.sum()), len(COUNTS)
    # the curvature is read at the mode found, whose error is about the
    # gradient tolerance over the curvature, so the tolerance is tight
    fit = Model(POISSON).fit(
        {"y": COUNTS},
        method=LaplaceMethod(settings=ModeSettings(jacobian=True, tolerance=1e-11)),
    )
    approximation = fit.posterior.approximation
    alpha, beta = A + s, B + n
    z = math.log(alpha / beta)
    log_factorials = float(torch.lgamma(COUNTS.double() + 1).sum())
    # density of z = log(rate): the Gamma-Poisson joint times rate
    f = (
        A * math.log(B)
        - special.gammaln(A)
        - log_factorials
        + alpha * z
        - beta * math.exp(z)
    )
    precision = beta * math.exp(z)
    expected = f + 0.5 * math.log(2 * math.pi) - 0.5 * math.log(precision)
    assert approximation.log_evidence == pytest.approx(expected, abs=1e-9)
    exact = (
        A * math.log(B)
        - special.gammaln(A)
        + special.gammaln(alpha)
        - alpha * math.log(beta)
        - log_factorials
    )
    # the approximation is close to, and not equal to, the exact evidence
    assert approximation.log_evidence != pytest.approx(exact, abs=1e-6)
    assert approximation.log_evidence == pytest.approx(exact, abs=0.05)


def test_fits_are_deterministic_per_seed():
    first = Model(NORMAL).fit({"y": Y}, method=LaplaceMethod(draws=16))
    again = Model(NORMAL).fit({"y": Y}, method=LaplaceMethod(draws=16))
    torch.testing.assert_close(first.draws()["mu"], again.draws()["mu"], rtol=0, atol=0)
    other = Model(NORMAL).fit(
        {"y": Y},
        method=LaplaceMethod(settings=ModeSettings(jacobian=True, seed=5), draws=16),
    )
    assert not torch.equal(first.draws()["mu"], other.draws()["mu"])


def test_an_unconverged_search_is_refused():
    with pytest.raises(ModeNotFound, match="above the tolerance"):
        Model(POISSON).fit(
            {"y": COUNTS},
            method=ModeMethod(settings=ModeSettings(iterations=1, tolerance=1e-12)),
        )


def test_laplace_requires_the_jacobian_mode():
    bound = Model(NORMAL).bind({"y": Y})
    potential = program_potential(
        bound.require_tensor_program(),
        bound.input,
        observed_tensors(bound.tensor_data()),
        0,
    )
    mode = posterior_mode(potential, ModeSettings())
    with pytest.raises(ValueError, match="jacobian=True"):
        laplace_approximation(potential, mode)
    with pytest.raises(ValueError, match="jacobian=True"):
        Model(NORMAL).fit(
            {"y": Y}, method=LaplaceMethod(settings=ModeSettings(jacobian=False))
        )


def test_a_curvature_that_is_not_positive_definite_is_refused():
    # two Cauchy observations at -5 and 5 make the posterior of mu bimodal,
    # and by symmetry its gradient vanishes at the trough mu = 0
    bound = Model(CAUCHY).bind({"y": torch.tensor([-5.0, 5.0], dtype=torch.float64)})
    potential = program_potential(
        bound.require_tensor_program(),
        bound.input,
        observed_tensors(bound.tensor_data()),
        0,
    )
    trough = PosteriorMode(
        position=torch.zeros(1, dtype=torch.float64),
        log_density=float(potential.log_density(torch.zeros(1))),
        gradient_max=0.0,
        iterations=0,
        evaluations=0,
        termination="given",
        jacobian=True,
    )
    with pytest.raises(LaplaceCurvatureError, match="not positive definite"):
        laplace_approximation(potential, trough)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"iterations": 0}, "iterations"),
        ({"tolerance": 0.0}, "tolerance"),
        ({"tolerance": math.inf}, "tolerance"),
        ({"init_radius": -1.0}, "init_radius"),
    ],
)
def test_invalid_settings_are_refused(settings, message):
    with pytest.raises(dx.ValidationError, match=message):
        ModeSettings(**settings)


@pytest.mark.parametrize(
    "method",
    [
        ModeMethod(),
        LaplaceMethod(draws=8),
        SMCMethod(
            sampler=SMC(
                NUTSKernel(),
                num_particles=16,
                num_mcmc_steps=1,
                num_pilot_steps=0,
                seed=2,
            )
        ),
    ],
    ids=["map", "laplace", "smc"],
)
def test_fits_round_trip_through_saved_artifacts(tmp_path, method):
    fit = Model(NORMAL).fit({"y": Y}, method=method)
    path = tmp_path / "fit.qvrfit"
    save_fit(fit, path)
    restored = load_fit(path)
    assert isinstance(restored, ModelFit)
    assert type(restored.posterior) is type(fit.posterior)
    torch.testing.assert_close(
        restored.draws()["mu"], fit.draws()["mu"], rtol=0, atol=0
    )
