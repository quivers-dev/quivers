"""The No-U-Turn transition against a posterior known exactly.

The program has four Dirichlet sites, three of them observed through
forty categorical draws each and one left at its prior, so every site's
posterior is a Beta distribution. Three properties are checked.

1. The integrator is reversible and second order.
2. A transition leaves the posterior invariant, at step sizes the test
   fixes.
3. A transition leaves a standard normal invariant, in its mean,
   variance and tails.

The first is deterministic. The bounds of the next two hold for every
correct sampler at the sample size used.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from scipy.stats import binom, chi2, norm

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.inference.mcmc import MCMC, NUTSKernel
from quivers.inference.mcmc.hmc import _leapfrog
from quivers.inference.mcmc.kernel import KernelState
from tests._sampler_validation import (
    dkw_radius,
    exact_start_statistics,
    independent_dirichlets,
)

_ROWS = 40
_PRIOR = {"p_a": (2.0, 3.0), "p_b": (1.0, 1.0), "p_c": (1.5, 0.5), "p_d": (2.0, 1.0)}
_FIRST = {"p_a": 30, "p_b": 15, "p_c": 23}
"""Rows in the first category, for each observed site."""

_DATA = {
    f"y_{name}": (torch.arange(_ROWS) >= count).long() for name, count in _FIRST.items()
}
_MARGINALS = {
    name: (
        first + _FIRST.get(name, 0),
        second + (_ROWS - _FIRST[name] if name in _FIRST else 0),
    )
    for name, (first, second) in _PRIOR.items()
}
_FALSE_ALARM = 1e-6
"""The probability allowed to each test's rejection of a correct sampler."""


@pytest.fixture(scope="module", autouse=True)
def _double_precision() -> Iterator[None]:
    """Run the module with double-precision tensors by default.

    The bounds are exact for exact arithmetic, and the rounding of a
    double-precision density is far below them.
    """
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(before)


@pytest.fixture(scope="module")
def model() -> MonadicProgram:
    source = independent_dirichlets(_ROWS, _PRIOR, tuple(_FIRST))
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _posterior_kernel(model: MonadicProgram, step_size: float) -> NUTSKernel:
    """A kernel with a fixed step size and the posterior's own variances.

    Parameters
    ----------
    model : MonadicProgram
        The program.
    step_size : float
        The step size.

    Returns
    -------
    NUTSKernel
        The kernel, initialized on the program.
    """
    kernel = NUTSKernel(
        step_size=step_size, mass_matrix="diagonal", adapt_step_size=False
    )
    MCMC(kernel, num_warmup=0, num_samples=1, num_chains=1, seed=0).run(
        model, torch.zeros(1, 1), dict(_DATA)
    )
    assert kernel._mass is not None
    # The logit of a Beta(a, b) variable has variance trigamma(a) + trigamma(b).
    kernel._mass.set_inverse(
        torch.tensor(
            [
                float(torch.polygamma(1, torch.tensor(parameters)).sum())
                for parameters in _MARGINALS.values()
            ]
        )
    )
    return kernel


def test_the_integrator_is_reversible_and_second_order(model: MonadicProgram) -> None:
    """A trajectory retraces itself, and its energy error is second order.

    Both properties hold at every position, so the test has no false-alarm
    probability. A step with a dropped or reversed half update is
    irreversible, or conserves no energy. The energy error of a fixed
    trajectory falls by four when the step size halves; the ratio tends
    to four as the step size falls, and its error here is of the order of
    the squared step size.
    """
    kernel = _posterior_kernel(model, 0.1)
    mass = kernel._mass
    assert mass is not None
    driver = MCMC(kernel, num_warmup=0, num_samples=1, num_chains=1)
    potential = driver._setup(
        model, torch.zeros(1, 1), dict(_DATA), "test", 0
    ).potential
    generator = torch.Generator().manual_seed(0)
    for _ in range(4):
        z = torch.randn(len(_MARGINALS), generator=generator)
        p = mass.sample_momentum(generator)
        density, gradient = potential.value_and_grad(z)
        energy = float(mass.kinetic(p) - density)
        errors = []
        for steps, size in ((10, 0.05), (20, 0.025)):
            end = _leapfrog(z, p, gradient, size, steps, potential, mass)
            errors.append(float(mass.kinetic(end[1]) - end[2]) - energy)
            back = _leapfrog(end[0], end[1], end[3], -size, steps, potential, mass)
            assert torch.allclose(back[0], z, rtol=0.0, atol=1e-10)
            assert torch.allclose(back[1], p, rtol=0.0, atol=1e-9)
        assert errors[0] / errors[1] == pytest.approx(4.0, abs=0.2), errors


def _assert_invariant(
    model: MonadicProgram, kernels: list[NUTSKernel], replicates: int, seed: int
) -> None:
    """Refuse kernels that move exact posterior draws off the posterior.

    Every replicate starts at an independent exact draw, so after any
    number of transitions of a correct kernel the replicates are
    independent exact draws. The Dvoretzky-Kiefer-Wolfowitz inequality
    with Massart's constant bounds each site's Kolmogorov distance, and
    the union bound over the sites gives ``_FALSE_ALARM`` in all.
    """
    distances = exact_start_statistics(
        model,
        _DATA,
        _MARGINALS,
        kernels,
        replicates=replicates,
        transitions=3,
        seed=seed,
    )
    radius = dkw_radius(len(kernels) * replicates, _FALSE_ALARM / len(_MARGINALS))
    assert max(distances.values()) <= radius, (distances, radius)


@pytest.mark.parametrize("step_size", [1.0, 1.7])
def test_a_transition_leaves_the_posterior_invariant(
    model: MonadicProgram, step_size: float
) -> None:
    """The No-U-Turn transition is invariant at a fixed step size.

    The false-alarm probability is at most ``_FALSE_ALARM``, whatever the
    seed and however slowly the chain mixes; see `_assert_invariant`. The
    larger step size makes the energy vary along a trajectory, so that the
    weights of its states matter.
    """
    kernel = _posterior_kernel(model, step_size)
    _assert_invariant(model, [kernel], replicates=2500, seed=1)


_NORMAL = """object Row : FinSet 1
object Value : Real 1

program standard : Row -> Value
    let z <- sample Normal(loc=0.0, scale=1.0)
    return z

export standard
"""


@pytest.mark.parametrize("step_size", [0.9, 1.4])
def test_a_transition_leaves_a_standard_normal_invariant(step_size: float) -> None:
    """Moved draws of a standard normal keep its moments and tails.

    Each of ``n`` chains starts at an independent exact draw and makes two
    transitions, so its final value is again an independent exact draw.
    Then ``sqrt(n)`` times the mean is standard normal, the sum of squares
    has a chi-square law with ``n`` degrees of freedom, and the count
    beyond each of the 1st, 10th, 90th and 99th percentiles is binomial.
    Each of the six statistics is compared with its exact two-sided
    quantiles at ``_FALSE_ALARM / 6``, which bounds the false-alarm
    probability by ``_FALSE_ALARM``.
    """
    program = loads(_NORMAL).morphism
    assert isinstance(program, MonadicProgram)
    kernel = NUTSKernel(
        step_size=step_size, adapt_step_size=False, adapt_mass_matrix=False
    )
    driver = MCMC(kernel, num_warmup=0, num_samples=1, num_chains=1, seed=0)
    driver.run(program, torch.zeros(1, 1), {})
    potential = driver._setup(program, torch.zeros(1, 1), {}, "test", 0).potential
    generator = torch.Generator().manual_seed(3)
    kernel._set_generator(generator)
    chains = 10_000
    final = torch.empty(chains)
    for index, start in enumerate(torch.randn(chains, 1, generator=generator)):
        state = KernelState(position=start)
        for _ in range(2):
            state = kernel.step(state, potential)
        final[index] = state.position[0]
    tail = _FALSE_ALARM / 12
    statistics = {
        "mean": (float(final.mean()) * chains**0.5, norm()),
        "square": (float((final**2).sum()), chi2(chains)),
        **{
            f"beyond {sign * level}": (
                float((final * sign > norm.isf(level)).sum()),
                binom(chains, level),
            )
            for level in (0.01, 0.1)
            for sign in (-1, 1)
        },
    }
    for name, (value, law) in statistics.items():
        assert law.ppf(tail) <= value <= law.isf(tail), (name, value)
