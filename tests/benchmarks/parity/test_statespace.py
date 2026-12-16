"""Parity of state-space models: the Kalman log likelihood of a marginalized chain.

A linear-Gaussian state-space model whose latent states a ``scan`` over a
``marginalize`` cell integrates out: a ``MultivariateNormal`` transition
whose location is affine in the previous state, observed through a
``MultivariateNormal`` whose location is affine in the next one, over
:data:`STEPS` positions, with four and sixteen dimensional states. The
compiled chain runs the Kalman filter its transition family's Gaussian
message algebra declares. The reference is the filter a PyTorch user writes:
predict, factor the innovation covariance by Cholesky, score the whitened
residual, and update in Joseph form, one position per loop iteration.

The log likelihood is timed at :data:`STEPS` positions without gradients.
The gradient cases differentiate the log likelihood with respect to the four
matrices at :data:`GRADIENT_STEPS` positions: the autograd graph of either
filter holds every position's intermediates, about 40 tensors a step, which
at ten times the length outgrows the memory a parity run is given. One call
takes seconds at these lengths, so each case takes five pairs of repeats
rather than the default.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import Normal

from quivers.continuous.programs import MonadicProgram
from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
    real,
)

pytestmark = pytest.mark.perf

STEPS = 100_000
"""The length of the observed sequence of the log likelihood cases."""

GRADIENT_STEPS = 10_000
"""The length of the observed sequence of the gradient cases."""

OBSERVED = 4
"""The dimension of each observation."""

SMALL = 4
"""The state dimension of the small case."""

LARGE = 16
"""The state dimension of the large case."""

# A sum of up to 10^5 terms of order one, each accurate to a few ulps: the two
# filters differ by rounding alone.
_VALUES = Tolerance(rtol=1e-10, atol=1e-8)
_GRADIENTS = Tolerance(rtol=1e-8, atol=1e-8)

_LOG_TWO_PI = math.log(2.0 * math.pi)


def _source(width: int) -> str:
    """A linear-Gaussian state-space model whose states a marginalized scan sums out.

    Parameters
    ----------
    width : int
        The state dimension.

    Returns
    -------
    str
        The QVR source.
    """
    return f"""
object State : Real {width}
object Obs : Real {OBSERVED}
object Out : Real 1

program kalman_step(y_t, s_prev) : Obs * State -> State
    let center = matmul(transition, s_prev) + shift
    marginalize s : State <- MultivariateNormal(loc=center, scale_tril=noise)
        let reading = matmul(loading, s) + level
        observe y_t <- MultivariateNormal(loc=reading, scale_tril=readout)
    return s

define chain = scan(kalman_step, init=s0)

program lgssm(transition : Real[Fin {width}, Fin {width}], shift : Real[Fin {width}], noise : Real[Fin {width}, Fin {width}], loading : Real[Fin {OBSERVED}, Fin {width}], level : Real[Fin {OBSERVED}], readout : Real[Fin {OBSERVED}, Fin {OBSERVED}], s0 : Real[Fin {width}]) : Obs -> Out
    let path <- apply chain [transition, shift, noise, loading, level, readout, s0]
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w

export lgssm
"""


@pytest.fixture(scope="module")
def small() -> MonadicProgram:
    """The four-dimensional model, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(_source(SMALL))


@pytest.fixture(scope="module")
def large() -> MonadicProgram:
    """The sixteen-dimensional model, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(_source(LARGE))


def _inputs(width: int, steps: int) -> dict[str, torch.Tensor]:
    """A stable model, its observations, and the draw.

    The transition is a rotation scaled to spectral radius 0.95, the noise
    factors are lower triangular with a positive diagonal, and the
    observations are simulated from the model, so the filter's evidence is
    the likelihood of data the model could have produced.

    Parameters
    ----------
    width : int
        The state dimension.
    steps : int
        The length of the sequence.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(width * steps)
    dtype = torch.float64

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=dtype)

    rotation, _ = torch.linalg.qr(draw(width, width))
    transition = 0.95 * rotation
    noise = 0.3 * torch.eye(width, dtype=dtype) + 0.05 * torch.tril(
        draw(width, width), -1
    )
    readout = 0.5 * torch.eye(OBSERVED, dtype=dtype) + 0.05 * torch.tril(
        draw(OBSERVED, OBSERVED), -1
    )
    loading = draw(OBSERVED, width) / math.sqrt(width)
    shift = 0.1 * draw(width)
    level = 0.1 * draw(OBSERVED)
    state = torch.zeros(width, dtype=dtype)
    states = []
    for innovation in draw(steps, width):
        state = transition @ state + shift + noise @ innovation
        states.append(state)
    path = torch.stack(states)
    y = path @ loading.T + level + draw(steps, OBSERVED) @ readout.T
    return {
        "transition": transition,
        "shift": shift,
        "noise": noise,
        "loading": loading,
        "level": level,
        "readout": readout,
        "s0": torch.zeros(width, dtype=dtype),
        "y": y.unsqueeze(0),
        "w": torch.zeros(1, dtype=dtype),
    }


def _kalman_filter(inputs: Inputs) -> torch.Tensor:
    """The log joint by the Kalman filter in PyTorch.

    Parameters
    ----------
    inputs : Inputs
        The model's matrices, the observations and the draw.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    transition, shift = inputs["transition"], inputs["shift"]
    loading, level = inputs["loading"], inputs["level"]
    # A ``scale_tril`` reads the lower triangle of its factor alone, so the
    # entries above the diagonal have no gradient.
    noise, readout = torch.tril(inputs["noise"]), torch.tril(inputs["readout"])
    q = noise @ noise.T
    r = readout @ readout.T
    mean = inputs["s0"]
    width = int(mean.shape[0])
    covariance = torch.zeros(width, width, dtype=mean.dtype)
    identity = torch.eye(width, dtype=mean.dtype)
    transition_t, loading_t = transition.T, loading.T
    constant = 0.5 * OBSERVED * _LOG_TWO_PI
    total = torch.zeros((), dtype=mean.dtype)
    for observation in inputs["y"][0]:
        mean = transition @ mean + shift
        covariance = transition @ covariance @ transition_t + q
        loaded = loading @ covariance
        factor = torch.linalg.cholesky(loaded @ loading_t + r)
        residual = observation - loading @ mean - level
        whitened = torch.linalg.solve_triangular(
            factor, residual.unsqueeze(-1), upper=False
        )
        total = (
            total
            - 0.5 * (whitened * whitened).sum()
            - torch.log(torch.diagonal(factor)).sum()
            - constant
        )
        gain = torch.cholesky_solve(loaded, factor).T
        mean = mean + gain @ residual
        complement = identity - gain @ loading
        covariance = complement @ covariance @ complement.T + gain @ r @ gain.T
        covariance = 0.5 * (covariance + covariance.T)
    draw = Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["w"]).sum()
    return (total + draw).reshape(1)


def _check(
    program: MonadicProgram,
    parity: ParityRecorder,
    case: str,
    width: int,
    steps: int,
    differentiate: tuple[str, ...],
) -> None:
    def qvr(inputs: Inputs) -> torch.Tensor:
        # The chain observes its scanned entries: the run is the sequence.
        values = {name: value for name, value in inputs.items() if name != "y"}
        return program.log_joint(inputs["y"], values)

    parity.check(
        case,
        qvr=qvr,
        reference=_kalman_filter,
        inputs=_inputs(width, steps),
        sizes=f"{width}-dimensional state, {OBSERVED}-dimensional observations, {steps} steps, float64",
        tolerance=_VALUES,
        varying=_MATRICES,
        differentiate=differentiate,
        gradient_tolerance=_GRADIENTS if differentiate else None,
        min_pairs=5,
    )


_MATRICES = ("transition", "noise", "loading", "readout")


def test_kalman_log_likelihood_small_state(
    small: MonadicProgram, parity: ParityRecorder
) -> None:
    _check(small, parity, "kalman_log_likelihood_4", SMALL, STEPS, ())


def test_kalman_log_likelihood_large_state(
    large: MonadicProgram, parity: ParityRecorder
) -> None:
    _check(large, parity, "kalman_log_likelihood_16", LARGE, STEPS, ())


def test_kalman_gradient_small_state(
    small: MonadicProgram, parity: ParityRecorder
) -> None:
    _check(small, parity, "kalman_gradient_4", SMALL, GRADIENT_STEPS, _MATRICES)


def test_kalman_gradient_large_state(
    large: MonadicProgram, parity: ParityRecorder
) -> None:
    _check(large, parity, "kalman_gradient_16", LARGE, GRADIENT_STEPS, _MATRICES)
