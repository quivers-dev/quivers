"""Parity of families with constrained supports and the bijectors that unconstrain them.

The program draws a positive rate (``Gamma``), a probability (``Beta``), a
five-component simplex (``Dirichlet``) and a 4 x 4 correlation Cholesky factor
(``LKJCholesky``), and observes thirty rows under a multivariate normal whose
scale factor is the correlation factor times the rate.

- ``constrained_families_density``: ``log_joint`` and its gradient with
  respect to every draw, against ``torch.distributions``;
- ``constrained_families_potential``: the unconstrained, Jacobian-corrected
  log density and its gradient (``PotentialFn.value_and_grad``), against the
  same density pushed through ``torch.distributions.transforms`` (``exp``,
  ``sigmoid``, stick breaking, and the correlation Cholesky transform) with
  their log Jacobians, differentiated by ``torch.autograd``.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.distributions import (
    Beta,
    Dirichlet,
    Gamma,
    LKJCholesky,
    MultivariateNormal,
)
from torch.distributions.transforms import (
    CorrCholeskyTransform,
    ExpTransform,
    SigmoidTransform,
    StickBreakingTransform,
)

from quivers.continuous.programs import MonadicProgram
from quivers.inference.modes import program_potential
from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
    real,
)

pytestmark = pytest.mark.perf

DIMENSION = 4
COMPONENTS = 5
ROWS = 30
SEED = 4

SOURCE = f"""
object Dim : FinSet {DIMENSION}
object Comp : FinSet {COMPONENTS}
object Row : FinSet {ROWS}
object One : FinSet 1

program constrained(center : Real[Fin Dim]) : One -> Real 1
    let rate <- sample Gamma(concentration=2.0, rate=3.0)
    let share <- sample Beta(concentration1=2.0, concentration0=5.0)
    let weights <- sample Dirichlet(concentration=1.5) [over=Comp]
    let chol : Dim <- sample LKJCholesky(concentration=2.0)
    let scale_tril = chol * rate
    observe y : Row <- MultivariateNormal(loc=center, scale_tril=scale_tril) [over=Dim]
    return rate

export constrained
"""

_VALUES = Tolerance(rtol=1e-10, atol=1e-10)
_GRADIENTS = Tolerance(rtol=1e-8, atol=1e-10)
_RUN = torch.zeros(1, 1)


@pytest.fixture(scope="module")
def program() -> MonadicProgram:
    """The program, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(SOURCE)


def _data() -> dict[str, torch.Tensor]:
    """The centre and the observed rows.

    Returns
    -------
    dict[str, torch.Tensor]
        ``center`` and ``y``, in float64.
    """
    generator = torch.Generator().manual_seed(SEED)
    return {
        "center": torch.zeros(DIMENSION, dtype=torch.float64),
        "y": torch.randn(ROWS, DIMENSION, generator=generator, dtype=torch.float64),
    }


def _draws(position: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """The constrained draws at an unconstrained position, and the log Jacobian.

    Parameters
    ----------
    position : torch.Tensor
        ``(log rate, logit share, 4 stick-breaking coordinates, 6 correlation
        coordinates)``.

    Returns
    -------
    tuple[dict[str, torch.Tensor], torch.Tensor]
        The draws, shaped as ``log_joint`` takes them, and the summed log
        absolute determinant of the transforms.
    """
    pieces = (
        (ExpTransform(), position[0:1]),
        (SigmoidTransform(), position[1:2]),
        (StickBreakingTransform(), position[2 : 1 + COMPONENTS]),
        (CorrCholeskyTransform(), position[1 + COMPONENTS :]),
    )
    values = []
    log_jacobian = torch.zeros((), dtype=position.dtype)
    for transform, coordinates in pieces:
        value = transform(coordinates)
        log_jacobian = (
            log_jacobian + transform.log_abs_det_jacobian(coordinates, value).sum()
        )
        values.append(value)
    rate, share, weights, chol = values
    return {
        "rate": rate,
        "share": share,
        "weights": weights.unsqueeze(0),
        "chol": chol.unsqueeze(0),
    }, log_jacobian


def _log_joint(inputs: Inputs) -> torch.Tensor:
    """The log joint by direct ``torch.distributions`` calls.

    Parameters
    ----------
    inputs : Inputs
        The data and the draws.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    rate, chol = inputs["rate"], inputs["chol"][0]
    concentration = torch.full((COMPONENTS,), 1.5, dtype=torch.float64)
    return (
        Gamma(real(2.0), real(3.0), validate_args=False).log_prob(rate).sum()
        + Beta(real(2.0), real(5.0), validate_args=False)
        .log_prob(inputs["share"])
        .sum()
        + Dirichlet(concentration, validate_args=False).log_prob(inputs["weights"][0])
        # A float64 tensor keeps the normalizer in float64; torch's stub types
        # the concentration as a float, which it also accepts.
        + LKJCholesky(DIMENSION, real(2.0), validate_args=False).log_prob(chol)  # pyright: ignore[reportArgumentType]
        + MultivariateNormal(
            inputs["center"], scale_tril=chol * rate, validate_args=False
        )
        .log_prob(inputs["y"])
        .sum()
    ).reshape(1)


def _position() -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED)
    dimension = 2 + (COMPONENTS - 1) + DIMENSION * (DIMENSION - 1) // 2
    return 0.4 * torch.randn(dimension, generator=generator, dtype=torch.float64)


def test_constrained_density(program: MonadicProgram, parity: ParityRecorder) -> None:
    draws, _ = _draws(_position())
    parity.check(
        "constrained_families_density",
        qvr=lambda inputs: program.log_joint(_RUN, dict(inputs)),
        reference=_log_joint,
        inputs={**_data(), **draws},
        sizes=f"Gamma, Beta, Dirichlet {COMPONENTS}, LKJ {DIMENSION}, {ROWS} rows",
        tolerance=_VALUES,
        differentiate=("rate", "share", "weights", "chol"),
        gradient_tolerance=_GRADIENTS,
    )


def _reference_potential(
    data: Inputs,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The unconstrained log density and its gradient, joined.

    Parameters
    ----------
    data : Inputs
        The centre and the rows.

    Returns
    -------
    Callable[[torch.Tensor], torch.Tensor]
        Takes a position and returns the value followed by its gradient.
    """

    def value_and_grad(position: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            leaf = position.detach().requires_grad_(True)
            draws, log_jacobian = _draws(leaf)
            value = _log_joint({**data, **draws}).sum() + log_jacobian
            (gradient,) = torch.autograd.grad(value, leaf)
        return torch.cat([value.detach().reshape(1), gradient])

    return value_and_grad


def test_constrained_potential(program: MonadicProgram, parity: ParityRecorder) -> None:
    data = _data()
    potential = program_potential(program, _RUN, data, 0)
    reference = _reference_potential(data)

    def compiled(inputs: Inputs) -> torch.Tensor:
        value, gradient = potential.value_and_grad(inputs["z"])
        return torch.cat([value.reshape(1), gradient])

    parity.check(
        "constrained_families_potential",
        qvr=compiled,
        reference=lambda inputs: reference(inputs["z"]),
        inputs={"z": _position()},
        varying=("z",),
        sizes=f"{_position().numel()} unconstrained coordinates, {ROWS} rows",
        tolerance=_VALUES,
    )
