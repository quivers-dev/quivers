"""Parity of inference methods: the per-iteration work of MAP and tempered SMC.

Every case runs on the Bayesian linear regression of
``test_inference_steps`` (normal coefficients, a half-normal noise scale
moved to the real line by ``exp``), at the small size (20 rows, 3
coefficients), where the per-call overhead dominates, and the realistic one
(4096 rows, 306 coefficients):

- ``*_map_objective``: one evaluation of the objective a posterior mode
  maximizes without the Jacobian of the bijectors (what each L-BFGS
  iteration of `fit_mode` computes), value and gradient; the reference is
  the log joint a PyTorch user writes at the constrained values, with
  ``autograd.grad``.
- ``*_tempered_potential``: one evaluation of a tempered posterior
  ``log p(z) + beta log L(z)`` at ``beta = 0.4`` (what each move of an SMC
  particle at an intermediate temperature computes), value and gradient;
  the reference adds the prior and the scaled likelihood by hand.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.distributions import HalfNormal, Normal

from quivers.inference.modes import _Objective, program_potential
from quivers.inference.smc import TemperedPotential
from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
    real,
)
from tests.benchmarks.parity.test_inference_steps import (
    REALISTIC,
    SMALL,
    _joined,
    _position,
    _regression_data,
    _regression_source,
    _value_and_grad,
)

pytestmark = pytest.mark.perf

_VALUES = Tolerance(rtol=1e-10, atol=1e-10)
_RUN = torch.zeros(1, 1)
TEMPERATURE = 0.4


def _parts(
    data: Inputs, columns: int
) -> tuple[
    Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]
]:
    """The regression's log prior and log likelihood over a flat position.

    Parameters
    ----------
    data : Inputs
        The design and the responses.
    columns : int
        The coefficients, the first coordinates of the position; the last is
        the log of the noise scale.

    Returns
    -------
    tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]
        The log prior of the constrained values (without the Jacobian), and
        the log likelihood of the responses.
    """
    design, responses = data["design"], data["y"]

    def prior(position: torch.Tensor) -> torch.Tensor:
        sigma = position[columns].exp()
        return Normal(real(0.0), real(1.0), validate_args=False).log_prob(
            position[:columns]
        ).sum() + HalfNormal(real(1.0), validate_args=False).log_prob(sigma)

    def likelihood(position: torch.Tensor) -> torch.Tensor:
        sigma = position[columns].exp()
        return (
            Normal(design @ position[:columns], sigma, validate_args=False)
            .log_prob(responses)
            .sum()
        )

    return prior, likelihood


_SIZES = [
    ("small", *SMALL),
    ("realistic", *REALISTIC),
]


def _label(size: str, rows: int, columns: int) -> tuple[str, str]:
    """The case-name prefix and the report's size text.

    Parameters
    ----------
    size : str
        ``"small"`` or ``"realistic"``.
    rows : int
        The responses.
    columns : int
        The coefficients.

    Returns
    -------
    tuple[str, str]
        The prefix (empty at the realistic size) and the size text.
    """
    prefix = "small_" if size == "small" else ""
    return prefix, f"{columns} coefficients, {rows} rows, float64"


@pytest.mark.parametrize(("size", "rows", "columns"), _SIZES)
def test_map_objective(
    size: str, rows: int, columns: int, parity: ParityRecorder
) -> None:
    data = _regression_data(rows, columns)
    program = compiled_program(_regression_source(rows, columns))
    objective = _Objective(program_potential(program, _RUN, data, 0), jacobian=False)
    prior, likelihood = _parts(data, columns)
    prefix, sizes = _label(size, rows, columns)
    parity.check(
        f"{prefix}regression_map_objective",
        qvr=lambda inputs: _joined(*objective.value_and_grad(inputs["z"])),
        reference=lambda inputs: _joined(
            *_value_and_grad(
                lambda position: prior(position) + likelihood(position), inputs["z"]
            )
        ),
        inputs={"z": _position(columns + 1)},
        sizes=sizes,
        tolerance=_VALUES,
        varying=("z",),
    )


@pytest.mark.parametrize(("size", "rows", "columns"), _SIZES)
def test_tempered_potential(
    size: str, rows: int, columns: int, parity: ParityRecorder
) -> None:
    data = _regression_data(rows, columns)
    program = compiled_program(_regression_source(rows, columns))
    base = program_potential(program, _RUN, data, 0)
    tempered = TemperedPotential(
        program, base.registry, _RUN, data, temperature=TEMPERATURE
    )
    prior, likelihood = _parts(data, columns)
    columns_index = columns

    def density(position: torch.Tensor) -> torch.Tensor:
        return (
            prior(position)
            + position[columns_index]
            + TEMPERATURE * likelihood(position)
        )

    prefix, sizes = _label(size, rows, columns)
    parity.check(
        f"{prefix}regression_tempered_potential",
        qvr=lambda inputs: _joined(*tempered.value_and_grad(inputs["z"])),
        reference=lambda inputs: _joined(*_value_and_grad(density, inputs["z"])),
        inputs={"z": _position(columns + 1)},
        sizes=sizes,
        tolerance=_VALUES,
        varying=("z",),
    )
