"""A std.ode program with Float64 inputs scores a Float64 joint on both machines."""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.effects.interpreter import REFERENCE_EVALUATOR

EPS = torch.finfo(torch.float64).eps


def _tolerance(exact: float) -> float:
    return 8 * EPS * max(1.0, abs(exact))


_STEPS = 10
_STEP = 0.05

_ODE_PROGRAM = f"""
import std.ode as O

object Step : FinSet {_STEPS}
object One : FinSet 1

define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{{}} =
    return x * (1.0 - x) + 0.0 * t

define trajectory(ts : Real[Fin {_STEPS}], x0 : Real[Fin 1]) : Real[Fin {_STEPS}, Fin 1] !{{}} =
    let xs <- O.rk4[1, {_STEPS}](logistic, {_STEP}, x0, ts)
    return xs

program growth(ts : Real[Fin Step], x0 : Real[Fin 1]) : One -> One
    let path <- trajectory(ts, x0)
    let level = map(path, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Step <- Normal(loc=level, scale=0.1)
    return w

export growth
"""


@pytest.mark.parametrize("x_dtype", [torch.long, torch.float32, torch.float64])
def test_an_ode_program_with_float64_inputs_gives_a_float64_joint(x_dtype):
    # Literal step sizes and constants inside a define and a std.ode loop
    # take the precision of the Float64 inputs on both machines.
    program = loads(_ODE_PROGRAM)
    times = torch.arange(_STEPS, dtype=torch.float64) * _STEP
    values = {
        "ts": times,
        "x0": torch.tensor([0.1], dtype=torch.float64),
        "w": torch.tensor(0.3, dtype=torch.float64),
        "y": torch.linspace(0.1, 0.2, _STEPS, dtype=torch.float64),
    }
    state = values["x0"]
    path = []
    for _ in range(_STEPS):
        k1 = state * (1 - state)
        k2 = (state + _STEP / 2 * k1) * (1 - (state + _STEP / 2 * k1))
        k3 = (state + _STEP / 2 * k2) * (1 - (state + _STEP / 2 * k2))
        k4 = (state + _STEP * k3) * (1 - (state + _STEP * k3))
        state = state + _STEP / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(state)
    level = torch.cat(path)
    expected = float(
        torch.distributions.Normal(
            torch.tensor(0.0, dtype=torch.float64),
            torch.tensor(1.0, dtype=torch.float64),
        ).log_prob(values["w"])
        + torch.distributions.Normal(level, torch.tensor(0.1, dtype=torch.float64))
        .log_prob(values["y"])
        .sum()
    )
    x = (
        torch.zeros(1, dtype=x_dtype)
        if x_dtype == torch.long
        else torch.zeros(1, 1, dtype=x_dtype)
    )
    for value in (
        program.morphism.log_joint(x, values),
        REFERENCE_EVALUATOR.log_joint(program.morphism, x, values),
    ):
        assert value.dtype == torch.float64
        assert abs(float(value.squeeze()) - expected) <= 4 * _tolerance(expected)
