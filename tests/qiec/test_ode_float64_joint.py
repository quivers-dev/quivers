"""A std.ode program with Float64 inputs scores a Float64 joint on both machines."""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.effects.interpreter import REFERENCE_EVALUATOR
from quivers.qiec.kernels._affine_ode import affine_rk4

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
    let xs <- O.rk4[1, {_STEPS}](logistic, x0, ts)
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
    # Literal constants inside a define and the field std.ode integrates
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
    path = [state]
    for _ in range(_STEPS - 1):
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


def test_affine_rk4_preserves_reversed_nonuniform_time_gradients() -> None:
    times = torch.tensor([1.2, 0.9, 0.3, -0.1], dtype=torch.float64, requires_grad=True)
    initial = torch.tensor([0.5, -0.7], dtype=torch.float64, requires_grad=True)
    matrix = torch.tensor(
        [[-0.2, 0.3], [-0.7, 0.1]], dtype=torch.float64, requires_grad=True
    )
    offset = torch.tensor([0.1, -0.2], dtype=torch.float64, requires_grad=True)

    state = initial
    trajectory = [state]
    for step in times.diff():
        k1 = matrix @ state + offset
        k2 = matrix @ (state + step * k1 / 2) + offset
        k3 = matrix @ (state + step * k2 / 2) + offset
        k4 = matrix @ (state + step * k3) + offset
        state = state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        trajectory.append(state)
    reference = torch.stack(trajectory)
    actual = affine_rk4(initial, times, matrix, offset)
    assert actual is not None
    torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)

    parameters = (initial, times, matrix, offset)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), parameters),
        torch.autograd.grad(reference.square().sum(), parameters),
        rtol=1e-12,
        atol=1e-12,
    )
