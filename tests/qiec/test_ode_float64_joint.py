"""A std.ode program with Float64 inputs scores a Float64 joint on both machines."""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects.interpreter import REFERENCE_EVALUATOR
from quivers.ode import _scalar_rk4 as scalar_solver
from quivers.ode.solvers import IntegrationAbort, integrate_fixed
from quivers.ode.tableaus import RK4
from quivers.qiec._scalar_field import ScalarFieldProgram
from quivers.qiec.kernel_functions import FlatField
from quivers.qiec.kernels import ode as ode_kernels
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

object Values : Real 1

program growth(ts : Real[Fin Step], x0 : Real[Fin 1]) : One -> Values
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


def test_adaptive_compiled_field_retains_the_ordinary_trajectory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare a warm direct solve with the checked field on changed inputs."""
    source = _ODE_PROGRAM.replace(
        "let xs <- O.rk4[1, 10](logistic, x0, ts)\n    return xs",
        'return odeint(logistic, x0, ts, method="dopri5")',
    )
    original = ode_kernels.integrate_ode
    modes: list[bool] = []

    def observe(*args):
        modes.append(torch.is_inference_mode_enabled())
        return original(*args)

    monkeypatch.setattr(ode_kernels, "integrate_ode", observe)
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    x = torch.zeros(1, 1, dtype=torch.float64)
    values = {
        "ts": torch.arange(_STEPS, dtype=torch.float64) * _STEP,
        "x0": torch.tensor([0.1], dtype=torch.float64),
        "w": torch.tensor(0.3, dtype=torch.float64),
        "y": torch.linspace(0.1, 0.2, _STEPS, dtype=torch.float64),
    }
    with torch.no_grad():
        program.log_joint(x, values)
        changed = {**values, "x0": values["x0"] + 0.05}
        actual = program.log_joint(x, changed)
        assert modes[-1]
        assert not actual.is_inference()
        monkeypatch.setattr(ode_kernels, "native_modes", lambda: False)
        expected = program.log_joint(x, {k: v.clone() for k, v in changed.items()})
        assert not modes[-1]
        assert torch.equal(actual, expected)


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


@pytest.mark.parametrize("differentiate_captures", [False, True])
def test_compiled_rk4_replays_live_field_parameters_and_times(
    monkeypatch: pytest.MonkeyPatch,
    differentiate_captures: bool,
) -> None:
    source = """
import std.ode as O

object One : FinSet 1
object Step : FinSet 4

define trajectory(rate : Real, ts : Real[Fin 4], x0 : Real[Fin 1]) : Real[Fin 4, Fin 1] !{} =
    let xs <- O.rk4[1, 4](field, x0, ts)
    return xs
where
    define field(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
        return x * (rate - x) - t

object Values : Real 1

program score(rate : Real, ts : Real[Fin Step], x0 : Real[Fin 1]) : One -> Values
    let path <- trajectory(rate, ts, x0)
    let level = map(path, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Step <- Normal(loc=level, scale=0.25)
    return w

export score
"""

    def reject_field_replay(*_: object) -> torch.Tensor:
        raise AssertionError("the compiled field entered the graph cache")

    native_calls = 0
    native = scalar_solver._scalar_path

    def count_native(*args):
        nonlocal native_calls
        native_calls += 1
        return native(*args)

    monkeypatch.setattr(FlatField, "__call__", reject_field_replay)
    monkeypatch.setattr(scalar_solver, "_scalar_path", count_native)
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    run = torch.zeros(1, 1, dtype=torch.float64)
    values = {
        "rate": torch.tensor(
            0.6, dtype=torch.float64, requires_grad=differentiate_captures
        ),
        "ts": torch.tensor(
            [0.5, 0.3, 0.0, -0.1],
            dtype=torch.float64,
            requires_grad=differentiate_captures,
        ),
        "x0": torch.tensor([0.2], dtype=torch.float64, requires_grad=True),
        "w": torch.tensor(0.3, dtype=torch.float64),
        "y": torch.linspace(0.1, 0.2, 4, dtype=torch.float64),
    }
    program.log_joint(
        run,
        {
            **values,
            "rate": (values["rate"].detach() + 0.1).requires_grad_(
                differentiate_captures
            ),
            "ts": (values["ts"].detach() + 0.2).requires_grad_(differentiate_captures),
        },
    )

    def reject_field_rebuilding(*_: object) -> torch.Tensor:
        raise AssertionError("the compiled joint did not reuse the captured solver")

    monkeypatch.setattr(FlatField, "direct_tensor_field", reject_field_rebuilding)
    actual = program.log_joint(run, values).squeeze()

    def field(time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return state * (values["rate"] - state) - time

    state = values["x0"]
    path = [state]
    for start, stop in zip(values["ts"][:-1], values["ts"][1:], strict=True):
        step = stop - start
        midpoint = start + step / 2
        k1 = field(start, state)
        k2 = field(midpoint, state + step * k1 / 2)
        k3 = field(midpoint, state + step * k2 / 2)
        k4 = field(start + step, state + step * k3)
        state = state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        path.append(state)
    expected = (
        torch.distributions.Normal(values["w"].new_zeros(()), 1.0).log_prob(values["w"])
        + torch.distributions.Normal(torch.cat(path), 0.25).log_prob(values["y"]).sum()
    )

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    assert native_calls == (0 if differentiate_captures else 2)
    parameters = tuple(
        values[name] for name in ("rate", "ts", "x0") if values[name].requires_grad
    )
    torch.testing.assert_close(
        torch.autograd.grad(actual, parameters),
        torch.autograd.grad(expected, parameters),
        rtol=1e-12,
        atol=1e-12,
    )


def test_compiled_scalar_rk4_keeps_initial_state_higher_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = scalar_solver._scalar_path
    calls = 0

    def count_native(*args):
        nonlocal calls
        calls += 1
        return native(*args)

    monkeypatch.setattr(scalar_solver, "_scalar_path", count_native)
    program = loads(_ODE_PROGRAM).morphism
    assert isinstance(program, MonadicProgram)
    run = torch.zeros(1, 1, dtype=torch.float64)
    initial = torch.tensor([0.16], dtype=torch.float64, requires_grad=True)
    values = {
        "ts": torch.linspace(0.0, 0.4, _STEPS, dtype=torch.float64).square(),
        "x0": initial,
        "w": torch.tensor(0.3, dtype=torch.float64),
        "y": torch.linspace(0.1, 0.2, _STEPS, dtype=torch.float64),
    }
    actual = program.log_joint(run, values)
    assert calls == 1

    def field(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del parameters
        return torch.add(state * (1.0 - state), time, alpha=0.0)

    path = integrate_fixed(field, initial, values["ts"], (), RK4)
    expected = (
        torch.distributions.Normal(values["w"].new_zeros(()), 1.0).log_prob(values["w"])
        + torch.distributions.Normal(path[:, 0], 0.1).log_prob(values["y"]).sum()
    ).reshape_as(actual)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    (actual_first,) = torch.autograd.grad(actual.sum(), initial, create_graph=True)
    (expected_first,) = torch.autograd.grad(expected.sum(), initial, create_graph=True)
    torch.testing.assert_close(actual_first, expected_first, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        torch.autograd.grad(actual_first.sum(), initial),
        torch.autograd.grad(expected_first.sum(), initial),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    ("grid", "code", "message"),
    [
        ((0.0, 0.0, 1.0), "ode:times", "strictly increasing or strictly decreasing"),
        ((0.0, 0.1, 1.0), "ode:non-finite", "not finite at t = 0.1"),
    ],
)
def test_scalar_rk4_reports_the_original_failure(
    grid: tuple[float, ...],
    code: str,
    message: str,
) -> None:
    # The field squares the state. The first positive step overflows.
    program = ScalarFieldProgram(instructions=(2, 1, 1), constants=(), result=2)
    initial = torch.tensor([1e200], dtype=torch.float64)
    times = torch.tensor(grid, dtype=torch.float64)

    def field(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del time, parameters
        return state.square()

    with pytest.raises(IntegrationAbort, match=message) as raised:
        scalar_solver.scalar_rk4(program, initial, times, (), field)
    assert raised.value.code == code
