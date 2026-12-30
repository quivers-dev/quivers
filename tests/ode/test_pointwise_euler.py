"""Checked pointwise Euler programs and their differentiable replay."""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.ode import _pointwise_euler as native
from quivers.ode.sde import SCHEMES, StochasticMethod, sdeint
from quivers.ode.solvers import Field, IntegrationAbort
from quivers.qiec._scalar_field import ScalarFieldProgram

_SOURCE = """
object One : FinSet 1
object Path : FinSet 3

define trajectory(theta : {rate_type}, sigma : Real, x0 : Real[Fin 3], ts : Real[Fin 5], noise : Real[Fin 4, Fin 3]) : Real[Fin 5, Fin 3] !{{}} =
    return sdeint(drift, diffusion, x0, ts, noise, scheme="euler_maruyama")
where
    define drift(t : Real, x : Real[Fin 3]) : Real[Fin 3] !{{}} =
        return {drift}
    define diffusion(t : Real, x : Real[Fin 3]) : Real[Fin 3] !{{}} =
        return {diffusion}

program score(theta : {rate_type}, sigma : Real, x0 : Real[Fin Path], ts : Real[Fin 5], noise : Real[Fin 4, Fin Path]) : One -> Real 1
    let path <- trajectory(theta, sigma, x0, ts, noise)
    let final = path[4]
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Path <- Normal(loc=final, scale=0.5)
    return w

export score
"""

_METHOD = StochasticMethod(scheme=SCHEMES["euler_maruyama"])


def _linear_drift(time, state, parameters):
    del time
    return parameters[0] * (1.0 - state)


def _additive(time, state, parameters):
    del time
    return 0.0 * state + parameters[1]


def _nonlinear_drift(time, state, parameters):
    return (state - parameters[0]) * state - time


def _state_diffusion(time, state, parameters):
    del time
    return parameters[1] - state


def _score(
    model: MonadicProgram,
    points: tuple[torch.Tensor, ...],
    draw: torch.Tensor,
    response: torch.Tensor,
) -> torch.Tensor:
    values: dict[str, torch.Tensor] = {
        name: value
        for name, value in zip(
            ("theta", "sigma", "x0", "ts", "noise"), points, strict=True
        )
    }
    values.update(w=draw, y=response)
    return model.log_joint(draw.new_zeros(1, 1), values).squeeze()


def _reference(
    drift: Field,
    diffusion: Field,
    points: tuple[torch.Tensor, ...],
    draw: torch.Tensor,
    response: torch.Tensor,
) -> torch.Tensor:
    theta, sigma, initial, times, noise = points
    trajectory = sdeint(
        drift, diffusion, initial, times, noise, (theta, sigma), _METHOD
    )
    return (
        Normal(draw.new_zeros(()), 1.0).log_prob(draw)
        + Normal(trajectory[-1], 0.5).log_prob(response).sum()
    )


@pytest.mark.parametrize(
    ("rate_type", "theta", "drift_text", "diffusion_text", "drift", "diffusion"),
    [
        ("Real", 1.4, "theta * (1.0 - x)", "0.0 * x + sigma", _linear_drift, _additive),
        (
            "Real[Fin 3]",
            [0.1, 0.7, -0.4],
            "(x - theta) * x - t",
            "sigma - x",
            _nonlinear_drift,
            _state_diffusion,
        ),
    ],
)
def test_native_euler_replays_new_inputs_and_differentiates(
    monkeypatch: pytest.MonkeyPatch,
    rate_type: str,
    theta: float | list[float],
    drift_text: str,
    diffusion_text: str,
    drift: Field,
    diffusion: Field,
) -> None:
    calls = 0
    adjoints = 0
    original_path = native._forward
    original_adjoint = native._adjoint

    def count_path(*arguments):
        nonlocal calls
        calls += 1
        return original_path(*arguments)

    def count_adjoint(*arguments):
        nonlocal adjoints
        adjoints += 1
        return original_adjoint(*arguments)

    monkeypatch.setattr(native, "_forward", count_path)
    monkeypatch.setattr(native, "_adjoint", count_adjoint)
    model = loads(
        _SOURCE.format(rate_type=rate_type, drift=drift_text, diffusion=diffusion_text)
    ).morphism
    assert isinstance(model, MonadicProgram)
    dtype = torch.float64
    terms = (
        torch.tensor(theta, dtype=dtype),
        torch.tensor(0.6, dtype=dtype),
        torch.tensor([0.2, -0.1, 0.4], dtype=dtype),
        torch.tensor([0.0, 0.17, 0.2, 0.43, 0.51], dtype=dtype),
        torch.randn(4, 3, dtype=dtype, generator=torch.Generator().manual_seed(91)),
    )
    points = tuple(value.requires_grad_() for value in terms)
    draw = torch.tensor(0.3, dtype=dtype)
    response = torch.tensor([0.1, 0.7, -0.2], dtype=dtype)
    actual = _score(model, points, draw, response)
    expected = _reference(drift, diffusion, points, draw, response)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        torch.autograd.grad(actual, points),
        torch.autograd.grad(expected, points),
        rtol=1e-11,
        atol=1e-11,
    )
    assert (calls, adjoints) == (1, 1)

    def reject_reconstruction(*_arguments):
        raise AssertionError("replay rebuilt the pointwise Euler program")

    monkeypatch.setattr(native.EulerFields, "__init__", reject_reconstruction)
    replay = tuple((value.detach() + 0.05).requires_grad_() for value in points)
    actual = _score(model, replay, draw, response)
    expected = _reference(drift, diffusion, replay, draw, response)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    gradient = torch.autograd.grad(actual, replay, create_graph=True)
    assert (calls, adjoints) == (2, 1)
    expected_gradient = torch.autograd.grad(expected, replay, create_graph=True)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(
        torch.autograd.grad(
            sum((term.square().sum() for term in gradient), actual.new_zeros(())),
            replay,
        ),
        torch.autograd.grad(
            sum(
                (term.square().sum() for term in expected_gradient),
                expected.new_zeros(()),
            ),
            replay,
        ),
        rtol=1e-11,
        atol=1e-11,
    )


@pytest.mark.parametrize(
    ("grid", "code", "message"),
    [
        ((1.0, 0.5, 0.0), "ode:times", "runs forward in time"),
        ((0.0, 0.25, 1.0), "ode:non-finite", "not finite at t = 0.25"),
    ],
)
def test_pointwise_euler_preserves_typed_failure(grid, code, message) -> None:
    square = ScalarFieldProgram(instructions=(2, 1, 1), constants=(), result=2)
    fields = native.EulerFields(square, square, 0, 0)
    initial = torch.tensor([1e200, 0.1], dtype=torch.float64)
    times = torch.tensor(grid, dtype=torch.float64)
    noise = torch.ones((2, 2), dtype=torch.float64)

    def sequential(start, at, normals, held):
        raise AssertionError("the pointwise solver declined the checked operands")

    with pytest.raises(IntegrationAbort, match=message) as raised:
        native.pointwise_euler(fields, initial, times, noise, (), sequential)
    assert raised.value.code == code
