"""The ``odeint`` and ``sdeint`` builtins in QVR source.

A define integrating an equation is checked against its closed form or
against the library integrator it calls; a record state, a captured
parameter, delays, adjoint gradients, stochastic paths and the
non-centred latent path of a program are each pinned; and the typing
rules refuse what they must, with their codes.
"""

from __future__ import annotations

import math
from typing import cast

import pytest
import torch
from torch.distributions import HalfNormal, Normal

from quivers._traced import TracedGraph, trace
from quivers.dsl import loads, parse
from quivers.continuous.programs import MonadicProgram
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.ode import SCHEMES, StochasticMethod, sdeint
from quivers.ode.delays import DelayedField
from quivers.ode.solvers import (
    Field,
    Method,
    Parameters,
    integrate,
    integrate_fixed,
    tableau_named,
)
from quivers.ode.tableaus import RK4
from quivers.qiec import QiecModule, invoke_entry
from quivers.qiec._scalar_field import ScalarFieldProgram
from quivers.qiec.entries import HostValue
from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.kernel_functions import FlatField
from quivers.qiec.kernels import ode as ode_kernels
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

_SOURCE = """
record Oscillator {pos : Real, vel : Real}

define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return x * (1.0 - x)

export define growth(x0 : Real[Fin 1], ts : Real[Fin 5]) : Real[Fin 5, Fin 1] !{} =
    return odeint(logistic, x0, ts, method="dopri5", rtol=1e-10, atol=1e-12)

export define growth_adjoint(x0 : Real[Fin 1], ts : Real[Fin 5]) : Real[Fin 5, Fin 1] !{} =
    return odeint(logistic, x0, ts, method="dopri5", rtol=1e-10, atol=1e-12, gradient="adjoint")

export define swing(k : Real, ts : Real[Fin 3]) : Oscillator[Fin 3] !{} =
    return odeint(spring, {pos = 1.0, vel = 0.0}, ts, method="rk4", adaptive=false, substeps=64)
where
    define spring(t : Real, s : Oscillator) : Oscillator !{} =
        return {pos = s.vel, vel = 0.0 - k * s.pos}

export define pair(ts : Real[Fin 3]) : (Real[Fin 1] * Real)[Fin 3] !{} =
    return odeint(coupled, ([1.0], 0.0), ts, method="tsit5", rtol=1e-10, atol=1e-12)
where
    define coupled(t : Real, s : Real[Fin 1] * Real) : Real[Fin 1] * Real !{} =
        let decay = s[0]
        return (0.0 - decay, decay[0])

export define delayed(a : Real[Fin 2, Fin 2], d : Real[Fin 2, Fin 2], x0 : Real[Fin 2], ts : Real[Fin 4]) : Real[Fin 4, Fin 2] !{} =
    return odeint(field, x0, ts, d, method="rk4", adaptive=false, substeps=8)
where
    define field(t : Real, x : Real[Fin 2]) : Real[Fin 2] !{} =
        return matmul(a, tanh(x)) - x

export define stiff(ts : Real[Fin 3]) : Real[Fin 3, Fin 1] !{} =
    return odeint(fast, [1.0], ts, method="rodas5p", rtol=1e-8, atol=1e-10)
where
    define fast(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
        return -1000.0 * (x - cos(t))

export define ou(theta : Real, sigma : Real, x0 : Real[Fin 3], ts : Real[Fin 4], z : Real[Fin 3, Fin 3]) : Real[Fin 4, Fin 3] !{} =
    return sdeint(drift, diffusion, x0, ts, z, scheme="milstein")
where
    define drift(t : Real, x : Real[Fin 3]) : Real[Fin 3] !{} =
        return theta * (1.0 - x)
    define diffusion(t : Real, x : Real[Fin 3]) : Real[Fin 3] !{} =
        return sigma * x
"""


@pytest.fixture(scope="module")
def module() -> QiecModule:
    checked = loads(_SOURCE).qiec
    assert checked is not None
    return checked


def _logistic(t: torch.Tensor, x0: float | torch.Tensor) -> torch.Tensor:
    return 1.0 / (1.0 + (1.0 / x0 - 1.0) * torch.exp(-t))


def _value(module: QiecModule, name: str, *arguments: HostValue) -> torch.Tensor:
    value = invoke_entry(module, name, arguments).value
    assert isinstance(value, torch.Tensor)
    return value


def test_an_adaptive_integration_matches_the_closed_form(module: QiecModule) -> None:
    ts = torch.linspace(0.0, 3.0, 5, dtype=torch.float64)
    x0 = torch.tensor([0.1], dtype=torch.float64)
    value = _value(module, "growth", x0, ts)
    assert value[0, 0] == 0.1
    torch.testing.assert_close(value[:, 0], _logistic(ts, 0.1), rtol=1e-8, atol=1e-10)


def test_adjoint_gradients_match_direct_ones(module: QiecModule) -> None:
    ts = torch.linspace(0.0, 3.0, 5, dtype=torch.float64)
    gradients = []
    for name in ("growth", "growth_adjoint"):
        x0 = torch.tensor([0.1], dtype=torch.float64, requires_grad=True)
        (gradient,) = torch.autograd.grad(_value(module, name, x0, ts).sum(), (x0,))
        gradients.append(gradient)
    # The closed form's derivative in x0, summed over the times.
    x0 = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    (exact,) = torch.autograd.grad(_logistic(ts, x0).sum(), (x0,))
    torch.testing.assert_close(gradients[0][0], exact, rtol=1e-7, atol=1e-9)
    torch.testing.assert_close(gradients[1], gradients[0], rtol=1e-6, atol=1e-8)


def test_a_record_state_and_a_captured_parameter(module: QiecModule) -> None:
    ts = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    k = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    value = invoke_entry(module, "swing", (k, ts)).value
    assert isinstance(value, tuple)
    rows = [row for row in value if isinstance(row, RuntimeRecord)]
    assert len(rows) == len(value)
    positions = torch.stack([cast(torch.Tensor, row.field("pos")) for row in rows])
    torch.testing.assert_close(
        positions.detach(), torch.cos(2.0 * ts), rtol=1e-8, atol=1e-10
    )
    # The gradient reaches the parameter the local field captures:
    # d cos(sqrt(k) t) / dk = -t sin(sqrt(k) t) / (2 sqrt(k)).
    (gradient,) = torch.autograd.grad(positions[-1], (k,))
    expected = -1.0 * math.sin(2.0) / 4.0
    assert float(gradient) == pytest.approx(expected, abs=1e-8)


def test_a_product_state(module: QiecModule) -> None:
    ts = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    value = invoke_entry(module, "pair", (ts,)).value
    assert isinstance(value, tuple)
    rows = cast(tuple[tuple[torch.Tensor, torch.Tensor], ...], value)
    decay = torch.stack([row[0][0] for row in rows])
    area = torch.stack([row[1] for row in rows])
    torch.testing.assert_close(decay, torch.exp(-ts), rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(area, 1.0 - torch.exp(-ts), rtol=1e-8, atol=1e-10)


def test_delays_integrate_the_first_order_approximation(module: QiecModule) -> None:
    generator = torch.Generator().manual_seed(2)
    a = 0.5 * torch.randn(2, 2, generator=generator, dtype=torch.float64)
    d = torch.tensor([[0.0, 0.05], [0.08, 0.0]], dtype=torch.float64)
    x0 = torch.tensor([0.3, -0.2], dtype=torch.float64)
    ts = torch.linspace(0.0, 1.5, 4, dtype=torch.float64)
    value = _value(module, "delayed", a, d, x0, ts)

    def field(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return parameters[0] @ torch.tanh(state) - state

    expected = integrate(
        DelayedField(field=field),
        x0,
        ts,
        (a, d),
        Method(tableau=tableau_named("rk4"), adaptive=False, substeps=8),
    )
    torch.testing.assert_close(value, expected, rtol=0.0, atol=1e-14)
    # The delays change the path: without them it is another solution.
    undelayed = integrate(
        field,
        x0,
        ts,
        (a,),
        Method(tableau=tableau_named("rk4"), adaptive=False, substeps=8),
    )
    assert float((value - undelayed).abs().max()) > 1e-4


def test_a_stiff_equation_by_a_rosenbrock_method(module: QiecModule) -> None:
    ts = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    value = _value(module, "stiff", ts)[:, 0]
    # x' = -1000 (x - cos t): x = cos t + sin t / 1000 + O(1e-6) after the
    # transient.
    expected = torch.cos(ts) + 1000.0 * torch.sin(ts) / (1000.0**2 + 1.0)
    torch.testing.assert_close(value[1:], expected[1:], rtol=0.0, atol=1e-6)


def test_a_stochastic_path_matches_the_library_scheme(module: QiecModule) -> None:
    generator = torch.Generator().manual_seed(5)
    theta = torch.tensor(1.2, dtype=torch.float64)
    sigma = torch.tensor(0.3, dtype=torch.float64)
    x0 = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float64)
    ts = torch.tensor([0.0, 0.1, 0.3, 0.4], dtype=torch.float64)
    z = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    value = _value(module, "ou", theta, sigma, x0, ts, z)
    expected = sdeint(
        lambda time, state, parameters: parameters[0] * (1.0 - state),
        lambda time, state, parameters: parameters[1] * state,
        x0,
        ts,
        z,
        (theta, sigma),
        StochasticMethod(scheme=SCHEMES["milstein"]),
    )
    torch.testing.assert_close(value, expected, rtol=0.0, atol=1e-14)


_LATENT = """
object Step : FinSet 20
object Time : FinSet 21
object One : FinSet 1

define drift(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return 1.5 * (0.5 - x)

define path(sigma : Real, x0 : Real[Fin 1], ts : Real[Fin 21], z : Real[Fin 20]) : Real[Fin 21, Fin 1] !{} =
    return sdeint(drift, volatility, x0, ts, map(z, w -> [w]))
where
    define volatility(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
        return 0.0 * x + sigma

object Values : Real 1

program ou(ts : Real[Fin Time], x0 : Real[Fin 1]) : One -> Values
    let sigma <- sample HalfNormal(scale=1.0)
    let z : Step <- sample Normal(loc=0.0, scale=1.0)
    let xs <- path(sigma, x0, ts, z)
    let level = map(xs, row -> row[0])
    observe y : Time <- Normal(loc=level, scale=0.1)
    return sigma

export ou
"""


def test_a_non_centred_latent_path_is_scored_and_differentiated() -> None:
    program = loads(_LATENT).morphism
    assert isinstance(program, MonadicProgram)
    generator = torch.Generator().manual_seed(21)
    ts = torch.linspace(0.0, 2.0, 21, dtype=torch.float64)
    values = {
        "ts": ts,
        "x0": torch.tensor([2.0], dtype=torch.float64),
        "sigma": torch.tensor([0.4], dtype=torch.float64, requires_grad=True),
        "z": torch.randn(20, generator=generator, dtype=torch.float64).requires_grad_(),
        "y": torch.linspace(2.0, 0.5, 21, dtype=torch.float64),
    }
    value = program.log_joint(torch.zeros(1, 1), dict(values)).reshape(())
    sigma, z = values["sigma"], values["z"]
    state, levels = values["x0"][0], [values["x0"][0]]
    for k in range(20):
        h = ts[k + 1] - ts[k]
        state = state + h * 1.5 * (0.5 - state) + h.sqrt() * sigma[0] * z[k]
        levels.append(state)
    one = torch.tensor(1.0, dtype=torch.float64)
    expected = (
        HalfNormal(one).log_prob(sigma).sum()
        + Normal(0.0 * one, one).log_prob(z).sum()
        + Normal(torch.stack(levels), 0.1 * one).log_prob(values["y"]).sum()
    )
    torch.testing.assert_close(value, expected, rtol=1e-12, atol=1e-10)
    # The latent innovations and the scale both receive gradients, so a
    # gradient-based sampler moves them.
    got = torch.autograd.grad(value, (sigma, z))
    want = torch.autograd.grad(expected, (sigma, z))
    for left, right in zip(got, want, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-10)


def test_the_centred_density_is_the_non_centred_one_less_the_log_jacobian() -> None:
    # Euler-Maruyama maps the innovations to the path triangularly, with
    # diagonal sqrt(h) g(t_k, x_k): the centred density of the path is
    # the standard normal density of z less the log of that diagonal.
    generator = torch.Generator().manual_seed(8)
    ts = torch.tensor([0.0, 0.2, 0.5, 0.6], dtype=torch.float64)
    x0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    z = torch.randn(3, 2, generator=generator, dtype=torch.float64)

    def drift(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return -state

    def diffusion(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return 0.3 + 0.1 * state.square()

    path = sdeint(
        drift,
        diffusion,
        x0,
        ts,
        z,
        (),
        StochasticMethod(scheme=SCHEMES["euler_maruyama"]),
    )
    centred = torch.zeros((), dtype=torch.float64)
    log_jacobian = torch.zeros((), dtype=torch.float64)
    for k in range(3):
        h = ts[k + 1] - ts[k]
        scale = h.sqrt() * diffusion(ts[k], path[k], ())
        loc = path[k] + h * drift(ts[k], path[k], ())
        centred = centred + Normal(loc, scale).log_prob(path[k + 1]).sum()
        log_jacobian = log_jacobian + scale.log().sum()
    non_centred = Normal(0.0, 1.0).log_prob(z).sum()
    torch.testing.assert_close(
        centred, non_centred - log_jacobian, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    ("call", "code"),
    [
        ('odeint(logistic, x0, ts, method="lsoda")', "kernel:odeint:option"),
        ('odeint(logistic, x0, ts, method="rk4", substeps=0)', "kernel:odeint:option"),
        ("odeint(x0, x0, ts)", "kernel:odeint:function"),
        ("odeint(logistic, x0, [[0.0, 1.0, 2.0]])", "kernel:odeint:times"),
        ("sdeint(logistic, logistic, x0, ts, [[1.0]])", "kernel:sdeint:innovations"),
    ],
)
def test_the_typing_rules_refuse_with_their_codes(call: str, code: str) -> None:
    source = f"""
define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{{}} =
    return x * (1.0 - x)

define use(x0 : Real[Fin 1], ts : Real[Fin 3]) : Real[Fin 3, Fin 1] !{{}} =
    return {call}
"""
    with pytest.raises(QiecDiagnosticError) as refusal:
        loads(source)
    assert refusal.value.code.startswith(code), refusal.value.code


_TRANSPILED = """
object Time : FinSet 3
object One : FinSet 1

define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return x * (1.0 - x)

object Values : Real 1

program growth(ts : Real[Fin Time], x0 : Real[Fin 1]) : One -> Values
    let xs = odeint(logistic, x0, ts, method="rk4", adaptive=false)
    let level = map(xs, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Time <- Normal(loc=level, scale=0.1)
    return w

export growth
"""


@pytest.mark.parametrize("target", sorted(available_targets()))
def test_every_target_refuses_an_integration(target: str) -> None:
    with pytest.raises(UnsupportedConstruct) as refusal:
        transpile(parse(_TRANSPILED), target=target)
    assert any("odeint" in kind for kind in refusal.value.kinds), refusal.value.kinds


def test_fixed_rk4_replays_a_matrix_state_with_live_time_and_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = """
export define path(rate : Real, ts : Real[Fin 4], x0 : Real[Fin 2, Fin 3]) : Real[Fin 4, Fin 2, Fin 3] !{} =
    return odeint(field, x0, ts, method="rk4", adaptive=false)
where
    define field(t : Real, x : Real[Fin 2, Fin 3]) : Real[Fin 2, Fin 3] !{} =
        return x * (rate - x) - t
"""
    checked = loads(source).qiec
    assert checked is not None
    field_call = FlatField.__call__
    shapes: list[torch.Size] = []
    integrator = ode_kernels._integrate_rk4
    grouped: list[bool] = []

    def observed_integrator(
        field: Field,
        initial: torch.Tensor,
        times: torch.Tensor,
        parameters: Parameters,
        *,
        stack_dim: int = -2,
        group_weights: bool = False,
    ) -> torch.Tensor:
        grouped.append(group_weights)
        return integrator(
            field,
            initial,
            times,
            parameters,
            stack_dim=stack_dim,
            group_weights=group_weights,
        )

    monkeypatch.setattr(ode_kernels, "_integrate_rk4", observed_integrator)

    def checked_field(
        field: FlatField,
        time: torch.Tensor,
        state: torch.Tensor,
        parameters: Parameters,
    ) -> torch.Tensor:
        shapes.append(state.shape)
        return field_call(field, time, state, parameters)

    monkeypatch.setattr(FlatField, "__call__", checked_field)

    def path(
        rate: torch.Tensor, times: torch.Tensor, initial: torch.Tensor
    ) -> torch.Tensor:
        return _value(checked, "path", rate, times, initial)

    rate = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    times = torch.tensor([0.5, 0.2, 0.0, -0.1], dtype=torch.float64, requires_grad=True)
    strided_initial = torch.arange(6, dtype=torch.float64).reshape(3, 2).T / 16
    initial = strided_initial.contiguous().requires_grad_()
    _, graph = trace(path, (rate, times, initial))
    assert isinstance(graph, TracedGraph), graph
    rate = (rate.detach() + 0.1).requires_grad_()
    times = (times.detach() - 0.1).requires_grad_()
    arguments = (rate, times, initial)
    actual = graph.replay(arguments)
    assert isinstance(actual, torch.Tensor)
    assert shapes and all(shape == (2, 3) for shape in shapes)
    assert grouped[-1] is True

    def field(
        time: torch.Tensor, state: torch.Tensor, parameters: Parameters
    ) -> torch.Tensor:
        return state * (parameters[0] - state) - time

    expected = integrate_fixed(field, initial.reshape(-1), times, (rate,), RK4).reshape(
        4, 2, 3
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual_gradient = torch.autograd.grad(
        actual.square().sum(), arguments, create_graph=True
    )
    expected_gradient = torch.autograd.grad(
        expected.square().sum(), arguments, create_graph=True
    )
    torch.testing.assert_close(
        actual_gradient, expected_gradient, rtol=1e-13, atol=1e-13
    )
    torch.testing.assert_close(
        torch.autograd.grad(
            torch.stack([value.sum() for value in actual_gradient]).sum(), arguments
        ),
        torch.autograd.grad(
            torch.stack([value.sum() for value in expected_gradient]).sum(), arguments
        ),
        rtol=1e-13,
        atol=1e-13,
    )

    call_count = len(shapes)
    with torch.no_grad():
        forward, forward_graph = trace(path, arguments)
        assert isinstance(forward_graph, TracedGraph), forward_graph
        new_arguments = (rate * 0.7, times + 0.1, initial - 0.1)
        recorded = forward_graph.replay(new_arguments)
        assert isinstance(recorded, torch.Tensor)
        direct = path(*new_arguments)
    assert len(shapes) > call_count
    assert grouped[-1] is False
    torch.testing.assert_close(forward, expected, rtol=0, atol=0)
    torch.testing.assert_close(recorded, direct, rtol=0, atol=0)

    call_count = len(shapes)
    with torch.no_grad(), torch.autograd.forward_ad.dual_level():
        dual_rate = torch.autograd.forward_ad.make_dual(rate, torch.ones_like(rate))
        actual_dual = path(dual_rate, times, initial)
        expected_dual = integrate_fixed(
            field, initial.reshape(-1), times, (dual_rate,), RK4
        ).reshape(4, 2, 3)
        torch.testing.assert_close(
            torch.autograd.forward_ad.unpack_dual(actual_dual),
            torch.autograd.forward_ad.unpack_dual(expected_dual),
            rtol=0,
            atol=0,
        )
    assert len(shapes) > call_count

    strided_times = torch.stack((times, times), dim=1)[:, 0]
    assert not strided_times.is_contiguous()
    strided_initial.requires_grad_()
    strided_arguments = (rate, strided_times, strided_initial)
    strided = path(*strided_arguments)
    assert grouped[-1] is False
    strided_expected = integrate_fixed(
        field, strided_initial.reshape(-1), strided_times, (rate,), RK4
    ).reshape(4, 2, 3)
    torch.testing.assert_close(strided, strided_expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(strided.square().sum(), strided_arguments),
        torch.autograd.grad(strided_expected.square().sum(), strided_arguments),
        rtol=1e-13,
        atol=1e-13,
    )


def test_a_scalar_field_with_literals_runs_in_the_native_recurrence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = loads("""import std.ode as O

object One : FinSet 1

define growth(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return x * (1.0 - x) * (0.5 * 2.0) + 0.0 * t

define final(ts : Real[Fin 5], x0 : Real[Fin 1]) : Real !{} =
    let xs <- O.rk4[1, 5](growth, x0, ts)
    return xs[4, 0]

program p(ts : Real[Fin 5], x0 : Real[Fin 1]) : One -> Int
    let v <- final(ts, x0)
    score s = v
    let point = 0
    return point

export p
""").morphism
    assert isinstance(program, MonadicProgram)
    native: list[bool] = []
    scalar = ode_kernels.scalar_rk4

    def recorded(
        field: ScalarFieldProgram,
        initial: torch.Tensor,
        times: torch.Tensor,
        parameters: Parameters,
        checked: Field,
    ) -> torch.Tensor | None:
        path = scalar(field, initial, times, parameters, checked)
        native.append(path is not None)
        return path

    monkeypatch.setattr(ode_kernels, "scalar_rk4", recorded)
    times = torch.arange(5, dtype=torch.float64) * 0.05
    actual = program.log_joint(
        torch.zeros(1, 1), {"ts": times, "x0": torch.tensor([0.1], dtype=torch.float64)}
    )
    exact = 1.0 / (1.0 + 9.0 * math.exp(-0.2))
    assert native == [True]
    assert float(actual[0]) == pytest.approx(exact, abs=1e-9)
