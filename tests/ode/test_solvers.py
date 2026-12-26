"""The integrators of ``quivers.ode.solvers`` against SciPy and closed forms.

Fixed-step methods are pinned to their observed orders of convergence on
a nonlinear, non-autonomous problem; adaptive methods to their agreement
with ``scipy.integrate.solve_ivp`` at tight tolerances, including at
requested times between steps (dense output) and on stiff problems
against SciPy's Radau method. The rejections are pinned to their codes.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.integrate
import torch

from quivers.ode import solvers as solver_runtime
from quivers.ode.solvers import (
    DenseLinearization,
    IntegrationAbort,
    Method,
    StepControl,
    integrate,
    tableau_named,
)
from quivers.ode.tableaus import EXPLICIT_TABLEAUS, ROSENBROCK_TABLEAUS

_PARAMETERS = (
    torch.tensor(1.3, dtype=torch.float64),
    torch.tensor([0.4, 0.2], dtype=torch.float64),
)


def _field(
    time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """A damped, forced nonlinear oscillator."""
    rate, damping = parameters
    first, second = state[..., 0], state[..., 1]
    return torch.stack(
        [
            second,
            -rate * torch.sin(first)
            - damping[0] * second
            + damping[1] * torch.cos(2 * time),
        ],
        dim=-1,
    )


@pytest.mark.parametrize("learn_times", [False, True])
def test_grouped_rk4_reproduces_the_trajectory_and_two_derivatives(
    learn_times: bool,
) -> None:
    """Check the state update on a decreasing grid with unequal widths."""
    initial = torch.tensor([0.3, -0.2], dtype=torch.float64, requires_grad=True)
    parameters = tuple(value.clone().requires_grad_() for value in _PARAMETERS)
    times = torch.tensor(
        [0.5, 0.24, 0.11, -0.12], dtype=torch.float64, requires_grad=learn_times
    )
    inputs = (initial, *parameters, times) if learn_times else (initial, *parameters)

    def run(grouped: bool) -> tuple[torch.Tensor, ...]:
        path = solver_runtime._integrate_rk4(
            _field, initial, times, parameters, group_weights=grouped
        )
        first = torch.autograd.grad(path.square().sum(), inputs, create_graph=True)
        second = torch.autograd.grad(sum(value.sum() for value in first), inputs)
        return (path, *first, *second)

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


def test_grouped_rk4_worker_keeps_the_graph_alive_in_sections(monkeypatch):
    """Retain every interval's node without changing the stack axis or gradient."""
    initial = torch.tensor([[0.3, -0.2]], dtype=torch.float64, requires_grad=True)
    times = torch.linspace(
        0, 1, 2 * solver_runtime._RELEASE_INTERVAL + 2, dtype=torch.float64
    )

    def run(worker):
        monkeypatch.setattr(solver_runtime, "_WORKER", worker)
        path = solver_runtime._integrate_rk4(
            _field, initial, times, _PARAMETERS, group_weights=True, stack_dim=0
        )
        assert path.shape == (len(times), 1, 2)
        assert path.grad_fn is not None
        nodes = path.grad_fn.metadata.get("quivers.ode.anchors", [])
        assert len(nodes) == (2 if worker else 0)
        (gradient,) = torch.autograd.grad(path.square().sum(), initial)
        return path.detach(), gradient

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@pytest.mark.parametrize("width", [3, 8, 32, 33])
def test_worker_stage_combination_preserves_tensor_order(width: int):
    """Check the native width boundary and the tensor fallback."""
    scale = torch.tensor(-0.03125, dtype=torch.float64)
    generator = torch.Generator().manual_seed(width)
    base, *stages = torch.randn(5, width, dtype=torch.float64, generator=generator)
    weights = solver_runtime.RK4.b
    update = solver_runtime.weighted_update_cpu()(base, scale, stages, weights)
    assert (update is None) == (width > 32)
    actual = solver_runtime._combine_small(base, scale, weights, stages)
    expected = solver_runtime._combine(base, scale, weights, stages)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _numpy_field(time: float, state: np.ndarray) -> np.ndarray:
    return _field(torch.tensor(time), torch.from_numpy(state), _PARAMETERS).numpy()


_INITIAL = np.array([1.0, -0.5])
_TIMES = np.array([0.0, 0.7, 1.9, 3.0])


def _reference(times: np.ndarray = _TIMES) -> np.ndarray:
    solution = scipy.integrate.solve_ivp(
        _numpy_field,
        (times[0], times[-1]),
        _INITIAL,
        method="DOP853",
        t_eval=times,
        rtol=1e-13,
        atol=1e-14,
    )
    return solution.y.T


def _solve(method: Method, times: np.ndarray = _TIMES) -> np.ndarray:
    return integrate(
        _field, torch.from_numpy(_INITIAL), torch.from_numpy(times), _PARAMETERS, method
    ).numpy()


def _observed_order(name: str, substeps: tuple[int, ...]) -> float:
    reference = _reference()
    errors = [
        np.abs(
            _solve(Method(tableau=tableau_named(name), adaptive=False, substeps=count))
            - reference
        ).max()
        for count in substeps
    ]
    return float(-np.polyfit(np.log(substeps), np.log(errors), 1)[0])


@pytest.mark.parametrize("name", sorted(EXPLICIT_TABLEAUS))
def test_fixed_step_order(name: str) -> None:
    order = EXPLICIT_TABLEAUS[name].order
    # Fifth-order pairs reach their asymptotic regime from 16 substeps.
    counts = {5: (16, 32, 64), 4: (8, 16, 32)}.get(order, (32, 64, 128))
    observed = _observed_order(name, counts)
    assert order - 0.12 < observed < order + 0.3, observed


@pytest.mark.parametrize(("name", "order"), [("rodas5p", 5), ("ros34pw3", 4)])
def test_rosenbrock_fixed_step_order_with_the_exact_jacobian(
    name: str, order: int
) -> None:
    # ros34pw3 is a W-method of order 3 that reaches order 4 when its
    # Jacobian is exact.
    observed = _observed_order(name, (8, 16, 32))
    assert order - 0.15 < observed < order + 0.4, observed


def test_w_method_keeps_order_three_with_an_inexact_jacobian() -> None:
    def wrong(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del time, parameters
        return torch.tensor([[0.3, 1.2], [-0.4, -0.9]]).expand(*state.shape[:-1], 2, 2)

    reference = _reference()
    counts = (16, 32, 64)
    errors = []
    for count in counts:
        method = Method(
            tableau=ROSENBROCK_TABLEAUS["ros34pw3"], adaptive=False, substeps=count
        )
        result = integrate(
            _field,
            torch.from_numpy(_INITIAL),
            torch.from_numpy(_TIMES),
            _PARAMETERS,
            method,
            DenseLinearization(jacobian=wrong),
        ).numpy()
        errors.append(np.abs(result - reference).max())
    observed = -np.polyfit(np.log(counts), np.log(errors), 1)[0]
    assert 2.85 < observed < 3.4, observed
    # rodas5p is not a W-method: the same Jacobian costs it its order.
    wrong_rodas = [
        np.abs(
            integrate(
                _field,
                torch.from_numpy(_INITIAL),
                torch.from_numpy(_TIMES),
                _PARAMETERS,
                Method(
                    tableau=ROSENBROCK_TABLEAUS["rodas5p"],
                    adaptive=False,
                    substeps=count,
                ),
                DenseLinearization(jacobian=wrong),
            ).numpy()
            - reference
        ).max()
        for count in counts
    ]
    assert -np.polyfit(np.log(counts), np.log(wrong_rodas), 1)[0] < 3.5


# The largest error against DOP853 at rtol 1e-8, atol 1e-10, pinned about
# a factor of three above what each method reaches.
_ADAPTIVE_BOUNDS = {
    "bosh3": 2e-7,
    "dopri5": 3e-8,
    "tsit5": 3e-8,
    "rodas5p": 1e-8,
    "ros34pw3": 3e-8,
}


@pytest.mark.parametrize("name", sorted(_ADAPTIVE_BOUNDS))
def test_adaptive_agrees_with_scipy(name: str) -> None:
    times = np.linspace(0.0, 3.0, 41)
    method = Method(
        tableau=tableau_named(name), control=StepControl(rtol=1e-8, atol=1e-10)
    )
    error = np.abs(_solve(method, times) - _reference(times)).max()
    assert error < _ADAPTIVE_BOUNDS[name], error


@pytest.mark.parametrize("name", ["dopri5", "tsit5", "bosh3", "rodas5p"])
def test_dense_output_between_steps(name: str) -> None:
    # Far more requested times than steps: almost every output is
    # interpolated, and must stay within the tolerance's reach.
    times = np.linspace(0.0, 3.0, 601)
    loose = Method(
        tableau=tableau_named(name), control=StepControl(rtol=1e-6, atol=1e-8)
    )
    error = np.abs(_solve(loose, times) - _reference(times)).max()
    coarse = np.abs(_solve(loose, _TIMES) - _reference()).max()
    assert error < 10 * max(coarse, 1e-7), (error, coarse)


def test_decreasing_times_integrate_backward() -> None:
    forward = _solve(
        Method(
            tableau=tableau_named("dopri5"), control=StepControl(rtol=1e-10, atol=1e-12)
        )
    )
    backward = integrate(
        _field,
        torch.from_numpy(forward[-1]),
        torch.from_numpy(_TIMES[::-1].copy()),
        _PARAMETERS,
        Method(
            tableau=tableau_named("tsit5"), control=StepControl(rtol=1e-10, atol=1e-12)
        ),
    ).numpy()
    np.testing.assert_allclose(backward[::-1], forward, atol=2e-8)


def test_leading_axes_are_independent_problems() -> None:
    initial = torch.tensor([[1.0, -0.5], [0.2, 0.3], [-1.0, 0.0]])
    method = Method(
        tableau=tableau_named("dopri5"), control=StepControl(rtol=1e-9, atol=1e-11)
    )
    joint = integrate(_field, initial, torch.from_numpy(_TIMES), _PARAMETERS, method)
    assert joint.shape == (3, 4, 2)
    for row in range(3):
        alone = integrate(
            _field, initial[row], torch.from_numpy(_TIMES), _PARAMETERS, method
        )
        # The shared steps are chosen for the worst problem, so each row is
        # at least as accurate as alone; both are within the tolerance.
        np.testing.assert_allclose(joint[row].numpy(), alone.numpy(), atol=1e-7)


def test_linear_system_matches_the_matrix_exponential() -> None:
    matrix = torch.tensor([[-0.5, 2.0], [-2.0, -0.5]])

    def linear(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del time
        return state @ parameters[0].T

    times = torch.linspace(0.0, 4.0, 9)
    initial = torch.tensor([1.0, 0.0])
    exact = torch.stack(
        [torch.linalg.matrix_exp(matrix * time) @ initial for time in times]
    )
    for name in ("dopri5", "tsit5", "rodas5p"):
        result = integrate(
            linear,
            initial,
            times,
            (matrix,),
            Method(
                tableau=tableau_named(name), control=StepControl(rtol=1e-10, atol=1e-12)
            ),
        )
        torch.testing.assert_close(result, exact, atol=5e-9, rtol=0.0)


def _robertson(
    time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    del time, parameters
    first, second, third = state[..., 0], state[..., 1], state[..., 2]
    return torch.stack(
        [
            -0.04 * first + 1e4 * second * third,
            0.04 * first - 1e4 * second * third - 3e7 * second**2,
            3e7 * second**2,
        ],
        dim=-1,
    )


def test_stiff_robertson_agrees_with_radau() -> None:
    times = np.array([0.0, 0.4, 4.0, 40.0, 400.0, 4000.0])
    initial = np.array([1.0, 0.0, 0.0])
    reference = scipy.integrate.solve_ivp(
        lambda time, state: _robertson(
            torch.tensor(time), torch.from_numpy(state), ()
        ).numpy(),
        (0.0, 4000.0),
        initial,
        method="Radau",
        t_eval=times,
        rtol=1e-11,
        atol=1e-14,
    ).y.T
    for name, bound in (("rodas5p", 2e-7), ("ros34pw3", 2e-6)):
        result = integrate(
            _robertson,
            torch.from_numpy(initial),
            torch.from_numpy(times),
            (),
            Method(
                tableau=ROSENBROCK_TABLEAUS[name],
                control=StepControl(rtol=1e-7, atol=1e-11, max_steps=3000),
            ),
        ).numpy()
        scaled = np.abs(result - reference) / (np.abs(reference) + 1e-6)
        assert scaled.max() < bound * 1e3, (name, scaled.max())
        np.testing.assert_allclose(result.sum(axis=1), 1.0, atol=1e-9)


def test_explicit_method_exhausts_its_steps_on_a_stiff_problem() -> None:
    with pytest.raises(IntegrationAbort, match="steps reached") as caught:
        integrate(
            _robertson,
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.0, 400.0]),
            (),
            Method(
                tableau=tableau_named("dopri5"), control=StepControl(max_steps=2000)
            ),
        )
    assert caught.value.code == "ode:max-steps"


def test_van_der_pol_with_large_stiffness() -> None:
    mu = 1000.0

    def van_der_pol(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del time, parameters
        first, second = state[..., 0], state[..., 1]
        return torch.stack([second, mu * (1 - first**2) * second - first], dim=-1)

    times = np.linspace(0.0, 3000.0, 7)
    reference = scipy.integrate.solve_ivp(
        lambda time, state: van_der_pol(
            torch.tensor(time), torch.from_numpy(state), ()
        ).numpy(),
        (0.0, 3000.0),
        [2.0, 0.0],
        method="Radau",
        t_eval=times,
        rtol=1e-10,
        atol=1e-10,
    ).y.T
    result = integrate(
        van_der_pol,
        torch.tensor([2.0, 0.0]),
        torch.from_numpy(times),
        (),
        Method(
            tableau=ROSENBROCK_TABLEAUS["rodas5p"],
            control=StepControl(rtol=1e-8, atol=1e-8, max_steps=20000),
        ),
    ).numpy()
    np.testing.assert_allclose(result[:, 0], reference[:, 0], atol=1e-5)


@pytest.mark.parametrize("substeps", [1, 4])
def test_times_gradient_of_a_fixed_step_solution(substeps: int) -> None:
    times = torch.tensor([0.0, 0.7, 1.9, 3.0], requires_grad=True)
    method = Method(tableau=tableau_named("rk4"), adaptive=False, substeps=substeps)
    initial = torch.from_numpy(_INITIAL)
    (gradient,) = torch.autograd.grad(
        integrate(_field, initial, times, _PARAMETERS, method).sum(), times
    )
    for index in range(4):
        shift = torch.zeros(4)
        shift[index] = 1e-6
        up = integrate(
            _field, initial, times.detach() + shift, _PARAMETERS, method
        ).sum()
        down = integrate(
            _field, initial, times.detach() - shift, _PARAMETERS, method
        ).sum()
        assert math.isclose(
            float(gradient[index]), float((up - down) / 2e-6), abs_tol=1e-6
        )


def _code(call: object) -> str:
    with pytest.raises(IntegrationAbort) as caught:
        assert callable(call)
        call()
    return caught.value.code


def _run(
    times: list[float],
    method: Method,
    field: object = _field,
    initial: list[float] | None = None,
) -> torch.Tensor:
    return integrate(
        field,  # type: ignore[arg-type]
        torch.tensor(initial if initial is not None else list(_INITIAL)),
        torch.tensor(times),
        _PARAMETERS,
        method,
    )


_DOPRI = Method(tableau=EXPLICIT_TABLEAUS["dopri5"])


@pytest.mark.parametrize(
    ("times", "method", "code"),
    [
        ([0.0, 1.0, 0.5], _DOPRI, "ode:times"),
        ([0.0, 1.0, 1.0], _DOPRI, "ode:times"),
        ([0.0, math.nan], _DOPRI, "ode:times"),
        ([0.0, 1.0], Method(tableau=EXPLICIT_TABLEAUS["rk4"]), "ode:method"),
        (
            [0.0, 1.0],
            Method(tableau=EXPLICIT_TABLEAUS["rk4"], adaptive=False, substeps=0),
            "ode:options",
        ),
        (
            [0.0, 1.0],
            Method(tableau=EXPLICIT_TABLEAUS["dopri5"], control=StepControl(rtol=0.0)),
            "ode:options",
        ),
        (
            [0.0, 1.0],
            Method(
                tableau=EXPLICIT_TABLEAUS["dopri5"], control=StepControl(min_factor=1.5)
            ),
            "ode:options",
        ),
        (
            [0.0, 1.0],
            Method(
                tableau=EXPLICIT_TABLEAUS["dopri5"], control=StepControl(max_steps=3)
            ),
            "ode:max-steps",
        ),
    ],
)
def test_rejections(times: list[float], method: Method, code: str) -> None:
    assert _code(lambda: _run(times, method)) == code


def test_times_must_be_one_axis() -> None:
    with pytest.raises(IntegrationAbort) as caught:
        integrate(
            _field, torch.from_numpy(_INITIAL), torch.zeros(2, 2), _PARAMETERS, _DOPRI
        )
    assert caught.value.code == "ode:times"


def test_unknown_method_is_refused() -> None:
    with pytest.raises(IntegrationAbort, match="no method") as caught:
        tableau_named("rk7")
    assert caught.value.code == "ode:method"


def test_complex_finiteness_is_checked_on_the_components() -> None:
    def zero_field(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del time, parameters
        return torch.zeros_like(state)

    initial = torch.tensor([1.7e308 + 1.7e308j], dtype=torch.complex128)
    times = torch.tensor([0.0, 1.0])
    method = Method(tableau=tableau_named("rk4"), adaptive=False)

    result = integrate(zero_field, initial, times, (), method)

    torch.testing.assert_close(result, initial.expand(2, 1), rtol=0, atol=0)


def test_blowup_is_refused_as_non_finite() -> None:
    def blowup(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del time, parameters
        return state**2

    # Euler from 1e100 squares past the largest double on its second step.
    fixed = Method(tableau=EXPLICIT_TABLEAUS["euler"], adaptive=False, substeps=1)
    assert (
        _code(lambda: _run([0.0, 1.0, 2.0], fixed, blowup, [1e100])) == "ode:non-finite"
    )
    adaptive = Method(
        tableau=EXPLICIT_TABLEAUS["dopri5"], control=StepControl(max_steps=100_000)
    )
    # y' = y^2 from y(0) = 1 leaves every bound at t = 1: the adaptive
    # integrator shrinks its step until it underflows.
    assert _code(lambda: _run([0.0, 2.0], adaptive, blowup, [1.0])) in {
        "ode:step-underflow",
        "ode:non-finite",
    }


def test_singular_linearization_is_refused() -> None:
    # W = I / (gamma h) - J is singular when J = 1 / (gamma h).
    tableau = ROSENBROCK_TABLEAUS["ros34pw3"]
    rate = 1.0 / tableau.gamma

    def linear(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del time, parameters
        return rate * state

    method = Method(tableau=tableau, adaptive=False, substeps=1)
    assert _code(lambda: _run([0.0, 1.0], method, linear, [1.0])) == "ode:singular"


def test_native_rk4_aborts_at_the_first_invalid_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = solver_runtime.finite_state_cpu()
    checked: list[bool | None] = []

    def finite(state: torch.Tensor) -> bool | None:
        answer = native(state)
        checked.append(answer)
        return answer

    def field(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        fill = 0.0 if float(time) < 0.5 else math.nan
        return torch.full_like(state, fill)

    monkeypatch.setattr(solver_runtime, "finite_state_cpu", lambda: finite)
    initial = torch.ones(2, dtype=torch.float64)
    times = torch.tensor([0.0, 0.25, 0.5, 1.0], dtype=torch.float64)
    method = Method(tableau=EXPLICIT_TABLEAUS["rk4"], adaptive=False)
    with pytest.raises(IntegrationAbort, match="not finite at t = 0.5") as caught:
        integrate(field, initial, times, (), method)
    assert caught.value.code == "ode:non-finite"
    assert checked == [True, False]


@pytest.mark.parametrize("width", [1, 2])
def test_native_adaptive_checks_preserve_trajectory_and_derivatives(
    monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    native = solver_runtime.small_error_ratio_cpu()
    calls: list[float | None] = []
    weighted_update = solver_runtime.weighted_update_cpu()
    combinations: list[bool] = []

    def update(
        base: torch.Tensor | None,
        scale: torch.Tensor,
        stages: list[torch.Tensor],
        weights: tuple[float, ...],
    ) -> torch.Tensor | None:
        result = weighted_update(base, scale, stages, weights)
        combinations.append(result is not None)
        return result

    monkeypatch.setattr(solver_runtime, "weighted_update_cpu", lambda: update)

    def error_ratio(
        before: torch.Tensor,
        after: torch.Tensor,
        error: torch.Tensor,
        rtol: float,
        atol: float,
    ) -> float | None:
        ratio = native(before, after, error, rtol, atol)
        calls.append(ratio)
        return ratio

    def field(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return time + state * (parameters[0] - state)

    monkeypatch.setattr(solver_runtime, "small_error_ratio_cpu", lambda: error_ratio)
    initial = torch.linspace(0.2, 0.3, width, dtype=torch.float64, requires_grad=True)
    times = torch.tensor(
        [0.5, 0.24, 0.11, -0.12], dtype=torch.float64, requires_grad=True
    )
    rate = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
    method = Method(tableau=EXPLICIT_TABLEAUS["dopri5"], control=StepControl(rtol=1e-9))
    actual = integrate(field, initial, times, (rate,), method)
    assert calls and all(ratio is not None for ratio in calls)
    assert not combinations
    with torch.no_grad():
        forward = integrate(field, initial, times, (rate,), method)
    assert combinations and all(combinations)

    monkeypatch.setattr(solver_runtime, "native_modes", lambda: False)
    expected = integrate(field, initial, times, (rate,), method)
    with torch.no_grad():
        torch.testing.assert_close(
            forward, integrate(field, initial, times, (rate,), method), rtol=0, atol=0
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    operands = (initial, times, rate)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), operands),
        torch.autograd.grad(expected.square().sum(), operands),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "variant", ["strided", "float32", "negative-view", "unused-sparse", "nonfinite"]
)
def test_adaptive_stage_combination_preserves_tensor_semantics(variant: str) -> None:
    stage = torch.arange(4, dtype=torch.float64)
    if variant == "strided":
        stage = stage[::2]
    elif variant == "float32":
        stage = stage[:2].float()
    elif variant == "negative-view":
        stage = torch._neg_view(stage[:2])
    elif variant == "nonfinite":
        stage = torch.tensor([math.inf, -math.inf], dtype=torch.float64)
    else:
        stage = stage[:2]
    stages = [stage, -stage, stage]
    weights = (1.0, 0.5, -1.0)
    if variant == "unused-sparse":
        stages.insert(0, stage.to_sparse())
        weights = (0.0, *weights)
    step = torch.tensor(-0.1, dtype=stage.dtype)
    with torch.no_grad():
        actual = solver_runtime._combine_small(stage, step, weights, stages)
        expected = solver_runtime._combine(stage, step, weights, stages)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_adaptive_native_stages_preserve_nonfinite_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def field(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return torch.full_like(state, math.nan)

    initial = torch.ones(2, dtype=torch.float64)
    times = torch.tensor([0.0, 1.0], dtype=torch.float64)
    method = Method(
        tableau=EXPLICIT_TABLEAUS["dopri5"],
        control=StepControl(first_step=0.25, max_steps=3),
    )
    with torch.no_grad():
        with pytest.raises(IntegrationAbort, match="3 steps reached t = 0") as native:
            integrate(field, initial, times, (), method)
        monkeypatch.setattr(solver_runtime, "native_modes", lambda: False)
        with pytest.raises(IntegrationAbort, match="3 steps reached t = 0") as tensor:
            integrate(field, initial, times, (), method)
    assert native.value.code == tensor.value.code == "ode:max-steps"
