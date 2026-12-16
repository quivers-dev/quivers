"""Adjoint sensitivities against direct differentiation and closed forms.

The adjoint method solves a continuous equation for the gradient, so it
agrees with differentiating through the integrator's steps up to the
integration error. The bound on their disagreement is derived from the
tolerance (or the step) and from how much the forward and the adjoint
flows amplify an error, measured by the Jacobian's logarithmic norms
along the solution.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from quivers.ode.adjoint import _JointField, odeint
from quivers.ode.solvers import IntegrationAbort, Method, StepControl, tableau_named

torch.set_default_dtype(torch.float64)


def _field(
    time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    rate, coupling = parameters
    first, second = state[..., 0], state[..., 1]
    return torch.stack(
        [
            coupling[0] * second,
            -rate * first + 0.3 * torch.sin(time) * second - coupling[1] * second**3,
        ],
        dim=-1,
    )


def _gradients(method: Method, weights: torch.Tensor) -> tuple[torch.Tensor, ...]:
    rate = torch.tensor(2.0, requires_grad=True)
    coupling = torch.tensor([1.1, 0.2], requires_grad=True)
    initial = torch.tensor([[1.0, 0.0], [0.5, 0.3]], requires_grad=True)
    times = torch.linspace(0.2, 3.0, 6).requires_grad_()
    states = odeint(_field, initial, times, (rate, coupling), method)
    loss = (states**2 * weights).sum()
    return torch.autograd.grad(loss, (rate, coupling, initial, times))


_WEIGHTS = torch.arange(1.0, 7.0).unsqueeze(-1)


_TIMES = (0.2, 3.0)
_SUBSTEPS = 40
_RTOL = 1e-9


def _amplification() -> float:
    """How much the forward and the adjoint flows grow a perturbation.

    A perturbation of a solution grows at most as ``exp(mu T)`` over a
    span ``T``, for ``mu`` the largest logarithmic norm (the top
    eigenvalue of the symmetric part) of the Jacobian along the solution,
    and the adjoint's at most as ``exp(mu' T)``, for ``mu'`` that of the
    negated transpose. Both are taken over the reference solution.
    """
    rate, coupling = torch.tensor(2.0), torch.tensor([1.1, 0.2])
    times = torch.linspace(*_TIMES, 400)
    states = odeint(
        _field,
        torch.tensor([[1.0, 0.0], [0.5, 0.3]]),
        times,
        (rate, coupling),
        Method(tableau=tableau_named("dopri5"), control=StepControl(rtol=1e-10)),
    )
    worst_forward = worst_adjoint = -math.inf
    # The solution has the problems first and the times next.
    for position, time in enumerate(times):
        for state in states[..., position, :]:
            jacobian = torch.autograd.functional.jacobian(
                lambda point: _field(time, point, (rate, coupling)), state
            )
            symmetric = 0.5 * (jacobian + jacobian.T)
            eigenvalues = torch.linalg.eigvalsh(symmetric)
            worst_forward = max(worst_forward, float(eigenvalues.max()))
            worst_adjoint = max(worst_adjoint, float(-eigenvalues.min()))
    span = _TIMES[1] - _TIMES[0]
    return math.exp(worst_forward * span) + math.exp(worst_adjoint * span)


_AMPLIFICATION = _amplification()


def _bound(adaptive: bool, gradient: torch.Tensor) -> float:
    """The largest disagreement the integration error allows.

    Each gradient is the exact one plus the global error of the solves it
    takes: the forward solve and, for the adjoint, the backward one. A
    local error of relative size ``e`` grows by at most the flows'
    amplification, so each gradient is within ``A e |g|`` of the exact
    one, for ``|g|`` the gradient's size; ``e`` is the relative tolerance
    for an adaptive method and ``h^4`` for the classical method at step
    ``h``.
    """
    if adaptive:
        error = _RTOL
    else:
        step = (_TIMES[1] - _TIMES[0]) / 5 / _SUBSTEPS
        error = step**4
    return _AMPLIFICATION * error * float(gradient.abs().max())


def _method(name: str, adaptive: bool, gradient: str) -> Method:
    return Method(
        tableau=tableau_named(name),
        adaptive=adaptive,
        substeps=_SUBSTEPS,
        control=StepControl(rtol=_RTOL, atol=_RTOL * 1e-2),
        gradient="adjoint" if gradient == "adjoint" else "direct",
    )


@pytest.mark.parametrize(
    ("name", "adaptive"),
    [
        ("dopri5", True),
        ("tsit5", True),
        ("rk4", False),
        ("rodas5p", True),
        ("ros34pw3", True),
    ],
)
def test_adjoint_agrees_with_direct(name: str, adaptive: bool) -> None:
    direct = _gradients(_method(name, adaptive, "direct"), _WEIGHTS)
    adjoint = _gradients(_method(name, adaptive, "adjoint"), _WEIGHTS)
    # The state and parameter gradients agree to the integration error;
    # the time gradients of the direct method differentiate the dense
    # output at fixed steps, so they agree to the interpolant's accuracy.
    for left, right in zip(direct[:3], adjoint[:3], strict=True):
        torch.testing.assert_close(left, right, atol=_bound(adaptive, left), rtol=0.0)
    torch.testing.assert_close(direct[3], adjoint[3], atol=2e-3, rtol=0.0)


def test_a_dropped_jacobian_transpose_term_fails_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bound rejects an adjoint that omits ``-a^T df/dy``."""
    original = _JointField.__call__

    def mutated(
        self: _JointField,
        time: torch.Tensor,
        joint: torch.Tensor,
        unused: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        derivative = original(self, time, joint, unused)
        state, adjoint, parts = self.layout.unpack(derivative)
        return self.layout.pack(state, torch.zeros_like(adjoint), parts)

    direct = _gradients(_method("dopri5", True, "direct"), _WEIGHTS)
    monkeypatch.setattr(_JointField, "__call__", mutated)
    adjoint = _gradients(_method("dopri5", True, "adjoint"), _WEIGHTS)
    assert any(
        float((left - right).abs().max()) > _bound(True, left)
        for left, right in zip(direct[:3], adjoint[:3], strict=True)
    )


def test_adjoint_time_gradient_is_the_exact_derivative() -> None:
    method = Method(
        tableau=tableau_named("dopri5"),
        control=StepControl(rtol=1e-11, atol=1e-13),
        gradient="adjoint",
    )
    parameters = (torch.tensor(2.0), torch.tensor([1.1, 0.2]))
    initial = torch.tensor([1.0, 0.0])
    times = torch.tensor([0.2, 0.9, 1.7, 3.0], requires_grad=True)
    weights = torch.arange(1.0, 5.0).unsqueeze(-1)
    loss = (odeint(_field, initial, times, parameters, method) ** 2 * weights).sum()
    (gradient,) = torch.autograd.grad(loss, times)
    for index in range(4):
        shift = torch.zeros(4)
        shift[index] = 1e-5
        up = (
            odeint(_field, initial, times.detach() + shift, parameters, method) ** 2
            * weights
        ).sum()
        down = (
            odeint(_field, initial, times.detach() - shift, parameters, method) ** 2
            * weights
        ).sum()
        assert math.isclose(
            float(gradient[index]), float((up - down) / 2e-5), abs_tol=2e-6
        )


def test_adjoint_matches_the_closed_form() -> None:
    # y' = -k y, y(t) = y0 exp(-k t): dL/dk and dL/dy0 of L = sum_k y(t_k).
    def decay(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del time
        return -parameters[0] * state

    rate = torch.tensor(0.7, requires_grad=True)
    initial = torch.tensor([2.0, -1.0], requires_grad=True)
    times = torch.tensor([0.0, 0.5, 1.5, 4.0])
    for name in ("dopri5", "rodas5p"):
        method = Method(
            tableau=tableau_named(name),
            control=StepControl(rtol=1e-10, atol=1e-12),
            gradient="adjoint",
        )
        loss = odeint(decay, initial, times, (rate,), method).sum()
        rate_gradient, initial_gradient = torch.autograd.grad(loss, (rate, initial))
        decays = torch.exp(-0.7 * times)
        assert math.isclose(
            float(rate_gradient),
            float(-(times * decays).sum() * initial.detach().sum()),
            abs_tol=1e-8,
        )
        torch.testing.assert_close(
            initial_gradient, decays.sum().expand(2), atol=1e-8, rtol=0.0
        )


def test_parameters_without_gradients_are_skipped() -> None:
    rate = torch.tensor(2.0)
    coupling = torch.tensor([1.1, 0.2], requires_grad=True)
    method = Method(
        tableau=tableau_named("dopri5"),
        control=StepControl(rtol=1e-9, atol=1e-11),
        gradient="adjoint",
    )
    states = odeint(
        _field,
        torch.tensor([1.0, 0.0]),
        torch.linspace(0.0, 2.0, 5),
        (rate, coupling),
        method,
    )
    (gradient,) = torch.autograd.grad(states.sum(), coupling)
    direct = odeint(
        _field,
        torch.tensor([1.0, 0.0]),
        torch.linspace(0.0, 2.0, 5),
        (rate, coupling),
        Method(
            tableau=tableau_named("dopri5"), control=StepControl(rtol=1e-9, atol=1e-11)
        ),
    )
    (expected,) = torch.autograd.grad(direct.sum(), coupling)
    torch.testing.assert_close(gradient, expected, atol=1e-6, rtol=0.0)


def test_one_time_has_the_identity_gradient() -> None:
    initial = torch.tensor([1.0, 2.0], requires_grad=True)
    method = Method(tableau=tableau_named("dopri5"), gradient="adjoint")
    states = odeint(
        _field,
        initial,
        torch.tensor([0.5]),
        (torch.tensor(1.0), torch.tensor([1.0, 0.0])),
        method,
    )
    (gradient,) = torch.autograd.grad(
        (states * torch.tensor([3.0, 4.0])).sum(), initial
    )
    np.testing.assert_allclose(gradient.numpy(), [3.0, 4.0])


def test_second_derivatives_are_refused() -> None:
    rate = torch.tensor(2.0, requires_grad=True)
    method = Method(tableau=tableau_named("dopri5"), gradient="adjoint")
    states = odeint(
        _field,
        torch.tensor([1.0, 0.0]),
        torch.linspace(0.0, 1.0, 3),
        (rate, torch.tensor([1.0, 0.1])),
        method,
    )
    with pytest.raises(IntegrationAbort) as caught:
        torch.autograd.grad(states.sum(), rate, create_graph=True)
    assert caught.value.code == "ode:adjoint-order"


def test_direct_gradient_differentiates_twice() -> None:
    rate = torch.tensor(2.0, requires_grad=True)
    method = Method(tableau=tableau_named("rk4"), adaptive=False, substeps=20)
    states = odeint(
        _field,
        torch.tensor([1.0, 0.0]),
        torch.linspace(0.0, 1.0, 3),
        (rate, torch.tensor([1.0, 0.1])),
        method,
    )
    (first,) = torch.autograd.grad(states.sum(), rate, create_graph=True)
    (second,) = torch.autograd.grad(first, rate)
    assert torch.isfinite(second)
