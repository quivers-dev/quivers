"""Integrators of ordinary differential equations over PyTorch tensors.

Every integrator here solves an initial value problem

.. math::

    y'(t) = f(t, y(t), \\theta), \\qquad y(t_0) = y_0,

and returns the solution at the requested times ``t_0, t_1, \\dots,
t_{m-1}`` (strictly monotone, increasing or decreasing), the first of which
is the initial time. The state is a tensor whose last axis holds the
coordinates; any leading axes are independent problems solved together
(one step size serves them all, chosen by the largest error among them).

* :func:`integrate_fixed` takes a fixed number of equal steps over every
  interval between requested times, with an explicit tableau or a
  Rosenbrock tableau.
* :func:`integrate_adaptive` chooses its steps to keep an embedded
  estimate of the local error within ``atol + rtol |y|``, and reads the
  solution at the requested times from the method's dense output, so the
  steps are not tied to the requested times.

The field is a function of the time, the state and a tuple of parameter
tensors, and every tensor it depends on is in that tuple: the adjoint
method (:mod:`quivers.ode.adjoint`) differentiates with respect to them,
and a traced graph replays the integrator on new values of them.

Failures are typed: [`IntegrationAbort`][quivers.ode.solvers.IntegrationAbort]
carries a stable code (``ode:max-steps``, ``ode:step-underflow``,
``ode:non-finite``, ``ode:times``, ``ode:singular``).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from typing import Literal, Protocol, cast

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.ode._native import (
    finite_state_cpu,
    native_modes,
    ordinary_binary64,
    small_error_ratio_cpu,
    weighted_update_cpu,
)
from quivers.ode.tableaus import (
    EXPLICIT_TABLEAUS,
    RK4,
    ROSENBROCK_TABLEAUS,
    ExplicitTableau,
    RosenbrockTableau,
)
from quivers.qiec.tensor_kernels import KernelAbort

type Parameters = tuple[torch.Tensor, ...]
"""The tensors a field depends on besides the time and the state."""

type Tableau = ExplicitTableau | RosenbrockTableau
"""A method's coefficients."""


class Field(Protocol):
    """A vector field ``f(t, y, \\theta)``.

    It maps a scalar time tensor and a state of shape ``(..., n)`` to the
    derivative of the same shape, reading every tensor it depends on from
    ``parameters``.
    """

    def __call__(
        self, time: torch.Tensor, state: torch.Tensor, parameters: Parameters
    ) -> torch.Tensor:
        """The derivative of the state.

        Parameters
        ----------
        time : torch.Tensor
            The time, a scalar tensor.
        state : torch.Tensor
            The state, coordinates on the last axis.
        parameters : Parameters
            The tensors the field depends on.

        Returns
        -------
        torch.Tensor
            The derivative, of the state's shape.
        """
        ...


class Jacobian(Protocol):
    """The Jacobian ``\\partial f / \\partial y`` of a field, given in closed form."""

    def __call__(
        self, time: torch.Tensor, state: torch.Tensor, parameters: Parameters
    ) -> torch.Tensor:
        """The Jacobian at a time and state.

        Parameters
        ----------
        time : torch.Tensor
            The time, a scalar tensor.
        state : torch.Tensor
            The state, coordinates on the last axis.
        parameters : Parameters
            The tensors the field depends on.

        Returns
        -------
        torch.Tensor
            The Jacobian, of shape ``(..., n, n)``, row ``i`` the gradient
            of coordinate ``i`` of the field.
        """
        ...


class IntegrationAbort(KernelAbort):
    """An integration cannot produce a solution for its input.

    Parameters
    ----------
    code : str
        A stable code, ``ode:<reason>``.
    message : str
        What failed, with the time it failed at where there is one.
    """


class StepControl(dx.Model):
    """How an adaptive integrator chooses its steps.

    The local error ``e`` of a step from ``y`` to ``y_1`` is accepted when
    its scaled root mean square

    .. math::

        \\lVert e \\rVert = \\sqrt{\\tfrac{1}{N}\\sum_i
            \\big(e_i / (\\mathrm{atol} + \\mathrm{rtol}
            \\max(|y_i|, |y_{1,i}|))\\big)^2}

    is at most one; the next step is the current one scaled by
    ``safety * \\lVert e \\rVert^{-1/(q+1)}`` for the embedded order
    ``q``, kept within ``[min_factor, max_factor]`` (and below one after a
    rejection).

    Parameters
    ----------
    rtol
        The relative tolerance, positive.
    atol
        The absolute tolerance, nonnegative.
    max_steps
        The most steps, accepted or rejected, an integration may attempt;
        reaching it aborts with ``ode:max-steps``.
    first_step
        The first step's size; ``0`` chooses it from the field at the
        initial state (Hairer, Norsett and Wanner's rule).
    safety
        The factor applied to the optimal step.
    min_factor
        The least factor a step may shrink by.
    max_factor
        The greatest factor a step may grow by.
    """

    rtol: float = 1e-6
    atol: float = 1e-9
    max_steps: int = 100_000
    first_step: float = 0.0
    safety: float = 0.9
    min_factor: float = 0.2
    max_factor: float = 10.0


def check_control(control: StepControl) -> None:
    """Refuse step controls that cannot converge.

    Parameters
    ----------
    control : StepControl
        The control.

    Raises
    ------
    IntegrationAbort
        With code ``ode:options`` if a tolerance, bound or factor is out of
        range.
    """
    problems = []
    if not control.rtol > 0.0:
        problems.append(f"rtol is positive, not {control.rtol}")
    if not control.atol >= 0.0:
        problems.append(f"atol is nonnegative, not {control.atol}")
    if control.max_steps < 1:
        problems.append(f"max_steps is positive, not {control.max_steps}")
    if not control.first_step >= 0.0:
        problems.append(f"first_step is nonnegative, not {control.first_step}")
    if not 0.0 < control.safety <= 1.0:
        problems.append(f"safety is in (0, 1], not {control.safety}")
    if not 0.0 < control.min_factor < 1.0 < control.max_factor:
        problems.append(
            "min_factor is in (0, 1) and max_factor above 1, not "
            f"{control.min_factor} and {control.max_factor}"
        )
    if problems:
        raise IntegrationAbort("ode:options", "; ".join(problems))


def tableau_named(name: str) -> Tableau:
    """A catalogue method by name.

    Parameters
    ----------
    name : str
        An explicit or Rosenbrock method's name.

    Returns
    -------
    Tableau
        Its tableau.

    Raises
    ------
    IntegrationAbort
        With code ``ode:method`` if no method has the name.
    """
    found = EXPLICIT_TABLEAUS.get(name) or ROSENBROCK_TABLEAUS.get(name)
    if found is None:
        known = ", ".join(sorted({*EXPLICIT_TABLEAUS, *ROSENBROCK_TABLEAUS}))
        raise IntegrationAbort(
            "ode:method", f"no method {name!r}; the methods are {known}"
        )
    return found


def check_times(times: torch.Tensor) -> int:
    """Check requested times and return the direction of integration.

    Parameters
    ----------
    times : torch.Tensor
        The times, one axis.

    Returns
    -------
    int
        ``1`` for increasing times, ``-1`` for decreasing ones (and ``1``
        for a single time).

    Raises
    ------
    IntegrationAbort
        With code ``ode:times`` if the times are not one finite, strictly
        monotone axis.
    """
    if times.dim() != 1 or times.shape[0] == 0:
        raise IntegrationAbort(
            "ode:times",
            f"the times are one nonempty axis, not of shape {tuple(times.shape)}",
        )
    values = times.detach()
    if not bool(torch.isfinite(values).all()):
        raise IntegrationAbort("ode:times", "the times are finite")
    if values.shape[0] == 1:
        return 1
    steps = values[1:] - values[:-1]
    if bool((steps > 0).all()):
        return 1
    if bool((steps < 0).all()):
        return -1
    raise IntegrationAbort(
        "ode:times", "the times are strictly increasing or strictly decreasing"
    )


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def _combine(
    base: torch.Tensor | None,
    scale: torch.Tensor | float,
    weights: tuple[float, ...],
    stages: list[torch.Tensor],
) -> torch.Tensor:
    """``base + scale * sum_j weights[j] stages[j]``, skipping zero weights.

    Parameters
    ----------
    base : torch.Tensor | None
        The term added, or ``None`` for none.
    scale : torch.Tensor | float
        The factor of the sum.
    weights : tuple[float, ...]
        A weight per stage (extra weights beyond the stages given are
        ignored).
    stages : list[torch.Tensor]
        The stages.

    Returns
    -------
    torch.Tensor
        The combination; ``base`` itself (or zeros) when every weight is zero.
    """
    total: torch.Tensor | None = None
    for weight, stage in zip(weights, stages, strict=False):
        if weight == 0.0:
            continue
        term = stage * weight if weight != 1.0 else stage
        total = term if total is None else total + term
    if total is None:
        if base is None:
            return torch.zeros_like(stages[0])
        return base
    scaled = total * scale
    return scaled if base is None else base + scaled


type _Combine = Callable[
    [torch.Tensor | None, torch.Tensor, tuple[float, ...], list[torch.Tensor]],
    torch.Tensor,
]
"""An ordered combination of explicit Runge–Kutta stages."""


def _combine_small(
    base: torch.Tensor | None,
    scale: torch.Tensor,
    weights: tuple[float, ...],
    stages: list[torch.Tensor],
) -> torch.Tensor:
    """Combine a small step's stages outside autograd.

    Parameters
    ----------
    base
        The term added after scaling, when present.
    scale
        The step width.
    weights
        A coefficient per stage.
    stages
        The evaluated Runge–Kutta stages.

    Returns
    -------
    torch.Tensor
        The original ordered combination, using Torch for other operands.
    """
    if (
        len(stages) >= 3
        and not torch.is_grad_enabled()
        and all(
            type(value) is torch.Tensor and not value.is_nested and not value.is_neg()
            for value in (base, scale, *stages)
            if value is not None
        )
    ):
        combined = weighted_update_cpu()(base, scale, stages, weights)
        if combined is not None:
            return combined
    return _combine(base, scale, weights, stages)


class ExplicitStep(ValueModel):
    """One step of an explicit method.

    Parameters
    ----------
    state
        The solution at the step's end.
    stages
        The stages ``k_i``.
    error
        The local error estimate ``h \\sum_i e_i k_i``, or ``None``.
    end_slope
        The field at the step's end when the last stage is evaluated
        there, else ``None``.
    """

    state: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    stages: tuple[torch.Tensor, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    error: torch.Tensor | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    end_slope: torch.Tensor | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def explicit_step(
    field: Field,
    tableau: ExplicitTableau,
    time: torch.Tensor,
    state: torch.Tensor,
    step: torch.Tensor,
    parameters: Parameters,
    first: torch.Tensor | None = None,
) -> ExplicitStep:
    """Take one step of an explicit Runge-Kutta method.

    Parameters
    ----------
    field : Field
        The vector field.
    tableau : ExplicitTableau
        The method.
    time : torch.Tensor
        The step's start.
    state : torch.Tensor
        The state there.
    step : torch.Tensor
        The step ``h`` (negative when integrating backward).
    parameters : Parameters
        The field's parameters.
    first : torch.Tensor | None
        The field at the start when it is already known.

    Returns
    -------
    ExplicitStep
        The new state, the stages and the error estimate.
    """
    return _explicit_step(
        field, tableau, time, state, step, parameters, first, _combine
    )


def _explicit_step(
    field: Field,
    tableau: ExplicitTableau,
    time: torch.Tensor,
    state: torch.Tensor,
    step: torch.Tensor,
    parameters: Parameters,
    first: torch.Tensor | None,
    combine: _Combine,
) -> ExplicitStep:
    """Take one explicit step with the selected stage combination.

    Parameters
    ----------
    field
        The vector field.
    tableau
        The method.
    time
        The step's start.
    state
        The state at the start.
    step
        The signed step width.
    parameters
        The field's parameters.
    first
        The field at the start when it is already known.
    combine
        The ordered weighted combination of stages.

    Returns
    -------
    ExplicitStep
        The new state, the stages and the error estimate.
    """
    stages = [field(time, state, parameters) if first is None else first]
    solution: torch.Tensor | None = None
    last = tableau.stages - 1
    fsal = tableau.last_stage_is_solution
    for index in range(1, tableau.stages):
        inner = combine(state, step, tableau.a[index], stages)
        if index == last and fsal:
            solution = inner
        stages.append(field(time + tableau.c[index] * step, inner, parameters))
    if solution is None:
        solution = combine(state, step, tableau.b, stages)
    error = combine(None, step, tableau.error, stages) if tableau.error else None
    return ExplicitStep(
        state=solution,
        stages=tuple(stages),
        error=error,
        end_slope=stages[-1] if fsal else None,
    )


class RosenbrockStep(ValueModel):
    """One step of a Rosenbrock method.

    Parameters
    ----------
    state
        The solution at the step's end.
    stages
        The stages ``k_i``.
    error
        The local error estimate ``\\sum_i e_i k_i``.
    start_slope
        The field at the step's start.
    """

    state: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    stages: tuple[torch.Tensor, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    error: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    start_slope: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


def field_jacobian(
    field: Field,
    time: torch.Tensor,
    state: torch.Tensor,
    parameters: Parameters,
    closed_form: Jacobian | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The field, its Jacobian and its time derivative, by automatic differentiation.

    Leading axes of the state are independent problems, so the gradient of
    a coordinate summed over them gives each problem's row of the Jacobian
    (one batched reverse pass). The time is shared by the problems, so its
    derivative is taken in forward mode, by the double reverse-pass
    identity, which keeps each problem's own.

    When gradients are being recorded the results are differentiable in
    the time, the state and the parameters, so that a Rosenbrock solution
    differentiates through its Jacobian. They are computed on detached
    copies of those inputs and joined to the recorded graph by one node
    (`_Linearized`) whose backward pass differentiates that local
    computation. A reverse pass from the field's value walks every node
    it can reach, so differentiating at the recorded state itself would
    walk the whole solution so far at every step, and a solution of ``N``
    steps would cost ``O(N^2)``.

    Parameters
    ----------
    field : Field
        The vector field.
    time : torch.Tensor
        The time.
    state : torch.Tensor
        The state, of shape ``(..., n)``.
    parameters : Parameters
        The field's parameters.
    closed_form : Jacobian | None
        The Jacobian in closed form, used instead of differentiating.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        The field ``(..., n)``, the Jacobian ``(..., n, n)`` and
        ``\\partial f / \\partial t`` of the state's shape.
    """
    record = torch.is_grad_enabled() and (
        state.requires_grad
        or time.requires_grad
        or any(parameter.requires_grad for parameter in parameters)
    )
    if not record:
        value, jacobian, in_time = _linearize(
            field, time, state.detach().requires_grad_(True), parameters, closed_form
        )
        return value.detach(), jacobian.detach(), in_time.detach()

    def linearize(
        *inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _linearize(field, inputs[0], inputs[1], inputs[2:], closed_form)

    linearized = _Linearized.apply(linearize, time, state, *parameters)
    return cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], linearized)


def _linearize(
    field: Field,
    time: torch.Tensor,
    state: torch.Tensor,
    parameters: Parameters,
    closed_form: Jacobian | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The field, its Jacobian and its time derivative at a state that is a leaf.

    The results keep their graph back to the state, the time and the
    parameters.

    Parameters
    ----------
    field : Field
        The vector field.
    time : torch.Tensor
        The time.
    state : torch.Tensor
        The state, a tensor that requires its gradient.
    parameters : Parameters
        The field's parameters.
    closed_form : Jacobian | None
        The Jacobian in closed form, used instead of differentiating.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        The field, the Jacobian and the time derivative.
    """
    with torch.enable_grad():
        shift = torch.zeros(
            (), dtype=state.dtype, device=state.device, requires_grad=True
        )
        value = field(time + shift, state, parameters)
        if closed_form is None:
            size = value.shape[-1]
            basis = torch.eye(size, dtype=value.dtype, device=value.device)
            directions = basis.reshape(size, *([1] * (value.dim() - 1)), size).expand(
                size, *value.shape
            )
            (rows,) = torch.autograd.grad(
                value,
                state,
                grad_outputs=directions,
                is_grads_batched=True,
                retain_graph=True,
                create_graph=True,
                materialize_grads=True,
            )
            jacobian = rows.movedim(0, -2)
        else:
            jacobian = closed_form(time, state, parameters)
        cotangent = torch.zeros_like(value, requires_grad=True)
        (inner,) = torch.autograd.grad(
            value,
            shift,
            grad_outputs=cotangent,
            create_graph=True,
            materialize_grads=True,
        )
        (in_time,) = torch.autograd.grad(
            inner,
            cotangent,
            grad_outputs=torch.ones_like(inner),
            create_graph=True,
            materialize_grads=True,
        )
    return value, jacobian, in_time


class _Linearized(torch.autograd.Function):
    """A field's linearization joined to the recorded graph by one node.

    The forward pass computes the linearization on detached copies of the
    time, the state and the parameters, keeping that local graph; the
    backward pass differentiates it, so a reverse pass through a step
    walks one step's graph.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        linearize: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        *inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Linearize at detached copies of the inputs.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            The node's context, which keeps the local graph.
        linearize : Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
            The linearization of the time, the state and the parameters.
        *inputs : torch.Tensor
            The time, the state and the parameters.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            The field, the Jacobian and the time derivative.
        """
        leaves = tuple(
            item.detach().requires_grad_(position == 1 or item.requires_grad)
            for position, item in enumerate(inputs)
        )
        with torch.enable_grad():
            outputs = linearize(*leaves)
        setattr(ctx, "leaves", leaves)
        setattr(ctx, "outputs", outputs)
        value, jacobian, in_time = outputs
        return value.detach(), jacobian.detach(), in_time.detach()

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *cotangents: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        """Differentiate the local linearization.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            The node's context.
        *cotangents : torch.Tensor
            The cotangents of the field, the Jacobian and the time
            derivative.

        Returns
        -------
        tuple[torch.Tensor | None, ...]
            ``None`` for the linearization, then the cotangent of each
            input, ``None`` for one that takes no gradient.
        """
        leaves: tuple[torch.Tensor, ...] = getattr(ctx, "leaves")
        outputs: tuple[torch.Tensor, ...] = getattr(ctx, "outputs")
        wanted = [
            position
            for position, needed in enumerate(
                cast(tuple[bool, ...], getattr(ctx, "needs_input_grad"))[1:]
            )
            if needed
        ]
        found = torch.autograd.grad(
            outputs,
            [leaves[position] for position in wanted],
            grad_outputs=cotangents,
            allow_unused=True,
            materialize_grads=True,
        )
        gradients: list[torch.Tensor | None] = [None] * len(leaves)
        for position, gradient in zip(wanted, found, strict=True):
            gradients[position] = gradient
        return (None, *gradients)


class Linearized(ValueModel):
    """A field linearized at the start of a Rosenbrock step.

    Parameters
    ----------
    slope
        The field at the step's start.
    time_slope
        ``\\partial f / \\partial t`` there.
    solve
        Solves ``W k = r`` for ``W = I / (\\gamma h) - J``, ``J`` the
        Jacobian there (or, for a W-method, an approximation of it).
    """

    slope: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    time_slope: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    solve: Callable[[torch.Tensor], torch.Tensor] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class Linearization(Protocol):
    """How a Rosenbrock step linearizes the field and solves its systems."""

    def __call__(
        self,
        field: Field,
        time: torch.Tensor,
        state: torch.Tensor,
        scale: torch.Tensor,
        parameters: Parameters,
    ) -> Linearized:
        """Linearize at a time and state for a step with ``1 / (\\gamma h)`` = ``scale``.

        Parameters
        ----------
        field : Field
            The vector field.
        time : torch.Tensor
            The step's start.
        state : torch.Tensor
            The state there.
        scale : torch.Tensor
            ``1 / (\\gamma h)``.
        parameters : Parameters
            The field's parameters.

        Returns
        -------
        Linearized
            The slope, time slope and solver of the step's systems.
        """
        ...


def lu_solver(
    system: torch.Tensor, time: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """A solver of a batch of linear systems, factored once.

    Parameters
    ----------
    system : torch.Tensor
        The matrices, of shape ``(..., n, n)``.
    time : torch.Tensor
        The time, for the diagnostic.

    Returns
    -------
    Callable[[torch.Tensor], torch.Tensor]
        Maps right-hand sides ``(..., n)`` to solutions.

    Raises
    ------
    IntegrationAbort
        With code ``ode:singular`` if a matrix is singular.
    """
    factors, pivots, info = torch.linalg.lu_factor_ex(system)
    if bool((info != 0).any()):
        raise IntegrationAbort(
            "ode:singular",
            f"I / (gamma h) - J is singular at t = {float(time.detach()):g}",
        )

    def solve(right: torch.Tensor) -> torch.Tensor:
        return torch.linalg.lu_solve(factors, pivots, right.unsqueeze(-1)).squeeze(-1)

    return solve


class DenseLinearization(ValueModel):
    """The exact Jacobian, by automatic differentiation or in closed form.

    Parameters
    ----------
    jacobian
        The Jacobian in closed form, or ``None`` to differentiate the field.
    """

    jacobian: Jacobian | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def __call__(
        self,
        field: Field,
        time: torch.Tensor,
        state: torch.Tensor,
        scale: torch.Tensor,
        parameters: Parameters,
    ) -> Linearized:
        """Linearize at a time and state.

        Parameters
        ----------
        field : Field
            The vector field.
        time : torch.Tensor
            The step's start.
        state : torch.Tensor
            The state there.
        scale : torch.Tensor
            ``1 / (\\gamma h)``.
        parameters : Parameters
            The field's parameters.

        Returns
        -------
        Linearized
            The slope, time slope and an LU solver of ``W``.

        Raises
        ------
        IntegrationAbort
            With code ``ode:singular`` if ``W`` is singular.
        """
        slope, matrix, time_slope = field_jacobian(
            field, time, state, parameters, self.jacobian
        )
        identity = torch.eye(state.shape[-1], dtype=state.dtype, device=state.device)
        return Linearized(
            slope=slope,
            time_slope=time_slope,
            solve=lu_solver(identity * scale - matrix, time),
        )


def rosenbrock_step(
    field: Field,
    tableau: RosenbrockTableau,
    time: torch.Tensor,
    state: torch.Tensor,
    step: torch.Tensor,
    parameters: Parameters,
    linearization: Linearization,
) -> RosenbrockStep:
    """Take one step of a Rosenbrock method.

    Parameters
    ----------
    field : Field
        The vector field.
    tableau : RosenbrockTableau
        The method.
    time : torch.Tensor
        The step's start.
    state : torch.Tensor
        The state there, of shape ``(..., n)``.
    step : torch.Tensor
        The step ``h``.
    parameters : Parameters
        The field's parameters.
    linearization : Linearization
        How the field is linearized and the step's systems solved.

    Returns
    -------
    RosenbrockStep
        The new state, the stages and the error estimate.
    """
    linear = linearization(field, time, state, 1.0 / (tableau.gamma * step), parameters)
    stages: list[torch.Tensor] = []
    slope = linear.slope
    for index in range(tableau.stages):
        if index > 0:
            same = tableau.c[index] == tableau.c[index - 1] and tableau.a[index][
                :index
            ] == (tableau.a[index - 1][: index - 1] + (0.0,))
            if not same:
                inner = _combine(state, 1.0, tableau.a[index], stages)
                slope = field(time + tableau.c[index] * step, inner, parameters)
        right = slope
        if tableau.d[index] != 0.0:
            right = right + (tableau.d[index] * step) * linear.time_slope
        if index > 0:
            coupling = _combine(None, 1.0 / step, tableau.C[index], stages)
            right = right + coupling
        stages.append(linear.solve(right))
    solution = _combine(state, 1.0, tableau.b, stages)
    error = _combine(None, 1.0, tableau.error, stages)
    return RosenbrockStep(
        state=solution, stages=tuple(stages), error=error, start_slope=linear.slope
    )


# ---------------------------------------------------------------------------
# Dense output
# ---------------------------------------------------------------------------


def hermite(
    fraction: torch.Tensor,
    step: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    start_slope: torch.Tensor,
    end_slope: torch.Tensor,
) -> torch.Tensor:
    """The cubic Hermite interpolant of a step at a fraction of it.

    Parameters
    ----------
    fraction : torch.Tensor
        ``\\theta`` in ``[0, 1]``.
    step : torch.Tensor
        The step ``h``.
    start, end : torch.Tensor
        The states at the step's ends.
    start_slope, end_slope : torch.Tensor
        The field at the step's ends.

    Returns
    -------
    torch.Tensor
        The interpolated state.
    """
    theta = fraction
    return (
        (1 - theta) * start
        + theta * end
        + theta
        * (theta - 1)
        * (
            (1 - 2 * theta) * (end - start)
            + (theta - 1) * step * start_slope
            + theta * step * end_slope
        )
    )


def explicit_dense(
    tableau: ExplicitTableau,
    fraction: torch.Tensor,
    step: torch.Tensor,
    start: torch.Tensor,
    taken: ExplicitStep,
    end_slope: torch.Tensor,
) -> torch.Tensor:
    """The dense output of an explicit step at a fraction of it.

    Parameters
    ----------
    tableau : ExplicitTableau
        The method.
    fraction : torch.Tensor
        ``\\theta`` in ``[0, 1]``.
    step : torch.Tensor
        The step ``h``.
    start : torch.Tensor
        The state at the step's start.
    taken : ExplicitStep
        The step.
    end_slope : torch.Tensor
        The field at the step's end.

    Returns
    -------
    torch.Tensor
        The method's continuous extension at ``\\theta``, or the cubic
        Hermite interpolant for a method without one.
    """
    if not tableau.interpolant:
        return hermite(fraction, step, start, taken.state, taken.stages[0], end_slope)
    powers = [fraction ** (power + 1) for power in range(len(tableau.interpolant[0]))]
    total: torch.Tensor | None = None
    for coefficients, stage in zip(tableau.interpolant, taken.stages, strict=True):
        weight = sum(
            (
                value * power
                for value, power in zip(coefficients, powers, strict=True)
                if value != 0.0
            ),
            start=torch.zeros_like(fraction),
        )
        term = weight * stage
        total = term if total is None else total + term
    assert total is not None
    return start + step * total


def rosenbrock_dense(
    tableau: RosenbrockTableau,
    fraction: torch.Tensor,
    step: torch.Tensor,
    start: torch.Tensor,
    taken: RosenbrockStep,
    end_slope: torch.Tensor,
) -> torch.Tensor:
    """The dense output of a Rosenbrock step at a fraction of it.

    Parameters
    ----------
    tableau : RosenbrockTableau
        The method.
    fraction : torch.Tensor
        ``\\theta`` in ``[0, 1]``.
    step : torch.Tensor
        The step ``h``.
    start : torch.Tensor
        The state at the step's start.
    taken : RosenbrockStep
        The step.
    end_slope : torch.Tensor
        The field at the step's end.

    Returns
    -------
    torch.Tensor
        The method's interpolant at ``\\theta``, or the cubic Hermite
        interpolant for a method without one.
    """
    if not tableau.interpolant:
        return hermite(fraction, step, start, taken.state, taken.start_slope, end_slope)
    terms = [
        _combine(None, 1.0, row, list(taken.stages)) for row in tableau.interpolant
    ]
    inner = terms[-1]
    for term in reversed(terms[:-1]):
        inner = term + fraction * inner
    return (1 - fraction) * start + fraction * (taken.state + (1 - fraction) * inner)


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


def _scalar(value: float, like: torch.Tensor) -> torch.Tensor:
    """A scalar tensor of a reference tensor's dtype and device.

    Parameters
    ----------
    value : float
        The value.
    like : torch.Tensor
        The reference.

    Returns
    -------
    torch.Tensor
        The scalar.
    """
    return torch.tensor(value, dtype=like.dtype, device=like.device)


_FINITE_COMPARISON_DTYPES = frozenset(
    (torch.float16, torch.bfloat16, torch.float32, torch.float64)
)


def _all_finite(state: torch.Tensor) -> bool:
    """Check the coordinates of a solver state without building a graph."""
    values = state.detach()
    # A complex magnitude can overflow while both coordinates are finite.
    if (
        type(values) is torch.Tensor
        and values.layout == torch.strided
        and values.dtype in _FINITE_COMPARISON_DTYPES
    ):
        finite = values.abs() < math.inf
    else:
        finite = torch.isfinite(values)
    return bool(finite.all())


def _check_finite(state: torch.Tensor, time: torch.Tensor) -> None:
    """Abort when a fixed step produced a value that is not finite.

    Parameters
    ----------
    state : torch.Tensor
        The state after the step.
    time : torch.Tensor
        The time it is at, read only if validation fails.

    Raises
    ------
    IntegrationAbort
        With code ``ode:non-finite``.
    """
    if not _all_finite(state):
        moment = float(time.detach())
        raise IntegrationAbort(
            "ode:non-finite", f"the solution is not finite at t = {moment:g}"
        )


class _FixedWidthUpdate(torch.autograd.Function):
    """A classical RK4 update at a fixed step width, with one backward node.

    The four stages remain in the autograd graph. Only the linear map from
    those stages and the state to the next state has a shared backward pass.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        state: torch.Tensor,
        step: torch.Tensor,
        *stages: torch.Tensor,
    ) -> torch.Tensor:
        """Weight the stages in the integrator's order, retaining the width."""
        ctx.save_for_backward(step)
        if _WORKER:
            # A single call into the same CPU kernel as adaptive steps
            # preserves the order of the four products and their sum.
            return _combine_small(state, step, RK4.b, list(stages))
        w1, w2, w3, w4 = torch._foreach_mul(stages, RK4.b)
        return state + (w1 + w2 + w3 + w4) * step

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *cotangents: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        """Pass the state cotangent through and scale it for each stage."""
        (step,) = ctx.saved_tensors  # pyright: ignore[reportAttributeAccessIssue]
        (gradient,) = cotangents
        scaled = gradient * step
        if _WORKER and not torch.is_grad_enabled():
            # RK4 has only two distinct weights. Keep independent edges
            # when differentiating the adjoint itself.
            outer, inner = torch._foreach_mul((scaled, scaled), RK4.b[:2])
            return gradient, None, outer, inner, inner, outer
        return gradient, None, *torch._foreach_mul((scaled,) * 4, RK4.b)


def _integrate_rk4(
    field: Field,
    initial: torch.Tensor,
    times: torch.Tensor,
    parameters: Parameters,
    *,
    stack_dim: int = -2,
    group_weights: bool = False,
) -> torch.Tensor:
    """Integrate classical RK4 with one step per validated interval.

    Parameters
    ----------
    field : Field
        The vector field.
    initial : torch.Tensor
        The initial state.
    times : torch.Tensor
        The validated time grid.
    parameters : Parameters
        The field's captured parameters.
    stack_dim : int
        The axis that indexes the requested times in the result.
    group_weights : bool
        Multiply the four stages by their coefficients in one Torch call.

    Returns
    -------
    torch.Tensor
        The states in grid order.
    """
    boundaries = times.unbind()
    starts = times[:-1]
    widths = times.diff()
    midpoints = (starts + 0.5 * widths).unbind()
    # Use the integrator's computed endpoint, including its rounding.
    endpoints = (starts + widths).unbind()
    b1, b2, b3, b4 = RK4.b
    fixed_width = group_weights and not widths.requires_grad and native_modes()
    finite = (
        finite_state_cpu()
        if initial.numel() <= 256 and ordinary_binary64(initial) and native_modes()
        else None
    )
    state = initial
    states = [initial]
    for time, midpoint, endpoint, stop, step in zip(
        boundaries[:-1],
        midpoints,
        endpoints,
        boundaries[1:],
        widths.unbind(),
        strict=True,
    ):
        k1 = field(time, state, parameters)
        if _WORKER and fixed_width:
            # On the worker, dispatch each intermediate state as one
            # differentiable ATen operation. The step is a fixed scalar.
            k2 = field(midpoint, torch.addcmul(state, k1, step, value=0.5), parameters)
            k3 = field(midpoint, torch.addcmul(state, k2, step, value=0.5), parameters)
            k4 = field(endpoint, torch.addcmul(state, k3, step), parameters)
        else:
            k2 = field(midpoint, state + (k1 * 0.5) * step, parameters)
            k3 = field(midpoint, state + (k2 * 0.5) * step, parameters)
            k4 = field(endpoint, state + k3 * step, parameters)
        if fixed_width:
            state = cast(
                torch.Tensor, _FixedWidthUpdate.apply(state, step, k1, k2, k3, k4)
            )
        else:
            if group_weights:
                w1, w2, w3, w4 = torch._foreach_mul((k1, k2, k3, k4), RK4.b)
            else:
                w1, w2, w3, w4 = k1 * b1, k2 * b2, k3 * b3, k4 * b4
            state = state + (w1 + w2 + w3 + w4) * step
        if (
            finite is None
            or type(state) is not torch.Tensor
            or state.device.type != "cpu"
            or finite(state) is not True
        ):
            _check_finite(state, stop)
        states.append(state)
    # Match the other solvers' bounded release without changing the grouped
    # RK4 update. Every accepted state is already present in this path.
    if _WORKER and states[-1].grad_fn is not None:
        anchors = [
            node
            for index in range(_RELEASE_INTERVAL, len(states), _RELEASE_INTERVAL)
            if (node := states[index].grad_fn) is not None
        ]
        return _stack_solution(states, anchors, dim=stack_dim)
    return torch.stack(states, dim=stack_dim)


# On wasm32 a long chain of Python autograd Functions can overflow the
# worker stack as PyTorch releases their Python contexts. Keep references
# to occasional nodes in forward order. The result's graph owns the list,
# so releasing it drops the references in reverse order, bounding the
# depth of each deletion. This holds no additional tensor values and
# leaves the forward computation and the gradient edges unchanged.
_WORKER = sys.platform == "emscripten"
_RELEASE_INTERVAL = 24


def _stack_solution(
    states: list[torch.Tensor],
    anchors: list[torch.autograd.graph.Node],
    *,
    dim: int = -2,
) -> torch.Tensor:
    result = torch.stack(states, dim=dim)
    if anchors and result.grad_fn is not None:
        metadata = cast(dict[str, object], result.grad_fn.metadata)
        metadata["quivers.ode.anchors"] = anchors
    return result


def integrate_fixed(
    field: Field,
    initial: torch.Tensor,
    times: torch.Tensor,
    parameters: Parameters,
    tableau: Tableau,
    substeps: int = 1,
    linearization: Linearization | None = None,
) -> torch.Tensor:
    """Integrate with equal steps, ``substeps`` of them between requested times.

    The step over the interval ``[t_k, t_{k+1}]`` is ``(t_{k+1} - t_k) /
    substeps``, a function of the times, so the solution differentiates
    with respect to them as well.

    Parameters
    ----------
    field : Field
        The vector field.
    initial : torch.Tensor
        The state at ``times[0]``, of shape ``(..., n)``.
    times : torch.Tensor
        The requested times, one strictly monotone axis.
    parameters : Parameters
        The field's parameters.
    tableau : Tableau
        An explicit or a Rosenbrock method.
    substeps : int
        The number of steps per interval, positive.
    linearization : Linearization | None
        How a Rosenbrock method linearizes the field; ``None`` for the
        exact Jacobian by automatic differentiation.

    Returns
    -------
    torch.Tensor
        The solution at every time, of shape ``(..., m, n)``.

    Raises
    ------
    IntegrationAbort
        If the times are malformed, ``substeps`` is not positive, a step is
        not finite, or a Rosenbrock system is singular.
    """
    check_times(times)
    if substeps < 1:
        raise IntegrationAbort("ode:options", f"substeps is positive, not {substeps}")
    if tableau is RK4 and substeps == 1:
        return _integrate_rk4(field, initial, times, parameters)
    linear = DenseLinearization() if linearization is None else linearization
    states = [initial]
    state = initial
    slope: torch.Tensor | None = None
    anchors: list[torch.autograd.graph.Node] = []
    boundaries = times.unbind()
    widths = times.diff()
    if substeps != 1:
        widths = widths / substeps
    for start, stop, step in zip(
        boundaries[:-1], boundaries[1:], widths.unbind(), strict=True
    ):
        for sub in range(substeps):
            time = start + sub * step if sub else start
            if isinstance(tableau, ExplicitTableau):
                taken = explicit_step(
                    field, tableau, time, state, step, parameters, slope
                )
                state = taken.state
                slope = taken.end_slope
            else:
                state = rosenbrock_step(
                    field, tableau, time, state, step, parameters, linear
                ).state
            if (
                _WORKER
                and ((len(states) - 1) * substeps + sub + 1) % _RELEASE_INTERVAL == 0
            ):
                if state.grad_fn is not None:
                    anchors.append(state.grad_fn)
        _check_finite(state, stop)
        states.append(state)
    return _stack_solution(states, anchors)


def _norm(values: torch.Tensor) -> float:
    """The root mean square of a tensor, as a host float.

    Parameters
    ----------
    values : torch.Tensor
        The scaled values.

    Returns
    -------
    float
        Their root mean square.
    """
    return float(values.detach().square().mean().sqrt())


def _first_step(
    field: Field,
    time: float,
    state: torch.Tensor,
    slope: torch.Tensor,
    parameters: Parameters,
    order: int,
    control: StepControl,
    direction: int,
    span: float,
) -> float:
    """Hairer, Norsett and Wanner's choice of the first step.

    Parameters
    ----------
    field : Field
        The vector field.
    time : float
        The initial time.
    state : torch.Tensor
        The initial state.
    slope : torch.Tensor
        The field there.
    parameters : Parameters
        The field's parameters.
    order : int
        The order the error estimate is of, ``q``.
    control : StepControl
        The tolerances.
    direction : int
        ``1`` forward, ``-1`` backward.
    span : float
        The length of the whole integration.

    Returns
    -------
    float
        The first step's magnitude.
    """
    with torch.no_grad():
        scale = control.atol + control.rtol * state.detach().abs()
        initial_size = _norm(state.detach() / scale)
        slope_size = _norm(slope.detach() / scale)
        if initial_size < 1e-5 or slope_size < 1e-5:
            guess = 1e-6
        else:
            guess = 0.01 * initial_size / slope_size
        guess = min(guess, span)
        trial = state.detach() + direction * guess * slope.detach()
        moved = field(_scalar(time + direction * guess, state), trial, parameters)
        curvature = _norm((moved - slope.detach()) / scale) / guess
        largest = max(slope_size, curvature)
        if largest <= 1e-15:
            second = max(1e-6, guess * 1e-3)
        else:
            second = (0.01 / largest) ** (1.0 / (order + 1))
    return min(100 * guess, second, span)


def integrate_adaptive(
    field: Field,
    initial: torch.Tensor,
    times: torch.Tensor,
    parameters: Parameters,
    tableau: Tableau,
    control: StepControl,
    linearization: Linearization | None = None,
) -> torch.Tensor:
    """Integrate with error control, reading the requested times from dense output.

    Steps are chosen to meet the tolerances of ``control``; each requested
    time inside an accepted step is read from that step's continuous
    extension, and the last step ends exactly at the last requested time.
    The step sizes are decided on host floats, so gradients flow through
    the states and the requested times but treat the sequence of step
    sizes as fixed, as in every adaptive integrator.

    Parameters
    ----------
    field : Field
        The vector field.
    initial : torch.Tensor
        The state at ``times[0]``, of shape ``(..., n)``.
    times : torch.Tensor
        The requested times, one strictly monotone axis.
    parameters : Parameters
        The field's parameters.
    tableau : Tableau
        An embedded explicit pair or a Rosenbrock method.
    control : StepControl
        The tolerances and step bounds.
    linearization : Linearization | None
        How a Rosenbrock method linearizes the field; ``None`` for the
        exact Jacobian by automatic differentiation.

    Returns
    -------
    torch.Tensor
        The solution at every time, of shape ``(..., m, n)``.

    Raises
    ------
    IntegrationAbort
        With ``ode:method`` for an explicit method without an error
        estimate, ``ode:max-steps`` when the step budget runs out,
        ``ode:step-underflow`` when the step becomes negligible against
        the time, and the codes of :func:`check_times`, :func:`check_control`.
    """
    direction = check_times(times)
    check_control(control)
    if isinstance(tableau, ExplicitTableau) and not tableau.adaptive:
        raise IntegrationAbort(
            "ode:method",
            f"{tableau.name} has no embedded error estimate, so it takes fixed steps",
        )
    linear = DenseLinearization() if linearization is None else linearization
    count = times.shape[0]
    outputs: list[torch.Tensor] = [initial]
    if count == 1:
        return initial.unsqueeze(-2)
    small_error_ratio = (
        small_error_ratio_cpu()
        if initial.numel() in (1, 2) and ordinary_binary64(initial) and native_modes()
        else None
    )
    combine = (
        _combine_small
        if small_error_ratio is not None and not torch.is_grad_enabled()
        else _combine
    )
    host_times = [float(value) for value in times.detach()]
    end = host_times[-1]
    time = host_times[0]
    state = initial
    slope = field(_scalar(time, initial), state, parameters)
    exponent = 1.0 / (tableau.error_order + 1)
    if control.first_step > 0.0:
        size = control.first_step
    else:
        size = _first_step(
            field,
            time,
            state,
            slope,
            parameters,
            tableau.error_order,
            control,
            direction,
            abs(end - time),
        )
    first_time, last_time = times[0], times[-1]
    following = 1
    attempts = 0
    anchors: list[torch.autograd.graph.Node] = []
    accepted = 0
    while following < count:
        if attempts >= control.max_steps:
            raise IntegrationAbort(
                "ode:max-steps",
                f"{control.max_steps} steps reached t = {time:g} of {end:g}; raise "
                "max_steps or loosen the tolerances",
            )
        attempts += 1
        remaining = abs(end - time)
        last = size >= remaining
        magnitude = remaining if last else size
        if magnitude <= 10 * math.ulp(abs(time) or 1.0):
            raise IntegrationAbort(
                "ode:step-underflow",
                f"the step fell to {magnitude:g} at t = {time:g}, below the "
                "resolution of the time",
            )
        # The step's start is anchored to the initial time and the last step
        # ends at the last requested time, as tensors: the solution then
        # differentiates with respect to the requested times exactly as the
        # discrete scheme depends on them, with the step sizes fixed.
        moment = first_time + (time - host_times[0])
        step = last_time - moment if last else _scalar(direction * magnitude, initial)
        if isinstance(tableau, ExplicitTableau):
            explicit = _explicit_step(
                field, tableau, moment, state, step, parameters, slope, combine
            )
            estimate = explicit.error
            if estimate is None:
                raise IntegrationAbort(
                    "ode:method", f"{tableau.name} has no embedded error estimate"
                )
            error = estimate
            taken: ExplicitStep | RosenbrockStep = explicit
        else:
            implicit = rosenbrock_step(
                field, tableau, moment, state, step, parameters, linear
            )
            error = implicit.error
            taken = implicit
        new = taken.state
        ratio: float | None = None
        if small_error_ratio is not None and all(
            type(tensor) is torch.Tensor and tensor.device.type == "cpu"
            for tensor in (state, new, error)
        ):
            ratio = small_error_ratio(state, new, error, control.rtol, control.atol)
        if ratio is None:
            with torch.no_grad():
                scale = control.atol + control.rtol * torch.maximum(
                    state.detach().abs(), new.detach().abs()
                )
                ratio = _norm(error.detach() / scale)
            if math.isfinite(ratio) and not _all_finite(new):
                ratio = math.nan
        if not math.isfinite(ratio):
            size = magnitude * control.min_factor
            continue
        if ratio > 1.0:
            factor = max(control.min_factor, control.safety * ratio**-exponent)
            size = magnitude * min(1.0, factor)
            continue
        new_time = end if last else time + direction * magnitude
        if isinstance(taken, ExplicitStep) and taken.end_slope is not None:
            new_slope = taken.end_slope
        else:
            new_slope = field(moment + step, new, parameters)
        while following < count and (
            direction * (host_times[following] - new_time) <= 0.0
        ):
            if following == count - 1 and last:
                outputs.append(new)
            else:
                fraction = (times[following] - moment) / step
                if isinstance(taken, ExplicitStep):
                    assert isinstance(tableau, ExplicitTableau)
                    outputs.append(
                        explicit_dense(tableau, fraction, step, state, taken, new_slope)
                    )
                else:
                    assert isinstance(tableau, RosenbrockTableau)
                    outputs.append(
                        rosenbrock_dense(
                            tableau, fraction, step, state, taken, new_slope
                        )
                    )
            following += 1
        time, state, slope = new_time, new, new_slope
        if _WORKER:
            accepted += 1
            if accepted % _RELEASE_INTERVAL == 0 and state.grad_fn is not None:
                anchors.append(state.grad_fn)
        factor = (
            control.max_factor
            if ratio == 0.0
            else min(
                control.max_factor,
                max(control.min_factor, control.safety * ratio**-exponent),
            )
        )
        size = magnitude * factor
    return _stack_solution(outputs, anchors)


class Method(ValueModel):
    """A complete choice of integrator.

    Parameters
    ----------
    tableau
        The method's coefficients.
    adaptive
        Whether steps are chosen by error control (``control``) rather than
        fixed (``substeps`` per interval).
    substeps
        The number of equal steps between requested times of a fixed-step
        integration.
    control
        The tolerances and step bounds of an adaptive integration.
    gradient
        ``"direct"`` differentiates through the integrator's operations;
        ``"adjoint"`` solves the adjoint equation backward in time, with
        memory independent of the number of steps.
    """

    tableau: Tableau = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    adaptive: bool = True
    substeps: int = 1
    control: StepControl = dx.field(
        default_factory=StepControl, opaque=True, extras=OPAQUE_BY_VALUE
    )
    gradient: Literal["direct", "adjoint"] = "direct"


def integrate(
    field: Field,
    initial: torch.Tensor,
    times: torch.Tensor,
    parameters: Parameters,
    method: Method,
    linearization: Linearization | None = None,
) -> torch.Tensor:
    """Integrate by a method, differentiating through its operations.

    The adjoint method is :func:`quivers.ode.adjoint.odeint`.

    Parameters
    ----------
    field : Field
        The vector field.
    initial : torch.Tensor
        The state at ``times[0]``, of shape ``(..., n)``.
    times : torch.Tensor
        The requested times.
    parameters : Parameters
        The field's parameters.
    method : Method
        The integrator.
    linearization : Linearization | None
        How a Rosenbrock method linearizes the field.

    Returns
    -------
    torch.Tensor
        The solution at every time, of shape ``(..., m, n)``.
    """
    if method.adaptive:
        return integrate_adaptive(
            field,
            initial,
            times,
            parameters,
            method.tableau,
            method.control,
            linearization,
        )
    return integrate_fixed(
        field,
        initial,
        times,
        parameters,
        method.tableau,
        method.substeps,
        linearization,
    )


__all__ = [
    "DenseLinearization",
    "ExplicitStep",
    "Field",
    "IntegrationAbort",
    "Jacobian",
    "Linearization",
    "Linearized",
    "Method",
    "Parameters",
    "RosenbrockStep",
    "StepControl",
    "Tableau",
    "check_control",
    "check_times",
    "explicit_dense",
    "explicit_step",
    "field_jacobian",
    "hermite",
    "integrate",
    "integrate_adaptive",
    "integrate_fixed",
    "lu_solver",
    "rosenbrock_dense",
    "rosenbrock_step",
    "tableau_named",
]
