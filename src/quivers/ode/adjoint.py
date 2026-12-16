"""Gradients of an integration by the adjoint method.

For a loss ``L`` of the solution at the times ``t_0 < t_1 < \\dots <
t_{m-1}`` (or a decreasing sequence), with ``g_k = \\partial L /
\\partial y(t_k)``, the [adjoint state](https://en.wikipedia.org/wiki/Adjoint_state_method)
``a(t)`` solves, backward from ``a(t_{m-1}) = g_{m-1}``,

.. math::

    a'(t) = -a(t)^\\top \\frac{\\partial f}{\\partial y}(t, y(t), \\theta),

jumping by ``g_k`` at every requested time ``t_k``. The gradients are then

.. math::

    \\frac{\\partial L}{\\partial y_0} = a(t_0), \\qquad
    \\frac{\\partial L}{\\partial \\theta} = \\int_{t_0}^{t_{m-1}}
        a(t)^\\top \\frac{\\partial f}{\\partial \\theta}\\,dt, \\qquad
    \\frac{\\partial L}{\\partial t_k} = g_k^\\top f(t_k, y(t_k))\\ (k \\ge 1),
    \\qquad \\frac{\\partial L}{\\partial t_0} = -a(t_0^+)^\\top f(t_0, y_0),

where ``a(t_0^+)`` is the adjoint before the jump ``g_0``
([Pontryagin et al., 1962](https://en.wikipedia.org/wiki/Pontryagin%27s_maximum_principle);
[Chen et al., 2018](https://doi.org/10.48550/arXiv.1806.07366)). The
state, the adjoint and the parameter integral are integrated together
backward over each interval, starting every interval from the forward
solution stored at its right end, so the memory does not grow with the
number of steps; the vector-Jacobian products come from reverse-mode
differentiation of the field.

The backward integration uses the forward method's tableau and step
control for an explicit method. For a Rosenbrock method it uses the
W-method ROS34PW3 ([`quivers.ode.tableaus.ROS34PW3`][quivers.ode.tableaus.ROS34PW3]),
whose order holds with an approximate Jacobian: the Jacobian of the joint
system is replaced by its block diagonal ``(J, -J^\\top, 0)``, so every
stage solves two ``n x n`` systems rather than one of the joint size.

Adjoint gradients are first derivatives: differentiating them again is
refused (``ode:adjoint-order``); the direct gradient differentiates any
number of times.
"""

from __future__ import annotations

import math
from typing import cast

import didactic.api as dx
import torch
from torch.autograd.function import FunctionCtx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.ode.solvers import (
    ExplicitTableau,
    Field,
    IntegrationAbort,
    Linearization,
    Linearized,
    Method,
    Parameters,
    field_jacobian,
    integrate,
    lu_solver,
)
from quivers.ode.tableaus import ROS34PW3


class Problem(ValueModel):
    """What an adjoint integration holds besides its tensors.

    Parameters
    ----------
    field
        The vector field.
    method
        The integrator.
    linearization
        How a Rosenbrock method linearizes the field, or ``None`` for the
        exact Jacobian.
    """

    field: Field = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    method: Method = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    linearization: Linearization | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class _Layout(dx.Model):
    """How the joint backward state packs into one axis.

    Parameters
    ----------
    batch
        The leading axes of the state.
    size
        The number of coordinates of the state.
    shapes
        The shape of every differentiated parameter.
    """

    batch: tuple[int, ...]
    size: int
    shapes: tuple[tuple[int, ...], ...]

    @property
    def state_entries(self) -> int:
        """The number of entries of the state with its leading axes.

        Returns
        -------
        int
            ``prod(batch) * size``.
        """
        return math.prod(self.batch) * self.size

    def pack(
        self,
        state: torch.Tensor,
        adjoint: torch.Tensor,
        parameters: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Pack the state, its adjoint and the parameter integrals.

        Parameters
        ----------
        state : torch.Tensor
            The state.
        adjoint : torch.Tensor
            The adjoint, of the state's shape.
        parameters : tuple[torch.Tensor, ...]
            The parameter integrals, of the parameters' shapes.

        Returns
        -------
        torch.Tensor
            One axis.
        """
        return torch.cat(
            [
                state.reshape(-1),
                adjoint.reshape(-1),
                *(item.reshape(-1) for item in parameters),
            ]
        )

    def unpack(
        self, joint: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        """Split a joint vector into the state, adjoint and parameter integrals.

        Parameters
        ----------
        joint : torch.Tensor
            The packed vector.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]
            The three parts in their own shapes.
        """
        entries = self.state_entries
        shape = (*self.batch, self.size)
        state = joint[:entries].reshape(shape)
        adjoint = joint[entries : 2 * entries].reshape(shape)
        offset = 2 * entries
        parts = []
        for item in self.shapes:
            count = math.prod(item)
            parts.append(joint[offset : offset + count].reshape(item))
            offset += count
        return state, adjoint, tuple(parts)


class _JointField(ValueModel):
    """The field of the state, its adjoint and the parameter integrals.

    Parameters
    ----------
    field
        The forward field.
    layout
        The packing.
    parameters
        The forward field's parameters.
    differentiated
        The positions of the parameters whose integrals are carried.
    """

    field: Field = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    layout: _Layout = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: Parameters = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    differentiated: tuple[int, ...]

    def __call__(
        self, time: torch.Tensor, joint: torch.Tensor, unused: Parameters
    ) -> torch.Tensor:
        """The derivative of the joint state.

        Parameters
        ----------
        time : torch.Tensor
            The time.
        joint : torch.Tensor
            The packed state, adjoint and parameter integrals.
        unused : Parameters
            Empty: the forward parameters are held by the field.

        Returns
        -------
        torch.Tensor
            ``(f, -a^T df/dy, -a^T df/dtheta)``, packed.
        """
        del unused
        state, adjoint, _ = self.layout.unpack(joint)
        with torch.enable_grad():
            point = state.detach().requires_grad_(True)
            leaves = tuple(
                parameter.detach().requires_grad_(index in self.differentiated)
                for index, parameter in enumerate(self.parameters)
            )
            value = self.field(time, point, leaves)
            gradients = torch.autograd.grad(
                value,
                (point, *(leaves[index] for index in self.differentiated)),
                grad_outputs=adjoint,
                allow_unused=True,
                materialize_grads=True,
            )
        return self.layout.pack(
            value.detach(),
            -gradients[0],
            tuple(-gradient for gradient in gradients[1:]),
        )


class _JointLinearization(ValueModel):
    """The block-diagonal linearization of the joint backward system.

    Parameters
    ----------
    joint
        The joint field.
    """

    joint: _JointField = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    def __call__(
        self,
        field: Field,
        time: torch.Tensor,
        state: torch.Tensor,
        scale: torch.Tensor,
        parameters: Parameters,
    ) -> Linearized:
        """Linearize the joint system by the forward Jacobian.

        Parameters
        ----------
        field : Field
            The joint field.
        time : torch.Tensor
            The time.
        state : torch.Tensor
            The packed joint state.
        scale : torch.Tensor
            ``1 / (\\gamma h)``.
        parameters : Parameters
            Empty.

        Returns
        -------
        Linearized
            The joint slope, the forward time derivative padded with zeros,
            and the block solver of ``diag(sI - J, sI + J^T, sI)``.
        """
        layout = self.joint.layout
        forward_state, _, integrals = layout.unpack(state)
        _, jacobian, time_slope = field_jacobian(
            self.joint.field, time, forward_state, self.joint.parameters
        )
        identity = torch.eye(layout.size, dtype=state.dtype, device=state.device)
        solve_state = lu_solver(identity * scale - jacobian, time)
        solve_adjoint = lu_solver(identity * scale + jacobian.transpose(-1, -2), time)

        def solve(right: torch.Tensor) -> torch.Tensor:
            first, second, rest = layout.unpack(right)
            return layout.pack(
                solve_state(first),
                solve_adjoint(second),
                tuple(item / scale for item in rest),
            )

        return Linearized(
            slope=field(time, state, parameters),
            time_slope=layout.pack(
                time_slope,
                torch.zeros_like(time_slope),
                tuple(torch.zeros_like(item) for item in integrals),
            ),
            solve=solve,
        )


class _AdjointIntegral(torch.autograd.Function):
    """An integration whose backward pass solves the adjoint equation."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        problem: Problem,
        initial: torch.Tensor,
        times: torch.Tensor,
        *parameters: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate without recording the operations.

        Parameters
        ----------
        ctx : FunctionCtx
            The autograd context.
        problem : Problem
            The field and method.
        initial : torch.Tensor
            The initial state.
        times : torch.Tensor
            The requested times.
        *parameters : torch.Tensor
            The field's parameters.

        Returns
        -------
        torch.Tensor
            The solution at every time.
        """
        with torch.no_grad():
            states = integrate(
                problem.field,
                initial,
                times,
                tuple(parameters),
                problem.method,
                problem.linearization,
            )
        ctx.save_for_backward(times, states, *parameters)
        ctx.problem = problem  # type: ignore[attr-defined]
        return states

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: FunctionCtx, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        """Solve the adjoint equation backward over every interval.

        Parameters
        ----------
        ctx : FunctionCtx
            The autograd context.
        grad : torch.Tensor
            The gradient of the loss with respect to the solution.

        Returns
        -------
        tuple[torch.Tensor | None, ...]
            ``None`` for the problem, then the gradients of the initial
            state, the times and the parameters.

        Raises
        ------
        IntegrationAbort
            With code ``ode:adjoint-order`` when a second derivative is
            requested.
        """
        if torch.is_grad_enabled():
            raise IntegrationAbort(
                "ode:adjoint-order",
                "adjoint sensitivities are first derivatives; differentiate twice "
                "with the direct gradient",
            )
        problem: Problem = ctx.problem  # type: ignore[attr-defined]
        times, states, *parameters = ctx.saved_tensors  # type: ignore[attr-defined]
        needs = ctx.needs_input_grad  # type: ignore[attr-defined]
        differentiated = tuple(
            index for index, wanted in enumerate(needs[3:]) if wanted
        )
        layout = _Layout(
            batch=tuple(states.shape[:-2]),
            size=states.shape[-1],
            shapes=tuple(tuple(parameters[index].shape) for index in differentiated),
        )
        joint = _JointField(
            field=problem.field,
            layout=layout,
            parameters=tuple(parameters),
            differentiated=differentiated,
        )
        method = problem.method
        linearization: Linearization | None = None
        if not isinstance(method.tableau, ExplicitTableau):
            method = Method(
                tableau=ROS34PW3,
                adaptive=method.adaptive,
                substeps=method.substeps,
                control=method.control,
                gradient="direct",
            )
            linearization = _JointLinearization(joint=joint)
        held = tuple(parameters)
        count = times.shape[0]
        if count == 1:
            # The solution at the initial time is the initial state.
            return (
                None,
                grad[..., 0, :] if needs[1] else None,
                torch.zeros_like(times) if needs[2] else None,
                *(
                    torch.zeros_like(item) if wanted else None
                    for item, wanted in zip(parameters, needs[3:], strict=True)
                ),
            )
        adjoint = grad[..., count - 1, :]
        integrals = tuple(
            torch.zeros_like(parameters[index]) for index in differentiated
        )
        time_gradient = torch.zeros_like(times)
        for index in range(count - 1, 0, -1):
            end_state = states[..., index, :]
            time_gradient[index] = (
                grad[..., index, :] * problem.field(times[index], end_state, held)
            ).sum()
            joint_path = integrate(
                joint,
                layout.pack(end_state, adjoint, integrals),
                times[index - 1 : index + 1].flip(0),
                (),
                method,
                linearization,
            )
            _, adjoint, integrals = layout.unpack(joint_path[-1])
            if index > 1:
                adjoint = adjoint + grad[..., index - 1, :]
        start_slope = problem.field(times[0], states[..., 0, :], held)
        time_gradient[0] = -(adjoint * start_slope).sum()
        initial_gradient = adjoint + grad[..., 0, :]
        parameter_gradients: list[torch.Tensor | None] = [None] * len(parameters)
        for position, index in enumerate(differentiated):
            parameter_gradients[index] = integrals[position]
        return (
            None,
            initial_gradient if needs[1] else None,
            time_gradient if needs[2] else None,
            *parameter_gradients,
        )


def odeint(
    field: Field,
    initial: torch.Tensor,
    times: torch.Tensor,
    parameters: Parameters,
    method: Method,
    linearization: Linearization | None = None,
) -> torch.Tensor:
    """Integrate, with the gradient the method names.

    Parameters
    ----------
    field : Field
        The vector field.
    initial : torch.Tensor
        The state at ``times[0]``, of shape ``(..., n)``.
    times : torch.Tensor
        The requested times, one strictly monotone axis.
    parameters : Parameters
        Every tensor the field depends on.
    method : Method
        The integrator and its gradient: ``"direct"`` differentiates
        through the steps, ``"adjoint"`` solves the adjoint equation.
    linearization : Linearization | None
        How a Rosenbrock method linearizes the field.

    Returns
    -------
    torch.Tensor
        The solution at every time, of shape ``(..., m, n)``.
    """
    if method.gradient == "direct":
        return integrate(field, initial, times, parameters, method, linearization)
    problem = Problem(field=field, method=method, linearization=linearization)
    return cast(
        torch.Tensor, _AdjointIntegral.apply(problem, initial, times, *parameters)
    )


__all__ = ["Problem", "odeint"]
