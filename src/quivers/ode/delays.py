"""Delayed coupling by the first-order delay approximation.

A system whose coordinate ``i`` feels coordinate ``j`` after a delay
``D_{ij}``,

.. math::

    \\dot x_i(t) = f_i\\big(x_1(t - D_{i1}), \\dots, x_n(t - D_{in})\\big),

is a delay differential equation. For delays short against the system's
time constants, expanding each delayed state to first order,
``x_j(t - D_{ij}) \\approx x_j(t) - D_{ij} \\dot x_j(t)``, and the field
to first order about ``x(t)`` gives the implicit equation
``\\dot x = f(x) - (D \\circ J)\\,\\dot x`` with ``J = \\partial f /
\\partial x`` and ``\\circ`` the entrywise product, whose solution is the
ordinary differential equation

.. math::

    \\dot x = (I + D \\circ J)^{-1} f(x).

This is the approximation of the dynamic causal models of evoked
responses ([David et al., 2006](https://doi.org/10.1016/j.neuroimage.2005.10.045)),
where ``J`` is the Jacobian of the neural field and ``D`` holds the
conduction delays between sources (zero on the diagonal). It keeps the
state finite dimensional, so every integrator applies; it is accurate
while ``\\lVert D \\circ J \\rVert`` stays well below one.
"""

from __future__ import annotations

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.ode.solvers import Field, IntegrationAbort, Parameters, field_jacobian


class DelayedField(ValueModel):
    """A field with delayed coupling, by the first-order delay approximation.

    The delays are the field's last parameter, so a gradient with respect
    to them is a gradient like any other parameter's.

    Parameters
    ----------
    field
        The undelayed field ``f(t, x, \\theta)``, whose parameters are all
        but the last of this field's.
    """

    field: Field = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    def __call__(
        self, time: torch.Tensor, state: torch.Tensor, parameters: Parameters
    ) -> torch.Tensor:
        """The delayed field ``(I + D \\circ J)^{-1} f``.

        Parameters
        ----------
        time : torch.Tensor
            The time.
        state : torch.Tensor
            The state, of shape ``(..., n)``.
        parameters : Parameters
            The undelayed field's parameters, then the delays ``D`` of
            shape ``(n, n)``: ``D[i, j]`` is how long coordinate ``j``
            takes to reach coordinate ``i``.

        Returns
        -------
        torch.Tensor
            The derivative, of the state's shape.

        Raises
        ------
        IntegrationAbort
            With code ``ode:delays`` if the delays are not ``(n, n)`` or
            ``I + D \\circ J`` is singular.
        """
        *inner, delays = parameters
        size = state.shape[-1]
        if tuple(delays.shape) != (size, size):
            raise IntegrationAbort(
                "ode:delays",
                f"the delays of a state of {size} coordinates are {size} x {size}, "
                f"not {tuple(delays.shape)}",
            )
        slope, jacobian, _ = field_jacobian(self.field, time, state, tuple(inner))
        system = (
            torch.eye(size, dtype=state.dtype, device=state.device) + delays * jacobian
        )
        solution, info = torch.linalg.solve_ex(system, slope.unsqueeze(-1))
        if bool((info != 0).any()):
            raise IntegrationAbort(
                "ode:delays",
                "I + D o J is singular; the delays are too long for the "
                "first-order approximation",
            )
        return solution.squeeze(-1)


__all__ = ["DelayedField"]
