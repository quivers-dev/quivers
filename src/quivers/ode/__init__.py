"""Integrators of ordinary and stochastic differential equations.

The integrators work on PyTorch tensors and serve the QVR builtins
``odeint`` and ``sdeint`` (catalogue [`quivers.qiec.kernels.ode`][quivers.qiec.kernels.ode]),
which every runtime calls with the vector field compiled to a function of
the time, the state and the field's parameters.

* [`quivers.ode.tableaus`][quivers.ode.tableaus]: Butcher tableaus of
  explicit Runge-Kutta methods and embedded pairs, and Rosenbrock tableaus.
* [`quivers.ode.solvers`][quivers.ode.solvers]: fixed-step and adaptive
  integration with dense output.
* [`quivers.ode.adjoint`][quivers.ode.adjoint]: gradients by the adjoint
  method.
* [`quivers.ode.sde`][quivers.ode.sde]: stochastic schemes driven by given
  innovations.
"""

from quivers.ode.adjoint import odeint
from quivers.ode.sde import SCHEMES, StochasticMethod, sdeint
from quivers.ode.solvers import IntegrationAbort, Method, StepControl
from quivers.ode.tableaus import (
    EXPLICIT_TABLEAUS,
    ROSENBROCK_TABLEAUS,
    ExplicitTableau,
    RosenbrockTableau,
    explicit_tableau,
)

__all__ = [
    "EXPLICIT_TABLEAUS",
    "ExplicitTableau",
    "IntegrationAbort",
    "Method",
    "ROSENBROCK_TABLEAUS",
    "RosenbrockTableau",
    "SCHEMES",
    "StepControl",
    "StochasticMethod",
    "explicit_tableau",
    "odeint",
    "sdeint",
]
