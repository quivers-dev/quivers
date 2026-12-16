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

from quivers.ode.adjoint import Problem
from quivers.ode.delays import DelayedField
from quivers.ode.sde import (
    Calculus,
    Coefficient,
    NoiseKind,
    PLATEN,
    SRA1,
    SRIW1,
    Scheme,
    StochasticTableau,
    check_method,
    scheme_named,
)
from quivers.ode.solvers import (
    DenseLinearization,
    ExplicitStep,
    Field,
    Jacobian,
    Linearization,
    Linearized,
    Parameters,
    RosenbrockStep,
    Tableau,
    check_control,
    check_times,
    explicit_dense,
    explicit_step,
    field_jacobian,
    hermite,
    integrate,
    integrate_adaptive,
    integrate_fixed,
    lu_solver,
    rosenbrock_dense,
    rosenbrock_step,
    tableau_named,
)
from quivers.ode.tableaus import (
    BOGACKI_SHAMPINE,
    DOPRI5,
    EULER,
    HEUN,
    MIDPOINT,
    RALSTON,
    RK38,
    RK4,
    RODAS5P,
    ROS34PW3,
    TSIT5,
    TableauError,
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

__all__ += [
    "BOGACKI_SHAMPINE",
    "Calculus",
    "Coefficient",
    "DOPRI5",
    "DelayedField",
    "DenseLinearization",
    "EULER",
    "ExplicitStep",
    "Field",
    "HEUN",
    "Jacobian",
    "Linearization",
    "Linearized",
    "MIDPOINT",
    "NoiseKind",
    "PLATEN",
    "Parameters",
    "Problem",
    "RALSTON",
    "RK38",
    "RK4",
    "RODAS5P",
    "ROS34PW3",
    "RosenbrockStep",
    "SRA1",
    "SRIW1",
    "Scheme",
    "StochasticTableau",
    "TSIT5",
    "Tableau",
    "TableauError",
    "check_control",
    "check_method",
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
    "scheme_named",
    "tableau_named",
]
