# Differential equations

The integrators behind QVR's [differential equation](../../reference/qvr/differential-equations.md)
builtins `odeint` and `sdeint`. Explicit Runge-Kutta methods are given by their Butcher tableaus,
fixed-step or adaptive with an embedded error estimate and dense output; stiff equations are
integrated by Rosenbrock methods; gradients are direct or by the adjoint method; delayed coupling
is integrated by its first-order approximation; and stochastic equations are integrated by
Euler-Maruyama, Milstein, Platen, stochastic Heun and Rößler's strong order 3/2 schemes, given their
standard normal innovations.

::: quivers.ode

::: quivers.ode.tableaus

::: quivers.ode.solvers

::: quivers.ode.adjoint

::: quivers.ode.delays

::: quivers.ode.sde
