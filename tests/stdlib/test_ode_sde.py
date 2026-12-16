"""The integrators of ``std.ode`` and ``std.sde`` against closed forms.

Each fixed-step method is run through an import of the module on the
reference machine and compared with the exact solution of a problem that
has one. The observed order of convergence (the slope of the log error
against the log step) is pinned for each method, local linearization is
pinned to be exact on a linear system, and the stochastic schemes are
pinned on geometric Brownian motion (strong error at fixed innovations)
and on the Ornstein-Uhlenbeck process (moments over many independent
coordinates).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg
import torch

from quivers.dsl import loads
from quivers.qiec import QiecModule, invoke_entry

_ODE_SOURCE = """
import std.ode as O

define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return x * (1.0 - x) + 0.0 * t

define linear(t : Real, x : Real[Fin 2]) : Real[Fin 2] !{} =
    return [-0.5 * x[0] + 1.0 * x[1] + 0.3, -1.0 * x[0] - 0.2 * x[1] - 0.1]

define linear_jacobian(t : Real, x : Real[Fin 2]) : Real[Fin 2, Fin 2] !{} =
    return [[-0.5, 1.0], [-1.0, -0.2]]

export define path[m : Nat](method : Int, ts : Real[Fin m]) : Real[Fin m, Fin 1] !{} =
    if method == 0 then
        let xs <- O.euler[1, m](logistic, [0.1], ts)
        return xs
    else
        if method == 1 then
            let xs <- O.midpoint[1, m](logistic, [0.1], ts)
            return xs
        else
            if method == 2 then
                let xs <- O.heun[1, m](logistic, [0.1], ts)
                return xs
            else
                if method == 3 then
                    let xs <- O.rk4[1, m](logistic, [0.1], ts)
                    return xs
                else
                    if method == 4 then
                        let xs <- O.ralston[1, m](logistic, [0.1], ts)
                        return xs
                    else
                        let xs <- O.rk38[1, m](logistic, [0.1], ts)
                        return xs

export define linearized[m : Nat](ts : Real[Fin m]) : Real[Fin m, Fin 2] !{} =
    let xs <- O.local_linearization[2, m](linear, linear_jacobian, [1.0, -1.0], ts)
    return xs
"""

_SDE_SOURCE = """
import std.sde as S

define gbm_drift(t : Real, x : Real[Fin 2000]) : Real[Fin 2000] !{} =
    return 0.4 * x

define gbm_diffusion(t : Real, x : Real[Fin 2000]) : Real[Fin 2000] !{} =
    return 0.6 * x

define gbm_stratonovich_drift(t : Real, x : Real[Fin 2000]) : Real[Fin 2000] !{} =
    return 0.22 * x

export define gbm[k : Nat](method : Int, ts : Real[Fin nat_add(k, 1)], z : Real[Fin k, Fin 2000]) : Real[Fin nat_add(k, 1), Fin 2000] !{} =
    let x0 = map(z[0], w -> 1.0)
    if method == 0 then
        let xs <- S.euler_maruyama[2000, k](gbm_drift, gbm_diffusion, x0, ts, z)
        return xs
    else
        if method == 1 then
            let xs <- S.milstein[2000, k](gbm_drift, gbm_diffusion, x0, ts, z)
            return xs
        else
            if method == 2 then
                let xs <- S.runge_kutta_strong[2000, k](gbm_drift, gbm_diffusion, x0, ts, z)
                return xs
            else
                let xs <- S.stratonovich_heun[2000, k](gbm_stratonovich_drift, gbm_diffusion, x0, ts, z)
                return xs

export define gbm_three_halves[k : Nat](ts : Real[Fin nat_add(k, 1)], z : Real[Fin k, Fin 2, Fin 2000]) : Real[Fin nat_add(k, 1), Fin 2000] !{} =
    let x0 = map(z[0, 0], w -> 1.0)
    let xs <- S.strong_order_three_halves[2000, k](gbm_drift, gbm_diffusion, x0, ts, z)
    return xs

define ou_drift(t : Real, x : Real[Fin 4000]) : Real[Fin 4000] !{} =
    return 1.5 * (0.5 - x)

define ou_diffusion(t : Real, x : Real[Fin 4000]) : Real[Fin 4000] !{} =
    return 0.0 * x + 0.8

export define ou[k : Nat](ts : Real[Fin nat_add(k, 1)], z : Real[Fin k, Fin 4000]) : Real[Fin nat_add(k, 1), Fin 4000] !{} =
    let x0 = map(z[0], w -> 2.0)
    let xs <- S.euler_maruyama[4000, k](ou_drift, ou_diffusion, x0, ts, z)
    return xs
"""


@pytest.fixture(scope="module")
def ode() -> QiecModule:
    module = loads(_ODE_SOURCE).qiec
    assert module is not None
    return module


@pytest.fixture(scope="module")
def sde() -> QiecModule:
    module = loads(_SDE_SOURCE).qiec
    assert module is not None
    return module


def _logistic(t: float) -> float:
    return 1.0 / (1.0 + 9.0 * math.exp(-t))


def _ode_error(module: QiecModule, method: int, steps: int) -> float:
    h = 2.0 / steps
    ts = torch.tensor([k * h for k in range(steps + 1)], dtype=torch.float64)
    path = invoke_entry(
        module, "path", (method, ts), static_arguments=(f"m={steps + 1}",)
    ).value
    assert isinstance(path, torch.Tensor)
    assert float(path[0, 0]) == 0.1
    assert isinstance(path, torch.Tensor)
    return abs(float(path[-1, 0]) - _logistic(2.0))


@pytest.mark.parametrize(
    ("method", "order"),
    [(0, 1.0), (1, 2.0), (2, 2.0), (3, 4.0), (4, 2.0), (5, 4.0)],
    ids=["euler", "midpoint", "heun", "rk4", "ralston", "rk38"],
)
def test_each_method_converges_at_its_order(
    ode: QiecModule, method: int, order: float
) -> None:
    coarse = _ode_error(ode, method, 16)
    fine = _ode_error(ode, method, 32)
    observed = math.log2(coarse / fine)
    # Halving the step divides the error by 2^order, up to the next term
    # of the error expansion.
    assert observed == pytest.approx(order, abs=0.15)
    # A method of one lower order would be refused.
    assert abs(observed - (order - 1.0)) > 0.5


def test_rk4_agrees_with_scipy_on_a_fine_grid(ode: QiecModule) -> None:
    error = _ode_error(ode, 3, 64)
    assert error < 1e-8


def test_local_linearization_is_exact_on_a_linear_system(ode: QiecModule) -> None:
    a = np.array([[-0.5, 1.0], [-1.0, -0.2]])
    b = np.array([0.3, -0.1])
    x0 = np.array([1.0, -1.0])
    h = 0.7
    steps = 5
    ts = torch.tensor([k * h for k in range(steps + 1)], dtype=torch.float64)
    path = invoke_entry(
        ode, "linearized", (ts,), static_arguments=(f"m={steps + 1}",)
    ).value
    assert isinstance(path, torch.Tensor)
    equilibrium = -np.linalg.solve(a, b)
    for k in range(steps + 1):
        exact = equilibrium + scipy.linalg.expm(a * h * k) @ (x0 - equilibrium)
        np.testing.assert_allclose(path[k].numpy(), exact, rtol=0.0, atol=1e-12)


_PATHS = 2000
_FINE = 1024
_GRIDS = (16, 32, 64, 128, 256)


def _gbm_error(module: QiecModule, method: int, steps: int) -> float:
    """The mean absolute error at time 1 over independent paths.

    The paths are the coordinates of one diagonal equation, so each grid
    is one call. The coarse innovations are the normalized sums of fixed
    fine ones, so every grid integrates the same Brownian paths, whose
    exact solution is known in closed form.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    method : int
        0 for Euler-Maruyama, 1 for Milstein, 2 for the stochastic
        Runge-Kutta scheme, 3 for the stochastic Heun scheme on the
        Stratonovich equation of the same process.
    steps : int
        The number of steps over the unit interval.

    Returns
    -------
    float
        The mean absolute error of the state at time 1.
    """
    generator = torch.Generator().manual_seed(_FINE)
    fine = torch.randn(_FINE, _PATHS, generator=generator, dtype=torch.float64)
    z = fine.reshape(steps, _FINE // steps, _PATHS).sum(1) / math.sqrt(_FINE // steps)
    ts = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    path = invoke_entry(
        module, "gbm", (method, ts, z), static_arguments=(f"k={steps}",)
    ).value
    assert isinstance(path, torch.Tensor)
    w = fine.sum(0) / math.sqrt(_FINE)
    exact = torch.exp((0.4 - 0.5 * 0.36) + 0.6 * w)
    return float((path[-1] - exact).abs().mean())


@pytest.mark.parametrize(
    ("method", "order"),
    [(0, 0.5), (1, 1.0), (2, 1.0), (3, 1.0)],
    ids=["euler_maruyama", "milstein", "runge_kutta_strong", "stratonovich_heun"],
)
def test_each_scheme_converges_strongly_at_its_order(
    sde: QiecModule, method: int, order: float
) -> None:
    errors = [_gbm_error(sde, method, steps) for steps in _GRIDS]
    # The least-squares slope of log error against log step over five
    # grids, each halving the step.
    slope = float(
        np.polyfit(np.log([1.0 / steps for steps in _GRIDS]), np.log(errors), 1)[0]
    )
    assert slope == pytest.approx(order, abs=0.15)


def test_euler_maruyama_matches_the_ornstein_uhlenbeck_moments(
    sde: QiecModule,
) -> None:
    steps = 200
    h = 0.01
    generator = torch.Generator().manual_seed(4000)
    z = torch.randn(steps, 4000, generator=generator, dtype=torch.float64)
    ts = torch.arange(steps + 1, dtype=torch.float64) * h
    path = invoke_entry(sde, "ou", (ts, z), static_arguments=(f"k={steps}",)).value
    assert isinstance(path, torch.Tensor)
    final = path[-1]
    theta, mu, sigma, t = 1.5, 0.5, 0.8, steps * h
    mean = mu + (2.0 - mu) * math.exp(-theta * t)
    # The exact variance of the Euler-Maruyama chain, whose step
    # multiplies the state by 1 - theta h and adds sigma^2 h of variance.
    factor = 1.0 - theta * h
    variance = sigma**2 * h * (1.0 - factor ** (2 * steps)) / (1.0 - factor**2)
    standard_error = math.sqrt(variance / 4000)
    discrete_mean = mu + (2.0 - mu) * factor**steps
    assert float(final.mean()) == pytest.approx(discrete_mean, abs=4 * standard_error)
    # The discretization bias of the mean is O(h).
    assert abs(discrete_mean - mean) < 2 * h
    assert float(final.var()) == pytest.approx(variance, rel=0.1)


def test_the_strong_order_three_halves_scheme_converges_at_its_order(
    sde: QiecModule,
) -> None:
    # Each fine step reads two normals: its increment, and the part of the
    # time integral of the motion over the step that the increment leaves.
    # A coarse step's pair is aggregated from the fine ones, so every grid
    # integrates the same paths.
    generator = torch.Generator().manual_seed(_FINE)
    fine = torch.randn(_FINE, 2, _PATHS, generator=generator, dtype=torch.float64)
    fine_step = 1.0 / _FINE
    increments = fine[:, 0] * math.sqrt(fine_step)
    iterated = 0.5 * fine_step**1.5 * (fine[:, 0] + fine[:, 1] / math.sqrt(3.0))
    w = increments.sum(0)
    exact = torch.exp((0.4 - 0.5 * 0.36) + 0.6 * w)
    errors = []
    grids = (8, 16, 32, 64)
    for steps in grids:
        h = 1.0 / steps
        shape = (steps, _FINE // steps, _PATHS)
        blocks = increments.reshape(shape)
        before = blocks.cumsum(1) - blocks
        coarse = blocks.sum(1)
        coarse_iterated = (before * fine_step + iterated.reshape(shape)).sum(1)
        first = coarse / math.sqrt(h)
        second = math.sqrt(3.0) * (2.0 * coarse_iterated / h**1.5 - first)
        z = torch.stack((first, second), dim=1)
        ts = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
        path = invoke_entry(
            sde, "gbm_three_halves", (ts, z), static_arguments=(f"k={steps}",)
        ).value
        assert isinstance(path, torch.Tensor)
        errors.append(float((path[-1] - exact).abs().mean()))
    slope = float(
        np.polyfit(np.log([1.0 / steps for steps in grids]), np.log(errors), 1)[0]
    )
    assert slope == pytest.approx(1.5, abs=0.2)
    # A strong order 1 scheme would be refused.
    assert slope > 1.25
