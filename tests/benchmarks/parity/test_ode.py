"""Parity of differential equation integration against hand-written PyTorch.

Each case is a program whose log joint integrates a differential equation
with the builtin ``odeint`` or ``sdeint`` and observes the path with
normal noise; the reference is the same integrator written as a PyTorch
loop, as an expert writes it.

- ``dcm_rk4_density``: an eight-region neural mass model,
  ``x' = A tanh(x) - x + c sin(t)``, integrated by the classical
  Runge-Kutta method over 5472 times;
- ``balloon_microtime_density``: the hemodynamic balloon model of four
  regions, its state the four hemodynamic variables of each region,
  integrated by the classical
  Runge-Kutta method over a microtime grid of 16 bins per 2 s scan for 64
  scans, and observed through the BOLD signal;
- ``van_der_pol_dopri5_density``: the Van der Pol oscillator at
  ``mu = 5``, a stiff-ish problem, integrated by the adaptive
  Dormand-Prince 5(4) pair under error control, observed at 41 times;
- ``sde_ensemble_density``: 1000 independent Ornstein-Uhlenbeck paths
  over 200 Euler-Maruyama steps, driven by given innovations, observed at
  the final time.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch.distributions import Normal

from quivers.continuous.programs import MonadicProgram
from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
    real,
)

pytestmark = pytest.mark.perf

_RUN = torch.zeros(1, 1)

# -- a neural mass model over 5472 steps ------------------------------------------

REGIONS = 8
TIMES = 5472
DT = 0.002

DCM = f"""
object Time : FinSet {TIMES}
object One : FinSet 1

define trajectory(a : Real[Fin {REGIONS}, Fin {REGIONS}], c : Real[Fin {REGIONS}], ts : Real[Fin {TIMES}], x0 : Real[Fin {REGIONS}]) : Real[Fin {TIMES}, Fin {REGIONS}] !{{}} =
    return odeint(field, x0, ts, method="rk4", adaptive=false)
where
    define field(t : Real, x : Real[Fin {REGIONS}]) : Real[Fin {REGIONS}] !{{}} =
        return matmul(a, tanh(x)) - x + c * sin(t)

program dcm(a : Real[Fin {REGIONS}, Fin {REGIONS}], c : Real[Fin {REGIONS}], ts : Real[Fin Time], x0 : Real[Fin {REGIONS}]) : One -> Real 1
    let path <- trajectory(a, c, ts, x0)
    let level = map(path, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Time <- Normal(loc=level, scale=0.1)
    return w

export dcm
"""


@pytest.fixture(scope="module")
def dcm() -> MonadicProgram:
    """The neural mass program, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(DCM)


def _dcm_inputs() -> dict[str, torch.Tensor]:
    """The coupling, the input gains, the times, the initial state and the data.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(TIMES)
    return {
        "a": 0.4
        * torch.randn(REGIONS, REGIONS, generator=generator, dtype=torch.float64),
        "c": torch.randn(REGIONS, generator=generator, dtype=torch.float64),
        "ts": torch.arange(TIMES, dtype=torch.float64) * DT,
        "x0": 0.1 * torch.randn(REGIONS, generator=generator, dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": 0.1 * torch.randn(TIMES, generator=generator, dtype=torch.float64),
    }


def _dcm_reference(inputs: Inputs) -> torch.Tensor:
    """The log joint with the Runge-Kutta loop written in PyTorch.

    Parameters
    ----------
    inputs : Inputs
        The coupling, gains, times, initial state, draw and data.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    a, c, ts = inputs["a"], inputs["c"], inputs["ts"]

    def field(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return a @ torch.tanh(x) - x + c * torch.sin(t)

    state = inputs["x0"]
    path = [state]
    for k in range(TIMES - 1):
        t, h = ts[k], ts[k + 1] - ts[k]
        k1 = field(t, state)
        k2 = field(t + 0.5 * h, state + 0.5 * h * k1)
        k3 = field(t + 0.5 * h, state + 0.5 * h * k2)
        k4 = field(t + h, state + h * k3)
        state = state + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        path.append(state)
    level = torch.stack(path)[:, 0]
    return (
        Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["w"]).sum()
        + Normal(level, real(0.1), validate_args=False).log_prob(inputs["y"]).sum()
    ).reshape(1)


def test_dcm_rk4(dcm: MonadicProgram, parity: ParityRecorder) -> None:
    parity.check(
        "dcm_rk4_density",
        qvr=lambda inputs: dcm.log_joint(_RUN, dict(inputs)),
        reference=_dcm_reference,
        inputs=_dcm_inputs(),
        sizes=f"{REGIONS} regions, {TIMES - 1} rk4 steps, float64",
        tolerance=Tolerance(rtol=1e-11, atol=1e-9),
        differentiate=("a", "c", "x0"),
        gradient_tolerance=Tolerance(rtol=1e-9, atol=1e-9),
    )


# -- the balloon model on a microtime grid --------------------------------------

AREAS = 4
SCANS = 64
BINS = 16
REPETITION = 2.0
MICROTIMES = SCANS * BINS + 1

# Hemodynamic constants: signal decay, autoregulation, transit time,
# Grubb's exponent, resting oxygen extraction, resting blood volume.
KAPPA, GAMMA, TAU, ALPHA, RHO, VOLUME = 0.65, 0.41, 0.98, 0.32, 0.34, 0.02

BALLOON = f"""
object Scan : FinSet {MICROTIMES}
object One : FinSet 1

define hemodynamics(onset : Real[Fin {AREAS}], ts : Real[Fin {MICROTIMES}]) : Real[Fin {MICROTIMES}, Fin 4, Fin {AREAS}] !{{}} =
    let rest = 0.0 * onset + 1.0
    return odeint(balloon, [0.0 * onset, rest, rest, rest], ts, method="rk4", adaptive=false)
where
    define balloon(t : Real, x : Real[Fin 4, Fin {AREAS}]) : Real[Fin 4, Fin {AREAS}] !{{}} =
        let u = sigmoid(4.0 * (t - onset)) * sigmoid(4.0 * (onset + 8.0 - t))
        let outflow = exp(log(x[2]) / {ALPHA})
        let extraction = (1.0 - exp(log(1.0 - {RHO}) / x[1])) / {RHO}
        return [u - {KAPPA} * x[0] - {GAMMA} * (x[1] - 1.0), x[0], (x[1] - outflow) / {TAU}, (x[1] * extraction - outflow * x[3] / x[2]) / {TAU}]

program bold(onset : Real[Fin {AREAS}], ts : Real[Fin Scan]) : One -> Real 1
    let states <- hemodynamics(onset, ts)
    let signal = map(states, x -> {VOLUME} * (7.0 * {RHO} * (1.0 - x[3, 0]) + 2.0 * (1.0 - x[3, 0] / x[2, 0]) + (2.0 * {RHO} - 0.2) * (1.0 - x[2, 0])))
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Scan <- Normal(loc=signal, scale=0.001)
    return w

export bold
"""


@pytest.fixture(scope="module")
def bold() -> MonadicProgram:
    """The balloon program, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(BALLOON)


def _bold_inputs() -> dict[str, torch.Tensor]:
    """The onsets, the microtime grid, the draw and the data.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(MICROTIMES)
    return {
        "onset": torch.tensor([10.0, 30.0, 50.0, 70.0], dtype=torch.float64),
        "ts": torch.arange(MICROTIMES, dtype=torch.float64) * (REPETITION / BINS),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": 0.001 * torch.randn(MICROTIMES, generator=generator, dtype=torch.float64),
    }


def _bold_reference(inputs: Inputs) -> torch.Tensor:
    """The log joint with the balloon model's Runge-Kutta loop in PyTorch.

    Parameters
    ----------
    inputs : Inputs
        The onsets, the grid, the draw and the data.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    onset, ts = inputs["onset"], inputs["ts"]

    def field(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        s, f, v, q = x
        u = torch.sigmoid(4.0 * (t - onset)) * torch.sigmoid(4.0 * (onset + 8.0 - t))
        outflow = torch.exp(torch.log(v) / ALPHA)
        extraction = (1.0 - torch.exp(math.log(1.0 - RHO) / f)) / RHO
        return torch.stack(
            (
                u - KAPPA * s - GAMMA * (f - 1.0),
                s,
                (f - outflow) / TAU,
                (f * extraction - outflow * q / v) / TAU,
            )
        )

    rest = torch.ones(AREAS, dtype=torch.float64)
    state = torch.stack((0.0 * rest, rest, rest, rest))
    path = [state]
    for k in range(MICROTIMES - 1):
        t, h = ts[k], ts[k + 1] - ts[k]
        k1 = field(t, state)
        k2 = field(t + 0.5 * h, state + 0.5 * h * k1)
        k3 = field(t + 0.5 * h, state + 0.5 * h * k2)
        k4 = field(t + h, state + h * k3)
        state = state + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        path.append(state)
    states = torch.stack(path)
    v, q = states[:, 2, 0], states[:, 3, 0]
    signal = VOLUME * (
        7.0 * RHO * (1.0 - q) + 2.0 * (1.0 - q / v) + (2.0 * RHO - 0.2) * (1.0 - v)
    )
    return (
        Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["w"]).sum()
        + Normal(signal, real(0.001), validate_args=False).log_prob(inputs["y"]).sum()
    ).reshape(1)


def test_balloon_microtime(bold: MonadicProgram, parity: ParityRecorder) -> None:
    parity.check(
        "balloon_microtime_density",
        qvr=lambda inputs: bold.log_joint(_RUN, dict(inputs)),
        reference=_bold_reference,
        inputs=_bold_inputs(),
        sizes=f"{AREAS} regions x 4 states, {MICROTIMES - 1} rk4 steps, float64",
        tolerance=Tolerance(rtol=1e-11, atol=1e-8),
        differentiate=("onset",),
        gradient_tolerance=Tolerance(rtol=1e-9, atol=1e-8),
    )


# -- adaptive Dormand-Prince on the Van der Pol oscillator ----------------------

OBSERVATIONS = 41
HORIZON = 20.0
RTOL, ATOL = 1e-9, 1e-11

# The Dormand-Prince 5(4) pair, its fifth-order weights the last row of A.
_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_E = (
    71 / 57600,
    0.0,
    -71 / 16695,
    71 / 1920,
    -17253 / 339200,
    22 / 525,
    -1 / 40,
)

VAN_DER_POL = f"""
object Time : FinSet {OBSERVATIONS}
object One : FinSet 1

define oscillator(mu : Real, ts : Real[Fin {OBSERVATIONS}], x0 : Real[Fin 2]) : Real[Fin {OBSERVATIONS}, Fin 2] !{{}} =
    return odeint(field, x0, ts, method="dopri5", rtol={RTOL}, atol={ATOL})
where
    define field(t : Real, x : Real[Fin 2]) : Real[Fin 2] !{{}} =
        return [x[1], mu * (1.0 - x[0] * x[0]) * x[1] - x[0]]

program vdp(mu : Real, ts : Real[Fin Time], x0 : Real[Fin 2]) : One -> Real 1
    let path <- oscillator(mu, ts, x0)
    let level = map(path, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Time <- Normal(loc=level, scale=0.5)
    return w

export vdp
"""


@pytest.fixture(scope="module")
def vdp() -> MonadicProgram:
    """The Van der Pol program, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(VAN_DER_POL)


def _vdp_inputs() -> dict[str, torch.Tensor]:
    """The stiffness, the observation times, the initial state and the data.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(OBSERVATIONS)
    return {
        "mu": torch.tensor(5.0, dtype=torch.float64),
        "ts": torch.linspace(0.0, HORIZON, OBSERVATIONS, dtype=torch.float64),
        "x0": torch.tensor([2.0, 0.0], dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": torch.randn(OBSERVATIONS, generator=generator, dtype=torch.float64),
    }


def _dopri5(
    field: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    ts: torch.Tensor,
) -> torch.Tensor:
    """Adaptive Dormand-Prince 5(4), stepping to each requested time.

    The step is chosen by the standard controller on the root mean square
    of the scaled embedded error, and clipped to land on each requested
    time, so the solution there is a step's end rather than an
    interpolation.

    Parameters
    ----------
    field : Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        The vector field, a function of the time and the state.
    x0 : torch.Tensor
        The initial state.
    ts : torch.Tensor
        The requested times, increasing.

    Returns
    -------
    torch.Tensor
        The state at every requested time.
    """
    state = x0
    time = float(ts[0])
    slope = field(ts[0], state)
    step = 1e-3
    rows = [state]
    for target_index in range(1, ts.shape[0]):
        target = float(ts[target_index])
        while time < target:
            h = min(step, target - time)
            moment = ts[target_index] - (target - time)
            stages = [slope]
            for i in range(1, 7):
                increment = sum(
                    (coefficient * stage for coefficient, stage in zip(_A[i], stages)),
                    torch.zeros_like(state),
                )
                stages.append(field(moment + _C[i] * h, state + h * increment))
            new = state + h * sum(
                (b * k for b, k in zip(_A[6], stages[:6])), torch.zeros_like(state)
            )
            error = h * sum(
                (e * k for e, k in zip(_E, stages)), torch.zeros_like(state)
            )
            scale = ATOL + RTOL * torch.maximum(state.abs(), new.abs())
            ratio = float((error.detach() / scale).square().mean().sqrt())
            if ratio <= 1.0:
                state, time, slope = new, time + h, stages[6]
                factor = 10.0 if ratio == 0.0 else min(10.0, 0.9 * ratio**-0.2)
            else:
                factor = max(0.2, 0.9 * ratio**-0.2)
            step = h * factor
        rows.append(state)
    return torch.stack(rows)


def _vdp_reference(inputs: Inputs) -> torch.Tensor:
    """The log joint with the adaptive integrator written in PyTorch.

    Parameters
    ----------
    inputs : Inputs
        The stiffness, times, initial state, draw and data.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    mu = inputs["mu"]

    def field(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.stack((x[1], mu * (1.0 - x[0] * x[0]) * x[1] - x[0]))

    level = _dopri5(field, inputs["x0"], inputs["ts"])[:, 0]
    return (
        Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["w"]).sum()
        + Normal(level, real(0.5), validate_args=False).log_prob(inputs["y"]).sum()
    ).reshape(1)


def test_van_der_pol_dopri5(vdp: MonadicProgram, parity: ParityRecorder) -> None:
    # Two adaptive integrations at rtol 1e-9 take different steps, so their
    # solutions agree to a multiple of the tolerance over the horizon.
    parity.check(
        "van_der_pol_dopri5_density",
        qvr=lambda inputs: vdp.log_joint(_RUN, dict(inputs)),
        reference=_vdp_reference,
        inputs=_vdp_inputs(),
        sizes=f"2 states, mu 5, t in [0, {HORIZON:g}], rtol {RTOL:g}, float64",
        tolerance=Tolerance(rtol=1e-6, atol=1e-6),
        differentiate=("mu", "x0"),
        gradient_tolerance=Tolerance(rtol=1e-5, atol=1e-5),
    )


# -- an ensemble of stochastic paths --------------------------------------------

PATHS = 1000
STEPS = 200
SPAN = 2.0

ENSEMBLE = f"""
object Path : FinSet {PATHS}
object One : FinSet 1

define paths(theta : Real, sigma : Real, x0 : Real[Fin {PATHS}], ts : Real[Fin {STEPS + 1}], z : Real[Fin {STEPS}, Fin {PATHS}]) : Real[Fin {STEPS + 1}, Fin {PATHS}] !{{}} =
    return sdeint(drift, diffusion, x0, ts, z)
where
    define drift(t : Real, x : Real[Fin {PATHS}]) : Real[Fin {PATHS}] !{{}} =
        return theta * (1.0 - x)
    define diffusion(t : Real, x : Real[Fin {PATHS}]) : Real[Fin {PATHS}] !{{}} =
        return 0.0 * x + sigma

program ensemble(theta : Real, sigma : Real, x0 : Real[Fin Path], ts : Real[Fin {STEPS + 1}], z : Real[Fin {STEPS}, Fin {PATHS}]) : One -> Real 1
    let xs <- paths(theta, sigma, x0, ts, z)
    let final = xs[{STEPS}]
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Path <- Normal(loc=final, scale=0.5)
    return w

export ensemble
"""


@pytest.fixture(scope="module")
def ensemble() -> MonadicProgram:
    """The ensemble program, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(ENSEMBLE)


def _ensemble_inputs() -> dict[str, torch.Tensor]:
    """The rates, the initial states, the times, the innovations and the data.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(PATHS)
    return {
        "theta": torch.tensor(1.5, dtype=torch.float64),
        "sigma": torch.tensor(0.4, dtype=torch.float64),
        "x0": torch.randn(PATHS, generator=generator, dtype=torch.float64),
        "ts": torch.linspace(0.0, SPAN, STEPS + 1, dtype=torch.float64),
        "z": torch.randn(STEPS, PATHS, generator=generator, dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": torch.randn(PATHS, generator=generator, dtype=torch.float64),
    }


def _ensemble_reference(inputs: Inputs) -> torch.Tensor:
    """The log joint with the Euler-Maruyama loop written in PyTorch.

    Parameters
    ----------
    inputs : Inputs
        The rates, initial states, times, innovations, draw and data.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    theta, sigma, ts, z = inputs["theta"], inputs["sigma"], inputs["ts"], inputs["z"]
    state = inputs["x0"]
    for k in range(STEPS):
        h = ts[k + 1] - ts[k]
        state = state + h * theta * (1.0 - state) + h.sqrt() * sigma * z[k]
    return (
        Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["w"]).sum()
        + Normal(state, real(0.5), validate_args=False).log_prob(inputs["y"]).sum()
    ).reshape(1)


def test_sde_ensemble(ensemble: MonadicProgram, parity: ParityRecorder) -> None:
    parity.check(
        "sde_ensemble_density",
        qvr=lambda inputs: ensemble.log_joint(_RUN, dict(inputs)),
        reference=_ensemble_reference,
        inputs=_ensemble_inputs(),
        sizes=f"{PATHS} paths, {STEPS} Euler-Maruyama steps, float64",
        tolerance=Tolerance(rtol=1e-11, atol=1e-9),
        differentiate=("theta", "sigma", "x0"),
        gradient_tolerance=Tolerance(rtol=1e-9, atol=1e-9),
    )
