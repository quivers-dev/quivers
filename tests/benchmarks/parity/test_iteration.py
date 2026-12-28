"""Parity of iteration: QVR folds and scans against the loops a PyTorch user writes.

Every case runs at a small size, where the per-call overhead of the compiled
path dominates, and at a realistic one, where the per-step cost does:

- ``hmm_forward_fold``: the forward recursion of an eight-state hidden Markov
  model folded over emission scores, then the log likelihood; the reference
  makes one ``logsumexp`` per step;
- ``affine_recursion``: a scalar first-order recursion ``x = a * x + u``
  folded over a sequence of shocks and observed with normal noise, up to
  10^5 steps;
- ``linear_ode_rk4``: a ten-state linear system, the field
  ``std.ode.linear_field``, integrated by ``std.ode.rk4``, its first
  coordinate observed with normal noise; the reference is the classical
  Runge-Kutta loop.
"""

from __future__ import annotations

from functools import cache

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

# -- the forward algorithm ------------------------------------------------------

STATES = 8
HMM_STEPS = (100, 10_000)


def _hmm_source(steps: int) -> str:
    """The forward-algorithm program over some number of steps.

    Parameters
    ----------
    steps : int
        The number of emissions.

    Returns
    -------
    str
        The QVR source.
    """
    return f"""
object One : FinSet 1

program likelihood(start : Real[Fin {STATES}], transition : Real[Fin {STATES}, Fin {STATES}], emissions : Real[Fin {steps}, Fin {STATES}]) : One -> Real 1
    let alpha = fold(emissions, start, message -> emission -> map(transition, column -> logsumexp(message + column)) + emission)
    score evidence = logsumexp(alpha)
    let z <- sample Normal(loc=0.0, scale=1.0)
    return z

export likelihood
"""


@cache
def _hmm_program(steps: int) -> MonadicProgram:
    """The forward-algorithm program at one size, compiled once.

    Parameters
    ----------
    steps : int
        The number of steps.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(_hmm_source(steps))


def _hmm_inputs(steps: int) -> dict[str, torch.Tensor]:
    """Log initial and transition probabilities, emission scores, and the draw.

    The transition is passed with its source state on the last axis, so that
    row ``j`` holds the log probabilities of reaching state ``j``.

    Parameters
    ----------
    steps : int
        The number of emissions.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(steps)
    start = torch.randn(STATES, generator=generator, dtype=torch.float64)
    transition = torch.randn(STATES, STATES, generator=generator, dtype=torch.float64)
    return {
        "start": torch.log_softmax(start, -1),
        "transition": torch.log_softmax(transition, -1).T.contiguous(),
        "emissions": torch.randn(
            steps, STATES, generator=generator, dtype=torch.float64
        ),
        "z": torch.zeros(1, dtype=torch.float64),
    }


def _hmm_reference(inputs: Inputs) -> torch.Tensor:
    """The log joint by a hand-written PyTorch loop.

    Parameters
    ----------
    inputs : Inputs
        The log probabilities, the emission scores and the draw.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    alpha = inputs["start"]
    transition = inputs["transition"]
    for emission in inputs["emissions"]:
        alpha = torch.logsumexp(alpha + transition, -1) + emission
    draw = Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["z"]).sum()
    return (torch.logsumexp(alpha, -1) + draw).reshape(1)


@pytest.mark.parametrize("steps", HMM_STEPS, ids=lambda steps: f"{steps}_steps")
def test_forward_algorithm_fold(steps: int, parity: ParityRecorder) -> None:
    program = _hmm_program(steps)
    parity.check(
        "hmm_forward_fold",
        qvr=lambda inputs: program.log_joint(_RUN, dict(inputs)),
        reference=_hmm_reference,
        inputs=_hmm_inputs(steps),
        sizes=f"{STATES} states, {steps} steps, float64",
        tolerance=Tolerance(rtol=1e-10, atol=1e-8),
        differentiate=("transition", "emissions"),
        gradient_tolerance=Tolerance(rtol=1e-8, atol=1e-10),
    )


# -- a first-order recursion ----------------------------------------------------

RECURSION_STEPS = (100, 100_000)
PERSISTENCE = 0.999


def _recursion_source(steps: int) -> str:
    """The recursion program over some number of shocks.

    Parameters
    ----------
    steps : int
        The number of shocks.

    Returns
    -------
    str
        The QVR source.
    """
    return f"""
object One : FinSet 1

program recursion(a : Real, shocks : Real[Fin {steps}]) : One -> Real 1
    let level = fold(shocks, 0.0, x -> u -> a * x + u)
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : One <- Normal(loc=level, scale=1.0)
    return w

export recursion
"""


@cache
def _recursion_program(steps: int) -> MonadicProgram:
    """The recursion program at one size, compiled once.

    Parameters
    ----------
    steps : int
        The number of steps.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(_recursion_source(steps))


def _recursion_inputs(steps: int) -> dict[str, torch.Tensor]:
    """The persistence, the shocks, the draw and one observation.

    Parameters
    ----------
    steps : int
        The number of shocks.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(steps + 1)
    return {
        "a": torch.tensor(PERSISTENCE, dtype=torch.float64),
        "shocks": torch.randn(steps, generator=generator, dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": torch.randn(1, generator=generator, dtype=torch.float64),
    }


def _recursion_reference(inputs: Inputs) -> torch.Tensor:
    """The log joint with the recursion written as a PyTorch loop.

    Parameters
    ----------
    inputs : Inputs
        The persistence, the shocks, the draw and the observation.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    a = inputs["a"]
    level = torch.zeros((), dtype=torch.float64)
    for shock in inputs["shocks"]:
        level = a * level + shock
    return (
        Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["w"]).sum()
        + Normal(level, real(1.0), validate_args=False).log_prob(inputs["y"]).sum()
    ).reshape(1)


@pytest.mark.parametrize("steps", RECURSION_STEPS, ids=lambda steps: f"{steps}_steps")
def test_affine_recursion(steps: int, parity: ParityRecorder) -> None:
    program = _recursion_program(steps)
    parity.check(
        "affine_recursion",
        qvr=lambda inputs: program.log_joint(_RUN, dict(inputs)),
        reference=_recursion_reference,
        inputs=_recursion_inputs(steps),
        sizes=f"{steps} steps, float64",
        tolerance=Tolerance(rtol=1e-10, atol=1e-10),
        differentiate=("a", "shocks"),
        gradient_tolerance=Tolerance(rtol=1e-8, atol=1e-10),
    )


# -- a linear ODE ---------------------------------------------------------------

DIMENSION = 10
ODE_STEPS = (100, 5_472)
STEP_SIZE = 0.01


def _ode_source(steps: int) -> str:
    """The linear-system program over some number of Runge-Kutta steps.

    Parameters
    ----------
    steps : int
        The number of steps.

    Returns
    -------
    str
        The QVR source.
    """
    return f"""
import std.ode as O

object Step : FinSet {steps}
object One : FinSet 1

define system(a : Real[Fin {DIMENSION}, Fin {DIMENSION}], b : Real[Fin {DIMENSION}], ts : Real[Fin {steps}], x0 : Real[Fin {DIMENSION}]) : Real[Fin {steps}, Fin {DIMENSION}] !{{}} =
    let field <- O.linear_field[{DIMENSION}](a, b)
    let xs <- O.rk4[{DIMENSION}, {steps}](field, x0, ts)
    return xs

program linear(a : Real[Fin {DIMENSION}, Fin {DIMENSION}], b : Real[Fin {DIMENSION}], ts : Real[Fin Step], x0 : Real[Fin {DIMENSION}]) : One -> Real 1
    let path <- system(a, b, ts, x0)
    let level = map(path, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Step <- Normal(loc=level, scale=0.1)
    return w

export linear
"""


@cache
def _linear_program(steps: int) -> MonadicProgram:
    """The linear-system program at one size, compiled once.

    Parameters
    ----------
    steps : int
        The number of steps.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(_ode_source(steps))


def _ode_inputs(steps: int) -> dict[str, torch.Tensor]:
    """A lightly damped rotation, the times, the start, the draw and the data.

    Parameters
    ----------
    steps : int
        The number of steps.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(steps + 2)
    raw = torch.randn(DIMENSION, DIMENSION, generator=generator, dtype=torch.float64)
    rotation = 0.5 * (raw - raw.T)
    damping = 0.05 * torch.eye(DIMENSION, dtype=torch.float64)
    return {
        "a": rotation - damping,
        "b": 0.1 * torch.randn(DIMENSION, generator=generator, dtype=torch.float64),
        "ts": torch.arange(steps, dtype=torch.float64) * STEP_SIZE,
        "x0": torch.randn(DIMENSION, generator=generator, dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": torch.randn(steps, generator=generator, dtype=torch.float64),
    }


def _ode_reference(inputs: Inputs) -> torch.Tensor:
    """The log joint with the Runge-Kutta loop written in PyTorch.

    Parameters
    ----------
    inputs : Inputs
        The system, the times, the start, the draw and the observations.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    a = inputs["a"]
    b = inputs["b"]
    state = inputs["x0"]
    half = 0.5 * STEP_SIZE
    path = [state]
    for _ in range(int(inputs["ts"].shape[0]) - 1):
        k1 = a @ state + b
        k2 = a @ (state + half * k1) + b
        k3 = a @ (state + half * k2) + b
        k4 = a @ (state + STEP_SIZE * k3) + b
        state = state + STEP_SIZE / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        path.append(state)
    level = torch.stack(path)[:, 0]
    return (
        Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["w"]).sum()
        + Normal(level, real(0.1), validate_args=False).log_prob(inputs["y"]).sum()
    ).reshape(1)


@pytest.mark.parametrize("steps", ODE_STEPS, ids=lambda steps: f"{steps}_steps")
def test_linear_ode_rk4(steps: int, parity: ParityRecorder) -> None:
    program = _linear_program(steps)
    parity.check(
        "linear_ode_rk4",
        qvr=lambda inputs: program.log_joint(_RUN, dict(inputs)),
        reference=_ode_reference,
        inputs=_ode_inputs(steps),
        sizes=f"{DIMENSION} states, {steps} rk4 steps, float64",
        tolerance=Tolerance(rtol=1e-10, atol=1e-10),
        differentiate=("a", "b", "x0"),
        gradient_tolerance=Tolerance(rtol=1e-8, atol=1e-10),
    )
