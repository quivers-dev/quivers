"""Parity of iteration: the forward algorithm of a hidden Markov model as a QVR ``fold``.

The program folds the forward recursion of an eight-state hidden Markov model
over 10^4 steps of emission scores and scores the log likelihood. The
reference is the loop over the steps a PyTorch user writes by hand, one
``logsumexp`` per step.
"""

from __future__ import annotations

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

STATES = 8
STEPS = 10_000
SEED = 10_000

SOURCE = f"""
object One : FinSet 1

program likelihood(start : Real[Fin {STATES}], transition : Real[Fin {STATES}, Fin {STATES}], emissions : Real[Fin {STEPS}, Fin {STATES}]) : One -> One
    let alpha = fold(emissions, start, message -> emission -> map(transition, column -> logsumexp(message + column)) + emission)
    score evidence = logsumexp(alpha)
    let z <- sample Normal(loc=0.0, scale=1.0)
    return z

export likelihood
"""


@pytest.fixture(scope="module")
def program() -> MonadicProgram:
    """The program, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(SOURCE)


def _inputs() -> dict[str, torch.Tensor]:
    """Log initial and transition probabilities, emission scores, and the draw.

    The transition is passed with its source state on the last axis, so that
    row ``j`` holds the log probabilities of reaching state ``j``.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(SEED)
    start = torch.randn(STATES, generator=generator, dtype=torch.float64)
    transition = torch.randn(STATES, STATES, generator=generator, dtype=torch.float64)
    return {
        "start": torch.log_softmax(start, -1),
        "transition": torch.log_softmax(transition, -1).T.contiguous(),
        "emissions": torch.randn(
            STEPS, STATES, generator=generator, dtype=torch.float64
        ),
        "z": torch.zeros(1, dtype=torch.float64),
    }


def _reference(inputs: Inputs) -> torch.Tensor:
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


def test_forward_algorithm_fold(
    program: MonadicProgram, parity: ParityRecorder
) -> None:
    run = torch.zeros(1, 1)
    parity.check(
        "hmm_forward_fold",
        qvr=lambda inputs: program.log_joint(run, dict(inputs)),
        reference=_reference,
        inputs=_inputs(),
        sizes=f"{STATES} states, {STEPS} steps, float64",
        tolerance=Tolerance(rtol=1e-10, atol=1e-8),
        differentiate=("transition", "emissions"),
        gradient_tolerance=Tolerance(rtol=1e-8, atol=1e-10),
    )
