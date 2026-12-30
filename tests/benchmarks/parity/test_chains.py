"""Parity of recursions: marginalized chains and folds, small and realistic.

- ``hmm_chain_small`` and ``hmm_chain_realistic``: a hidden Markov model with
  Gaussian emissions whose states a ``scan`` over a ``marginalize`` cell sums
  out (two states over 50 steps; eight states over 2000 steps). The
  reference is the scaled forward algorithm a PyTorch user writes: one
  ``logsumexp`` over the previous states per step.
- ``hmm_fold_small``: the forward recursion of a two-state model written as a
  QVR ``fold`` over 50 steps of emission scores, against the same loop.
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

_VALUES = Tolerance(rtol=1e-10, atol=1e-8)
_GRADIENTS = Tolerance(rtol=1e-8, atol=1e-10)


def _chain_source(states: int) -> str:
    """A hidden Markov model whose chain is a scan over a marginalize cell.

    Parameters
    ----------
    states : int
        The number of hidden states.

    Returns
    -------
    str
        The QVR source.
    """
    return f"""
object State : FinSet {states}
object In : Real 1
object Out : Real 1

program hmm_step(u_t, z_prev) : In * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        observe y <- Normal(loc=centers[z], scale=1.0)
    return z

define chain = scan(hmm_step, init=start)

program hmm(start : Real[Fin State], transition : Real[Fin State, Fin State], centers : Real[Fin State]) : In -> Out
    let path <- apply chain [transition, centers, start]
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w

export hmm
"""


SMALL = (2, 50)
REALISTIC = (8, 2000)


@pytest.fixture(scope="module")
def small_chain() -> MonadicProgram:
    """The two-state chain, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(_chain_source(SMALL[0]))


@pytest.fixture(scope="module")
def realistic_chain() -> MonadicProgram:
    """The eight-state chain, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(_chain_source(REALISTIC[0]))


def _chain_inputs(states: int, steps: int) -> dict[str, torch.Tensor]:
    """Initial and transition probabilities, state centres, observations and the draw.

    Parameters
    ----------
    states : int
        The number of hidden states.
    steps : int
        The length of the sequence.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(states * steps)
    start = torch.softmax(
        torch.randn(states, generator=generator, dtype=torch.float64), -1
    )
    transition = torch.softmax(
        torch.randn(states, states, generator=generator, dtype=torch.float64), -1
    )
    return {
        "start": start,
        "transition": transition,
        "centers": torch.linspace(-2.0, 2.0, states, dtype=torch.float64),
        "y": 2.0 * torch.randn(1, steps, generator=generator, dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
    }


def _forward_algorithm(inputs: Inputs) -> torch.Tensor:
    """The log joint by the scaled forward algorithm in PyTorch.

    Parameters
    ----------
    inputs : Inputs
        The probabilities, the centres, the observations and the draw.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    # Categorical normalizes its probabilities, so the reference does too.
    start, transition = inputs["start"], inputs["transition"]
    log_alpha = torch.log(start / start.sum())
    log_transition = torch.log(transition / transition.sum(-1, keepdim=True))
    emissions = Normal(inputs["centers"], real(1.0), validate_args=False).log_prob(
        inputs["y"][0].unsqueeze(-1)
    )
    evidence = torch.zeros((), dtype=log_alpha.dtype)
    for emission in emissions:
        step = torch.logsumexp(log_alpha.unsqueeze(-1) + log_transition, 0) + emission
        normalizer = torch.logsumexp(step, 0)
        evidence = evidence + normalizer
        log_alpha = step - normalizer
    draw = Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["w"]).sum()
    return (evidence + draw).reshape(1)


def _check_chain(
    program: MonadicProgram,
    parity: ParityRecorder,
    case: str,
    states: int,
    steps: int,
) -> None:
    run = torch.zeros(1, steps, 1, dtype=torch.float64)
    parity.check(
        case,
        qvr=lambda inputs: program.log_joint(run, dict(inputs)),
        reference=_forward_algorithm,
        inputs=_chain_inputs(states, steps),
        sizes=f"{states} states, {steps} steps, float64",
        tolerance=_VALUES,
        differentiate=("start", "transition", "centers"),
        gradient_tolerance=_GRADIENTS,
    )


def test_small_marginalized_chain(
    small_chain: MonadicProgram, parity: ParityRecorder
) -> None:
    _check_chain(small_chain, parity, "hmm_chain_small", *SMALL)


def test_realistic_marginalized_chain(
    realistic_chain: MonadicProgram, parity: ParityRecorder
) -> None:
    _check_chain(realistic_chain, parity, "hmm_chain_realistic", *REALISTIC)


# -- a small fold ---------------------------------------------------------------

FOLD_STATES = 2
FOLD_STEPS = 50

FOLD = f"""
object One : FinSet 1

program likelihood(start : Real[Fin {FOLD_STATES}], transition : Real[Fin {FOLD_STATES}, Fin {FOLD_STATES}], emissions : Real[Fin {FOLD_STEPS}, Fin {FOLD_STATES}]) : One -> Real 1
    let alpha = fold(emissions, start, message -> emission -> map(transition, column -> logsumexp(message + column)) + emission)
    score evidence = logsumexp(alpha)
    let z <- sample Normal(loc=0.0, scale=1.0)
    return z

export likelihood
"""


@pytest.fixture(scope="module")
def fold_program() -> MonadicProgram:
    """The fold, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(FOLD)


def _fold_inputs() -> dict[str, torch.Tensor]:
    """Log initial and transition probabilities, emission scores, and the draw.

    The transition is passed with its source state on the last axis.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(FOLD_STEPS)
    start = torch.randn(FOLD_STATES, generator=generator, dtype=torch.float64)
    transition = torch.randn(
        FOLD_STATES, FOLD_STATES, generator=generator, dtype=torch.float64
    )
    return {
        "start": torch.log_softmax(start, -1),
        "transition": torch.log_softmax(transition, -1).T.contiguous(),
        "emissions": torch.randn(
            FOLD_STEPS, FOLD_STATES, generator=generator, dtype=torch.float64
        ),
        "z": torch.zeros(1, dtype=torch.float64),
    }


def _fold_reference(inputs: Inputs) -> torch.Tensor:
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


def test_small_fold(fold_program: MonadicProgram, parity: ParityRecorder) -> None:
    run = torch.zeros(1, 1)
    parity.check(
        "hmm_fold_small",
        qvr=lambda inputs: fold_program.log_joint(run, dict(inputs)),
        reference=_fold_reference,
        inputs=_fold_inputs(),
        sizes=f"{FOLD_STATES} states, {FOLD_STEPS} steps, float64",
        tolerance=_VALUES,
        differentiate=("transition", "emissions"),
        gradient_tolerance=_GRADIENTS,
    )
