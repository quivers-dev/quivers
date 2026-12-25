"""Executors run again after their inputs are changed in place.

A repeated run shows that a call leaves nothing behind that changes the
next one. These checks change the tensors an executor was given, or the
weights a kept plan is run on, and compare the second run with the oracle
at the new weights, so a value kept from the first run is a mismatch.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from functools import partial

import torch

from quivers.categorical.traced import KleeneStarTrace
from quivers.continuous.programs import MonadicProgram
from quivers.core.elimination import plan_contraction, run_contraction
from quivers.core.morphisms import observed
from quivers.core.objects import CoproductSet, FinSet
from quivers.qiec.contracts import FailurePolicy, Unestablished
from quivers.qiec.program_runtime import run_deduction
from quivers.stochastic._kleene import kleene_star
from quivers.stochastic.semiring import LOG_PROB
from tests.evidence.checks import closure, contraction, machine, mixture
from tests.evidence.checks._registry import add
from tests.evidence.checks.span import double_precision
from tests.evidence.compare import (
    Accuracy,
    Mismatch,
    compare_number,
    compare_tensor,
)
from tests.evidence.oracles import closed_forms, exact, finite_effects
from tests.evidence.problems import logarithm
from tests.evidence.sources import program

PRIORS = (mixture.PRIOR, (Fraction(1, 8), Fraction(7, 8)))
"""The distribution of a mixture's draw, before and after an update."""

INITIALS = (mixture.INITIAL, (Fraction(5, 8), Fraction(3, 8)))
"""The distribution of a chain's first state, before and after an update."""


def _halved(matrix: exact.Matrix) -> exact.Matrix:
    """A matrix with every entry halved.

    Parameters
    ----------
    matrix : exact.Matrix
        The matrix.

    Returns
    -------
    exact.Matrix
        The halves.
    """
    return [[value / 2 for value in row] for row in matrix]


def check_star_update() -> None:
    """Compare a closure before and after its matrix is changed in place."""
    before = closure.rational(closure.MATRICES["dense"])
    held = torch.empty(len(before), len(before), dtype=torch.float64)
    for matrix in (before, _halved(before)):
        held.copy_(closure.encode(matrix, True))
        compare_tensor(
            kleene_star(held, LOG_PROB),
            closure.closure_reference(matrix, "logprob"),
            closure.star_accuracy(matrix, True),
            "closure after an update",
        )


def check_trace_update() -> None:
    """Compare a trace before and after its morphism's tensor is changed."""
    outer = FinSet(name="A", cardinality=2)
    loop = FinSet(name="U", cardinality=2)
    whole = CoproductSet(components=(outer, loop))
    algebra = closure.TRACES["markov"]
    before = closure.rational(closure.FEEDBACK)
    held = closure.encode(before, False)
    morphism = observed(whole, whole, held, algebra=algebra)
    for matrix in (before, _halved(before)):
        morphism.tensor.copy_(closure.encode(matrix, False))
        compare_tensor(
            KleeneStarTrace(algebra).trace(morphism, loop, outer, outer).tensor,
            closure.encode(closure.trace_reference(matrix, "markov"), False),
            closure.trace_accuracy(matrix, False),
            "trace after an update",
        )


def check_plan_update() -> None:
    """Compare a kept contraction plan's runs before and after an update."""
    spec, sizes, tables, held = contraction.inputs_of("chain", "logprob", zeros=False)
    _, _, others, changed = contraction.inputs_of("chain", "logprob", zeros=True)
    letters, output = spec.split("->")
    algebra = contraction.RULES["logprob"]
    plan = plan_contraction(algebra, letters.split(","), output, sizes)
    updates = [(tables, [value.clone() for value in held]), (others, changed)]
    for entries, values in updates:
        for tensor, value in zip(held, values, strict=True):
            tensor.copy_(value)
        compare_tensor(
            run_contraction(plan, algebra, held)[0],
            contraction.tensor(
                "logprob",
                output,
                sizes,
                contraction.reference("logprob", spec, sizes, entries),
            ),
            contraction.accuracy("chain", "logprob"),
            "contraction plan after an update",
        )


def check_mixture_update() -> None:
    """Compare a mixture's log joint before and after its prior is changed."""
    with double_precision():
        held = mixture.floats(mixture.PRIOR)
        for prior in PRIORS:
            held.copy_(mixture.floats(prior))
            wanted = finite_effects.evidence(
                partial(mixture.mixture, groups=(0,) * len(mixture.ROWS), prior=prior)
            )
            compare_tensor(
                mixture.log_joint("ungrouped", held),
                torch.tensor([logarithm(wanted)], dtype=torch.float64),
                mixture.mixture_accuracy(),
                "mixture after an update",
            )


def check_chain_update() -> None:
    """Compare a chain's log joint before and after its first row is changed."""
    model = program("hmm").morphism
    assert isinstance(model, MonadicProgram)
    with double_precision():
        sites = mixture.chain_sites()
        for initial in INITIALS:
            sites["initial_row"].copy_(mixture.floats(initial))
            weight = exact.forward(
                initial, mixture.TRANSITION, mixture.EMISSION, mixture.SYMBOLS
            )
            compare_tensor(
                model.log_joint(torch.tensor([mixture.SYMBOLS]), sites),
                torch.tensor(
                    [logarithm(weight) + 2 * mixture.UNIFORM_THREE],
                    dtype=torch.float64,
                ),
                mixture.mixture_accuracy(),
                "chain after an update",
            )


def check_chained_update(
    turns: Sequence[Fraction] = (machine.ROUNDED_TURN, machine.ROUNDED_TURN / 2),
) -> None:
    """Compare a search's cyclic weight before and after a rule's is changed.

    Parameters
    ----------
    turns : Sequence of Fraction
        The weight of one turn of the cycle in each run.

    Raises
    ------
    Mismatch
        If a run claims a weight, or the value held is not the closed form
        within rounding.
    """
    module = machine.lower_cycle_without_tolerance("chained", "LogProb")
    held = torch.zeros((), dtype=torch.float64)
    for turn in turns:
        held.fill_(logarithm(turn))
        weight = run_deduction(
            module,
            "M",
            tokens=["a"],
            parameters={"M.rule.there:": held, "M.rule.back:": 0.0},
            fuel=300_000,
            on_failure=FailurePolicy.RETURN_UNESTABLISHED,
        ).weight
        if not isinstance(weight, Unestablished):
            raise Mismatch("value", float("inf"), f"a turn of {turn} gave {weight!r}")
        assert isinstance(weight.value, torch.Tensor)
        compare_number(
            float(weight.value),
            logarithm(closed_forms.geometric(turn)),
            Accuracy(domain="log", operations=machine.ROUNDINGS, magnitude=1.0),
            f"machine chained at a turn of {turn}",
        )


def _register() -> None:
    """Register every check of this module."""
    for name, row, check in (
        ("closure", "kleene-star", check_star_update),
        ("trace", "kleene-star-trace", check_trace_update),
        ("contraction-plan", "contraction-plan", check_plan_update),
        ("mixture", "marginalize-ungrouped", check_mixture_update),
        ("chain", "marginalize-chain", check_chain_update),
        ("chained", "machine-chained", check_chained_update),
    ):
        add(f"update/{name}", row, "Q24", check)


_register()
