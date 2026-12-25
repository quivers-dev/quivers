"""Moded judgments: type inference, mode checking, and weighted charts.

Simple-type inference for the lambda calculus with products and a monad is
declared as moded rules in `tests.structural.stlc`. It is compared with a
hand-written algorithm W on seeded random terms, its mode check is shown
to reject undetermined outputs, and its chart reading under the
log-probability and Boolean semirings is computed for an ambiguous term.
"""

from __future__ import annotations

import math
import random

import pytest
import torch

from quivers.stochastic.semiring import BOOLEAN, LOG_PROB, VITERBI
from quivers.structural.theories.judgments import (
    ContextValue,
    JudgmentError,
    JudgmentFailure,
    JudgmentSystem,
    probability_weights,
    rule_from_text,
)
from quivers.structural.theories.nbe import _ground
from quivers.structural.patterns import from_term
from quivers.structural.signature import Term, bound_var
from tests.structural import stlc
from tests.structural.stlc import SIGNATURE, TY, HandInference, base, canonical_type

SEED = 481
SAMPLES = 250
DEPTH = 4

EMPTY = ContextValue(entries=())


def _principal(system: JudgmentSystem, term: Term) -> list[Term]:
    """The canonical types the judgment infers for a closed term.

    Parameters
    ----------
    system : JudgmentSystem
        The judgments.
    term : Term
        The term.

    Returns
    -------
    list of Term
        One canonical type per derivation.
    """
    return [
        canonical_type(_ground(outputs[0]))
        for outputs in system.infer("Ty", EMPTY, term, None)
    ]


def test_inference_agrees_with_algorithm_w() -> None:
    """Differential: the judgment's types are algorithm W's principal types."""
    system = stlc.system()
    rng = random.Random(SEED)
    for _ in range(SAMPLES):
        term = stlc.random_term(rng, (), stlc.random_type(rng, 2), DEPTH)
        expected = HandInference().infer(term)
        assert expected is not None
        assert _principal(system, term) == [canonical_type(expected)], term


def test_ill_typed_terms_fail_alike() -> None:
    """Require terms algorithm W refuses to have no derivation, with a reason."""
    system = stlc.system()
    rng = random.Random(SEED + 1)
    refused = 0
    for _ in range(SAMPLES):
        left = stlc.random_term(rng, (), stlc.random_type(rng, 1), 2)
        right = stlc.random_term(rng, (), stlc.random_type(rng, 1), 2)
        term = Term(op="App", args=(left, right))
        if HandInference().infer(term) is None:
            refused += 1
            with pytest.raises(JudgmentFailure, match="cannot unify"):
                system.infer("Ty", EMPTY, term, None)
        else:
            assert len(system.infer("Ty", EMPTY, term, None)) == 1
    assert refused >= SAMPLES // 2


def test_open_terms_read_their_context() -> None:
    """Require a free variable's type to come from the context by index."""
    system = stlc.system()
    context = ContextValue(entries=(from_term(base("o")), from_term(base("nat"))))
    succ = Term(op="Const", args=("succ",))
    term = Term(
        op="Pair",
        args=(bound_var("Term", 1), Term(op="App", args=(succ, bound_var("Term", 0)))),
    )
    (outputs,) = system.infer("Ty", context, term, None)
    assert _ground(outputs[0]) == Term(op="Prod", args=(base("o"), base("nat")))
    with pytest.raises(JudgmentFailure, match="variable 2 is outside a context of 2"):
        system.infer("Ty", context, bound_var("Term", 2), None)


def test_mode_check_names_an_undetermined_output() -> None:
    """Require a rule whose output no premise determines to be refused."""
    forms = {"Ty": TY}
    bad = rule_from_text(
        "weird", "Ty(ctx, M, B) |- Ty(ctx, Fst(M), Arr(A, B))", forms, SIGNATURE
    )
    with pytest.raises(JudgmentError, match="output variable 'A' of Ty"):
        JudgmentSystem(SIGNATURE, (TY,), (*stlc.rules(), bad))
    scheme = rule_from_text("anything", '|- Ty(ctx, Const("c"), A)', forms, SIGNATURE)
    with pytest.raises(JudgmentError, match=r"rule anything\[A\]"):
        JudgmentSystem(SIGNATURE, (TY,), (scheme,))
    fresh = rule_from_text(
        "anything",
        '|- Ty(ctx, Const("c"), A)',
        forms,
        SIGNATURE,
        schematic=("A",),
    )
    JudgmentSystem(SIGNATURE, (TY,), (fresh,))


def test_mode_check_requires_a_determined_term_input() -> None:
    """Require a premise's term argument to be known before the premise."""
    forms = {"Ty": TY}
    bad = rule_from_text(
        "guess", "Ty(ctx, N, A) |- Ty(ctx, Ret(M), T(A))", forms, SIGNATURE
    )
    with pytest.raises(JudgmentError, match="variable 'N' of the term argument"):
        JudgmentSystem(SIGNATURE, (TY,), (bad,))


AMBIGUOUS = {"amb_o": ('|- Ty(ctx, Const("c"), Base("o"))', 0.75)}
AMBIGUOUS_NAT = {"amb_nat": ('|- Ty(ctx, Const("c"), Base("nat"))', 0.25)}


def _ambiguous_system() -> JudgmentSystem:
    """The typing judgment with a constant typed two ways, with weights.

    Returns
    -------
    JudgmentSystem
        The system; ``c`` is ``o`` with probability 3/4 and ``nat`` with 1/4.
    """
    forms = {"Ty": TY}
    rules = [rule for rule in stlc.rules() if rule.name not in ("const_c",)]
    weights = probability_weights({"amb_o": 0.75, "amb_nat": 0.25})
    for name, (text, _probability) in {**AMBIGUOUS, **AMBIGUOUS_NAT}.items():
        rules.append(rule_from_text(name, text, forms, SIGNATURE, weight=weights[name]))
    return JudgmentSystem(SIGNATURE, (TY,), rules)


def test_weighted_typing_gives_a_distribution_over_typings() -> None:
    """Require the log-probability chart to weigh each typing by its rules."""
    system = _ambiguous_system()
    c = Term(op="Const", args=("c",))
    pair = Term(op="Pair", args=(c, c))
    chart = system.chart(system.goal("Ty", EMPTY, pair, None), LOG_PROB)
    found = {item[3]: float(weight) for item, weight in chart.items()}
    expected = {
        "Prod(Base('o'), Base('o'))": math.log(0.75 * 0.75),
        "Prod(Base('o'), Base('nat'))": math.log(0.75 * 0.25),
        "Prod(Base('nat'), Base('o'))": math.log(0.25 * 0.75),
        "Prod(Base('nat'), Base('nat'))": math.log(0.25 * 0.25),
    }
    assert found.keys() == expected.keys()
    for key, value in expected.items():
        assert found[key] == pytest.approx(value, abs=1e-12)
    total = torch.logsumexp(
        torch.tensor(list(found.values()), dtype=torch.float64), dim=0
    )
    assert float(total) == pytest.approx(0.0, abs=1e-12)


def test_context_disambiguates_a_weighted_typing() -> None:
    """Require an application to keep only the typing its argument admits."""
    system = _ambiguous_system()
    c = Term(op="Const", args=("c",))
    succ = Term(op="Const", args=("succ",))
    term = Term(op="App", args=(succ, c))
    chart = system.chart(system.goal("Ty", EMPTY, term, None), LOG_PROB)
    assert {item[3]: float(weight) for item, weight in chart.items()} == {
        "Base('nat')": pytest.approx(math.log(0.25), abs=1e-12)
    }
    viterbi = system.chart(
        system.goal("Ty", EMPTY, Term(op="Pair", args=(c, c)), None), VITERBI
    )
    best = max(float(weight) for weight in viterbi.values())
    assert best == pytest.approx(math.log(0.75 * 0.75), abs=1e-12)


def test_boolean_chart_is_derivability() -> None:
    """Require the Boolean semiring to mark every typing derivable."""
    system = _ambiguous_system()
    c = Term(op="Const", args=("c",))
    chart = system.chart(system.goal("Ty", EMPTY, c, None), BOOLEAN)
    assert sorted(item[3] for item in chart) == ["Base('nat')", "Base('o')"]
    assert all(bool(weight) for weight in chart.values())


def test_shared_subderivations_are_counted_once_per_derivation() -> None:
    """Require the chart's inside weight to sum over derivations, not items."""
    system = _ambiguous_system()
    c = Term(op="Const", args=("c",))
    double = Term(op="Fst", args=(Term(op="Pair", args=(c, c)),))
    chart = system.chart(system.goal("Ty", EMPTY, double, None), LOG_PROB)
    found = {item[3]: float(weight) for item, weight in chart.items()}
    assert found["Base('o')"] == pytest.approx(
        math.log(0.75 * (0.75 + 0.25)), abs=1e-12
    )
    assert found["Base('nat')"] == pytest.approx(
        math.log(0.25 * (0.75 + 0.25)), abs=1e-12
    )
