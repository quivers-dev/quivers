"""Folds over the outcome rows of a lexical deduction.

A program's outcome query declares a family of rows, ``D.Outcomes`` for the
goals of a deduction and ``D.BooleanOutcomes`` for its Boolean readings, each
an empty list or a key, a log weight and the rest. A ``deriving`` clause names
such a family as it names a declared one. These tests compare its fold with the
masses of the grammar, on sentences with several rows and with none, and pin
the refusals: the fold of a family that derives none, and the fold of proof
rows, whose key type depends on the size of the proof.
"""

from __future__ import annotations

from math import exp

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

GRAMMAR = """import std.semiring as SR

object Token : FinSet 2
object Result : Real 1

deduction Vote[W = SR.LogProb] : Token -> Token [normalize=lhs]
    atoms span, A, B, S, word
    rule no : span(I, J, A) |- span(I, J, S)
    rule yes : span(I, J, B) |- span(I, J, S)
    lexicon
        "x" : A = word
        "y" : A = word
        "x" : B = word

interpret decision : Vote -> Bool
    axiom span = lexical
    rule no = reject
    rule yes = accept

define lexical(word : String) : Bool !{} =
    return false

define reject(value : Bool) : Bool !{} =
    return false

define accept(value : Bool) : Bool !{} =
    return true
"""

DERIVED = """
deriving (Fold) for Vote.Outcomes

deriving (Fold) for Vote.BooleanOutcomes
"""

FOLDS = """
define total(rows : Vote.Outcomes) : Real !{} =
    Vote.Outcomes.fold[Real](zero, step, rows)
where
    define zero(u : Unit) : Real !{} =
        return 0.0
    define step(row : Vote.Item * Real * Real) : Real !{} =
        let (_, weight, rest) = row
        return 10.0 + exp(weight) + rest

define accepted(rows : Vote.BooleanOutcomes) : Real !{} =
    Vote.BooleanOutcomes.fold[Real](zero, step, rows)
where
    define zero(u : Unit) : Real !{} =
        return 0.0
    define step(row : Bool * Real * Real) : Real !{} =
        let (accept, weight, rest) = row
        if accept then
            return 10.0 + exp(weight) + rest
        else
            return 10.0 + rest

program goals : Token -> Result
    let rows = parse_outcomes(Vote, sentence, "category")
    let answer <- total(rows)
    return answer

program readings : Token -> Result
    let rows = parse_packed_boolean_outcomes(Vote, sentence, decision)
    let answer <- accepted(rows)
    return answer

export goals
export readings
"""


@pytest.fixture(scope="module")
def compiled():
    return loads(GRAMMAR + DERIVED + FOLDS)


@pytest.mark.parametrize(
    ("sentence", "goals", "readings"),
    [
        # A has two words of mass 1/2 each and B the one word x; S rewrites to
        # A or to B with mass 1/2 each. The goals of x are A, B and S.
        (("x",), 30.0 + 0.5 + 1.0 + 0.75, 20.0 + 0.5),
        (("y",), 20.0 + 0.5 + 0.25, 10.0),
        # no rule spans two words
        (("x", "x"), 0.0, 0.0),
    ],
    ids=["a word of both categories", "a word of one category", "no goal"],
)
def test_a_fold_adds_up_the_rows_of_each_family(
    compiled, sentence: tuple[str, ...], goals: float, readings: float
) -> None:
    data = {"sentence": sentence}
    assert float(compiled.run("goals", data=data).value) == pytest.approx(goals)
    assert float(compiled.run("readings", data=data).value) == pytest.approx(readings)


def test_a_row_family_that_derives_no_fold_is_named_with_the_clause_that_does() -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(GRAMMAR + FOLDS)
    message = str(raised.value)
    assert raised.value.code == "qiec-route"
    assert "unknown computation 'Vote.Outcomes.fold'" in message
    assert "`deriving (Fold) for Vote.Outcomes`" in message


def test_the_fold_of_proof_rows_is_refused_at_the_clause() -> None:
    """A proof row's key is a proof of some size, which the row's own binder
    names and one algebra cannot receive."""
    source = (
        GRAMMAR
        + """
deriving (Fold) for Vote.Proofs

program proofs : Token -> Result
    let rows = parse_proofs(Vote, sentence, 4)
    let answer <- first(rows)
    return answer

define first(rows : Vote.Proofs) : Real !{} =
    return 0.0
"""
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    message = str(raised.value)
    assert raised.value.code == "qiec-deriving"
    assert "field key of constructor Vote.proof_entry" in message
