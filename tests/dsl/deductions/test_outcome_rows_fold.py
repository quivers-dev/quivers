"""Folds over the outcome rows of a lexical deduction.

A program's outcome query declares a family of rows, ``D.Outcomes`` for the
goals of a deduction and ``D.BooleanOutcomes`` for its Boolean readings, each
an empty list or a key, a log weight and the rest. A ``deriving`` clause names
such a family as it names a declared one. These tests compare its fold with the
masses of the grammar, on sentences with several rows and with none, and pin
the refusal for a family without a deriving clause. A proof row also
binds the indices of the proof it holds.
"""

from __future__ import annotations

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


PROOF_FOLD = """
deriving (Fold) for Vote.Proofs

program proofs : Token -> Result
    let rows = parse_proofs(Vote, sentence, 4)
    let answer <- count(rows)
    return answer

define count(rows : Vote.Proofs) : Real !{} =
    Vote.Proofs.fold[Real](zero, step, rows)
where
    define zero(u : Unit) : Real !{} =
        return 0.0
    define step(row : Vote.proof_entry.Fields[Real]) : Real !{} =
        let Vote.proof_entry.fields[i,j,cat](key, weight, rest) = row
        return 1.0 + rest
"""


def test_proof_rows_include_the_empty_case() -> None:
    module = loads(GRAMMAR + PROOF_FOLD)
    for sentence, count in [(("x",), 4), (("y",), 2), (("x", "x"), 0)]:
        assert module.run("proofs", data={"sentence": sentence}).value == count


def test_normalized_proofs_count_both_attachments() -> None:
    module = loads(
        """import std.semiring as SR

object Word : FinSet 3
object Out : Real 1

deduction Attachment[S = SR.LogProb] : Word -> Word [start=S, normalize=lhs]
    atoms span, X, Y, Z, Left, Right, S, lex
    rule left_pair : span(I, K, X), span(K, J, Y) |- span(I, J, Left)
    rule right_pair : span(I, K, Y), span(K, J, Z) |- span(I, J, Right)
    rule finish_early : span(I, K, Left), span(K, J, Z) |- span(I, J, S)
    rule finish_late : span(I, K, X), span(K, J, Right) |- span(I, J, S)
    lexicon
        "we" : X = lex
        "saw" : Y = lex
        "them" : Z = lex

deriving (Fold) for Attachment.Proofs

define count(proofs : Attachment.Proofs) : Real !{} =
    Attachment.Proofs.fold[Real](zero, step, proofs)
where
    define zero(u : Unit) : Real !{} =
        return 0.0
    define step(row : Attachment.proof_entry.Fields[Real]) : Real !{} =
        let Attachment.proof_entry.fields[i, j, category](_, _, rest) = row
        return rest + 1.0

program counted(sentence : String[Fin Word], preference : Real[Fin 2]) : Word -> Out
    let proofs = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let n <- count(proofs)
    return n
"""
    )
    result = module.run(
        "counted",
        data={"sentence": ("we", "saw", "them"), "preference": (0.25, 0.75)},
    )
    assert result.value == 2
