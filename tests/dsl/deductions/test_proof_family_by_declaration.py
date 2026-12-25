"""A lexical deduction's proof family exists by declaration, not by use.

``D.SpanProof`` is the indexed family of the span proofs of a deduction with
a lexicon. A ``deriving`` declaration naming it finds it whether a program
of the module lists the proofs with ``parse_proofs`` or not, and wherever
that program stands; the description the deriving reads is the family's
own, one constructor per rule and one for the lexical axiom. A deduction
without a lexicon has certificates and no span proofs, and a name that is
no family of the module is still refused.
"""

from __future__ import annotations

import pytest

from quivers.dsl.meta import MetaExpansion, expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

DEDUCTION = """\
import std.semiring

object Token : FinSet 2
object Count : Real 1

deduction Words[W = std.semiring.LogProb] : Token -> Token [start=S]
    atoms span, A, B, S, word
    rule join : span(I, K, A), span(K, J, B) |- span(I, J, S)
    lexicon
        "left" : A = word #[entry=left]
        "right" : B = word #[entry=right]

"""

LISTING = """\
define listed(rows : Words.Proofs) : Real !{} =
    case rows
        Words.proof_end =>
            return 0.0
        Words.proof_entry[i, j, t](_, _, tail) =>
            let rest <- listed(tail)
            return rest + 1.0

program listing : Token -> Count
    let rows = parse_proofs(Words, sentence, 6)
    let n <- listed(rows)
    return n

"""

# The classification the categorial packages derive from a proof family: a
# lexical axiom has one String field and the three span indices, a binary
# rule two premises.
DERIVING = """\
meta define lexical(fields : Seq[FieldDesc], result : Seq[SynIndex]) : Bool !{} =
    let width <- seq_length[SynIndex](result)
    case fields
        SeqCons(FieldDesc(_, TypeName(n), _), SeqNil) =>
            return n == "String" && width == 3
        _ =>
            return false

meta define tally(cs : Seq[CtorDesc], axioms : Int, binary : Int) : SynValue !{} =
    case cs
        SeqNil =>
            return ValueTuple(SeqCons(ValueInt(axioms), SeqCons(ValueInt(binary), SeqNil)))
        SeqCons(CtorDesc(_, _, fields, result, _), rest) =>
            let axiom <- lexical(fields, result)
            let width <- seq_length[FieldDesc](fields)
            if axiom then
                let more <- tally(rest, axioms + 1, binary)
                return more
            else
                if width == 2 then
                    let more <- tally(rest, axioms, binary + 1)
                    return more
                else
                    let more <- tally(rest, axioms, binary)
                    return more

meta define Shape(d : Desc, instances : Seq[String]) : Seq[SynDecl] !{} =
    let Desc(_, _, _, ctors) = d
    let counts <- tally(ctors, 0, 0)
    let result = TypeProduct(SeqCons(StaticType(TypeName("Int")), SeqCons(StaticType(TypeName("Int")), SeqNil)))
    return SeqCons(DeclComputation("proof_shape", SeqNil, SeqNil, result, RowClosed(SeqNil), CompReturn(counts)), SeqNil)

deriving (Shape) for Words.SpanProof

"""

TEST = """\
test "the proof family has one lexical axiom and one binary rule" =
    expect proof_shape() == (1, 1)
"""

TITLE = "the proof family has one lexical axiom and one binary rule"


def _expanded(source: str) -> MetaExpansion:
    """The source's flat program, its meta phase run."""
    flat = interpret_source(source, loader=MappingLoader({}))
    return expand_meta(flat.module, module_name="main", file_path="main.qvr")


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome by title."""
    expansion = _expanded(source)
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize(
    "source",
    [
        DEDUCTION + DERIVING + TEST,
        DEDUCTION + LISTING + DERIVING + TEST,
        DEDUCTION + DERIVING + LISTING + TEST,
    ],
    ids=["no listing", "listing before", "listing after"],
)
def test_a_deriving_reads_the_proof_family_wherever_proofs_are_listed(
    source: str,
) -> None:
    assert _outcomes(source) == {TITLE: "passed"}


def test_a_deriving_for_a_name_that_is_no_family_is_refused() -> None:
    source = DEDUCTION + DERIVING.replace("Words.SpanProof", "Words.Spans") + TEST
    with pytest.raises(QiecDiagnosticError, match="no family is named 'Words.Spans'"):
        _expanded(source)


def test_a_deduction_without_a_lexicon_has_no_span_proof_family() -> None:
    source = (
        DEDUCTION.replace(
            "    lexicon\n"
            '        "left" : A = word #[entry=left]\n'
            '        "right" : B = word #[entry=right]\n',
            "",
        )
        + DERIVING
        + TEST
    )
    with pytest.raises(
        QiecDiagnosticError, match="no family is named 'Words.SpanProof'"
    ):
        _expanded(source)
