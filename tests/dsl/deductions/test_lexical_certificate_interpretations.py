"""Interpretations of a lexical span deduction's two proof families.

A deduction with a lexicon whose one judgment is the span has span proofs,
``D.SpanProof``, whose lexical leaf is ``axiom span``, and finite
certificates, ``D.Certificate``, whose leaves are ``axiom fact`` and
``axiom lexical``. An interpretation is an algebra of the family whose
leaves its clauses name, and covers every constructor of that family: a
search takes facts beside the sentence, so a certificate fold needs
``axiom fact``. One module may fold both families of one deduction, and a
certificate and the span proof of one derivation fold to the same value
under algebras that agree on the rule.
"""

from __future__ import annotations

import pytest

from quivers.dsl.meta import MetaExpansion, expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

SOURCE = """\
import std.semiring

object Token : FinSet 2

deduction Words[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms span, A, B, S, word
    rule join : span(I, K, A), span(K, J, B) |- span(I, J, S)
    lexicon
        "left" : A = word #[entry=left]
        "right" : B = word #[entry=right]

interpret size : Words -> Int
    rule join = pair
    axiom fact = given
    axiom lexical = leaf

interpret spans : Words -> Int
    rule join = pair
    axiom span = word_leaf

define pair(left : Int, right : Int) : Int !{} =
    return left + right + 1

define given(item : Words.Item, index : Int) : Int !{} =
    return 100

define leaf(item : Words.Item, position : Int, entry : Int) : Int !{} =
    return 1 + 10 * position + 1000 * entry

define word_leaf(word : String) : Int !{} =
    if word == "left" then
        return 1
    else
        return 1011

define read(tokens : String[Fin 2], facts : Words.WeightedItems) : Int !{} =
    let result <- Words.Certificate.search(tokens, facts, Words.span(0, 2, Words.S), 10, 100, Words.SearchOrder.Earliest)
    case result
        Words.WitnessResult.Proved(proof) =>
            size(proof)
        _ =>
            return 0

define built() : Int !{} =
    let left = (Words.axiom_span[0, 1, A]("left") : Words.SpanProof(0, 1, A))
    let right = (Words.axiom_span[1, 2, B]("right") : Words.SpanProof(1, 2, B))
    let proof = (Words.rule_join[0, 1, 2](left, right) : Words.SpanProof(0, 2, S))
    spans[0, 2, S](proof)

define with_fact() : Int !{} =
    let facts = Words.weighted_cons(Words.span(1, 2, Words.B), true, Words.weighted_nil)
    read(["left", "left"], facts)

test "a searched certificate folds its lexical leaves and its rule" =
    expect read(["left", "right"], Words.weighted_nil) == 1013
    expect read(["right", "left"], Words.weighted_nil) == 0

test "a fact leaf of a certificate is folded by axiom fact" =
    expect with_fact() == 102

test "the span proof of the same derivation folds to the same value" =
    expect built() == 1013
"""


def _expanded(source: str) -> MetaExpansion:
    """The source's flat program, its meta phase run."""
    flat = interpret_source(source, loader=MappingLoader({}))
    return expand_meta(flat.module, module_name="main", file_path="main.qvr")


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome by title."""
    expansion = _expanded(source)
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _refusal(source: str) -> str:
    """The message of the refusal loading a source raises."""
    with pytest.raises(QiecDiagnosticError) as caught:
        _outcomes(source)
    return str(caught.value)


def test_both_proof_families_of_one_deduction_fold() -> None:
    outcomes = _outcomes(SOURCE)
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 3


def test_a_certificate_fold_without_a_fact_clause_is_refused() -> None:
    message = _refusal(SOURCE.replace("    axiom fact = given\n", ""))
    assert "missing interpretation for axiom 'fact'" in message


def test_a_certificate_fold_without_a_lexical_clause_is_refused() -> None:
    message = _refusal(SOURCE.replace("    axiom lexical = leaf\n", ""))
    assert "missing interpretation for axiom 'lexical'" in message


def test_an_interpretation_naming_leaves_of_both_families_is_refused() -> None:
    message = _refusal(
        SOURCE.replace(
            "    axiom lexical = leaf\n",
            "    axiom lexical = leaf\n    axiom span = word_leaf\n",
        )
    )
    assert (
        "interpretation 'size' names axiom 'fact', a leaf of the certificates "
        "Words.Certificate, and axiom 'span', a leaf of the span proofs "
        "Words.SpanProof; an interpretation folds one proof family"
    ) in message


def test_a_span_proof_fold_keeps_its_clauses() -> None:
    message = _refusal(SOURCE.replace("    axiom span = word_leaf\n", ""))
    assert "missing interpretation for axiom 'span'" in message
