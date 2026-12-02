"""A schema index used as data in a rule's conclusion.

A schema's static index is a value of its sort, so an instance may record
it in the item it concludes: ``Comp(n, F, G)`` holds the composition
degree. Positions index judgments; an integer a term holds is a term's
integer field, typed ``Int`` by the item family, so the instances agree
with the rules written out by hand on the compiled agenda and on the
reference machine.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.deduction_reification import slot_sorts
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec

from tests.dsl.deductions._support import deduction_system, reference_weight

LEXICON = """\
    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = sleeps
        "probably" : Fwd(S, S) = probably
        "surely" : Fwd(S, S) = surely
        "gives" : Fwd(Fwd(S, NP), NP) = gives
"""

SCHEMA = (
    """\
object Word : FinSet 8

index Dir = Fwd | Bwd

deduction CCG : Word -> Word [start=S, depth=6, tolerance=0.001]
    atoms S, NP, Fwd, Bwd, span, App, Comp, kim, sleeps, probably, surely, gives
    rule fa : span(I, K, Fwd(X, Y), F), span(K, J, Y, A) |- span(I, J, X, App(F, A))
    rule ba : span(I, K, Y, A), span(K, J, Bwd(X, Y), F) |- span(I, J, X, App(F, A))
    rule fc[n : Nat, e : Dir] : span(I, K, Fwd(X, Y), F), span(K, J, Y |e Z ... n, G) |- span(I, J, X |e Z ... n, Comp(n, F, G))
    rules fc[n <= 2, e in {Fwd}] where n > 0
"""
    + LEXICON
)

HAND = (
    """\
object Word : FinSet 8

deduction CCG : Word -> Word [start=S, depth=6, tolerance=0.001]
    atoms S, NP, Fwd, Bwd, span, App, Comp, kim, sleeps, probably, surely, gives
    rule fa : span(I, K, Fwd(X, Y), F), span(K, J, Y, A) |- span(I, J, X, App(F, A))
    rule ba : span(I, K, Y, A), span(K, J, Bwd(X, Y), F) |- span(I, J, X, App(F, A))
    rule fc_1_Fwd : span(I, K, Fwd(X, Y), F), span(K, J, Fwd(Y, Z), G) |- span(I, J, Fwd(X, Z), Comp(1, F, G))
    rule fc_2_Fwd : span(I, K, Fwd(X, Y), F), span(K, J, Fwd(Fwd(Y, Z1), Z2), G) |- span(I, J, Fwd(Fwd(X, Z1), Z2), Comp(2, F, G))
"""
    + LEXICON
)

SENTENCES = (
    ("probably", "surely", "Kim", "sleeps"),
    ("probably", "gives", "Kim", "Kim"),
    ("Kim", "sleeps"),
)


def _deduction(source: str) -> DeductionDecl:
    """The composed deduction of a source."""
    (deduction,) = [
        statement
        for statement in compose_deductions(parse(source)).statements
        if isinstance(statement, DeductionDecl)
    ]
    return deduction


def _charts(source: str) -> list[tuple[float, list[tuple[str, float]]]]:
    """Each sentence's goal weight and chart on the compiled agenda."""
    system = deduction_system(source)
    out = []
    for sentence in SENTENCES:
        view = system(list(sentence))
        chart = sorted(
            (repr(item), float(weight.detach())) for item, weight in view.chart.items()
        )
        out.append((float(view.goal_weight().detach()), chart))
    return out


def test_the_index_is_an_integer_field_of_the_term() -> None:
    assert slot_sorts(_deduction(SCHEMA))["Comp"] == ("int", "item", "item")


def test_the_instances_conclude_the_index_they_were_instantiated_at() -> None:
    charts = _charts(SCHEMA)
    items = [item for _, chart in charts for item, _ in chart]
    assert any("('Comp', ('literal', 1)" in item for item in items)
    assert any("('Comp', ('literal', 2)" in item for item in items)


def test_the_instances_give_the_hand_written_charts() -> None:
    assert _charts(SCHEMA) == _charts(HAND)


def test_the_reference_machine_scores_the_instances_like_the_hand_written_rules() -> (
    None
):
    hand = lower_qvr_to_qiec(parse(HAND), file_path="hand.qvr")
    schema = lower_qvr_to_qiec(parse(SCHEMA), file_path="schema.qvr")
    for sentence in SENTENCES:
        assert reference_weight(schema, sentence) == pytest.approx(
            reference_weight(hand, sentence)
        )


def test_a_term_field_shared_with_a_position_is_refused() -> None:
    shared = HAND.replace("Comp(1, F, G)", "Comp(K, F, G)")
    with pytest.raises(QiecDiagnosticError, match="both as a position and as a term"):
        lower_qvr_to_qiec(parse(shared), file_path="shared.qvr")
