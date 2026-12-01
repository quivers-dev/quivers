"""Views between theories: signature checks and per-equation obligations."""

from __future__ import annotations

import panproto
import pytest

from quivers.gat import (
    Derivable,
    Discharged,
    MorphismRecord,
    Refused,
    ViewRefused,
    check_view,
    compose_morphisms,
)
from tests.gat._theories import monoid


def _rename(name: str, mul: str, e: str, sort: str = "N") -> MorphismRecord:
    return MorphismRecord(
        name=name,
        domain="Monoid",
        codomain="Target",
        sort_map={"M": sort},
        op_renames={"mul": mul, "e": e},
    )


def test_a_renaming_into_a_monoid_discharges_every_law_by_its_axiom() -> None:
    target = monoid("Target", sort="N", mul="add", e="zero")
    check = check_view(_rename("additive", "add", "zero"), monoid(), target)
    assert check.status == "passed"
    assert [o.equation for o in check.obligations] == [
        "associativity",
        "left_identity",
        "right_identity",
    ]
    for obligation in check.obligations:
        assert isinstance(obligation, Discharged)
        assert obligation.witness.is_certified
        assert obligation.witness.witness_kind == "axiom"
        assert obligation.witness.axiom == obligation.equation


def test_a_view_that_breaks_an_equation_is_refused_with_its_image() -> None:
    """Subtraction has a right unit but no left unit and is not associative."""
    target = (
        panproto.TheoryBuilder("Target")
        .sort("N")
        .op("sub", ["N", "N"], "N", input_names=["a", "b"])
        .op("zero", [], "N")
        .eq("right_identity", "sub(x, zero())", "x")
        .build()
    )
    check = check_view(_rename("subtractive", "sub", "zero"), monoid(), target)
    assert check.status == "failed"
    by_name = {o.equation: o for o in check.obligations}
    assert isinstance(by_name["right_identity"], Discharged)
    refused = by_name["left_identity"]
    assert isinstance(refused, Refused)
    assert refused.lhs == "mul(e(), x)"
    assert refused.image_lhs == "sub(zero(), x)"
    assert refused.image_rhs == "x"
    assert {o.equation for o in check.refused()} == {"associativity", "left_identity"}


def test_a_derived_term_assignment_is_checked_and_witnessed() -> None:
    """``twice`` sent to ``mul(x, x)``: its law follows from the unit law instance."""
    domain = (
        panproto.TheoryBuilder("Pointed")
        .sort("M")
        .op("e", [], "M")
        .op("twice", ["M"], "M", input_names=["x"])
        .eq("twice_unit", "twice(e())", "e()")
        .build()
    )
    view = MorphismRecord(
        name="doubling",
        domain="Pointed",
        codomain="Monoid",
        sort_map={"M": "M"},
        op_renames={"e": "e"},
        derived_terms={"twice": "mul(x, x)"},
    )
    check = check_view(view, domain, monoid())
    (obligation,) = check.obligations
    assert obligation.image_lhs == "mul(e(), e())"
    assert obligation.image_rhs == "e()"
    assert isinstance(obligation, Derivable | Discharged)
    assert check.status == "passed"


def test_an_ill_typed_derived_term_refuses_the_view() -> None:
    domain = (
        panproto.TheoryBuilder("Doubling")
        .sort("M")
        .op("twice", ["M"], "M", input_names=["x"])
        .build()
    )
    view = MorphismRecord(
        name="bad",
        domain="Doubling",
        codomain="Monoid",
        sort_map={"M": "M"},
        derived_terms={"twice": "mul(x)"},
    )
    with pytest.raises(ViewRefused) as caught:
        check_view(view, domain, monoid())
    assert caught.value.reason == "term_assignment_ill_typed"


def test_an_unmapped_sort_refuses_the_view() -> None:
    view = MorphismRecord(name="partial", domain="Monoid", codomain="Target")
    with pytest.raises(ViewRefused) as caught:
        check_view(view, monoid(), monoid("Target"))
    assert caught.value.reason == "missing_sort_mapping"


def test_views_compose() -> None:
    middle = monoid("Middle", sort="N", mul="add", e="zero")
    first = MorphismRecord(
        name="f",
        domain="Monoid",
        codomain="Middle",
        sort_map={"M": "N"},
        op_renames={"mul": "add", "e": "zero"},
    )
    second = MorphismRecord(
        name="g",
        domain="Middle",
        codomain="Target",
        sort_map={"N": "P"},
        op_renames={"add": "plus", "zero": "nil"},
    )
    composite = compose_morphisms(first, second, middle)
    assert composite.domain == "Monoid"
    assert composite.codomain == "Target"
    assert composite.sort_map == {"M": "P"}
    assert composite.op_renames == {"mul": "plus", "e": "nil"}
    target = monoid("Target", sort="P", mul="plus", e="nil")
    assert check_view(composite, monoid(), target).status == "passed"
