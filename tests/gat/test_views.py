"""Views between theories: signature checks and per-equation obligations."""

from __future__ import annotations

import panproto
import pytest

from quivers.gat import (
    Assumed,
    Derivable,
    Discharged,
    MorphismRecord,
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


def _subtraction(*laws: tuple[str, str, str]) -> panproto.Theory:
    builder = (
        panproto.TheoryBuilder("Target")
        .sort("N")
        .op("sub", ["N", "N"], "N", input_names=["a", "b"])
        .op("zero", [], "N")
    )
    for name, lhs, rhs in laws:
        builder = builder.eq(name, lhs, rhs)
    return builder.build()


def test_a_view_that_breaks_an_equation_is_refused_with_its_image() -> None:
    """Into a theory with no laws, no monoid law has an image that holds."""
    check = check_view(_rename("subtractive", "sub", "zero"), monoid(), _subtraction())
    assert check.status == "failed"
    assert [o.equation for o in check.refused()] == [
        "associativity",
        "left_identity",
        "right_identity",
    ]
    refused = check.refused()[1]
    assert refused.lhs == "mul(e(), x)"
    assert refused.rhs == "x"
    assert refused.image_lhs == "sub(zero(), x)"
    assert refused.image_rhs == "x"


def test_a_right_identity_does_not_discharge_a_left_identity() -> None:
    target = _subtraction(("right_identity", "sub(x, zero())", "x"))
    check = check_view(_rename("subtractive", "sub", "zero"), monoid(), target)
    assert check.status == "failed"
    by_name = {o.equation: o for o in check.obligations}
    assert isinstance(by_name["right_identity"], Discharged)
    assert {o.equation for o in check.refused()} == {"associativity", "left_identity"}


def test_an_undecided_law_is_assumed_and_never_passed() -> None:
    """The tested period holds for every unary map on up to three elements."""

    def shift(name: str) -> panproto.TheoryBuilder:
        return (
            panproto.TheoryBuilder(name)
            .sort("A")
            .op("c", [], "A")
            .op("s", ["A"], "A", input_names=["x"])
            .op("f", ["A"], "A", input_names=["x"])
            .eq("shift", "f(x)", "f(s(x))")
        )

    def power(n: int, term: str) -> str:
        for _ in range(n):
            term = f"s({term})"
        return term

    lhs, rhs = power(3, "f(c())"), power(9, "f(c())")
    domain = shift("Period").eq("period", lhs, rhs).build()
    view = MorphismRecord(
        name="period",
        domain="Period",
        codomain="Shift",
        sort_map={"A": "A"},
        op_renames={"c": "c", "s": "s", "f": "f"},
    )
    check = check_view(view, domain, shift("Shift").build())
    assert check.status == "incomplete"
    (axiom, assumed) = check.obligations
    assert isinstance(axiom, Discharged)
    assert isinstance(assumed, Assumed)
    assert assumed.equation == "period"
    assert (assumed.image_lhs, assumed.image_rhs) == (lhs, rhs)
    assert "preservation unknown" in assumed.reason


def _pointed_doubling() -> tuple[panproto.Theory, MorphismRecord]:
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
    return domain, view


def test_a_derived_term_law_is_discharged_by_rewriting() -> None:
    """``twice`` sent to ``mul(x, x)``: ``mul(e(), e())`` rewrites to ``e()``."""
    domain, view = _pointed_doubling()
    codomain = (
        panproto.TheoryBuilder("Monoid")
        .sort("M")
        .op("mul", ["M", "M"], "M", input_names=["a", "b"])
        .op("e", [], "M")
        .directed_eq("left_unit", "mul(e(), x)", "x", "x")
        .build()
    )
    check = check_view(view, domain, codomain)
    (obligation,) = check.obligations
    assert isinstance(obligation, Discharged)
    assert obligation.image_lhs == "mul(e(), e())"
    assert obligation.image_rhs == "e()"
    assert obligation.witness.witness_kind == "transitivity"
    assert obligation.witness.is_certified
    assert check.status == "passed"


def test_the_same_derived_term_law_is_derivable_from_undirected_laws() -> None:
    domain, view = _pointed_doubling()
    check = check_view(view, domain, monoid())
    (obligation,) = check.obligations
    assert isinstance(obligation, Derivable)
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
