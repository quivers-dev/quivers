"""Rewrite-system checks, normalization, and theory change classification."""

from __future__ import annotations

import panproto

from quivers.gat import classify_change, normalize, rewrite_system_report
from tests.gat._theories import monoid


def _peano() -> panproto.Theory:
    return (
        panproto.TheoryBuilder("Peano")
        .sort("N")
        .op("zero", [], "N")
        .op("succ", ["N"], "N", input_names=["n"])
        .op("add", ["N", "N"], "N", input_names=["a", "b"])
        .directed_eq("add_zero", "add(zero(), b)", "b", "b")
        .directed_eq("add_succ", "add(succ(a), b)", "succ(add(a, b))", "b")
        .build()
    )


def test_peano_addition_normalizes_and_is_sound() -> None:
    form = normalize(_peano(), "add(succ(zero()), succ(zero()))")
    assert form.term == "succ(succ(zero()))"
    assert not form.exhausted
    report = rewrite_system_report(_peano())
    assert report.is_sound
    assert report.warnings == ()


def test_overlapping_rules_are_not_confluent() -> None:
    theory = (
        panproto.TheoryBuilder("Fork")
        .sort("S")
        .op("a", [], "S")
        .op("b", [], "S")
        .op("f", ["S"], "S", input_names=["x"])
        .directed_eq("to_a", "f(x)", "a()", "x")
        .directed_eq("to_b", "f(x)", "b()", "x")
        .build()
    )
    report = rewrite_system_report(theory)
    assert not report.is_locally_confluent
    assert any(not pair.joins for pair in report.critical_pairs)
    assert report.warnings


def test_a_growing_rule_is_not_lpo_terminating() -> None:
    theory = (
        panproto.TheoryBuilder("Grow")
        .sort("S")
        .op("a", [], "S")
        .op("f", ["S"], "S", input_names=["x"])
        .directed_eq("grow", "a()", "f(a())", "x")
        .build()
    )
    report = rewrite_system_report(theory)
    assert not report.is_lpo_terminating
    assert [v.rule for v in report.termination_violations] == ["grow"]


def test_adding_an_operation_is_backward_compatible() -> None:
    old = monoid()
    new = (
        panproto.TheoryBuilder("Monoid")
        .sort("M")
        .op("mul", ["M", "M"], "M", input_names=["a", "b"])
        .op("e", [], "M")
        .op("inv", ["M"], "M", input_names=["a"])
        .eq("associativity", "mul(mul(x, y), z)", "mul(x, mul(y, z))")
        .eq("left_identity", "mul(e(), x)", "x")
        .eq("right_identity", "mul(x, e())", "x")
        .build()
    )
    report = classify_change(old, new)
    assert report.classification == "backward_compatible"
    assert report.clients == "passed"
    assert report.models == "failed"
    assert [(c.change, c.name, c.breaking) for c in report.changes] == [
        ("added_op", "inv", False)
    ]


def test_dropping_a_law_breaks_clients_but_keeps_models() -> None:
    old = monoid()
    new = (
        panproto.TheoryBuilder("Monoid")
        .sort("M")
        .op("mul", ["M", "M"], "M", input_names=["a", "b"])
        .op("e", [], "M")
        .eq("associativity", "mul(mul(x, y), z)", "mul(x, mul(y, z))")
        .eq("left_identity", "mul(e(), x)", "x")
        .build()
    )
    report = classify_change(old, new)
    assert report.classification == "breaking"
    assert report.clients != "passed"
    assert report.models == "passed"
    assert ("removed_equation", "right_identity", True) in [
        (c.change, c.name, c.breaking) for c in report.changes
    ]


def test_renaming_bound_variables_changes_nothing() -> None:
    renamed = (
        panproto.TheoryBuilder("Monoid")
        .sort("M")
        .op("mul", ["M", "M"], "M", input_names=["p", "q"])
        .op("e", [], "M")
        .eq("associativity", "mul(mul(u, v), w)", "mul(u, mul(v, w))")
        .eq("left_identity", "mul(e(), u)", "u")
        .eq("right_identity", "mul(u, e())", "u")
        .build()
    )
    report = classify_change(monoid(), renamed)
    assert report.classification == "fully_compatible"
    assert report.changes == ()
