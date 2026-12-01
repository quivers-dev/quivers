"""Rewrite-system checks, normalization, and theory change classification."""

from __future__ import annotations

import panproto

from quivers.gat import classify_change, normalize, rewrite_system_report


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


def _commuting(*extra_ops: str, laws: bool = True, var: str = "x") -> panproto.Theory:
    """Two commuting endomaps; laws avoid bare-variable sides on purpose.

    A law with a bare-variable side together with others can make
    deciding equation preservation expensive, so these theories keep to
    laws between applications.
    """
    builder = (
        panproto.TheoryBuilder("Commuting")
        .sort("S")
        .op("f", ["S"], "S", input_names=["a"])
        .op("g", ["S"], "S", input_names=["a"])
    )
    for op in extra_ops:
        builder = builder.op(op, ["S"], "S", input_names=["a"])
    if laws:
        builder = builder.eq("commute", f"f(g({var}))", f"g(f({var}))")
    return builder.build()


def test_adding_an_operation_is_backward_compatible() -> None:
    report = classify_change(_commuting(), _commuting("h"))
    assert report.classification == "backward-compatible"
    assert report.clients == "passed"
    assert report.models == "failed"
    assert [
        (c.change, c.name, c.breaks_clients, c.breaks_models) for c in report.changes
    ] == [("added_op", "h", False, True)]


def test_dropping_a_law_breaks_clients_but_keeps_models() -> None:
    report = classify_change(_commuting(), _commuting(laws=False))
    assert report.classification == "breaking"
    assert report.clients == "failed"
    assert report.models == "passed"
    assert [
        (c.change, c.name, c.breaks_clients, c.breaks_models) for c in report.changes
    ] == [("removed_equation", "commute", True, False)]


def test_adding_a_law_keeps_clients_but_breaks_models() -> None:
    report = classify_change(_commuting(laws=False), _commuting())
    assert report.classification == "backward-compatible"
    assert report.clients == "passed"
    assert report.models == "failed"
    assert [
        (c.change, c.name, c.breaks_clients, c.breaks_models) for c in report.changes
    ] == [("added_equation", "commute", False, True)]


def test_renaming_bound_variables_changes_nothing() -> None:
    report = classify_change(_commuting(), _commuting(var="y"))
    assert report.classification == "fully-compatible"
    assert report.clients == "passed"
    assert report.models == "passed"
    assert report.changes == ()
