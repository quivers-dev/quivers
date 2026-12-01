"""Colimits of theory diagrams through `quivers.gat`.

Each refusal test builds the smallest diagram that should be refused and
checks that the typed conflict names both sources; each acceptance test
pins the composed signature, the provenance, and the report.
"""

from __future__ import annotations

import panproto
import pytest

from quivers.gat import (
    CompositionRefused,
    DiagramEdge,
    MorphismRecord,
    NameClash,
    NameConflict,
    SymbolRef,
    compose_by_name,
    compose_diagram,
    compose_discrete,
    compose_span,
)
from tests.gat._theories import monoid


def _pointed(name: str, sort: str = "S", op: str = "e") -> panproto.Theory:
    return panproto.TheoryBuilder(name).sort(sort).op(op, [], sort).build()


def _unary(name: str, sort: str, op: str, arity: int = 1) -> panproto.Theory:
    return (
        panproto.TheoryBuilder(name)
        .sort(sort)
        .op(op, [sort] * arity, sort, input_names=[f"x{i}" for i in range(arity)])
        .build()
    )


def test_explicit_identity_refuses_an_unrelated_same_name_operation() -> None:
    """Two nodes that both declare ``f`` and are related by no edge clash."""
    with pytest.raises(CompositionRefused) as caught:
        compose_discrete(
            {"A": _unary("TA", "S", "f"), "B": _unary("TB", "T", "f")},
            result_name="R",
        )
    conflict = caught.value.conflict
    assert isinstance(conflict, NameClash)
    assert conflict.symbol_kind == "op"
    assert conflict.name == "f"
    assert conflict.classes == (
        (SymbolRef(node="A", name="f"),),
        (SymbolRef(node="B", name="f"),),
    )


def test_amalgamate_identifies_what_explicit_identity_freshens() -> None:
    """The same diagram: amalgamation merges by name, freshening keeps both."""
    nodes = {"A": _pointed("TA"), "B": _pointed("TB")}

    merged = compose_discrete(nodes, result_name="R", mode="amalgamate")
    assert merged.sort_names == ("S",)
    assert merged.op_names == ("e",)
    assert merged.provenance.members("op", "e") == (
        SymbolRef(node="A", name="e"),
        SymbolRef(node="B", name="e"),
    )
    assert not merged.report.name_clash_free

    apart = compose_discrete(nodes, result_name="R", clash="freshen")
    assert apart.sort_names == ("A.S", "B.S")
    assert apart.op_names == ("A.e", "B.e")
    assert apart.provenance.image("op", "A", "e") == "A.e"
    assert apart.provenance.image("op", "B", "e") == "B.e"
    assert len(apart.report.freshened) == 4
    assert {f.result for f in apart.report.freshened} == {"A.S", "B.S", "A.e", "B.e"}


def test_amalgamate_refuses_incompatible_namesakes_with_both_sources() -> None:
    """Under amalgamation a unary ``f`` and a binary ``f`` cannot be one symbol."""
    with pytest.raises(CompositionRefused) as caught:
        compose_discrete(
            {"A": _unary("TA", "S", "f", 1), "B": _unary("TB", "S", "f", 2)},
            result_name="R",
            mode="amalgamate",
        )
    conflict = caught.value.conflict
    assert isinstance(conflict, NameConflict)
    assert conflict.symbol_kind == "op"
    assert conflict.name == "f"
    assert {conflict.first, conflict.second} == {
        SymbolRef(node="A", name="f"),
        SymbolRef(node="B", name="f"),
    }


def test_a_span_shares_only_what_its_apex_declares() -> None:
    """A unit both sides declare is shared only when the apex declares it."""
    carrier = panproto.TheoryBuilder("Carrier").sort("M").build()
    left = monoid("Left")
    right = monoid("Right")
    with pytest.raises(CompositionRefused) as caught:
        compose_by_name(
            ("base", carrier), ("left", left), ("right", right), result_name="R"
        )
    conflict = caught.value.conflict
    assert isinstance(conflict, NameClash)
    assert conflict.symbol_kind == "op"
    assert {member.node for cls in conflict.classes for member in cls} == {
        "left",
        "right",
    }

    shared = monoid("Shared")
    composed = compose_by_name(
        ("base", shared), ("left", left), ("right", right), result_name="R"
    )
    assert composed.sort_names == ("M",)
    assert composed.op_names == ("e", "mul")
    assert composed.equation_names == (
        "associativity",
        "left_identity",
        "right_identity",
    )
    assert composed.report.status == "passed"
    assert composed.report.name_clash_free
    assert len(composed.report.records("leg_is_morphism")) == 2


def test_provenance_is_total_over_every_node() -> None:
    """Every sort, operation, and equation of every node has exactly one entry."""
    left = monoid("Left")
    right = monoid("Right", mul="times", e="one")
    shared = panproto.TheoryBuilder("Base").sort("M").build()
    leg = MorphismRecord(name="i", domain="Base", codomain="Left", sort_map={"M": "M"})
    leg2 = MorphismRecord(
        name="j", domain="Base", codomain="Right", sort_map={"M": "M"}
    )
    composed = compose_span(
        ("base", shared),
        ("left", left),
        ("right", right),
        leg,
        leg2,
        result_name="R",
        clash="freshen",
    )
    nodes = {"base": shared, "left": left, "right": right}
    for kind, count in (("sort", "sort_count"), ("op", "op_count"), ("eq", "eq_count")):
        for label, theory in nodes.items():
            entries = [
                e for e in composed.provenance.of_node(label) if e.symbol_kind == kind
            ]
            assert len(entries) == getattr(theory, count), (kind, label)
    assert composed.op_names == ("e", "mul", "one", "times")
    assert composed.provenance.members("sort", "M") == (
        SymbolRef(node="base", name="M"),
        SymbolRef(node="left", name="M"),
        SymbolRef(node="right", name="M"),
    )


def test_an_edge_to_a_derived_term_adds_its_defining_equation() -> None:
    """Sending ``twice`` to ``mul(x, x)`` identifies it with that term."""
    shared = (
        panproto.TheoryBuilder("Doubling")
        .sort("M")
        .op("twice", ["M"], "M", input_names=["x"])
        .build()
    )
    target = monoid("Target")
    leg = MorphismRecord(
        name="d",
        domain="Doubling",
        codomain="Target",
        sort_map={"M": "M"},
        derived_terms={"twice": "mul(x, x)"},
    )
    composed = compose_diagram(
        {"shared": shared, "target": target},
        (DiagramEdge(source="shared", target="target", morphism=leg),),
        result_name="R",
    )
    (added,) = composed.provenance.added_equations
    assert added.name == "shared.twice~0"
    assert added.op == SymbolRef(node="shared", name="twice")
    assert added.name in composed.equation_names
    cocone = composed.report.records("cocone_commutes")
    assert [record.outcome.kind for record in cocone] == ["passed_by_equation"]


def test_a_leg_that_is_not_a_morphism_is_refused_by_edge() -> None:
    """An edge whose morphism leaves a sort unmapped is an invalid leg."""
    shared = panproto.TheoryBuilder("Base").sort("M").build()
    target = monoid("Target")
    leg = MorphismRecord(name="bad", domain="Base", codomain="Target")
    with pytest.raises(CompositionRefused) as caught:
        compose_diagram(
            {"shared": shared, "target": target},
            (DiagramEdge(source="shared", target="target", morphism=leg),),
            result_name="R",
        )
    assert caught.value.conflict.kind == "invalid_leg"
