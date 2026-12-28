"""Static relation families specialize to ordinary finite weighted topologies."""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl._relation_expansion import ExpandedRelation
from quivers.dsl._relation_specs import authored_relation_specs
from quivers.dsl.emit import module_to_source
from quivers.dsl.modules.sources import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.entries import invoke_entry

_CHAIN = """object Tick : {step}
object Mark : {odd, even}
relation chain[k : Nat] [algebra=markov]
    input Tick
    output Mark
    state at[i : 0..k]
    initial at[0] [weight=1.0]
    final at[k - 1] [weight=1.0]
    for i : 0..k when i + 1 < k
        for j : 0..2 when (i / pow(2, 0)) % 2 == j
            arc at[i] -> at[i + 1] [labels=(step, j), weight=step_size]
relation three = chain[3]
relation five = chain[5]
"""

_BUFFER = """object Cue : {a, b, c}
relation shift[k : Nat] [algebra=markov]
    input Cue
    output Cue
    state at[v : Cue[Fin k]]
    initial at[[a, b]] [weight=1.0]
    for v : Cue[Fin k] when distinct(v) == 1
        final at[v] [weight=1.0]
        for z : Cue when contains(v, z) == 0 && int(z) >= 0
            for u : Cue when v[0] == u
                arc at[v] -> at[snoc(remove_at(v, 0), z)] [labels=(z, u), weight=choose[z]]
relation pair = shift[2]
"""

_FUNCTOR = """signature Places
    alphabet Place
    define next(q : Place) : Place !{}

object Event : {study, trial}
object Mark : {held, evicted}

module Buffer(P : Places)
    export relation shift [algebra=markov]
        input Event
        output Mark
        state held[q : P.Place]
        for q : P.Place, r : P.Place when P.next(r) == q
            initial held[q] [weight=1.0]
            final held[q] [weight=1.0]
            arc held[q] -> held[r] [labels=(trial, held), weight=down]

module Two
    export object Place : {x, y}
    export define next(q : Place) : Place !{} =
        case q
            Place.x =>
                return Place.y
            Place.y =>
                return Place.x

module Both = Buffer(Two)
"""


def _expand(source: str) -> dict[str, ExpandedRelation]:
    expanded: dict[str, ExpandedRelation] = {}
    flat = interpret_source(source)
    authored_relation_specs(flat.module, "test", "schemas.qvr", expanded)
    return expanded


@pytest.mark.parametrize("source", [_CHAIN, _BUFFER, _FUNCTOR])
def test_schema_round_trip(source: str) -> None:
    """The printed program preserves specialization, calls and parenthesization."""
    printed = module_to_source(parse(source))
    assert module_to_source(parse(printed)) == printed
    before, after = _expand(source), _expand(printed)
    assert before.keys() == after.keys()
    for name, graph in before.items():
        assert graph.arcs == after[name].arcs
        assert graph.state_names == after[name].state_names


def test_each_application_gets_its_own_states() -> None:
    """A family itself has no generated states or queries."""
    expanded = _expand(_CHAIN)
    assert set(expanded) == {"three", "five"}
    for relation, size in zip(("three", "five"), (3, 5), strict=True):
        graph = expanded[relation]
        assert graph.n_states == size
        assert graph.final[0].state == size - 1
        assert [(a.source, a.target, a.labels) for a in graph.arcs] == [
            (i, i + 1, (0, i % 2)) for i in range(size - 1)
        ]
    lower_qvr_to_qiec(interpret_source(_CHAIN).module)


def test_a_vector_state_supports_ordered_eviction() -> None:
    """A full pair evicts its oldest member before admitting a fresh cue."""
    graph = _expand(_BUFFER)["pair"]
    assert graph.n_states == 9
    assert graph.initial[0].state == 1
    assert len(graph.final) == 6
    assert [(a.source, a.target, a.labels) for a in graph.arcs] == [
        (3 * i + j, 3 * j + z, (z, i))
        for i in range(3)
        for j in range(3)
        for z in range(3)
        if len({i, j, z}) == 3
    ]


def test_a_guard_calls_the_checked_functor_argument() -> None:
    """The permutation is computed by the implementation of the alphabet signature."""
    (graph,) = _expand(_FUNCTOR).values()
    assert [(a.source, a.target) for a in graph.arcs] == [(0, 1), (1, 0)]
    lower_qvr_to_qiec(interpret_source(_FUNCTOR).module)


@pytest.mark.parametrize(
    ("source", "detail"),
    [
        (_CHAIN.replace("chain[3]", "chain[size]"), "literal Nat"),
        (_CHAIN.replace("chain[3]", "chain[3, 4]"), "takes 1 static"),
        (_CHAIN.replace("k - 1", "k"), "outside"),
        (_CHAIN.replace("pow(2, 0)", "i"), "binding i=0"),
        (_BUFFER.replace("v[0]", "v[2]"), "invalid vector index"),
        (_BUFFER.replace("v : Cue", "k : Cue"), "shadows"),
        (
            _BUFFER.replace("contains(v, z)", "contains(v, 0)"),
            "invalid vector arguments",
        ),
        (_BUFFER.replace("int(z) >= 0", "v == z"), "another vector"),
    ],
)
def test_refuse_invalid_schemata_at_the_declaration(source: str, detail: str) -> None:
    """Static and dynamic errors identify the written relation."""
    with pytest.raises(QiecDiagnosticError, match=detail) as error:
        _expand(source)
    assert "schemas.qvr:" in str(error.value)


_EFFECTFUL = """object Tick : {step}
define bad(i : Int) : Int !{score} =
    return i

relation moving [algebra=markov]
    input Tick
    output Tick
    state here
    initial here [weight=1.0]
    final here [weight=1.0]
    for i : 0..2 when bad(i) == 1
        arc here -> here [labels=(step, step), weight=repeat]
"""


def test_effects_are_rejected_even_on_an_empty_range() -> None:
    """An empty loop cannot validate an effectful guard."""
    with pytest.raises(QiecDiagnosticError, match="empty effect row, got score"):
        _expand(_EFFECTFUL.replace("0..2", "0..0"))


def test_a_computed_integer_is_read_from_the_machine() -> None:
    """The pure computation calls another checked computation."""
    source = (
        _EFFECTFUL.replace("!{score}", "!{}")
        .replace(
            "define bad",
            "define twice(j : Int) : Int !{} =\n    return 2 * j\n\ndefine bad",
        )
        .replace("return i", "twice(i)")
        .replace("bad(i) == 1", "bad(i) == 2")
    )
    graph = _expand(source)["moving"]
    assert len(graph.arcs) == 1


def test_the_abstract_signature_checks_integer_and_symbol_calls() -> None:
    """Type-check the functor before running the two-place specialization."""
    loads(_FUNCTOR.replace("P.next(r) == q", "int(r) >= 0 && P.next(r) == q"))


def test_a_static_instance_reuses_the_differentiable_query() -> None:
    """Both arcs reuse one scalar field of the generated weights record."""
    source = (
        "import std.strings as S\n\n"
        + _CHAIN
        + """
export define through(p : Real) : Real !{} =
    let lim <- S.limits()
    let w : three.Weights = {step_size = p}
    three.weight(three.tape0("stepstep"), three.tape1("oddeven"), w, lim)
"""
    )
    module = loads(source).qiec
    assert module is not None
    p = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    total = invoke_entry(module, "through", (p,)).value
    assert isinstance(total, torch.Tensor)
    assert total.item() == pytest.approx(0.25)
    assert torch.autograd.grad(total, p)[0].item() == pytest.approx(1.0)


_BY_HAND = """relation hand [algebra=markov]
    input Tick
    output Mark
    state first, second, third
    initial first [weight=1.0]
    final third [weight=1.0]
    arc first -> second [labels=(step, odd), weight=step_size]
    arc second -> third [labels=(step, even), weight=step_size]
"""


def test_an_application_is_the_relation_written_by_hand() -> None:
    """``chain[3]`` has the states, boundaries and arcs of its expansion."""
    expanded = _expand(_CHAIN + _BY_HAND)
    family, hand = expanded["three"], expanded["hand"]
    assert family.n_states == hand.n_states == 3
    assert [(b.state, b.slot) for b in family.initial] == [
        (b.state, b.slot) for b in hand.initial
    ]
    assert [(b.state, b.slot) for b in family.final] == [
        (b.state, b.slot) for b in hand.final
    ]
    assert [(a.source, a.target, a.labels, a.slot) for a in family.arcs] == [
        (a.source, a.target, a.labels, a.slot) for a in hand.arcs
    ]
