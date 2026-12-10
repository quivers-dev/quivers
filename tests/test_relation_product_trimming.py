"""Product-path preservation and separate construction and retention counts."""

from collections.abc import Callable
from math import nan
import tracemalloc

import pytest
import torch

from quivers import FinSet, StringSet
from quivers.core.relations import (
    Arc,
    Boundary,
    ComposedRelation,
    RationalRelation,
    RelationLimitError,
    RelationTopology,
    join,
)
from quivers.core.relations import calculus


def _operands(branches: int):
    x, y, z = (
        StringSet(alphabet=FinSet(name=name, cardinality=size))
        for name, size in (("Input", 2), ("Shared", branches + 2), ("Output", 2))
    )
    stop = branches + 2
    initial, final = (
        (Boundary(state=0, weight=0),),
        (Boundary(state=1, weight=0), Boundary(state=stop, weight=0)),
    )
    weights = torch.nn.Parameter(
        torch.tensor((1.0, 0.4, 0.0, 0.7), dtype=torch.float64)
    )
    left = RelationTopology(
        tapes=(x, y),
        input_tapes=1,
        n_states=stop + 1,
        arcs=(
            Arc(source=0, target=1, labels=(0, 0), weight=1),
            Arc(source=0, target=1, labels=(0, 0), weight=2),
            *(
                Arc(source=0, target=i + 1, labels=(0, i), weight=3)
                for i in range(1, branches + 1)
            ),
            *(
                Arc(source=i + 1, target=stop, labels=(1, 0), weight=3)
                for i in range(1, branches + 1)
            ),
        ),
        initial=initial,
        final=final,
        weight_names=("unit", "tied", "zero", "dead"),
    )
    right = RelationTopology(
        tapes=(y, z),
        input_tapes=1,
        n_states=stop + 1,
        arcs=(
            Arc(source=0, target=1, labels=(0, 0), weight=1),
            *(
                Arc(source=0, target=i + 1, labels=(i, 0), weight=3)
                for i in range(1, branches + 1)
            ),
            *(
                Arc(source=i + 1, target=stop, labels=(branches + 1, 1), weight=3)
                for i in range(1, branches + 1)
            ),
        ),
        initial=initial,
        final=final,
        weight_names=("unit", "tied", "zero", "dead"),
    )
    return RationalRelation(left, weights), RationalRelation(right, weights), weights


def _case(mode: str, branches: int) -> tuple[Callable, tuple, torch.Tensor]:
    left, right, weights = _operands(branches)
    if mode == "composition":
        relation = ComposedRelation(left, right)
        return relation.materialize, ((0,), (0,)), weights

    def joined(*, max_states: int, max_work: int) -> RationalRelation:
        return join(
            left,
            right,
            left_tape=1,
            right_tape=0,
            keep_shared=True,
            max_states=max_states,
            max_work=max_work,
        )

    return joined, ((0,), (0,), (0,)), weights


def _check(mode: str) -> None:
    make, words, weights = _case(mode, 2)
    result = make(max_states=8, max_work=13)
    topology = result.topology
    assert topology.n_states == 8
    assert [(arc.source, arc.target) for arc in topology.arcs] == [
        (0, 2),
        (2, 1),
        (0, 3),
        (3, 1),
    ]
    assert len(topology.initial) == len(topology.final) == 1
    (owner,) = tuple(result.module().parameters())
    assert owner is weights
    assert result.weight(tuple((1, 1) for _ in words)) == 0

    query = result.query(words)
    for q in (0.0, 0.2):
        with torch.no_grad():
            weights[2] = q
        u, p, zero, _ = weights
        # The right machine has one path on shared word (0,). The left
        # machine has two. Every continuation from shared prefix i>0
        # demands a different shared suffix in the two source machines.
        oracle = u**4 * (p * p + zero * p)
        actual = query.weight()
        torch.testing.assert_close(actual, oracle)
        torch.testing.assert_close(
            torch.autograd.grad(actual, weights), torch.autograd.grad(oracle, weights)
        )


@pytest.mark.parametrize("mode", ("composition", "join"))
def test_product_removes_dead_arcs_and_keeps_successful_zero_weight_tangents(mode):
    _check(mode)


def test_composition_provenance_keeps_source_arc_order_and_stable_product_state_ids():
    left, right, _ = _operands(3)
    relation = ComposedRelation(left, right)
    result, origins = relation._materialize(
        max_states=10, max_work=17, capture_origins=True
    )
    assert result.topology.n_states == 10
    assert origins == ((0, 0), (1, 0), (0, 1), (1, 0))
    reused, reused_origins = relation._materialize(
        max_states=10, max_work=17, capture_origins=True
    )
    assert reused.topology is result.topology and reused_origins is origins


def test_grouped_product_drops_a_dead_initial_and_its_boundary_origin():
    left, right, _ = _operands(2)
    dead = left.topology.n_states
    augmented = left.topology.with_(
        n_states=dead + 1,
        arcs=(*left.topology.arcs, Arc(source=dead, target=1, labels=(1, 3), weight=3)),
        initial=(Boundary(state=dead, weight=3), *left.topology.initial),
    )
    layout = calculus._JoinLayout.build(
        augmented, right.topology, 1, 0, keep_shared=True
    )
    boundaries: dict[int, tuple[int, int]] = {}
    origins: list[tuple[int, int]] = []
    topology, _ = calculus._materialize_product(
        augmented,
        right.topology,
        layout,
        20,
        50,
        arc_origins=origins,
        boundary_origins=boundaries,
    )
    (start,), (stop,) = topology.initial, topology.final
    assert start.state == 1 and 0 not in boundaries
    assert boundaries == {start.state: (0, 0), stop.state: (1, 1)}
    assert origins == [(0, 0), (1, 0), (0, 1), (1, 0)]


@pytest.mark.parametrize("mode", ("composition", "join"))
@pytest.mark.parametrize("branches", (1, 8, 64))
def test_measured_product_construction_and_retention(mode, branches, monkeypatch):
    make, _, _ = _case(mode, branches)
    states, work = 4 + 2 * branches, 5 + 4 * branches
    with pytest.raises(RelationLimitError, match="max_states"):
        make(max_states=states - 1, max_work=work)
    with pytest.raises(RelationLimitError, match="max_work"):
        make(max_states=states, max_work=work - 1)

    constructed_arcs = 0
    original = calculus.Arc

    def counted(*args, **kwargs):
        nonlocal constructed_arcs
        constructed_arcs += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(calculus, "Arc", counted)
    # Measure the cold Python product-builder call with prebuilt operands.
    # Keep the result live and read retained bytes separately from peak.
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        try:
            frozen = make(max_states=states, max_work=work)
            retained, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    else:
        frozen = make(max_states=states, max_work=work)
        retained = peak = nan
    assert frozen.topology.n_states == states
    assert constructed_arcs == 4 + 2 * branches
    assert len(frozen.topology.arcs) == 4
    print(f"{mode} {branches=} {states=} {constructed_arcs=} {peak=} {retained=}")


def test_product_oracle_rejects_leaving_the_dead_rows(monkeypatch):
    def untrimmed(roots, predecessors):
        return (
            set(roots)
            | set(predecessors)
            | {source for states in predecessors.values() for source in states}
        )

    monkeypatch.setattr(calculus, "_reached", untrimmed)
    with pytest.raises(AssertionError):
        _check("composition")


def test_product_oracle_rejects_detaching_the_successful_zero_weight(monkeypatch):
    forward = calculus._MaterializedWeights.forward

    def detached(self):
        weights = forward(self)
        return torch.where(weights == 0, weights.detach(), weights)

    monkeypatch.setattr(calculus._MaterializedWeights, "forward", detached)
    with pytest.raises(AssertionError, match="Tensor-likes are not close"):
        _check("join")
