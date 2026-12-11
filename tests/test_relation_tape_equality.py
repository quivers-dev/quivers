"""Exact weighted path tests for certified same-relation tape equality."""

from fractions import Fraction
from random import Random

import pytest
import torch
from torch import nn

from quivers.core.algebras import MARKOV
from quivers.core.relations import (
    Arc,
    Boundary,
    RationalRelation,
    RelationLimitError,
    RelationTopology,
    auto_intersect,
    trim,
)
from quivers.core.relations.equality import _certify_delay
from tests.evidence.oracles import paths
from tests.test_relation_composition import _OUTPUT, _SHARED, _topology, _words


def test_bounded_delay_equality_matches_independent_path_table():
    machine = paths.Machine(
        arcs=tuple(
            paths.Arc(name=str(i), source=a, target=b, labels=labels, weight=weight)
            for i, (a, b, labels, weight) in enumerate(
                (
                    (0, 1, ("a", None, "r"), "tied"),
                    (0, 1, ("a", None, "r"), "tied"),
                    (1, 3, (None, "a", None), "unit"),
                    (1, 3, (None, "b", None), "tail"),
                    (0, 2, (None, "a", "z"), "zero"),
                    (2, 3, ("a", None, None), "unit"),
                    (0, 3, (None, None, "z"), "tail"),
                )
            )
        ),
        initial=(paths.Mark(state=0, weight="unit"),),
        final=(paths.Mark(state=3, weight="unit"),),
    )
    values = dict(
        tied=Fraction(1, 4), unit=Fraction(1), tail=Fraction(1, 2), zero=Fraction(0)
    )
    topology = _topology(machine, (_SHARED, _SHARED, _OUTPUT))
    slots = nn.Parameter(
        torch.tensor(
            [float(values[name]) for name in topology.weight_names], dtype=torch.float64
        )
    )
    relation = RationalRelation(topology, slots, algebra=MARKOV)
    filtered = auto_intersect(relation, 0, 1, max_states=32, max_work=64)
    assert filtered.topology.tapes == topology.tapes
    assert filtered.module() is relation.module()
    scores = paths.relation(machine, values, tapes=3)
    for observation, weight in scores.items():
        expected = weight if observation[0] == observation[1] else 0
        assert filtered.weight(_words(observation)).item() == expected
    observed = filtered.weight(_words((("a",), ("a",), ("r",))))
    (gradient,) = torch.autograd.grad(observed, slots)
    assert gradient[topology.weight_names.index("tied")].item() == 2
    reversed_tapes = auto_intersect(relation, 1, 0, max_states=32, max_work=64)
    assert (
        reversed_tapes.weight(_words((("a",), ("a",), ("r",)))).item()
        == observed.item()
    )
    with pytest.raises(RelationLimitError, match="max_states"):
        auto_intersect(relation, 0, 1, max_states=1, max_work=64)
    with pytest.raises(RelationLimitError, match="max_work"):
        auto_intersect(relation, 0, 1, max_states=32, max_work=1)
    with pytest.raises(TypeError, match="same type"):
        auto_intersect(relation, 0, 2, max_states=32, max_work=64)
    with pytest.raises(ValueError, match="two distinct"):
        auto_intersect(relation, 0, 0, max_states=32, max_work=64)


def test_zero_net_productive_cycle_needs_no_approximate_lag_cutoff():
    active = 19
    transient = 27
    marks = (Boundary(state=active, weight=2),)
    topology = RelationTopology(
        tapes=(_SHARED, _SHARED),
        input_tapes=1,
        n_states=1 << 30,
        arcs=(
            Arc(source=active, target=transient, labels=(0, None), weight=0),
            Arc(source=transient, target=active, labels=(None, 0), weight=0),
            Arc(source=transient, target=active, labels=(None, 1), weight=1),
            Arc(
                source=1, target=1, labels=(0, None), weight=0
            ),  # unreachable drift is not productive
        ),
        initial=marks,
        final=marks,
        weight_names=("half", "incompatible", "unit"),
    )
    slots = nn.Parameter(torch.tensor([0.5, 0.25, 1.0], dtype=torch.float64))
    filtered = auto_intersect(
        RationalRelation(topology, slots, algebra=MARKOV),
        0,
        1,
        max_states=2,
        max_work=3,
    )
    assert filtered.topology.n_states == 2
    assert len(filtered.topology.arcs) == 2
    for count in range(6):
        word = (0,) * count
        assert filtered.weight((word, word)).item() == Fraction(1, 4) ** count
    total = filtered.total_weight(max_states=2, max_work=2, max_closure_size=2)
    (gradient,) = torch.autograd.grad(total, slots)
    assert total.item() == pytest.approx(4 / 3)
    assert gradient.tolist() == pytest.approx([16 / 9, 0.0, 8 / 3])


def test_unilateral_drift_is_filtered_independently_of_the_current_weight():
    mark = (Boundary(state=0, weight=1),)
    topology = RelationTopology(
        tapes=(_SHARED, _SHARED),
        input_tapes=1,
        n_states=1,
        arcs=(Arc(source=0, target=0, labels=(0, None), weight=0),),
        initial=mark,
        final=mark,
        weight_names=("arc", "unit"),
    )
    weights = nn.Parameter(torch.tensor([0.0, 1.0]))
    source = RationalRelation(topology, weights, algebra=MARKOV)
    filtered = auto_intersect(source, 0, 1, max_states=64, max_work=64)
    query = filtered.query(((), ()))
    assert query.weight().item() == 1
    with torch.no_grad():
        weights[0] = 0.5
    assert query.weight().item() == 1
    assert filtered.weight(((0,), ())).item() == 0


def _machine(arcs, initial, final):
    topology = RelationTopology(
        tapes=(_SHARED, _SHARED),
        input_tapes=1,
        n_states=1 << 25,
        arcs=tuple(
            Arc(source=source, target=target, labels=labels, weight=weight)
            for source, target, labels, weight in arcs
        ),
        initial=tuple(Boundary(state=q, weight=2) for q in initial),
        final=tuple(Boundary(state=q, weight=2) for q in final),
        weight_names=("p", "q", "unit"),
    )
    weights = nn.Parameter(torch.tensor([0.25, 0.5, 1.0], dtype=torch.float64))
    return RationalRelation(topology, weights, algebra=MARKOV), weights


@pytest.mark.parametrize("positive", [True, False])
def test_signed_cycle_can_have_nonzero_drift_when_balance_is_finitely_bounded(positive):
    loop = (0, None) if positive else (None, 0)
    balance = loop[::-1]
    source, weights = _machine(
        ((0, 0, loop, 0), (0, 1, balance, 2), (1, 2, balance, 2)), (0,), (2,)
    )
    result = auto_intersect(source, 0, 1, max_states=12, max_work=60)
    assert result.module() is source.module()
    for length in range(6):
        word = (0,) * length
        assert result.weight((word, word)).item() == (
            Fraction(1, 16) if length == 2 else 0
        )
    score = result.weight(((0, 0), (0, 0)))
    (gradient,) = torch.autograd.grad(score, weights)
    assert gradient[0].item() == 0.5
    with pytest.raises(RelationLimitError, match="cycle analysis exceeds max_work"):
        auto_intersect(source, 0, 1, max_states=12, max_work=1)


def test_opposite_signs_on_exclusive_branches_can_merge():
    source, _ = _machine(
        (
            (0, 0, (0, None), 0),
            (0, 2, (None, 0), 2),
            (1, 1, (None, 1), 1),
            (1, 2, (1, None), 2),
        ),
        (0, 1),
        (2,),
    )
    result = auto_intersect(source, 0, 1, max_states=12, max_work=60)
    assert result.weight(((0,), (0,))).item() == Fraction(1, 4)
    assert result.weight(((1,), (1,))).item() == Fraction(1, 2)
    assert result.weight(((0,), (1,))).item() == 0


@pytest.mark.parametrize("same_component", [False, True])
def test_mixed_cycle_signs_on_one_productive_path_are_refused_on_structural_support(
    same_component,
):
    arcs = (
        (0, 0, (0, None), 0),
        (0, 1, (None, None), 2),
        (1, 1, (None, 0), 1),
    )
    if same_component:
        arcs = (*arcs, (1, 0, (None, None), 2))
    source, weights = _machine(arcs, (0,), (1,))
    with torch.no_grad():
        weights[0] = 0
    with pytest.raises(ValueError, match="both positive and negative"):
        auto_intersect(source, 0, 1, max_states=20, max_work=100)


def test_cycle_certificate_matches_independent_simple_cycles_on_small_graphs():
    rng = Random(2137)
    for _ in range(120):
        size = 4
        records = [
            (i, j, rng.choice(((0, None), (None, 0), (0, 0))), 2)
            for i in range(size)
            for j in range(size)
            if rng.random() < 0.4
        ]
        relation, _ = _machine(records, (0,), (size - 1,))
        reached = {i: {i} for i in range(size)}
        for i, j, _, _ in records:
            reached[i].add(j)
        for k in range(size):
            for i in range(size):
                if k in reached[i]:
                    reached[i].update(reached[k])
        active = reached[0] & {i for i in range(size) if size - 1 in reached[i]}
        signs = {1: set(), -1: set()}
        for origin in active:
            stack = [(origin, frozenset((origin,)), 0)]
            while stack:
                state, visited, total = stack.pop()
                for i, j, (a, b), _ in records:
                    if i != state or j not in active:
                        continue
                    shift = total + int(a is not None) - int(b is not None)
                    if j == origin:
                        if shift:
                            signs[1 if shift > 0 else -1].add(origin)
                    elif j not in visited:
                        stack.append((j, visited | {j}, shift))
        mixed = any(
            a in reached[b] or b in reached[a] for a in signs[1] for b in signs[-1]
        )
        graph = trim(relation).topology
        if mixed:
            with pytest.raises(ValueError, match="both positive and negative"):
                _certify_delay(graph, 0, 1, 1000)
        else:
            delay, _ = _certify_delay(graph, 0, 1, 1000)
            assert delay == max(0, len(active) - 1)
