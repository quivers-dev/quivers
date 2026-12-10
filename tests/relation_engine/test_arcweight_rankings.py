"""Quivers' path rankings agree with ArcWeight's shortest paths.

The k best paths of a plan are ArcWeight's ``shortest_path(n,
paths="all")`` over the plan's weights, and the best path of each of the k
best distinct words is its ``shortest_path(n, unique=True)``. Both rank in
the tropical semiring, whose weights ArcWeight holds as ``float32``, so
weights are compared within that precision and the order of two paths
only where their weights differ by more than it: paths of tied weight may
come in either order, and a tie at the k-th place may be broken either way.
ArcWeight is optional, so these tests run wherever it is importable.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from fractions import Fraction
from math import isfinite, log
from types import ModuleType

import pytest
import torch

from quivers.core.relations.engine import Leaf, Limits, NumpyBackend, PlanEvaluator
from quivers.core.relations.engine import leaf_arrays
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers.core.relations.engine.evaluate import LOG
from quivers.core.relations.engine.paths import PathRanking, path_slots, path_words
from tests.oracles.relation_random import case
from tests.relation_engine.helpers import topology_of

pytestmark = pytest.mark.skipif(
    arcweight_module() is None, reason="the optional arcweight package is not installed"
)

SEEDS = range(160)
"""The pinned generated cases, those of the ranked path tests."""

K = 5
"""The number of ranked paths compared."""

TOLERANCE = 1e-5
"""Weights closer than this, relative or absolute, are tied: ``float32``."""

type Ranked = list[tuple[Hashable, float]]


def _ranking(seed: int) -> tuple[PlanEvaluator, list[float], tuple[int, ...]]:
    """The plan of a generated case, its log slot weights, and its free tapes."""
    generated = case(seed, consuming=True, max_states=4, max_tapes=2)
    topology, names = topology_of(generated.relation)
    leaf, tables = leaf_arrays(topology)
    plan = NumpyBackend().compile_plan(
        (leaf,),
        Leaf(index=0),
        generated.observed,
        Limits(max_states=None, max_work=None),
    )
    slots = [log(generated.values[name]) for name in names]
    free = tuple(t for t, word in enumerate(generated.observed) if word is None)
    return PlanEvaluator(plan, tables, None), slots, free


def _tropical(
    aw: ModuleType,
    evaluator: PlanEvaluator,
    slots: list[float],
    labels: Sequence[tuple[int, int]],
):
    """The plan as a tropical machine of costs ``-log w``, with given labels."""
    machine = evaluator.plan.machine
    values = torch.tensor(slots, dtype=torch.float64)
    arcs = evaluator.arc_weights(values, None, LOG).tolist()
    finals = evaluator.final_weights(values, LOG).tolist()
    fst = aw.Fst("tropical")
    fst.add_states(machine.num_states)
    fst.start = int(machine.start)
    for state, weight in zip(evaluator.final_state.tolist(), finals, strict=True):
        if isfinite(weight):
            fst.set_final(state, -weight)
    sources = machine.arc_sources.tolist()
    targets = machine.arc_targets.tolist()
    for arc, weight in enumerate(arcs):
        # a zero-weight arc carries no positive path, which neither ranks
        if isfinite(weight):
            ilabel, olabel = labels[arc]
            fst.add_arc(sources[arc], ilabel, olabel, -weight, targets[arc])
    return fst


def _tree_paths(tree) -> list[tuple[list[tuple[int, int]], float]]:
    """Every accepting path of a shortest-path tree, with its labels and cost."""
    found = []
    if tree.start is None:
        # no accepting path: the tree has no start state
        return found
    stack = [(tree.start, [], 0.0)]
    while stack:
        state, labels, cost = stack.pop()
        final = tree.final_weight(state)
        if isfinite(final):
            found.append((labels, cost + final))
        for arc in tree.arcs(state):
            stack.append(
                (arc.nextstate, [*labels, (arc.ilabel, arc.olabel)], cost + arc.weight)
            )
    return found


def _agree(found: Ranked, expected: Ranked) -> int:
    """Check two rankings agree up to float32 ties; return the entries compared.

    Both are sorted best first. Weights agree entry by entry; the entries
    split into groups of tied weight, and every group but the last holds
    the same keys in both rankings, while the last, which the k-th place
    may cut, agrees in size.
    """
    assert len(found) == len(expected), (found, expected)
    for (_, ours), (_, theirs) in zip(found, expected, strict=True):
        assert ours == pytest.approx(theirs, rel=TOLERANCE, abs=TOLERANCE)
    groups: list[list[int]] = []
    for index, (_, weight) in enumerate(found):
        if groups and abs(found[groups[-1][-1]][1] - weight) <= TOLERANCE * max(
            1.0, abs(weight)
        ):
            groups[-1].append(index)
        else:
            groups.append([index])
    for group in groups[:-1]:
        assert {found[i][0] for i in group} == {expected[i][0] for i in group}
    return len(found)


def test_the_k_best_paths_are_shortest_paths_over_all_paths() -> None:
    aw = arcweight_module()
    assert aw is not None
    compared = 0
    for seed in SEEDS:
        evaluator, slots, free = _ranking(seed)
        ranking = PathRanking(evaluator, slots, LOG, free)
        found: Ranked = [
            (
                (path.arcs, path.final),
                float(
                    sum(Fraction(slots[slot]) for slot in path_slots(evaluator, path))
                ),
            )
            for path in ranking.ranked(K)
        ]
        # label each arc by itself, so that a path of the tree names its arcs
        arcs = evaluator.plan.machine.num_arcs
        fst = _tropical(aw, evaluator, slots, [(a + 1, a + 1) for a in range(arcs)])
        targets = evaluator.plan.machine.arc_targets.tolist()
        expected: Ranked = []
        for labels, cost in _tree_paths(aw.shortest_path(fst, K, paths="all")):
            path = tuple(label - 1 for label, _ in labels)
            final = targets[path[-1]] if path else int(evaluator.plan.machine.start)
            expected.append(((path, final), -cost))
        expected.sort(key=lambda item: -item[1])
        compared += _agree(found, expected)
    assert compared > 300


def test_the_k_best_distinct_words_are_unique_shortest_paths() -> None:
    aw = arcweight_module()
    assert aw is not None
    compared = 0
    for seed in SEEDS:
        evaluator, slots, free = _ranking(seed)
        if not free:
            continue
        ranking = PathRanking(evaluator, slots, LOG, free)
        found: Ranked = [
            (
                tuple(path_words(evaluator, path)[tape] for tape in free),
                float(
                    sum(Fraction(slots[slot]) for slot in path_slots(evaluator, path))
                ),
            )
            for path in ranking.ranked(K, distinct=True)
        ]
        # the free tapes' labels on the two sides of the machine: one free
        # tape on both, so that unique compares that tape's word alone
        rows = evaluator.plan.machine.arc_labels[list(free)].T.tolist()
        labels = [(row[0], row[-1]) for row in rows]
        fst = _tropical(aw, evaluator, slots, labels)
        expected: Ranked = []
        for path, cost in _tree_paths(aw.shortest_path(fst, K, unique=True)):
            inputs = tuple(i - 1 for i, _ in path if i > 0)
            outputs = tuple(o - 1 for _, o in path if o > 0)
            words = (inputs,) if len(free) == 1 else (inputs, outputs)
            expected.append((words, -cost))
        expected.sort(key=lambda item: -item[1])
        compared += _agree(found, expected)
    assert compared > 100


def test_tied_weights_are_one_group_and_the_last_group_may_be_cut() -> None:
    # the comparison's own rule: a tie may come in either order, and the
    # last group is compared by size only, but distinct untied keys fail
    assert _agree([("a", -1.0), ("b", -1.0)], [("b", -1.0), ("a", -1.0)]) == 2
    assert _agree([("a", -1.0), ("b", -2.0)], [("a", -1.0), ("c", -2.0)]) == 2
    with pytest.raises(AssertionError):
        _agree([("a", -1.0), ("b", -2.0)], [("c", -1.0), ("b", -2.0)])
    with pytest.raises(AssertionError):
        _agree([("a", -1.0)], [("a", -1.1)])
