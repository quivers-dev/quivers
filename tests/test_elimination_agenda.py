"""Compare the indexed plan with direct scope rewriting and actual agenda work."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Collection, Sequence

import pytest

from quivers.core.elimination import _planned, elimination_order


def _direct_order(
    names: Sequence[str],
    scopes: Sequence[Collection[str]],
    retained: Collection[str],
    cost: Callable[[frozenset[str]], float],
) -> tuple[str, ...]:
    active = list(map(frozenset, scopes))
    position = {name: i for i, name in enumerate(names)}
    pending = [name for name in names if name not in retained]
    order = []
    while pending:
        bags = {
            name: frozenset(
                itertools.chain((name,), *(edge for edge in active if name in edge))
            )
            for name in pending
        }
        current = min(pending, key=lambda name: (cost(bags[name]), position[name]))
        active = [scope for scope in active if current not in scope]
        active.append(bags[current] - {current})
        order.append(current)
        pending.remove(current)
    return tuple(order)


def test_greedy_order_matches_direct_hyperedge_rewriting() -> None:
    rng = random.Random(73)
    names = tuple("abcdefghi")
    for _ in range(240):
        n = rng.randrange(1, len(names) + 1)
        # The external and retained variables can appear in active bags.
        candidates = names[:n] + tuple(rng.choices(names[:n], k=rng.randrange(3)))
        edges = tuple(
            rng.sample(names, rng.randrange(0, len(names) + 1))
            for _ in range(rng.randrange(18))
        )
        kept = set(rng.sample(names[:n], rng.randrange(n + 1)))
        extents = {name: rng.randrange(5) for name in names}

        def area(bag: frozenset[str]) -> int:
            return math.prod(extents[name] for name in bag)

        assert elimination_order(candidates, edges, kept, area) == _direct_order(
            candidates, edges, kept, area
        )
        assert elimination_order(candidates, edges, kept) == _direct_order(
            candidates, edges, kept, len
        )


@pytest.mark.parametrize("size", [16, 64, 256, 1024])
def test_chain_scores_each_locally_changed_bag_once(size: int) -> None:
    names = tuple(f"v{i}" for i in range(size))
    scopes = tuple(zip(names[:-1], names[1:], strict=True))
    observed_bags = []

    def checked_cost(bag: frozenset[str]) -> int:
        observed_bags.append(bag)
        return len(bag)

    assert elimination_order(names, scopes, names[-1:], checked_cost) == names[:-1]
    # n-1 initial priorities, and one changed remaining neighbor per step
    # except the final step, whose only neighbor is retained.
    assert len(observed_bags) == 2 * size - 3
    assert all(2 <= len(bag) <= 3 for bag in observed_bags)


@pytest.mark.parametrize("size", [8, 16, 32])
def test_dense_agenda_reschedules_exactly_the_changed_candidates(size: int) -> None:
    names = tuple(f"v{i}" for i in range(size))
    areas = []

    def checked_cost(bag: frozenset[str]) -> int:
        areas.append(len(bag))
        return len(bag)

    assert elimination_order(names, (names,), (), checked_cost) == names
    assert len(areas) == size * (size + 1) // 2
    assert sum(areas) == size * (size + 1) * (2 * size + 1) // 6


def test_tensor_schedule_preserves_factor_and_elimination_order() -> None:
    rng = random.Random(131)
    names = "abcdefg"
    for _ in range(180):
        inputs = tuple(
            "".join(rng.sample(names, rng.randrange(0, 5)))
            for _ in range(rng.randrange(1, 12))
        )
        universe = tuple(dict.fromkeys("".join(inputs)))
        output = "".join(rng.sample(universe, rng.randrange(len(universe) + 1)))
        sizes = tuple(rng.randrange(1, 6) for name in universe)
        extents = dict(zip(universe, sizes, strict=True))

        def area(bag: Collection[str]) -> int:
            return math.prod(extents[name] for name in bag)

        expected_order = _direct_order(universe, inputs, output, area)
        remaining = list(expected_order)
        factors = {i: factor for i, factor in enumerate(inputs)}
        expected = []
        for name in expected_order:
            if name not in remaining:
                continue
            selected = tuple(i for i, factor in factors.items() if name in factor)
            bag = tuple(
                letter
                for letter in universe
                if any(letter in factors[i] for i in selected)
            )
            eliminated = tuple(
                letter
                for letter in remaining
                if letter in bag
                and all(
                    i in selected for i, factor in factors.items() if letter in factor
                )
            )
            expected.append((eliminated, selected, bag, area(bag)))
            remaining = [letter for letter in remaining if letter not in eliminated]
            for i in selected:
                del factors[i]
            factors[len(inputs) + len(expected) - 1] = "".join(
                letter for letter in bag if letter not in eliminated
            )
        plan = _planned(True, inputs, output, sizes)
        assert plan.order == expected_order
        assert [
            (step.letters, step.factors, step.bag, step.elements) for step in plan.steps
        ] == expected


@pytest.mark.parametrize("columns", [16, 64, 256])
def test_fixed_width_strip_keeps_local_agenda_work(columns: int) -> None:
    rows = (
        tuple(f"a{i}" for i in range(columns)),
        tuple(f"b{i}" for i in range(columns)),
    )
    by_column = tuple(zip(*rows, strict=True))
    variables = tuple(itertools.chain.from_iterable(by_column))
    edges = (
        *by_column,
        *(pair for row in rows for pair in zip(row[:-1], row[1:], strict=True)),
    )
    changes = []

    def area(bag: frozenset[str]) -> int:
        changes.append(len(bag))
        return 2 ** len(bag)

    assert elimination_order(variables, edges, (), area) == variables
    assert max(changes) == 4
    assert len(changes) <= 3 * len(variables)
