"""Check exact live ordinals and bounded-width post-order factor work."""

from itertools import product
from math import prod

import pytest

from quivers.qiec import FiniteEliminationStep, FiniteFactor, eliminate_finite
from quivers.qiec import finite_elimination as elimination
from tests.qiec.test_finite_elimination import (
    _BOOLEAN_SOURCE,
    _algebra,
    _assert_counted_work,
    _compiled,
    _dense,
)


@pytest.fixture(scope="module")
def boolean():
    module = _compiled(_BOOLEAN_SOURCE, "stable-factor-slots")
    return module, _algebra(module, False, True)


def _and_or(factors, output, extents):
    return _dense(
        factors, output, extents, lambda a, b: a or b, lambda a, b: a and b, False, True
    )


def _contraction_trace(written, steps, output, extents):
    """Replay a literal ordered factor list and independently evaluate its sums."""
    axes = tuple(dict.fromkeys(axis for factor in written for axis in factor.axes))
    active = list(written)
    records = []
    for step in steps:
        positions = tuple(
            i for i, factor in enumerate(active) if step.variable in factor.axes
        )
        selected = tuple(active[i] for i in positions)
        touched = {axis for factor in selected for axis in factor.axes}
        bag = tuple(axis for axis in axes if axis in touched)
        extents_in_bag = {axis: extents[axis] for axis in bag}
        assert step == FiniteEliminationStep(
            step.variable, positions, bag, prod(extents_in_bag.values())
        )
        kept = tuple(axis for axis in bag if axis != step.variable)
        records.append((selected, kept, (step.variable,)))
        replacement = FiniteFactor(kept, _and_or(selected, kept, extents_in_bag))
        active = [
            replacement if i == positions[0] else factor
            for i, factor in enumerate(active)
            if i == positions[0] or i not in positions
        ]
    records.append((tuple(active), output, ()))
    return records


def test_noncontiguous_buckets_keep_live_ordinals_and_exact_written_products(
    boolean, monkeypatch
):
    module, algebra = boolean
    equal = True, False, False, True
    unequal = False, True, True, False
    factors = (
        FiniteFactor((), (True,)),
        FiniteFactor(("x", "b"), equal),
        FiniteFactor(("y", "a"), unequal),
        FiniteFactor(("x", "a"), unequal),
        FiniteFactor(("z", "b"), unequal),
        FiniteFactor(("y", "b"), equal),
        FiniteFactor(("z", "a"), equal),
        FiniteFactor(("a",), (True, False)),
    )
    output = "a", "b"
    extents = dict.fromkeys(("x", "a", "z", "b", "y"), 2)
    contract = elimination._contract
    seen = []

    def observe(tables, selected, output_axes, summed, dimensions):
        written = tuple(
            FiniteFactor(
                factor.axes, tuple(tables.values[index] for index in factor.cells)
            )
            for factor in selected
        )
        seen.append((written, output_axes, summed))
        return contract(tables, selected, output_axes, summed, dimensions)

    monkeypatch.setattr(elimination, "_contract", observe)
    actual = eliminate_finite(module, algebra, factors, output, extents)
    assert tuple(step.variable for step in actual.steps) == ("x", "y", "z")
    assert tuple(step.positions for step in actual.steps) == ((1, 3), (2, 4), (3, 4))
    assert seen == _contraction_trace(factors, actual.steps, output, extents)
    assert actual.factor == FiniteFactor(output, _and_or(factors, output, extents))
    _assert_counted_work(actual, len(factors), 4)


def test_commutative_execution_and_planning_avoid_live_list_shifts(
    boolean, monkeypatch
):
    module, algebra = boolean
    factors = tuple(
        FiniteFactor((f"x{i}", f"x{i + 1}"), (True, False, False, True))
        for i in range(8)
    )

    def reject(*_args):
        pytest.fail("the commutative factor path shifted an active list")

    monkeypatch.setattr(elimination, "_replace_factors", reject)
    extents = {f"x{i}": 2 for i in range(9)}
    result = eliminate_finite(module, algebra, factors, ("x8",), extents)
    assert result.factor == FiniteFactor(("x8",), (True, True))
    _assert_counted_work(result, len(factors), 2)


class _MeasuredAxis(str):
    touches = 0

    def __hash__(self):
        self.__class__.touches += 1
        return super().__hash__()

    def __eq__(self, other):
        self.__class__.touches += 1
        return super().__eq__(other)

    def __ne__(self, other):
        self.__class__.touches += 1
        return super().__ne__(other)


class _MeasuredTree(list):
    reads = writes = 0

    def __getitem__(self, index):
        self.__class__.reads += 1
        return super().__getitem__(index)

    def __setitem__(self, index, value):
        self.__class__.writes += 1
        super().__setitem__(index, value)


def _strip(length, width):
    columns = tuple(
        tuple(_MeasuredAxis(f"c{x}r{y}") for y in range(width)) for x in range(length)
    )
    factors = tuple(
        (column[y], columns[col][row])
        for x, column in enumerate(columns)
        for y in range(width)
        for col, row in ((x + 1, y), (x, y + 1))
        if col < length and row < width
    )
    return factors, columns[-1], tuple(axis for column in columns for axis in column)


@pytest.mark.parametrize("width", (1, 2, 3))
def test_post_order_schedule_counts_on_chains_and_fixed_width_strips(
    width, boolean, monkeypatch
):
    initialize = elimination._LiveFactorRanks.__init__

    def measure(self, size):
        initialize(self, size)
        self._tree = _MeasuredTree(self._tree)

    monkeypatch.setattr(elimination._LiveFactorRanks, "__init__", measure)

    counts = []
    for length in (32, 64, 128, 256):
        scopes, output, axes = _strip(length, width)
        extents = dict.fromkeys(axes, 2)
        order = axes[:-width]
        mentioned = tuple(dict.fromkeys(axis for scope in scopes for axis in scope))
        # Fix the known bounded-width order. Greedy order selection has a
        # separate implementation and cost contract.
        monkeypatch.setattr(
            elimination, "elimination_order", lambda *_args, **_kw: order
        )
        _MeasuredAxis.touches = _MeasuredTree.reads = _MeasuredTree.writes = 0
        plan = elimination._elimination_steps(scopes, output, mentioned, extents, True)
        axis_touches = _MeasuredAxis.touches
        rank_reads, rank_writes = _MeasuredTree.reads, _MeasuredTree.writes
        assert tuple(step.variable for step in plan) == order
        assert max(len(step.bag) for step in plan) <= width + 1
        selected = sum(len(step.positions) for step in plan)
        eliminated_slots = selected - len(order)
        final_slots = len(scopes) - eliminated_slots
        assert final_slots >= 1 and selected == len(order) + len(scopes) - final_slots

        incidence = sum(map(len, scopes))
        bags = sum(len(step.bag) for step in plan)
        # Scope and bag accesses touch only the selected incidences and
        # the ordered axes inserted into or removed from those buckets.
        assert (
            axis_touches
            <= 2 * len(axes) + incidence + (2 * width + 4) * selected + 4 * bags
        )
        # Each selected slot uses a prefix query, and each deleted slot
        # uses one update. Both touch at most bit_length(F) cells.
        depth = len(scopes).bit_length()
        assert 0 < rank_reads <= (selected + eliminated_slots) * depth
        assert 0 < rank_writes <= eliminated_slots * depth
        counts.append(axis_touches + rank_reads + rank_writes)

        module, algebra = boolean
        factors = tuple(
            FiniteFactor(scope, (True, False, False, True)) for scope in scopes
        )
        result = eliminate_finite(module, algebra, factors, output, extents)
        values = tuple(
            len(set(bits)) == 1 for bits in product((False, True), repeat=width)
        )
        assert result.factor == FiniteFactor(output, values)
        assert result.steps == plan
        assert result.largest <= 2 ** (width + 1)
        _assert_counted_work(result, len(factors), len(values))

    assert all(bigger < 3 * smaller for smaller, bigger in zip(counts, counts[1:]))
