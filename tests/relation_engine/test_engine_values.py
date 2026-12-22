"""The relation engine's structured values: didactic models compared by content.

Every value the engine builds (machines, side tables, recipes, limits,
switches, plans) is an immutable didactic model. These tests pin what
that promises: two values built from equal content are equal and hash
alike, arrays are held read-only in one element type, a value survives
pickling, and an invalid machine is refused with the reason.
"""

from __future__ import annotations

import pickle

import didactic.api as dx
import numpy as np
import pytest

from quivers.core.relations.engine import (
    CompileOptions,
    Leaf,
    LeafTables,
    Limits,
    MachineArrays,
    Operation,
    StructuralPlan,
)


def _ints(*values: int | list[int]) -> np.ndarray:
    """An int64 array of the given values (rows, when lists are given)."""
    return np.array(values, dtype=np.int64)


def _floats(*values: float) -> np.ndarray:
    """A float64 array of the given values."""
    return np.array(values, dtype=np.float64)


def _machine() -> MachineArrays:
    """A two-state, two-tape machine with one arc."""
    return MachineArrays(
        num_tapes=2,
        start=0,
        arc_offsets=_ints(0, 1, 1),
        arc_targets=_ints(1),
        arc_labels=_ints([1], [2]),
        arc_weights=_floats(1.0),
        final_weights=_floats(0.0, 1.0),
    )


def test_machines_from_equal_content_are_equal_and_hash_alike() -> None:
    first = _machine()
    second = _machine()
    assert first is not second
    assert first == second
    assert hash(first) == hash(second)
    assert first != first.with_(final_weights=_floats(1.0, 1.0))


def test_trimming_keeps_arcweight_state_ids_at_64_bits() -> None:
    from quivers.core.relations.engine.constants import _trimmed

    trimmed = _trimmed(_machine(), _floats(0.0), _floats(-np.inf, 0.0))
    assert trimmed is not None
    _, sources, targets, *_ = trimmed
    np.testing.assert_array_equal(sources, _ints(0), strict=True)
    np.testing.assert_array_equal(targets, _ints(1), strict=True)


def test_machine_arrays_are_read_only_in_their_element_types() -> None:
    machine = _machine()
    for name, dtype in (
        ("arc_offsets", np.int64),
        ("arc_targets", np.int64),
        ("arc_labels", np.int64),
        ("arc_weights", np.float64),
        ("final_weights", np.float64),
    ):
        array = getattr(machine, name)
        assert array.dtype == dtype
        assert not array.flags.writeable
        assert array.flags.c_contiguous
    with pytest.raises(ValueError, match="read-only"):
        machine.arc_targets[0] = 0
    with pytest.raises(AttributeError):
        machine.start = 1  # pyright: ignore[reportAttributeAccessIssue]


def test_a_given_writable_array_is_copied_and_a_frozen_one_is_kept() -> None:
    writable = _ints(0, 1, 1)
    machine = _machine().with_(arc_offsets=writable)
    assert machine.arc_offsets is not writable
    writable[1] = 0
    # the caller's later write does not reach the machine
    assert machine.arc_offsets.tolist() == [0, 1, 1]
    frozen = _ints(0, 1, 1)
    frozen.setflags(write=False)
    assert _machine().with_(arc_offsets=frozen).arc_offsets is frozen
    view = _ints(0, 0, 1, 1)[1:]
    view.setflags(write=False)
    # a read-only view of a writable base is copied: the base could change it
    assert _machine().with_(arc_offsets=view).arc_offsets is not view
    # a list is read as an array of the field's element type
    listed = _machine().with_(arc_weights=[1])
    assert listed.arc_weights.dtype == np.float64
    assert listed == _machine()


def test_flat_labels_are_read_as_one_row_per_tape() -> None:
    flat = _machine().with_(arc_labels=_ints(1, 2))
    assert flat.arc_labels.shape == (2, 1)
    assert flat == _machine()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"start": 2}, "a machine needs a start state among its states"),
        (
            {"arc_offsets": _ints(1, 1, 1)},
            "arc offsets must rise from 0 to the arc count",
        ),
        (
            {"arc_offsets": _ints(0, 1, 0)},
            "arc offsets must rise from 0 to the arc count",
        ),
        (
            {"arc_offsets": _ints(0, 2, 1)},
            "arc offsets must rise from 0 to the arc count",
        ),
        ({"arc_labels": _ints([1])}, "arc labels must have one row per tape"),
        (
            {"arc_weights": _floats(1.0, 1.0)},
            "one weight per arc and one final weight per state",
        ),
        (
            {"final_weights": _floats(1.0)},
            "one weight per arc and one final weight per state",
        ),
        ({"arc_targets": _ints(2)}, "an arc target is not a state"),
        ({"arc_targets": _ints(-1)}, "an arc target is not a state"),
        ({"arc_labels": _ints([1], [-2])}, "a label below the absent marker"),
        ({"schema_version": 1}, "unsupported schema version 1"),
        ({"schema_version": 3}, "unsupported schema version 3"),
        ({"num_tapes": "2"}, "num_tapes"),
        ({"start": True}, "start"),
    ],
)
def test_an_invalid_machine_is_refused_with_its_reason(
    change: dict[str, int | str | np.ndarray], reason: str
) -> None:
    with pytest.raises(dx.ValidationError, match=reason):
        _machine().with_(**change)


def test_offsets_place_each_arc_at_its_source() -> None:
    # offsets [0, 0, 1]: state 0 has no arc and the arc leaves state 1
    assert _machine().with_(arc_offsets=_ints(0, 0, 1)).arc_sources.tolist() == [1]


def test_leaf_tables_hold_read_only_slots_compared_by_content() -> None:
    tables = LeafTables(arc_origin=_ints(0), arc_slot=_ints(0), final_slot=_ints(-1, 0))
    assert tables == LeafTables(
        arc_origin=_ints(0), arc_slot=_ints(0), final_slot=_ints(-1, 0)
    )
    assert tables != LeafTables(
        arc_origin=_ints(0), arc_slot=_ints(1), final_slot=_ints(-1, 0)
    )
    assert not tables.arc_slot.flags.writeable
    arcs, finals = tables.global_slots(np.array([7], dtype=np.int64))
    assert arcs.tolist() == [7]
    assert finals.tolist() == [-1, 7]


def test_recipes_are_compared_by_their_trees() -> None:
    def tree(word: tuple[int, ...] | None) -> Operation:
        return Operation(
            name="compose",
            operands=(
                Leaf(index=0),
                Operation(name="closure", operands=(Leaf(index=1, inputs=2),)),
            ),
            word=word,
        )

    assert tree((1, 2)) == tree((1, 2))
    assert hash(tree((1, 2))) == hash(tree((1, 2)))
    assert tree((1, 2)) != tree((1,))
    assert tree(None) != tree((1, 2))
    assert Leaf(index=0) != Leaf(index=0, inputs=2)
    deep: Operation | Leaf = Leaf(index=0)
    for _ in range(5000):
        deep = Operation(name="closure", operands=(deep,))
    # a deep tree compares and hashes without exhausting the recursion limit
    again: Operation | Leaf = Leaf(index=0)
    for _ in range(5000):
        again = Operation(name="closure", operands=(again,))
    assert deep == again
    assert hash(deep) == hash(again)


def test_settings_are_typed_and_compared_by_content() -> None:
    assert Limits(max_states=None, max_work=3) == Limits(max_states=None, max_work=3)
    assert Limits(max_states=None, max_work=3) != Limits(max_states=3, max_work=3)
    assert CompileOptions() == CompileOptions(filter="sequence")
    assert CompileOptions().with_(lookahead=False) == CompileOptions(lookahead=False)
    with pytest.raises(dx.ValidationError):
        Leaf(index=True)
    with pytest.raises(dx.ValidationError):
        Limits(max_states=1.5, max_work=None)  # pyright: ignore[reportArgumentType]


def _plan(occurrences: tuple[int, ...] | None) -> StructuralPlan:
    """A one-state plan with no arc."""
    return StructuralPlan(
        machine=MachineArrays(
            num_tapes=1,
            start=0,
            arc_offsets=_ints(0, 0),
            arc_targets=_ints(),
            arc_labels=np.zeros((1, 0), dtype=np.int64),
            arc_weights=_floats(),
            final_weights=_floats(1.0),
        ),
        num_leaves=1,
        num_nodes=0,
        state_leaves=_ints([0]),
        state_filters=np.zeros((1, 0), dtype=np.int64),
        arc_source_offsets=_ints(0),
        arc_source_kinds=np.zeros(0, dtype=np.uint8),
        arc_source_indices=_ints(),
        final_source_offsets=_ints(0, 1),
        final_source_kinds=np.ones(1, dtype=np.uint8),
        final_source_indices=_ints(0),
        components=_ints(0),
        component_cyclic=np.zeros(1, dtype=bool),
        visited_states=1,
        examined_arcs=0,
        occurrences=occurrences,
    )


def test_plans_are_values_that_survive_pickling() -> None:
    plan = _plan((0,))
    assert plan == _plan((0,))
    assert plan != _plan(None)
    assert plan.backend == "numpy"
    assert plan.arcweight_plan is None
    assert plan.num_components == 1
    assert plan.component_cyclic.dtype == np.bool_
    assert plan.arc_source_kinds.dtype == np.uint8
    for value in (plan, plan.machine, Leaf(index=2), CompileOptions(nway=False)):
        assert pickle.loads(pickle.dumps(value)) == value
