"""Derived order, hash, and rendering over tensor fields.

A tensor field is ordered lexicographically over its entries read as
nested lists, first axis outermost and each axis's elements in the order
its type enumerates them; hashed from its shape and every entry in that
order; and rendered as a tensor literal with one pair of brackets per
axis. The laws are checked on ``Real[Fin 3]``, ``Real[World]``, and
``Int[Fin 2, World]`` fields for the order and on ``Int`` and ``Bool``
fields for the hash, whose ``Real`` entries have no hash: equal values
hash alike, and the order is total, antisymmetric, and zero exactly on
equal values. Two values of an indexed family whose fields have
different extents compare as nested lists, a prefix first. Reversing the
enumeration order, in the declaration or in the derivation, changes an
order result, so the tests would catch a derivation that ignored it.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from quivers.dsl.meta import library as meta_library_module
from quivers.dsl.meta.library import LIBRARY_DIRECTORY, LIBRARY_FILES, meta_library
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.module import QiecModule

from tests.dsl.meta._support import as_int, compile_source, run

FIELDS = """index World = Here | There

family Cells : Type deriving (Eq, Ord)
    constructor Cells : Real[Fin 3] -> Cells

family Table : Type deriving (Eq, Ord)
    constructor Table : Real[World] -> Table

family Grid : Type deriving (Eq, Ord, Hash, Show)
    constructor Grid : Int[Fin 2, World] -> Grid

family Counts : Type deriving (Eq, Ord, Hash, Show)
    constructor Counts : Int[Fin 3] -> Counts

family Tally : Type deriving (Eq, Ord, Hash, Show)
    constructor Tally : Int[World] -> Tally

family Flags : Type deriving (Eq, Ord, Hash, Show)
    constructor Flags : Bool[World] -> Flags

family Blank : Type deriving (Eq, Ord, Hash, Show)
    constructor Blank : Int[Fin 0, Fin 2] -> Blank
    constructor Hollow : Int[Fin 2, Fin 0] -> Blank

family Row(n : Nat) : Type deriving (Eq, Ord, Hash, Show)
    constructor Row[m : Nat] : Int[Fin m] -> Row(m)

define cells_eq(a : Real[Fin 3], b : Real[Fin 3]) : Bool !{} =
    Cells.eq(Cells(a), Cells(b))

define cells_ord(a : Real[Fin 3], b : Real[Fin 3]) : Int !{} =
    Cells.ord(Cells(a), Cells(b))

define table_eq(a : Real[World], b : Real[World]) : Bool !{} =
    Table.eq(Table(a), Table(b))

define table_ord(a : Real[World], b : Real[World]) : Int !{} =
    Table.ord(Table(a), Table(b))

define grid_eq(a : Int[Fin 2, World], b : Int[Fin 2, World]) : Bool !{} =
    Grid.eq(Grid(a), Grid(b))

define grid_ord(a : Int[Fin 2, World], b : Int[Fin 2, World]) : Int !{} =
    Grid.ord(Grid(a), Grid(b))

define grid_hash(a : Int[Fin 2, World]) : Int !{} =
    Grid.hash(Grid(a))

define grid_show(a : Int[Fin 2, World]) : String !{} =
    Grid.show(Grid(a))

define counts_eq(a : Int[Fin 3], b : Int[Fin 3]) : Bool !{} =
    Counts.eq(Counts(a), Counts(b))

define counts_hash(a : Int[Fin 3]) : Int !{} =
    Counts.hash(Counts(a))

define counts_show(a : Int[Fin 3]) : String !{} =
    Counts.show(Counts(a))

define tally_eq(a : Int[World], b : Int[World]) : Bool !{} =
    Tally.eq(Tally(a), Tally(b))

define tally_hash(a : Int[World]) : Int !{} =
    Tally.hash(Tally(a))

define flags_show(a : Bool[World]) : String !{} =
    Flags.show(Flags(a))

define flags_ord(a : Bool[World], b : Bool[World]) : Int !{} =
    Flags.ord(Flags(a), Flags(b))

define flags_hash(a : Bool[World]) : Int !{} =
    Flags.hash(Flags(a))

define blank_show() : String !{} =
    Blank.show(Blank(for i : Fin 0, j : Fin 2. i + j))

define hollow_show() : String !{} =
    Blank.show(Hollow(for i : Fin 2, j : Fin 0. i + j))

define blank_hashes_differ() : Bool !{} =
    let a <- Blank.hash(Blank(for i : Fin 0, j : Fin 2. i + j))
    let b <- Blank.hash(Hollow(for i : Fin 2, j : Fin 0. i + j))
    return a != b

define rows_ord_2_3(a : Int[Fin 2], b : Int[Fin 3]) : Int !{} =
    Row.ord[2, 3](Row[2](a), Row[3](b))

define rows_ord_3_2(a : Int[Fin 3], b : Int[Fin 2]) : Int !{} =
    Row.ord[3, 2](Row[3](a), Row[2](b))

define rows_eq_2_3(a : Int[Fin 2], b : Int[Fin 3]) : Bool !{} =
    Row.eq[2, 3](Row[2](a), Row[3](b))

define rows_eq_3_2(a : Int[Fin 3], b : Int[Fin 2]) : Bool !{} =
    Row.eq[3, 2](Row[3](a), Row[2](b))

define rows_eq_2_2(a : Int[Fin 2], b : Int[Fin 2]) : Bool !{} =
    Row.eq[2, 2](Row[2](a), Row[2](b))

define row_show(a : Int[Fin 3]) : String !{} =
    Row.show[3](Row[3](a))

define empty_rows_ord() : Int !{} =
    Row.ord[0, 2](Row[0](for i : Fin 0. i), Row[2](for i : Fin 2. i))
"""
"""Families with tensor fields over positional, named, and mixed axes."""


@pytest.fixture(scope="module")
def module() -> QiecModule:
    return compile_source(FIELDS)


def _pool(
    values: list[list[float]] | list[list[int]] | list[list[list[int]]],
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """The tensors of the given nested lists, each also as a separate copy."""
    tensors = [torch.tensor(value, dtype=dtype) for value in values]
    return tensors + [tensor.clone() for tensor in tensors[:3]]


REALS_3 = _pool(
    [
        [0.0, 1.0, 2.0],
        [0.0, 1.0, 3.0],
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 5.0, 5.0],
        [0.5, 0.5, 0.5],
    ],
    torch.float64,
)
REALS_WORLD = _pool(
    [[0.0, 1.0], [1.0, 0.0], [0.0, 2.0], [2.5, -1.0], [1.0, 1.0]], torch.float64
)
INTS_GRID = _pool(
    [
        [[1, 2], [3, 4]],
        [[1, 2], [3, 5]],
        [[1, 3], [0, 0]],
        [[0, 9], [9, 9]],
        [[2, 0], [0, 0]],
        [[-1, 2], [3, 4]],
    ],
    torch.int64,
)
INTS_3 = _pool([[1, 2, 3], [3, 2, 1], [0, 0, 0], [1, 2, 4], [-5, 0, 7]], torch.int64)
INTS_WORLD = _pool([[1, 2], [2, 1], [0, 0], [7, -3]], torch.int64)


def _reference(a: torch.Tensor, b: torch.Tensor) -> int:
    """Lexicographic order of two same-shaped tensors' entries, first axis slowest."""
    left, right = a.flatten().tolist(), b.flatten().tolist()
    return (left > right) - (left < right)


def _pairs(pool: list[torch.Tensor]) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    return itertools.product(pool, pool)


@pytest.mark.parametrize(
    ("order", "equal", "pool"),
    [
        ("cells_ord", "cells_eq", REALS_3),
        ("table_ord", "table_eq", REALS_WORLD),
        ("grid_ord", "grid_eq", INTS_GRID),
    ],
)
def test_the_order_is_total_and_agrees_with_equality(
    module: QiecModule, order: str, equal: str, pool: list[torch.Tensor]
) -> None:
    for a, b in _pairs(pool):
        forward = as_int(run(module, order, a, b))
        backward = as_int(run(module, order, b, a))
        same = bool(run(module, equal, a, b))
        assert forward in (-1, 0, 1)
        assert forward == -backward
        assert (forward == 0) == same == torch.equal(a, b)
        assert forward == _reference(a, b)


@pytest.mark.parametrize(
    ("hashed", "equal", "pool"),
    [
        ("counts_hash", "counts_eq", INTS_3),
        ("tally_hash", "tally_eq", INTS_WORLD),
        ("grid_hash", "grid_eq", INTS_GRID),
    ],
)
def test_equal_values_hash_alike(
    module: QiecModule, hashed: str, equal: str, pool: list[torch.Tensor]
) -> None:
    hashes = [as_int(run(module, hashed, tensor)) for tensor in pool]
    for (i, a), (j, b) in itertools.product(enumerate(pool), enumerate(pool)):
        if bool(run(module, equal, a, b)):
            assert hashes[i] == hashes[j]
    assert len(set(hashes)) == len({tuple(t.flatten().tolist()) for t in pool})


def test_a_hash_depends_on_where_each_entry_is(module: QiecModule) -> None:
    assert as_int(run(module, "counts_hash", torch.tensor([1, 2, 3]))) != as_int(
        run(module, "counts_hash", torch.tensor([3, 2, 1]))
    )
    assert bool(run(module, "blank_hashes_differ"))


def test_booleans_order_false_first_and_hash_as_integers(module: QiecModule) -> None:
    yes_no = torch.tensor([True, False])
    no_yes = torch.tensor([False, True])
    assert as_int(run(module, "flags_ord", no_yes, yes_no)) == -1
    assert as_int(run(module, "flags_ord", yes_no, yes_no.clone())) == 0
    assert as_int(run(module, "flags_hash", yes_no)) != as_int(
        run(module, "flags_hash", no_yes)
    )


def test_a_tensor_renders_as_a_literal_with_brackets_per_axis(
    module: QiecModule,
) -> None:
    assert run(module, "grid_show", torch.tensor([[1, 2], [3, -4]])) == (
        "Grid([[1, 2], [3, -4]])"
    )
    assert run(module, "counts_show", torch.tensor([7, 0, 12])) == "Counts([7, 0, 12])"
    assert run(module, "flags_show", torch.tensor([True, False])) == (
        "Flags([true, false])"
    )
    assert run(module, "row_show", torch.tensor([5, 6, 7])) == "Row([5, 6, 7])"


def test_an_empty_axis_renders_as_empty_brackets(module: QiecModule) -> None:
    assert run(module, "blank_show") == "Blank([])"
    assert run(module, "hollow_show") == "Hollow([[], []])"


@pytest.mark.parametrize(
    ("name", "a", "b", "expected"),
    [
        ("rows_ord_2_3", [1, 2], [1, 2, 0], -1),
        ("rows_ord_2_3", [1, 3], [1, 2, 9], 1),
        ("rows_ord_2_3", [0, 9], [1, 0, 0], -1),
        ("rows_ord_3_2", [1, 2, 0], [1, 2], 1),
        ("rows_ord_3_2", [1, 2, 0], [1, 3], -1),
    ],
)
def test_tensors_of_different_extents_compare_as_lists(
    module: QiecModule, name: str, a: list[int], b: list[int], expected: int
) -> None:
    assert as_int(run(module, name, torch.tensor(a), torch.tensor(b))) == expected
    assert (expected > 0) - (expected < 0) == (a > b) - (a < b)


def test_an_empty_tensor_precedes_a_nonempty_one(module: QiecModule) -> None:
    assert as_int(run(module, "empty_rows_ord")) == -1


@pytest.mark.parametrize(
    ("name", "a", "b"),
    [
        ("rows_eq_2_3", [1, 2], [1, 2, 0]),
        ("rows_eq_3_2", [1, 2, 0], [1, 2]),
    ],
)
def test_tensors_of_different_extents_are_unequal(
    module: QiecModule, name: str, a: list[int], b: list[int]
) -> None:
    assert not bool(run(module, name, torch.tensor(a), torch.tensor(b)))


def test_tensors_of_equal_extents_compare_entrywise(module: QiecModule) -> None:
    assert bool(run(module, "rows_eq_2_2", torch.tensor([4, 5]), torch.tensor([4, 5])))
    assert not bool(
        run(module, "rows_eq_2_2", torch.tensor([4, 5]), torch.tensor([4, 6]))
    )


NAMED = """index World = Here | There

family Tally : Type deriving (Ord)
    constructor Tally : Int[World] -> Tally

define named_ord() : Int !{} =
    Tally.ord(Tally(for w : World. select(w == Here, 1, 2)), Tally(for w : World. select(w == Here, 2, 1)))
"""


def test_a_named_axis_is_ordered_in_its_declaration_order() -> None:
    assert as_int(run(compile_source(NAMED), "named_ord")) == -1
    permuted = NAMED.replace("index World = Here | There", "index World = There | Here")
    assert as_int(run(compile_source(permuted), "named_ord")) == 1


ORDINALS = (
    'let ordinals = ValueBinary("-", ValueCall("cumsum", SeqCons(ValueTabulate('
    "elements, ValueReal(1.0)), SeqNil)), ValueReal(1.0))"
)
"""The derivation's ordinals: the elements numbered in enumeration order."""

REVERSED = (
    'let ordinals = ValueBinary("-", ValueReduce("sum", elements, ValueReal(1.0)), '
    'ValueCall("cumsum", SeqCons(ValueTabulate(elements, ValueReal(1.0)), SeqNil)))'
)
"""The mutation: the elements numbered against enumeration order."""


@pytest.fixture
def reversed_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The meta library with each axis's enumeration order reversed."""
    for name in LIBRARY_FILES:
        text = (LIBRARY_DIRECTORY / name).read_text()
        if name == "deriving.qvr":
            assert text.count(ORDINALS) == 1
            text = text.replace(ORDINALS, REVERSED)
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(meta_library_module, "LIBRARY_DIRECTORY", tmp_path)
    meta_library.cache_clear()
    try:
        yield
    finally:
        monkeypatch.undo()
        meta_library.cache_clear()


MUTATION_PROBE = """index World = Here | There

family Grid : Type deriving (Ord)
    constructor Grid : Int[Fin 2, World] -> Grid

define grid_ord(a : Int[Fin 2, World], b : Int[Fin 2, World]) : Int !{} =
    Grid.ord(Grid(a), Grid(b))
"""


@pytest.mark.usefixtures("reversed_library")
def test_reversing_the_enumeration_order_changes_an_order_result() -> None:
    a = torch.tensor([[1, 2], [3, 4]])
    b = torch.tensor([[1, 3], [0, 0]])
    assert _reference(a, b) == -1
    mutated = compile_source(MUTATION_PROBE)
    assert as_int(run(mutated, "grid_ord", a, b)) == 1


@pytest.mark.parametrize(
    ("cls", "reason"),
    [
        ("Hash", "entries have no hash: no primitive hashes a Real value"),
        ("Show", "entries have no rendering: no primitive renders a Real value"),
    ],
)
def test_real_entries_have_no_hash_or_rendering(cls: str, reason: str) -> None:
    source = (
        f"family Cells : Type deriving ({cls})\n"
        "    constructor Cells : Real[Fin 3] -> Cells\n"
    )
    with pytest.raises(
        QiecDiagnosticError,
        match=f"field arg0 of constructor Cells is a tensor whose {reason}",
    ):
        compile_source(source)
