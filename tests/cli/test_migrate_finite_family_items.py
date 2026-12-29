"""The hop states that a signature's type is finite where an axis needs it.

The compared value was recorded by running the same source with the
published ``quivers`` 0.97.0 package.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import RewriteExample
from quivers.cli.migrations._unit import MigrationUnit, UnitMigration
from quivers.cli.migrations.v0_97_0_to_v0_98_0.finite_family_items import FEATURE
from quivers.dsl import loads

_RECORDED = json.loads(
    (
        Path(__file__).resolve().parent
        / "fixtures/released-v0.97.0/finite-family-items.json"
    ).read_text(encoding="utf-8")
)


def _migrate(tmp_path: Path, files: dict[str, bytes]) -> UnitMigration:
    for name, source in files.items():
        (tmp_path / name).write_bytes(source)
    return hop.migrate_unit(
        MigrationUnit.of(
            tuple((str(tmp_path / name), source) for name, source in files.items())
        )
    )


@pytest.mark.parametrize("example", FEATURE.rewrites, ids=lambda item: item.name)
def test_an_item_an_axis_ranges_over_is_stated_finite(example: RewriteExample) -> None:
    assert hop.migrate(example.source) == example.expected


def test_an_item_no_axis_ranges_over_is_kept() -> None:
    (probe,) = FEATURE.probes
    assert hop.migrate(probe.source) == probe.source


def test_the_migrated_tables_keep_their_released_value() -> None:
    """Both items change, a family with a parameter included."""
    assert _RECORDED["package"] == "quivers 0.97.0"
    released = _RECORDED["tables"]
    migrated = hop.migrate(released["source"].encode()).decode()
    assert "family Rows : FinSet" in migrated
    assert "family Cols[n : Nat] : FinSet" in migrated
    value = loads(migrated).run("main").value
    assert isinstance(value, torch.Tensor)
    assert value.item() == released["value"]


_LIBRARY = b"""export signature Base
    family Rows : Type
    family Value : Type

export signature Shape
    include Base
    family Other : Type
"""

_CLIENT = b"""import library as L

module Sums(S : L.Shape)
    export define total(m : Real[S.Rows]) : Real !{} =
        return sum(m)

module Through(S : L.Shape)
    module Inner = Sums(S)
    export define total(m : Real[S.Rows], v : S.Value, o : S.Other) : Real !{} =
        let t <- Inner.total(m)
        return t
"""


def test_an_included_item_changes_in_the_file_that_writes_it(tmp_path: Path) -> None:
    """The axis is in one file and the item in another; the rest is kept."""
    result = _migrate(tmp_path, {"library.qvr": _LIBRARY, "client.qvr": _CLIENT})
    library, client = (item.source for item in result.files)
    assert library == _LIBRARY.replace(b"family Rows : Type", b"family Rows : FinSet")
    assert client == _CLIENT
    assert result.notes == ()


def test_an_item_of_a_signature_left_out_is_refused(tmp_path: Path) -> None:
    (tmp_path / "library.qvr").write_bytes(_LIBRARY)
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path, {"client.qvr": _CLIENT})
    assert "whose signature is in no file migrated here" in str(caught.value)


def test_a_type_that_is_not_finite_is_refused_where_it_is_given() -> None:
    (cut,) = FEATURE.cuts
    with pytest.raises(MigrationError) as caught:
        hop.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}: " in message
    assert "family 'Rows' is not finite" in message
    assert cut.replacement in message


def test_a_functor_that_ranges_over_nothing_is_noted(tmp_path: Path) -> None:
    """`Same` took any type; the note names it, the item and the way out."""
    (cut,) = FEATURE.cuts
    source = cut.source.split(b"module Reals")[0]
    result = _migrate(tmp_path, {"shared.qvr": source})
    (note,) = result.notes
    assert (note.line, note.column) == (2, 12)
    assert "family Rows is now stated to be finite" in note.message
    assert "Same takes this signature and does not" in note.message
    assert "Sums" not in note.message


@pytest.mark.parametrize(
    "constructor", [b"", b"    constructor leaf : String -> Item\n"]
)
def test_an_axis_over_a_deductions_items_is_refused(constructor: bytes) -> None:
    """No signature can state that a deduction's items are finite."""
    source = (
        b"import std.semiring\n\n"
        b"deduction signature Steps\n    atoms need\n"
        + constructor
        + b"\ndefine total(module K : Deduction[W = std.semiring.Boolean] extends "
        b"Steps, m : Real[K.Item]) : Real !{} =\n    return sum(m)\n"
    )
    with pytest.raises(MigrationError) as caught:
        hop.migrate(source)
    message = str(caught.value)
    assert "the items of a deduction parameter are no longer a tensor axis" in message
    assert "tabulate over a finite type of your own" in message


def test_one_check_finds_every_axis_and_reads_past_it() -> None:
    """An axis over an item not stated finite does not end the check."""
    released = _RECORDED["tables"]["source"].encode()
    checked = MigrationUnit.of((("tables.qvr", released),)).checked("tables.qvr")
    assert checked.failure is None
    assert {(item.name, item.line) for item in checked.family_items if item.axis} == {
        ("main.Sums#T:Rows", 2),
        ("main.Sums#T:Cols", 3),
        ("main.Twice#T:Rows", 2),
        ("main.Twice#T:Cols", 3),
    }


def test_a_documented_item_is_stated_finite(tmp_path: Path) -> None:
    """The compiler places a documented item at the first line of its docs."""
    library = _LIBRARY.replace(
        b"    family Rows",
        b"    #! The rows summed.\n    #! Each once.\n    family Rows",
    )
    result = _migrate(tmp_path, {"library.qvr": library, "client.qvr": _CLIENT})
    assert result.files[0].source == library.replace(b"Rows : Type", b"Rows : FinSet")
