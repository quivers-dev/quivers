"""An ``Int`` item slot v0.97.0 read as a position is written ``Nat``.

``fixtures/released-v0.97.0/item-slots.json`` holds sources and, for each
declared ``Int`` slot, whether the released package's own position inference
reaches it once its declaration no longer marks it, as ``quivers`` 0.97.0
recorded it. The hop writes ``Nat`` for the slots it reaches, for a slot that
holds the bound of a scoped variable, and for a slot a learned weight's rule
matches, and leaves every other slot an ``Int``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import SchemaView, parse_validated_source
from quivers.cli.migrations._features import line_column, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.dsl import loads

_RECORDED = json.loads(
    (
        Path(__file__).resolve().parent / "fixtures/released-v0.97.0/item-slots.json"
    ).read_text(encoding="utf-8")
)
_SCOPE_BOUNDS = {"the reference's calculus at line 417": frozenset({"infer", "has"})}
"""The constructors whose slots hold the bound of a scoped variable, a count of
variables v0.97.0 read at the declaration and no rule's offset reaches."""

_HEADER = """import std.semiring

object Word : FinSet 4

"""


def _unit(files: dict[str, str]) -> dict[str, str]:
    """The files of a unit, migrated together."""
    migrated = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(
            (path, source.encode("utf-8")) for path, source in files.items()
        ),
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )
    return {item.path: item.source.decode("utf-8") for item in migrated.files}


def _slots(source: str) -> dict[tuple[int, str], list[str]]:
    """The words of each item constructor's slots, by its line and name."""
    encoded = source.encode("utf-8")
    view = SchemaView(parse_validated_source("HEAD", encoded), encoded)
    found: dict[tuple[int, str], list[str]] = {}
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) != "deduction_item_constructor":
            continue
        name = view.field(vertex.id, "name")
        assert name is not None
        line, _column = line_column(encoded, view.span(vertex.id)[0])
        found[line, view.text(name)] = [
            view.text(slot) for slot in view.fields(vertex.id, "slots")
        ]
    return found


@pytest.mark.parametrize("record", _RECORDED, ids=lambda record: record["name"])
def test_the_hop_writes_the_released_verdict(
    record: dict[str, str | list[tuple[int, str, int, str]]], tmp_path: Path
) -> None:
    source, slots = record["source"], record["slots"]
    assert isinstance(source, str) and not isinstance(slots, str)
    path = str(tmp_path / "main.qvr")
    migrated = _unit({path: source})[path]
    written = _slots(migrated)
    assert slots
    bounds = _SCOPE_BOUNDS.get(str(record["name"]), frozenset())
    for line, name, index, inferred in slots:
        verdict = "Nat" if name in bounds else inferred
        assert written[line, name][index] == verdict, (line, name, index)
    loads(migrated)


def test_a_slot_is_read_in_the_deductions_of_other_files(tmp_path: Path) -> None:
    """The rule that offsets a signature's slot is in a file importing it."""
    stores = str(tmp_path / "stores.qvr")
    main = str(tmp_path / "main.qvr")
    migrated = _unit(
        {
            stores: """deduction signature Stores
    constructor hold : Int * Int * Item -> Item
    constructor label : Int * Item -> Item
    rule same : hold(I, K, X) |- label(K, X)

export Stores
""",
            main: _HEADER.replace(
                "import std.semiring", "import std.semiring\nimport stores"
            )
            + """deduction G[W = std.semiring.Boolean] : Word -> Word [start=S]
    extends stores.Stores
    atoms S
    rule shift : hold(I, K, X) |- hold(I + 1, K, X)
""",
        }
    )
    assert "constructor hold : Nat, Int, Item -> Item" in migrated[stores]
    assert "constructor label : Int, Item -> Item" in migrated[stores]


def test_a_signature_s_own_rules_are_read_without_a_deduction(tmp_path: Path) -> None:
    path = str(tmp_path / "main.qvr")
    migrated = _unit(
        {
            path: """deduction signature Stores
    constructor at : Int * Int -> Item
    rule next : at(I, K) |- at(I + 1, K)
"""
        }
    )
    assert "constructor at : Nat, Int -> Item" in migrated[path]


def test_a_child_of_a_learned_rule_keeps_its_positions(tmp_path: Path) -> None:
    """A rule reads its parent's parameters at its own bindings."""
    path = str(tmp_path / "main.qvr")
    source = (
        _HEADER
        + """deduction G[W = std.semiring.Boolean] : Word -> Word [start=done]
    atoms done
    constructor index : Int * Item -> Item
    constructor other : Int * Item -> Item
    rule base : index(0, X) |- done #[learnable]
    rule child : other(N, X) |- done #[parent=base]
"""
    )
    migrated = _unit({path: source})[path]
    assert "constructor other : Nat, Item -> Item" in migrated
