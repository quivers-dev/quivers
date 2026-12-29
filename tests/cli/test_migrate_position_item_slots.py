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

from quivers.cli.migrate import _migrate_all, _walk_inputs
from quivers.cli.migrations import compose_unit_migration
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import SchemaView, parse_validated_source
from quivers.cli.migrations._features import line_column, migrate_unit_with
from quivers.cli.migrations._unit import FileMigrationError, MigrationUnit
from quivers.dsl import load, loads
from tests.cli._migration_support import from_v0_98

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


def test_a_variable_that_is_a_whole_judgment_marks_no_slot() -> None:
    """``X`` of ``X, link(X, Y) |- Y`` stands for an item, so only the slot an
    offset reaches is a position, whichever item the rule passes on."""
    source = (
        _HEADER
        + """deduction D[W = std.semiring.Boolean] : Word -> Word
    atoms a
    constructor link : Item * Item -> Item
    constructor at : Int * Item -> Item
    constructor note : Int -> Item
    rule start : a |- at(0, a)
    rule step : at(N, K) |- at(N + 1, K)
    rule detach : X, link(X, Y) |- Y
    rule forget : note(M) |- a
"""
    )
    migrated = _unit({"main.qvr": source})["main.qvr"]
    assert migrated == source.replace("Int * Item", "Nat, Item").replace(" * ", ", ")
    loads(migrated)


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
    loads(from_v0_98(path, migrated.encode()).decode())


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


_MOVES = """import std.semiring

export deduction signature Moves
    atoms span, nil, S
    constructor hold : Int * Int * Item -> Item
    rule move : span(I, J, S) |- hold(I, J, nil)
"""
"""A signature whose slots are positions where a lexicon makes spans of them."""

_SPOKEN = """deduction G[W = std.semiring.Counting] : Word -> Word [start=S]
    extends C.Moves
    atoms w
    lexicon
        "a" : S = w
"""


def _page(*blocks: str) -> str:
    """A literate file of cumulative blocks."""
    return "---\ntitle: Page\n---\n" + "".join(
        f"\nProse.\n\n```qvr\n{block}```\n" for block in blocks
    )


def _run(
    tmp_path: Path, files: dict[str, str]
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Migrate files in one run, each literate file a unit of its own.

    Parameters
    ----------
    tmp_path : Path
        Where the files are written; also their import root.
    files : dict[str, str]
        Each file's name and source, in the order the run is given them.

    Returns
    -------
    tuple[dict[str, str], tuple[str, ...]]
        Each file's migrated text, and the notes' messages.
    """
    for name, source in files.items():
        (tmp_path / name).write_text(source, encoding="utf-8")
    inputs = _walk_inputs(str(tmp_path / name) for name in files)
    migrated, notes = _migrate_all(
        inputs,
        {item.source: item.source.read_bytes() for item in inputs},
        compose_unit_migration("v0.97.0", "HEAD"),
        (str(tmp_path),),
    )
    return (
        {path.name: data.decode("utf-8") for path, data in migrated.items()},
        tuple(note.message for note in notes),
    )


@pytest.mark.parametrize("literate", [False, True], ids=["module", "literate"])
def test_a_page_s_lexicon_decides_its_library(tmp_path: Path, literate: bool) -> None:
    """The library is migrated first, and again once the page is read."""
    library = "lib.qvr.md" if literate else "lib.qvr"
    migrated, notes = _run(
        tmp_path,
        {
            library: _page(_MOVES) if literate else _MOVES,
            "page.qvr.md": _page(
                "import lib as C\nimport std.semiring\n\nobject Word : FinSet 4\n",
                _SPOKEN,
            ),
        },
    )
    assert "constructor hold : Nat, Nat, Item -> Item" in migrated[library]
    assert not notes
    for name, text in migrated.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    load(tmp_path / "page.qvr.md", roots=(tmp_path,))


def test_a_decided_library_decides_the_files_already_migrated(tmp_path: Path) -> None:
    """A slot has one type, so another reader's slots follow the library's."""
    migrated, _notes = _run(
        tmp_path,
        {
            "lib.qvr": _MOVES,
            "first.qvr.md": _page(
                """import lib as C
import std.semiring

object Word : FinSet 4

deduction H[W = std.semiring.Counting] : Word -> Word [start=S]
    extends C.Moves
    constructor left : Int * Int -> Item
    rule keep : hold(I, J, X) |- left(I, 7)
"""
            ),
            "second.qvr.md": _page(
                "import lib as C\nimport std.semiring\n\nobject Word : FinSet 4\n",
                _SPOKEN,
            ),
        },
    )
    assert "constructor hold : Nat, Nat, Item -> Item" in migrated["lib.qvr"]
    assert "constructor left : Nat, Nat -> Item" in migrated["first.qvr.md"]


_GENERIC_MOVES = _page(
    "export signature Plain\n    family T : Type\n",
    "export module M(P : Plain)\n    "
    + _MOVES.split("\n\n", 1)[1].replace("\n", "\n    ").rstrip()
    + "\n",
)
"""The signature in the body of a functor of a literate file."""


def test_a_functor_body_s_signature_is_decided_by_an_application(
    tmp_path: Path,
) -> None:
    """The slot is found by its module and name, not by its line in a page."""
    migrated, _notes = _run(
        tmp_path,
        {
            "lib.qvr.md": _GENERIC_MOVES,
            "page.qvr.md": _page(
                """import lib
import std.semiring

module E
    export family T : Type = Real

module C = lib.M(E)

object Word : FinSet 4
""",
                _SPOKEN,
            ),
        },
    )
    assert "constructor hold : Nat, Nat, Item -> Item" in migrated["lib.qvr.md"]


def test_a_functor_body_no_file_applies_is_read(tmp_path: Path) -> None:
    with pytest.raises(FileMigrationError, match="`Moves` connects that to `span`"):
        _run(tmp_path, {"lib.qvr.md": _GENERIC_MOVES})


def test_a_library_no_deduction_extends_is_refused_where_it_is_open(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileMigrationError) as refused:
        _run(tmp_path, {"lib.qvr": _MOVES})
    assert refused.value.path == str(tmp_path / "lib.qvr")
    message = str(refused.value)
    assert message.startswith("line 5, column 5: `hold` writes `Int` for argument 1")
    assert "`Moves` connects that to `span`" in message


def test_a_unit_alone_refuses_its_open_slots(tmp_path: Path) -> None:
    """A unit no run encloses is a run of its own."""
    with pytest.raises(FileMigrationError, match="`Moves` connects that to `span`"):
        _unit({str(tmp_path / "lib.qvr"): _MOVES})


def test_a_deduction_without_positions_leaves_the_slot_an_integer(
    tmp_path: Path,
) -> None:
    """The use decides the slot, and the note says what would change it."""
    migrated, notes = _run(
        tmp_path,
        {
            "lib.qvr": _MOVES,
            "page.qvr.md": _page(
                """import lib as C
import std.semiring

object Word : FinSet 4

deduction G[W = std.semiring.Counting] : Word -> Word [start=S]
    extends C.Moves
"""
            ),
        },
    )
    assert "constructor hold : Int, Int, Item -> Item" in migrated["lib.qvr"]
    assert len(notes) == 1 and "it stays `Int`" in notes[0]


@pytest.mark.parametrize(
    "source",
    [
        _MOVES.replace("export ", ""),
        _MOVES.replace("span(I, J, S)", "hold(I, J, S)"),
    ],
    ids=["no importer can extend it", "its own rules decide it"],
)
def test_a_slot_no_extension_decides_is_an_integer(source: str, tmp_path: Path) -> None:
    migrated, notes = _run(tmp_path, {"lib.qvr": source})
    assert "constructor hold : Int, Int, Item -> Item" in migrated["lib.qvr"]
    assert not notes


def test_a_slot_is_a_position_in_every_deduction_of_a_unit(tmp_path: Path) -> None:
    """One deduction's offset fixes a slot another deduction connects."""
    path = str(tmp_path / "main.qvr")
    migrated = _unit(
        {
            path: _HEADER
            + """deduction signature Stores
    constructor hold : Int * Item -> Item

deduction G[W = std.semiring.Boolean] : Word -> Word [start=S]
    extends Stores
    atoms S
    constructor label : Int -> Item
    rule keep : hold(I, X) |- label(I)

deduction H[W = std.semiring.Boolean] : Word -> Word [start=S]
    extends Stores
    atoms S
    rule shift : hold(I, X) |- hold(I + 1, X)
"""
        }
    )[path]
    assert "constructor hold : Nat, Item -> Item" in migrated
    assert "constructor label : Nat -> Item" in migrated
    loads(migrated)


def test_a_slot_a_later_deduction_decides_is_not_noted(tmp_path: Path) -> None:
    """A slot is settled through every deduction before one is called open."""
    migrated, notes = _run(
        tmp_path,
        {
            "main.qvr": _HEADER
            + """export deduction signature Stores
    atoms span, nil, S
    constructor hold : Int * Item -> Item
    rule move : span(I, J, S) |- hold(I, nil)

export deduction signature Labels
    constructor label : Int -> Item

deduction G[W = std.semiring.Boolean] : Word -> Word [start=S]
    extends Stores, Labels
    rule keep : hold(I, X) |- label(I)

deduction H[W = std.semiring.Boolean] : Word -> Word [start=S]
    extends Labels
    atoms S
    rule next : label(I) |- label(I + 1)
"""
        },
    )
    assert "constructor hold : Nat, Item -> Item" in migrated["main.qvr"]
    assert "constructor label : Nat -> Item" in migrated["main.qvr"]
    assert not notes
