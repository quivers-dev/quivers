"""The names of a region are read from its file once in an elaboration."""

from __future__ import annotations

import pytest

from quivers.dsl.modules.elaborate import ModuleSystem, RegionNames, RegionRef
from quivers.dsl.modules.graph import ModuleGraph, load_source
from quivers.dsl.modules.sources import load_source_graph
from quivers.dsl.parser.scopes import CONSTRUCTOR_KINDS, Declared, FileNames

_SOURCE = """module Colors
    family Color : Type
        constructor red : Color
        constructor blue : Color

    export define first() : Color !{} =
        return red

    define second() : Color !{} =
        return blue
"""


def _system(source: str) -> tuple[ModuleSystem, RegionRef]:
    """An elaborator of a file, and the region of the file's first module."""
    graph: ModuleGraph = load_source_graph(source)
    region, *_ = graph.loaded[graph.root].names.regions
    return ModuleSystem(graph, {}), RegionRef(file=graph.root, vid=region.vid)


def test_every_lookup_shares_one_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    system, region = _system(_SOURCE)
    read: list[str] = []
    original = FileNames.region

    def counted(self: FileNames, vid: str) -> FileNames:
        read.append(vid)
        return original(self, vid)

    monkeypatch.setattr(FileNames, "region", counted)
    names = ("Color", "red", "first", "second", "absent")
    found = {name: system.declaring_statement(region, name) for name in names}
    assert read == [region.vid]
    again = RegionRef(file=region.file, vid=region.vid)
    assert system.names(again) is system.names(region)
    assert read == [region.vid]
    tree = system.tree(region)
    assert found["red"] == found["Color"]
    assert found["absent"] is None
    declared = {name: tree.kind(vid) for name, vid in found.items() if vid is not None}
    # `export` is around the declaration and is not the declaration.
    assert declared["first"] == declared["second"]
    assert found["first"] != found["second"]


def test_a_file_read_again_has_its_new_names() -> None:
    system, region = _system(_SOURCE)
    assert system.declaring_statement(region, "second") is not None
    loaded = system.graph.loaded[region.file]
    changed = load_source(
        loaded.source.with_(text=_SOURCE.replace("second", "renamed"))
    )
    assert changed.names.regions[0].vid == region.vid
    loaded.names, loaded.tree = changed.names, changed.tree
    assert system.declaring_statement(region, "second") is None
    assert system.declaring_statement(region, "renamed") is not None


@pytest.mark.parametrize(
    ("kinds", "statement"),
    [
        (("constructor", "family", "define"), "s1"),
        (("family", "constructor"), "s0"),
        (("constructor", "constructor"), "s0"),
        *(((kind, "define"), "s1") for kind in sorted(CONSTRUCTOR_KINDS)),
    ],
)
def test_a_constructor_yields_to_another_declaration(
    kinds: tuple[str, ...], statement: str
) -> None:
    names = FileNames(
        declarations=tuple(
            Declared(name="Same", kind=kind, statement=place)
            for place, kind in enumerate(kinds)
        )
    )
    statements = tuple(f"s{place}" for place in range(len(kinds)))
    assert RegionNames(names, names, statements).declaring == {"Same": statement}
