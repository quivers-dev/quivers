"""Navigation inside module bodies, functor parameters, and signatures.

A module body, a functor, and a signature resolve their names in scopes of
their own. Go-to-definition from a functor body follows a parameter's item
to its signature and a body's own name to its declaration; references and
rename cover the uses inside the body; hover shows the qualified name and
the declaring line.
"""

from __future__ import annotations

from pathlib import Path

from lsprotocol import types as lsp

from quivers.lsp.document import DocumentState
from quivers.lsp.server import (
    cross_module_definition,
    cross_module_references,
    cross_module_rename,
    module_language_hover,
)
from quivers.lsp.workspace import Workspace

SOURCE = """\
signature WorldModel
    define holds(n : Int) : Bool !{}

module Parity : WorldModel
    export define holds(n : Int) : Bool !{} =
        let half = n / 2
        return 2 * half == n

module Discourse(W : WorldModel)
    export define truth(n : Int) : Bool !{} =
        W.holds(n)

    export define both(n : Int) : Bool !{} =
        let a <- truth(n)
        let b <- truth(n + 1)
        return a && b

module Experiment = Discourse(Parity)

define rate(n : Int) : Bool !{} =
    Experiment.truth(n)
"""


def _open(tmp_path: Path) -> tuple[Workspace, DocumentState, Path]:
    file = tmp_path / "worlds.qvr"
    file.write_text(SOURCE, encoding="utf-8")
    workspace = Workspace(roots=(tmp_path,))
    doc = DocumentState(uri=file.as_uri(), workspace=workspace)
    workspace.open(file, SOURCE)
    doc.update(source=SOURCE, version=1)
    return workspace, doc, file


def _position(needle: str, offset: int = 0, occurrence: int = 0) -> lsp.Position:
    seen = 0
    for line, content in enumerate(SOURCE.split("\n")):
        column = content.find(needle)
        if column >= 0:
            if seen == occurrence:
                return lsp.Position(line=line, character=column + offset)
            seen += 1
    raise AssertionError(needle)


def test_a_parameter_item_goes_to_its_signature(tmp_path: Path) -> None:
    workspace, doc, file = _open(tmp_path)
    location = cross_module_definition(workspace, doc, _position("W.holds", offset=2))
    assert location is not None
    assert location.uri == file.resolve().as_uri()
    assert (location.range.start.line, location.range.start.character) == (1, 11)


def test_a_body_name_goes_to_its_declaration_in_the_body(tmp_path: Path) -> None:
    workspace, doc, _ = _open(tmp_path)
    location = cross_module_definition(
        workspace, doc, _position("let a <- truth", offset=9)
    )
    assert location is not None
    assert (location.range.start.line, location.range.start.character) == (9, 18)


def test_references_and_rename_cover_the_body(tmp_path: Path) -> None:
    workspace, doc, file = _open(tmp_path)
    locations = cross_module_references(
        workspace, doc, _position("define truth", offset=7)
    )
    assert locations is not None
    spans = sorted(
        (location.range.start.line, location.range.start.character)
        for location in locations
    )
    assert spans == [(9, 18), (13, 17), (14, 17)]
    edit = cross_module_rename(
        workspace, doc, _position("define truth", offset=7), "holds_in"
    )
    assert edit is not None and edit.changes is not None
    edits = edit.changes[file.resolve().as_uri()]
    assert sorted(item.range.start.line for item in edits) == [9, 13, 14]
    assert all(item.new_text == "holds_in" for item in edits)


def test_hover_names_the_module_and_the_declaring_line(tmp_path: Path) -> None:
    workspace, doc, _ = _open(tmp_path)
    body = module_language_hover(workspace, doc, _position("W.holds", offset=2))
    assert body is not None
    assert "`worlds.Discourse#W.holds`" in body
    assert "define holds(n : Int) : Bool !{}" in body


def test_an_instance_of_a_functor_is_checked_without_an_import(
    tmp_path: Path,
) -> None:
    """A document that imports and exports nothing has its modules checked."""
    _, doc, file = _open(tmp_path)
    assert doc.diagnostics == []
    broken = SOURCE.replace("return 2 * half == n", "return 2 * half + n")
    doc.update(source=broken, version=2)
    assert [(item.line, item.message) for item in doc.diagnostics] == [
        (5, "computation body returns Int, expected Bool")
    ]
