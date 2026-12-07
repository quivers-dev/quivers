"""Cross-module navigation in the language server.

A small package on disk: ``arith/basic.qvr`` declares and exports
``double``; ``exp/run.qvr`` reaches it through an alias, and
``exp/other.qvr`` through a selection list and an unqualified use. The
tests check that go-to-definition crosses files, that references and
rename find every spelling of one declaration in every module (and only
of that declaration), and that a document with imports reports the
module system's refusals.
"""

from __future__ import annotations

from pathlib import Path

from lsprotocol import types as lsp

from quivers.lsp.document import DocumentState
from quivers.lsp.server import (
    cross_module_definition,
    cross_module_references,
    cross_module_rename,
)
from quivers.lsp.workspace import Workspace

BASIC = """\
export define double(x : Real) : Real !{} =
    return x + x

define hidden(x : Real) : Real !{} =
    return x
"""

SCALE = """\
export define double(x : Real) : Real !{} =
    return x * 2.0
"""

RUN = """\
import arith.basic as A

define go(x : Real) : Real !{} =
    let y <- A.double(x)
    return y
"""

OTHER = """\
import arith.basic (double)
import arith.scale as S

define twice(x : Real) : Real !{} =
    let y <- double(x)
    let z <- S.double(y)
    return z
"""


def _package(root: Path) -> dict[str, Path]:
    files = {
        "basic": root / "arith" / "basic.qvr",
        "scale": root / "arith" / "scale.qvr",
        "run": root / "exp" / "run.qvr",
        "other": root / "exp" / "other.qvr",
    }
    for key, text in (
        ("basic", BASIC),
        ("scale", SCALE),
        ("run", RUN),
        ("other", OTHER),
    ):
        files[key].parent.mkdir(parents=True, exist_ok=True)
        files[key].write_text(text, encoding="utf-8")
    return files


def _doc(workspace: Workspace, file: Path) -> DocumentState:
    doc = DocumentState(uri=file.as_uri(), workspace=workspace)
    text = file.read_text(encoding="utf-8")
    workspace.open(file, text)
    doc.update(source=text, version=1)
    return doc


def _position(text: str, needle: str, offset: int = 0) -> lsp.Position:
    for line, content in enumerate(text.split("\n")):
        column = content.find(needle)
        if column >= 0:
            return lsp.Position(line=line, character=column + offset)
    raise AssertionError(needle)


def _spans(locations: list[lsp.Location]) -> list[tuple[str, int, int, int]]:
    return sorted(
        (
            Path(location.uri.removeprefix("file://")).name,
            location.range.start.line,
            location.range.start.character,
            location.range.end.character,
        )
        for location in locations
    )


def test_definition_crosses_into_the_declaring_module(tmp_path: Path) -> None:
    files = _package(tmp_path)
    workspace = Workspace(roots=(tmp_path,))
    doc = _doc(workspace, files["run"])
    assert doc.diagnostics == []
    location = cross_module_definition(
        workspace, doc, _position(RUN, "A.double", offset=3)
    )
    assert location is not None
    assert location.uri == files["basic"].resolve().as_uri()
    assert (location.range.start.line, location.range.start.character) == (0, 14)
    assert location.range.end.character == 20
    # The alias segment names a module, not a declaration.
    assert cross_module_definition(workspace, doc, _position(RUN, "A.double")) is None


def test_references_find_every_spelling_of_one_declaration(tmp_path: Path) -> None:
    files = _package(tmp_path)
    workspace = Workspace(roots=(tmp_path,))
    doc = _doc(workspace, files["basic"])
    locations = cross_module_references(
        workspace, doc, _position(BASIC, "double", offset=1)
    )
    assert locations is not None
    assert _spans(locations) == [
        ("basic.qvr", 0, 14, 20),
        ("other.qvr", 0, 20, 26),
        ("other.qvr", 4, 13, 19),
        ("run.qvr", 3, 15, 21),
    ]


def test_rename_edits_every_module_and_leaves_a_namesake_alone(tmp_path: Path) -> None:
    files = _package(tmp_path)
    workspace = Workspace(roots=(tmp_path,))
    doc = _doc(workspace, files["run"])
    edit = cross_module_rename(
        workspace, doc, _position(RUN, "A.double", offset=4), "twofold"
    )
    assert edit is not None and edit.changes is not None
    by_file = {
        Path(uri.removeprefix("file://")).name: sorted(
            (item.range.start.line, item.range.start.character) for item in edits
        )
        for uri, edits in edit.changes.items()
    }
    assert by_file == {
        "basic.qvr": [(0, 14)],
        "other.qvr": [(0, 20), (4, 13)],
        "run.qvr": [(3, 15)],
    }
    assert all(
        item.new_text == "twofold" for edits in edit.changes.values() for item in edits
    )
    # arith.scale's own `double`, used as S.double, is another declaration.
    assert "scale.qvr" not in by_file


def test_open_buffers_are_read_over_the_files_on_disk(tmp_path: Path) -> None:
    files = _package(tmp_path)
    workspace = Workspace(roots=(tmp_path,))
    edited = BASIC.replace("export define double", "export define doubled")
    workspace.open(files["basic"], edited)
    doc = _doc(workspace, files["run"])
    assert [item.code for item in doc.diagnostics] == ["name-unknown"]
    assert "did you mean" not in doc.diagnostics[0].message
    assert doc.diagnostics[0].line == 4


def test_a_document_with_imports_reports_private_and_cyclic_imports(
    tmp_path: Path,
) -> None:
    files = _package(tmp_path)
    workspace = Workspace(roots=(tmp_path,))
    private = files["run"].with_name("private.qvr")
    private.write_text(
        "import arith.basic as A\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- A.hidden(x)\n"
        "    return y\n",
        encoding="utf-8",
    )
    doc = _doc(workspace, private)
    assert [(item.code, item.line, item.col) for item in doc.diagnostics] == [
        ("name-private", 4, 15)
    ]
    loop = tmp_path / "loop"
    loop.mkdir()
    (loop / "a.qvr").write_text("import loop.b\n", encoding="utf-8")
    (loop / "b.qvr").write_text("import loop.a\n", encoding="utf-8")
    cyclic = _doc(workspace, loop / "a.qvr")
    assert [item.code for item in cyclic.diagnostics] == ["module-cycle"]
    assert "loop.a -> loop.b -> loop.a" in cyclic.diagnostics[0].message


def test_literate_navigation_maps_code_offsets_to_markdown(tmp_path):
    from quivers.lsp.workspace import Workspace

    source = tmp_path / "shared.qvr.md"
    text = "# 📚\n\n    ```qvr\n    export define twice(x : Int) : Int !{} =\n        return x + x\n    ```\n"
    source.write_bytes(text.encode())
    user = tmp_path / "user.qvr"
    authored = "import shared as S\nexport define use(x : Int) : Int !{} =\n    let n <- S.twice(x)\n    return n\n"
    user.write_text(authored)
    workspace = Workspace((tmp_path,))
    workspace.open(source, text)
    span = workspace.definition(user, authored.encode().index(b"twice"))
    assert span is not None
    assert text.encode()[span.start : span.end] == b"twice"
    assert span.start == text.encode().index(b"twice")
