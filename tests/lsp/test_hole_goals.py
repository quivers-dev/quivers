"""Typed holes in the language server: goals on hover, fills as code actions."""

from __future__ import annotations

from lsprotocol import types as lsp

from quivers.dsl.modules.elaborate import name_writer
from quivers.lsp import build_server
from quivers.lsp.document import DocumentState
from quivers.lsp.holes import fill_candidates, goal_at, hole_span, render_goal

SOURCE = """\
family Light : Type
    constructor Red : Light
    constructor Pair : Light, Light -> Light

define pick(b : Bool, x : Int, y : Int) : Int !{} =
    if b then
        return x
    else
        return ?fallback

define light(seen : Light) : Light !{} =
    return ?colour

?helper(n : Int) : Int
"""
URI = "file:///tmp/holes.qvr"


def _doc() -> DocumentState:
    doc = DocumentState(uri=URI)
    doc.update(source=SOURCE, version=1)
    return doc


def _server_with(doc_source: str = SOURCE):
    server = build_server()
    published: list[lsp.PublishDiagnosticsParams] = []
    setattr(server, "text_document_publish_diagnostics", published.append)
    handlers = server.protocol.fm.features
    handlers[lsp.TEXT_DOCUMENT_DID_OPEN](
        lsp.DidOpenTextDocumentParams(
            text_document=lsp.TextDocumentItem(
                uri=URI, language_id="qvr", version=1, text=doc_source
            )
        ),
    )
    return server, handlers


def test_each_hole_is_published_as_an_information_diagnostic() -> None:
    holes = [d for d in _doc().diagnostics if d.code == "qiec-hole"]
    assert [(d.severity, d.line, d.message) for d in holes] == [
        ("info", 9, "goal ?fallback : Int  [b : Bool, x : Int, y : Int]"),
        ("info", 12, "goal ?colour : Light  [seen : Light]"),
        ("info", 14, "goal ?helper : Int  [n : Int]"),
    ]
    assert not any(d.severity == "error" for d in _doc().diagnostics)


def test_hovering_a_hole_shows_its_goal_and_bindings() -> None:
    server, handlers = _server_with()
    hover = handlers[lsp.TEXT_DOCUMENT_HOVER](
        lsp.HoverParams(
            text_document=lsp.TextDocumentIdentifier(uri=URI),
            position=lsp.Position(line=8, character=17),
        ),
    )
    assert hover is not None
    assert isinstance(hover.contents, lsp.MarkupContent)
    assert hover.contents.value == (
        "**Goal** `?fallback : Int`\n\nin `pick`\n\n**In scope**\n\n"
        "- `b : Bool`\n- `x : Int`\n- `y : Int`"
    )


def test_hovering_beside_a_hole_shows_no_goal() -> None:
    doc = _doc()
    assert doc.qiec_module is not None
    assert goal_at(doc.qiec_module, doc.source, 8, 8) is None
    assert goal_at(doc.qiec_module, doc.source, 7, 4) is None


def test_fills_come_from_the_bindings_constructors_and_literals_in_scope() -> None:
    doc = _doc()
    assert doc.qiec_module is not None
    fallback = goal_at(doc.qiec_module, doc.source, 8, 16)
    colour = goal_at(doc.qiec_module, doc.source, 11, 12)
    assert fallback is not None and colour is not None
    assert [f.text for f in fill_candidates(fallback, doc.qiec_module)] == [
        "y",
        "x",
        "0",
    ]
    assert [f.text for f in fill_candidates(colour, doc.qiec_module)] == [
        "seen",
        "Red()",
        "Pair(?colour_1, ?colour_2)",
    ]
    assert render_goal(colour, name_writer(None)).startswith(
        "**Goal** `?colour : Light`"
    )


def test_a_fill_code_action_replaces_the_hole() -> None:
    server, handlers = _server_with()
    actions = handlers[lsp.TEXT_DOCUMENT_CODE_ACTION](
        lsp.CodeActionParams(
            text_document=lsp.TextDocumentIdentifier(uri=URI),
            range=lsp.Range(
                start=lsp.Position(line=8, character=16),
                end=lsp.Position(line=8, character=16),
            ),
            context=lsp.CodeActionContext(diagnostics=[]),
        ),
    )
    assert [action.title for action in actions] == [
        "Fill ?fallback with y",
        "Fill ?fallback with x",
        "Fill ?fallback with 0",
    ]
    edit = actions[0].edit.changes[URI][0]
    assert edit.new_text == "y"
    assert (edit.range.start.line, edit.range.start.character) == (8, 15)
    assert (edit.range.end.line, edit.range.end.character) == (8, 24)
    lines = SOURCE.split("\n")
    line = lines[8]
    filled = line[: edit.range.start.character] + "y" + line[edit.range.end.character :]
    lines[8] = filled
    refilled = DocumentState(uri=URI)
    refilled.update(source="\n".join(lines), version=2)
    assert [d.message for d in refilled.diagnostics if d.code == "qiec-hole"] == [
        "goal ?colour : Light  [seen : Light]",
        "goal ?helper : Int  [n : Int]",
    ]


def test_filling_a_declaration_hole_writes_its_definition() -> None:
    server, handlers = _server_with()
    actions = handlers[lsp.TEXT_DOCUMENT_CODE_ACTION](
        lsp.CodeActionParams(
            text_document=lsp.TextDocumentIdentifier(uri=URI),
            range=lsp.Range(
                start=lsp.Position(line=13, character=2),
                end=lsp.Position(line=13, character=2),
            ),
            context=lsp.CodeActionContext(diagnostics=[]),
        ),
    )
    edit = actions[0].edit.changes[URI][0]
    assert actions[0].title == "Fill ?helper with n"
    assert edit.new_text == "define helper(n : Int) : Int !{} =\n    return n"
    doc = _doc()
    assert doc.qiec_module is not None
    goal = goal_at(doc.qiec_module, doc.source, 13, 2)
    assert goal is not None
    span = hole_span(doc.source, goal)
    assert span is not None and span.declaration


def test_no_action_away_from_a_hole() -> None:
    server, handlers = _server_with()
    actions = handlers[lsp.TEXT_DOCUMENT_CODE_ACTION](
        lsp.CodeActionParams(
            text_document=lsp.TextDocumentIdentifier(uri=URI),
            range=lsp.Range(
                start=lsp.Position(line=0, character=0),
                end=lsp.Position(line=0, character=0),
            ),
            context=lsp.CodeActionContext(diagnostics=[]),
        ),
    )
    assert actions is None
