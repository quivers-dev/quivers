"""Language-server support for notation: hover and go-to-definition.

Hovering a quotation shows the de Bruijn term it elaborates to and its text
printed back; go-to-definition on a quotation's operator reaches the
production that read it, in the document or in the module that declares
the notation.
"""

from __future__ import annotations

from pathlib import Path

from lsprotocol import types as lsp

from quivers.lsp import build_server
from quivers.lsp.document import DocumentState
from quivers.lsp.notation import notation_definition, notation_hover
from tests.dsl.notation._support import LAMBDA_SOURCE

SOURCE = (
    LAMBDA_SOURCE
    + """
open notation LambdaNotation

define compose() : Lambda.Term !{} =
    return [| λf. λg. λx. f (g x) |]

define pick(t : Lambda.Term) : Lambda.Term !{} =
    case t
        [| ⟨$a, $b⟩ |] =>
            return [| λx. $a x |]
        other =>
            return other
"""
)


def _position(source: str, text: str, offset: int = 0) -> tuple[int, int]:
    for line, content in enumerate(source.splitlines()):
        column = content.find(text)
        if column >= 0:
            return line, column + offset
    raise AssertionError(text)


def _doc(source: str = SOURCE, uri: str = "file:///tmp/notation.qvr") -> DocumentState:
    doc = DocumentState(uri=uri)
    doc.update(source=source, version=1)
    return doc


def test_the_document_checks_cleanly() -> None:
    assert _doc().diagnostics == []


def test_hover_on_a_quotation_shows_the_elaborated_term_and_its_printing() -> None:
    doc = _doc()
    line, col = _position(SOURCE, "λf. λg.", 1)
    hover = notation_hover(doc.module, doc.source, line, col, file=doc.uri)
    assert hover is not None
    assert "**Quotation** : `Lambda.Term`" in hover
    assert (
        "Lam(Lam(Lam(App(Lambda.Term.var(2), App(Lambda.Term.var(1), "
        "Lambda.Term.var(0))))))" in hover
    )
    assert "Prints as `λx. λx1. λx2. x (x1 x2)`" in hover


def test_hover_on_a_quotation_pattern_shows_its_splices() -> None:
    doc = _doc()
    line, col = _position(SOURCE, "⟨$a, $b⟩", 2)
    hover = notation_hover(doc.module, doc.source, line, col, file=doc.uri)
    assert hover is not None and "Pair($a, $b)" in hover
    assert "Prints as" not in hover


def test_hover_off_a_quotation_is_left_to_the_other_hovers() -> None:
    doc = _doc()
    line, col = _position(SOURCE, "define compose")
    assert notation_hover(doc.module, doc.source, line, col, file=doc.uri) is None


def test_definition_on_an_operator_reaches_its_production() -> None:
    doc = _doc()
    line, col = _position(SOURCE, "⟨$a")
    target = notation_definition(doc.module, doc.source, line, col, file=doc.uri)
    assert target is not None and target.file == ""
    assert SOURCE.splitlines()[target.line][target.col :].startswith("pair :")
    line, col = _position(SOURCE, "λf. λg.")
    target = notation_definition(doc.module, doc.source, line, col, file=doc.uri)
    assert target is not None
    assert SOURCE.splitlines()[target.line][target.col :].startswith("lam :")


def test_definition_off_an_operator_is_none() -> None:
    doc = _doc()
    line, col = _position(SOURCE, "f (g x)")
    assert notation_definition(doc.module, doc.source, line, col, file=doc.uri) is None


def test_the_server_answers_hover_and_definition(tmp_path: Path) -> None:
    library = tmp_path / "lam.qvr"
    library.write_text(LAMBDA_SOURCE, encoding="utf-8")
    root = tmp_path / "main.qvr"
    text = (
        "import lam as L\n\nopen notation L\n\n"
        "define k() : L.Lambda.Term !{} =\n    return [| λx. λy. x |]\n"
    )
    root.write_text(text, encoding="utf-8")
    server = build_server()
    uri = root.as_uri()
    server.protocol.fm.features[lsp.TEXT_DOCUMENT_DID_OPEN](
        lsp.DidOpenTextDocumentParams(
            text_document=lsp.TextDocumentItem(
                uri=uri, language_id="qvr", version=1, text=text
            )
        ),
    )
    line, col = _position(text, "λx. λy.")
    position = lsp.Position(line=line, character=col)
    identifier = lsp.TextDocumentIdentifier(uri=uri)
    hover = server.protocol.fm.features[lsp.TEXT_DOCUMENT_HOVER](
        lsp.HoverParams(text_document=identifier, position=position)
    )
    assert hover is not None
    assert "Lam(Lam(Lambda.Term.var(1)))" in hover.contents.value
    locations = server.protocol.fm.features[lsp.TEXT_DOCUMENT_DEFINITION](
        lsp.DefinitionParams(text_document=identifier, position=position)
    )
    assert locations is not None and len(locations) == 1
    assert locations[0].uri == library.resolve().as_uri()
    declared = LAMBDA_SOURCE.splitlines()[locations[0].range.start.line]
    assert declared.strip().startswith("lam :")
