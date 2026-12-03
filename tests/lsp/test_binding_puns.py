"""Renaming a local through the bindings of a draw keeps the label it binds.

A pun ``[group_idx]`` in the bracket block of a draw from a program is the
input label ``group_idx`` of the drawn program and a reference to the
caller's local ``group_idx``. Renaming the local rewrites the pun to
``[group_idx = new]``: the label stays, the reference follows the rename,
and the caller's content hash is unchanged.
"""

from __future__ import annotations

import pytest
from lsprotocol import types as lsp

from quivers.incremental.identity import check_source
from quivers.lsp import build_server
from quivers.lsp import server as server_module
from quivers.qiec.content_hash import module_hashes

URI = "file:///tmp/binding_puns.qvr"

SOURCE = """object Row : FinSet 4
object Group : FinSet 2
object Val : Real 1

program part(tau : Real) : Row -> Val
    let effect : Group <- sample Normal(loc=0.0, scale=tau)
    let row_effect = effect[group_idx] * scale
    return row_effect

program caller : Row -> Val
    let group_idx = 1
    let scale <- sample Normal(loc=1.0, scale=0.1)
    let a <- program part(0.7) [group_idx, scale = scale]
    return a
"""


def _rename(source: str, line: int, character: int, new_name: str) -> str:
    """Rename the name at a position through the server and apply the edits.

    Parameters
    ----------
    source : str
        The document.
    line : int
        The 0-based line of the name.
    character : int
        The 0-based column of a character of the name.
    new_name : str
        The new spelling.

    Returns
    -------
    str
        The document after the server's edits.
    """
    server = build_server()
    features = server.protocol.fm.features
    features[lsp.TEXT_DOCUMENT_DID_OPEN](
        lsp.DidOpenTextDocumentParams(
            text_document=lsp.TextDocumentItem(
                uri=URI, language_id="qvr", version=1, text=source
            )
        )
    )
    edit = features[lsp.TEXT_DOCUMENT_RENAME](
        lsp.RenameParams(
            text_document=lsp.TextDocumentIdentifier(uri=URI),
            position=lsp.Position(line=line, character=character),
            new_name=new_name,
        )
    )
    assert edit is not None and edit.changes is not None
    lines = source.split("\n")
    for change in sorted(
        edit.changes[URI],
        key=lambda item: (item.range.start.line, item.range.start.character),
        reverse=True,
    ):
        start, end = change.range.start, change.range.end
        assert start.line == end.line
        text = lines[start.line]
        lines[start.line] = (
            text[: start.character] + change.new_text + text[end.character :]
        )
    return "\n".join(lines)


def _caller_hash(source: str) -> str:
    """The content hash of the caller program.

    Parameters
    ----------
    source : str
        The document.

    Returns
    -------
    str
        The hash of the declaration ``caller``.
    """
    hashes = module_hashes(
        check_source(source.encode(), module_name="m", file_path="m.qvr")
    )
    return next(item.hash for item in hashes.declarations if item.name == "caller")


def _position(source: str, text: str, occurrence: int = 0) -> tuple[int, int]:
    """The 0-based line and column of one occurrence of a text.

    Parameters
    ----------
    source : str
        The document.
    text : str
        The text to find.
    occurrence : int
        Which occurrence, counted from 0.

    Returns
    -------
    tuple[int, int]
        The line and the column.
    """
    offset = -1
    for _ in range(occurrence + 1):
        offset = source.index(text, offset + 1)
    line = source.count("\n", 0, offset)
    return line, offset - (source.rfind("\n", 0, offset) + 1)


def test_renaming_a_local_through_a_pun_keeps_the_label() -> None:
    line, column = _position(SOURCE, "let group_idx")
    renamed = _rename(SOURCE, line, column + 6, "row_group")
    assert "    let row_group = 1\n" in renamed
    assert "program part(0.7) [group_idx = row_group, scale = scale]" in renamed
    assert "effect[group_idx]" in renamed
    assert _caller_hash(renamed) == _caller_hash(SOURCE)


def test_renaming_a_bound_value_leaves_the_label_alone() -> None:
    line, column = _position(SOURCE, "let scale")
    renamed = _rename(SOURCE, line, column + 6, "spread")
    assert "    let spread <- sample Normal(loc=1.0, scale=0.1)\n" in renamed
    assert "program part(0.7) [group_idx, scale = spread]" in renamed
    assert "effect[group_idx] * scale" in renamed
    assert _caller_hash(renamed) == _caller_hash(SOURCE)


def test_renaming_from_the_pun_renames_the_local() -> None:
    line, column = _position(SOURCE, "[group_idx,")
    renamed = _rename(SOURCE, line, column + 2, "row_group")
    assert "    let row_group = 1\n" in renamed
    assert "[group_idx = row_group, scale = scale]" in renamed
    assert _caller_hash(renamed) == _caller_hash(SOURCE)


def test_a_rename_blind_to_puns_would_rebind_the_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        server_module,
        "_binding_tokens",
        lambda source: server_module._BindingTokens(),
    )
    line, column = _position(SOURCE, "let group_idx")
    renamed = _rename(SOURCE, line, column + 6, "row_group")
    assert "program part(0.7) [row_group, scale = scale]" in renamed
    with pytest.raises(
        Exception, match="binds .row_group., which program .part. does not read"
    ):
        _caller_hash(renamed)
