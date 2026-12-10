"""Walkers for the ``import`` and ``open`` statements.

Both name a module by the path the source writes and list the names they
bring into scope or hide. The walkers read those tokens as written, since
name resolution happens after parsing and never renames them.
"""

from __future__ import annotations

from quivers.dsl.ast_nodes import ImportDecl, OpenDecl
from quivers.dsl.parser._registry import ParseError, _Tree


def walk_import(tree: _Tree, vid: str, *, reexport: bool) -> ImportDecl:
    """Walk an ``import`` statement.

    Parameters
    ----------
    tree : _Tree
        The parse tree holding the statement.
    vid : str
        The vertex of the ``import`` statement.
    reexport : bool
        Whether the statement is an ``export import``, which makes the
        imported names part of this module's own interface.

    Returns
    -------
    ImportDecl
        The module path, optional alias, listed and hidden names, and
        attached doc comments, as the source writes them.

    Raises
    ------
    ParseError
        If the statement has no module path.
    """
    path_vid = tree.field(vid, "path")
    if path_vid is None:
        raise ParseError(f"import without a module path at {vid}")
    alias_vid = tree.field(vid, "alias")
    items_vid = tree.field(vid, "items")
    hidden_vid = tree.field(vid, "hidden")
    line, col = tree.line_col(vid)
    return ImportDecl(
        path=_raw_text(tree, path_vid),
        alias=_raw_text(tree, alias_vid) if alias_vid is not None else None,
        items=_list_names(tree, items_vid) if items_vid is not None else None,
        hidden=_list_names(tree, hidden_vid) if hidden_vid is not None else (),
        reexport=reexport,
        docs=_docs(tree, vid),
        line=line,
        col=col,
    )


def walk_open(tree: _Tree, vid: str) -> OpenDecl:
    """Walk an ``open`` statement.

    Parameters
    ----------
    tree : _Tree
        The parse tree holding the statement.
    vid : str
        The vertex of the ``open`` statement.

    Returns
    -------
    OpenDecl
        The opened module and its listed and hidden names, as the source
        writes them.

    Raises
    ------
    ParseError
        If the statement names no module.
    """
    module_vid = tree.field(vid, "module")
    if module_vid is None:
        raise ParseError(f"open without a module at {vid}")
    items_vid = tree.field(vid, "items")
    hidden_vid = tree.field(vid, "hidden")
    line, col = tree.line_col(vid)
    return OpenDecl(
        module=_raw_text(tree, module_vid),
        items=_list_names(tree, items_vid) if items_vid is not None else None,
        hidden=_list_names(tree, hidden_vid) if hidden_vid is not None else (),
        line=line,
        col=col,
    )


def _raw_text(tree: _Tree, vid: str) -> str:
    """A module-statement token as written; resolution never renames it."""
    consts = tree.consts(vid)
    return tree.source[int(consts["start-byte"]) : int(consts["end-byte"])].decode(
        "utf-8"
    )


def _list_names(tree: _Tree, vid: str) -> tuple[str, ...]:
    return tuple(_raw_text(tree, name) for name in tree.fields(vid, "names"))


def _docs(tree: _Tree, vid: str) -> tuple[str, ...]:
    group = tree.field(vid, "docs")
    if group is None:
        return ()
    lines: list[str] = []
    for line_vid in tree.positional(group):
        if tree.kind(line_vid) != "doc_comment":
            continue
        text = tree.text(line_vid)
        body = text[2:] if text.startswith("#!") else text
        lines.append((body[1:] if body.startswith(" ") else body).rstrip())
    return tuple(lines)


__all__ = ["walk_import", "walk_open"]
