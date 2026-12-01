"""Walkers for the mixin-linking statements ``hole``, ``link``, and ``share``.

Module paths are read as written, since resolution never renames a module
position. The two paths of a ``share`` are references, so they are read
through the tree's name view and arrive resolved to flat-program names with
their trailing member segments.
"""

from __future__ import annotations

from collections.abc import Callable

from quivers.dsl.ast_nodes import HoleDecl, LinkDecl, ShareDecl, Statement
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.testing import _docs


def _raw(tree: _Tree, vid: str) -> str:
    consts = tree.consts(vid)
    return tree.source[int(consts["start-byte"]) : int(consts["end-byte"])].decode(
        "utf-8"
    )


def _required(tree: _Tree, vid: str, field: str) -> str:
    child = tree.field(vid, field)
    if child is None:
        line, col = tree.line_col(vid)
        raise ParseError(
            f"line {line}, col {col}: {tree.kind(vid)} without its {field}"
        )
    return child


def walk_hole(tree: _Tree, vid: str) -> HoleDecl:
    """Walk a ``hole P : S`` statement.

    Parameters
    ----------
    tree : _Tree
        The parse tree.
    vid : str
        The ``hole_decl`` vertex.

    Returns
    -------
    HoleDecl
        The statement.

    Raises
    ------
    ParseError
        If the statement lacks its path or signature.
    """
    line, col = tree.line_col(vid)
    return HoleDecl(
        path=_raw(tree, _required(tree, vid, "path")),
        signature=tree.text(_required(tree, vid, "signature")),
        docs=_docs(tree, vid),
        line=line,
        col=col,
    )


def walk_link(tree: _Tree, vid: str) -> LinkDecl:
    """Walk a ``link P = M`` statement.

    Parameters
    ----------
    tree : _Tree
        The parse tree.
    vid : str
        The ``link_decl`` vertex.

    Returns
    -------
    LinkDecl
        The statement.

    Raises
    ------
    ParseError
        If the statement lacks its hole or module.
    """
    line, col = tree.line_col(vid)
    return LinkDecl(
        hole=_raw(tree, _required(tree, vid, "hole")),
        module=_raw(tree, _required(tree, vid, "module")),
        docs=_docs(tree, vid),
        line=line,
        col=col,
    )


def walk_share(tree: _Tree, vid: str) -> ShareDecl:
    """Walk a ``share x with y`` statement.

    Parameters
    ----------
    tree : _Tree
        The parse tree.
    vid : str
        The ``share_decl`` vertex.

    Returns
    -------
    ShareDecl
        The statement, its two paths resolved through the name view.

    Raises
    ------
    ParseError
        If the statement lacks either path.
    """
    line, col = tree.line_col(vid)
    return ShareDecl(
        site=tree.text(_required(tree, vid, "site")),
        target=tree.text(_required(tree, vid, "target")),
        docs=_docs(tree, vid),
        line=line,
        col=col,
    )


LINKING_WALKERS: dict[str, Callable[[_Tree, str], Statement]] = {
    "hole_decl": walk_hole,
    "link_decl": walk_link,
    "share_decl": walk_share,
}
"""The walker of each linking statement kind."""

PREAMBLE_KINDS: frozenset[str] = frozenset({"hole_decl", "link_decl"})
"""Linking statements that may stand among a module's imports: they do not
end the imports, and may also follow declarations."""


__all__ = [
    "LINKING_WALKERS",
    "PREAMBLE_KINDS",
    "walk_hole",
    "walk_link",
    "walk_share",
]
