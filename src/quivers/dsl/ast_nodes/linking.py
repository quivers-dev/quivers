"""Mixin-linking statements: ``hole``, ``link``, and ``share``.

A `HoleDecl` declares a module path of the package to be a hole with a
signature, which modules import like any module and which the package is
checked against without a filling. A `LinkDecl` fills a hole with a module.
A `ShareDecl` ties the sample sites and learnable parameters at one path to
those at another. Static interpretation of the module graph
([`quivers.dsl.modules`][quivers.dsl.modules]) consumes all three, so the
compiler never sees them.
"""

from __future__ import annotations

from typing import Literal

from quivers.dsl.ast_nodes._shared import Statement


class HoleDecl(Statement):
    """``hole P : S``.

    Attributes
    ----------
    path : str
        The dotted module path the hole occupies.
    signature : str
        The signature the hole is checked against, as written.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the statement.
    """

    path: str
    signature: str
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["hole_decl"] = "hole_decl"


class LinkDecl(Statement):
    """``link P = M``.

    Attributes
    ----------
    hole : str
        The dotted path of the hole filled.
    module : str
        The dotted path of the module that fills it.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the statement.
    """

    hole: str
    module: str
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["link_decl"] = "link_decl"


class ShareDecl(Statement):
    """``share x with y``.

    Attributes
    ----------
    site : str
        The path whose sites and parameters are tied, as resolved.
    target : str
        The path they are tied to, as resolved.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the statement.
    """

    site: str
    target: str
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["share_decl"] = "share_decl"


LINKING_STATEMENT_TYPES: tuple[type[Statement], ...] = (HoleDecl, LinkDecl, ShareDecl)
"""The linking statements, which the module system consumes."""


__all__ = [
    "HoleDecl",
    "LINKING_STATEMENT_TYPES",
    "LinkDecl",
    "ShareDecl",
]
