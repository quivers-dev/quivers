"""Module-system statements: ``import`` and ``open``.

A ``.qvr`` file is a module. An `ImportDecl` makes another module's public
names reachable; an `OpenDecl` brings an imported module's names into
unqualified scope. Static interpretation of the module graph
([`quivers.dsl.modules`][quivers.dsl.modules]) consumes both and removes
them from the flat program the compiler sees.
"""

from __future__ import annotations

from typing import Literal

from quivers.dsl.ast_nodes._shared import Statement
from quivers.dsl.ast_nodes.linking import HoleDecl, LinkDecl


class ImportDecl(Statement):
    """``import a.b [as L] [(x, y) | hiding (z)]``.

    Attributes
    ----------
    path : str
        The dotted module path.
    alias : str | None
        The name the module is reachable under, when ``as`` gives one.
    items : tuple[str, ...] | None
        The selected names, or ``None`` when every public name is imported.
    hidden : tuple[str, ...]
        The names ``hiding`` excludes.
    reexport : bool
        Whether ``export import`` re-exports what the import brings in.
    docs : tuple[str, ...]
        Doc-comment lines.
    line, col : int
        The location of the ``import`` statement.
    """

    path: str
    alias: str | None = None
    items: tuple[str, ...] | None = None
    hidden: tuple[str, ...] = ()
    reexport: bool = False
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["import_decl"] = "import_decl"


class OpenDecl(Statement):
    """``open L [(x, y) | hiding (z)]``.

    Attributes
    ----------
    module : str
        The opened module's alias or path.
    items : tuple[str, ...] | None
        The selected names, or ``None`` when every imported name opens.
    hidden : tuple[str, ...]
        The names ``hiding`` excludes.
    line, col : int
        The location of the ``open`` statement.
    """

    module: str
    items: tuple[str, ...] | None = None
    hidden: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["open_decl"] = "open_decl"


MODULE_STATEMENT_TYPES: tuple[type[Statement], ...] = (
    ImportDecl,
    OpenDecl,
    HoleDecl,
    LinkDecl,
)
"""The statements that belong to the module system rather than the program.

A ``share`` stays in the program: elaboration reads it to tie sites and
parameters."""


__all__ = [
    "ImportDecl",
    "MODULE_STATEMENT_TYPES",
    "OpenDecl",
]
