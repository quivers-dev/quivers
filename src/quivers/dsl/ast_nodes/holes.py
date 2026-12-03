"""Source nodes for typed holes.

A value hole ``?name`` is a pure expression of the shared expression tree,
optionally carrying its goal type (``?name : T``); a type hole ``?A`` is a
QIEC type expression. A declaration hole ``?f(x : A) : B !{e}`` is read as
the computation declaration whose body returns the value hole ``?f``, so it
has no node of its own.
"""

from __future__ import annotations

from typing import Literal

from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.qiec import QiecTypeExpr


class LetExprHole(LetExprNode):
    """A value hole ``?name`` or ``?name : T``.

    Parameters
    ----------
    name
        The hole's name, without the ``?``.
    type_expr
        The goal type written after the hole, or None when the position the
        hole stands in supplies it.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"let_hole"``.
    """

    name: str
    type_expr: QiecTypeExpr | None = None
    line: int = 0
    col: int = 0
    kind: Literal["let_hole"] = "let_hole"


class QiecTypeHole(QiecTypeExpr):
    """A type hole ``?A``: an unknown type, distinct from every other type.

    Parameters
    ----------
    name
        The hole's name, without the ``?``.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_type_hole"``.
    """

    name: str
    line: int = 0
    col: int = 0
    kind: Literal["qiec_type_hole"] = "qiec_type_hole"


__all__ = ["LetExprHole", "QiecTypeHole"]
