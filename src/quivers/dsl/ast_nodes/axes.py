"""Source nodes for tensors indexed by finite types.

``Real[World]`` is a tensor whose axis ranges over the finite type ``World``
and ``Real[Fin 3]`` one whose axis ranges over the positions ``0`` to ``2``.
A tensor of a parenthesized element type is written ``(Pair[Int])[World]``.
``for w : World. e`` tabulates an expression over finite types, and
``logsumexp over w : World. e`` reduces over them.
"""

from __future__ import annotations

from typing import Literal


from quivers._values import SettledModel
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.qiec import (
    QiecIndexExpr,
    QiecTypeApplication,
    QiecTypeExpr,
    QiecTypeName,
)


class QiecFinType(QiecTypeExpr):
    """The positional index set ``Fin n``.

    Parameters
    ----------
    extent
        The number of positions, a natural-number index.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_fin_type"``.
    """

    extent: QiecIndexExpr
    line: int = 0
    col: int = 0
    kind: Literal["qiec_fin_type"] = "qiec_fin_type"


class QiecTensorType(QiecTypeExpr):
    """A tensor of a parenthesized element type, ``(E)[T1, ..., Tk]``.

    A tensor of a named element type is the application ``Real[World]``;
    this node is the same type when the element is compound.

    Parameters
    ----------
    element
        The element type.
    axes
        The finite types indexing its axes, as written.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_tensor_type"``.
    """

    element: QiecTypeExpr
    axes: tuple[QiecTypeExpr, ...]
    line: int = 0
    col: int = 0
    kind: Literal["qiec_tensor_type"] = "qiec_tensor_type"


class LetAxisBinder(SettledModel):
    """One ``name : T`` binder of a tabulation or a reduction.

    Parameters
    ----------
    name
        The name the body reads an element through.
    axis
        The finite type it ranges over.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    axis: QiecTypeExpr
    line: int = 0
    col: int = 0


class LetExprTabulation(LetExprNode):
    """The tensor ``for w : World, s : Subject. e``.

    Its entry at each element of the binders' types is the body there, so
    its type is the body's indexed by those types, in canonical axis
    order.

    Parameters
    ----------
    binders
        The binders, at least one.
    body
        The entry.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"let_expr_tabulation"``.
    """

    binders: tuple[LetAxisBinder, ...]
    body: LetExprNode
    line: int = 0
    col: int = 0
    kind: Literal["let_expr_tabulation"] = "let_expr_tabulation"


class LetExprReduction(LetExprNode):
    """The reduction ``logsumexp over w : World. e``.

    Parameters
    ----------
    operator
        The reduction: ``sum``, ``mean``, ``max``, ``min``, ``prod``, or
        ``logsumexp``.
    binders
        The binders it reduces over, at least one.
    body
        The term reduced.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"let_expr_reduction"``.
    """

    operator: str
    binders: tuple[LetAxisBinder, ...]
    body: LetExprNode
    line: int = 0
    col: int = 0
    kind: Literal["let_expr_reduction"] = "let_expr_reduction"


def fin_tensor(
    element: QiecTypeExpr, extents: tuple[QiecIndexExpr, ...]
) -> QiecTypeExpr:
    """The positional tensor type ``element[Fin e1, ..., Fin ek]``.

    Parameters
    ----------
    element : QiecTypeExpr
        The element type.
    extents : tuple[QiecIndexExpr, ...]
        One extent per axis, outermost first.

    Returns
    -------
    QiecTypeExpr
        The application ``E[Fin e1, ...]`` for a named element type, the
        tensor type ``(E)[Fin e1, ...]`` for any other.
    """
    axes = tuple(QiecFinType(extent=extent) for extent in extents)
    if isinstance(element, QiecTypeName):
        return QiecTypeApplication(
            constructor=element.name,
            static_arguments=axes,
            line=element.line,
            col=element.col,
        )
    return QiecTensorType(element=element, axes=axes)


__all__ = [
    "fin_tensor",
    "LetAxisBinder",
    "LetExprReduction",
    "LetExprTabulation",
    "QiecFinType",
    "QiecTensorType",
]
