"""Tree walkers for tensor axes, tabulations, and reductions over finite types.

Importing the module registers its walkers with the type and expression
walkers of `quivers.dsl.parser.qiec` and `quivers.dsl.parser.expressions`.
"""

from __future__ import annotations

from quivers.dsl.ast_nodes.axes import (
    LetAxisBinder,
    LetExprReduction,
    LetExprTabulation,
    QiecFinType,
    QiecTensorType,
)
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.qiec import QiecTypeExpr
from quivers.dsl.parser._helpers import _field_text, _required_field
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.expressions import _QIEC_VALUE_WALKERS, _walk_let_arith
from quivers.dsl.parser.qiec import _QIEC_TYPE_WALKERS, _walk_index, _walk_type


def walk_fin_type(t: _Tree, vid: str) -> QiecTypeExpr:
    """Walk ``Fin n``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``qiec_fin_type`` vertex.

    Returns
    -------
    QiecTypeExpr
        The positional index set.
    """
    line, col = t.line_col(vid)
    return QiecFinType(
        extent=_walk_index(t, _required_field(t, vid, "extent")),
        line=line,
        col=col,
    )


def walk_tensor_type(t: _Tree, vid: str) -> QiecTypeExpr:
    """Walk ``(E)[T1, ..., Tk]``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``qiec_tensor_type`` vertex.

    Returns
    -------
    QiecTypeExpr
        The tensor type.

    Raises
    ------
    ParseError
        If it lists no axis.
    """
    line, col = t.line_col(vid)
    axes = tuple(_walk_type(t, child) for child in t.fields(vid, "axes"))
    if not axes:
        raise ParseError(f"a tensor type lists no axis at {vid}")
    return QiecTensorType(
        element=_walk_type(t, _required_field(t, vid, "element")),
        axes=axes,
        line=line,
        col=col,
    )


def _walk_binders(t: _Tree, vid: str) -> tuple[LetAxisBinder, ...]:
    """Walk the ``name : T`` binders of a tabulation or reduction.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The tabulation or reduction vertex.

    Returns
    -------
    tuple[LetAxisBinder, ...]
        Its binders, in order.

    Raises
    ------
    ParseError
        If it has none.
    """
    binders = tuple(
        LetAxisBinder(
            name=_field_text(t, child, "name"),
            axis=_walk_type(t, _required_field(t, child, "axis")),
            line=t.line_col(child)[0],
            col=t.line_col(child)[1],
        )
        for child in t.fields(vid, "binders")
    )
    if not binders:
        raise ParseError(f"a tabulation or reduction binds nothing at {vid}")
    return binders


def walk_tabulation(t: _Tree, vid: str) -> LetExprNode:
    """Walk ``for w : World. e``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``let_tabulation`` vertex.

    Returns
    -------
    LetExprNode
        The tabulation.
    """
    line, col = t.line_col(vid)
    return LetExprTabulation(
        binders=_walk_binders(t, vid),
        body=_walk_let_arith(t, _required_field(t, vid, "body")),
        line=line,
        col=col,
    )


def walk_reduction(t: _Tree, vid: str) -> LetExprNode:
    """Walk ``logsumexp over w : World. e``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``let_reduction`` vertex.

    Returns
    -------
    LetExprNode
        The reduction.
    """
    line, col = t.line_col(vid)
    return LetExprReduction(
        operator=_field_text(t, vid, "operator"),
        binders=_walk_binders(t, vid),
        body=_walk_let_arith(t, _required_field(t, vid, "body")),
        line=line,
        col=col,
    )


_QIEC_TYPE_WALKERS["qiec_fin_type"] = walk_fin_type
_QIEC_TYPE_WALKERS["qiec_tensor_type"] = walk_tensor_type
_QIEC_VALUE_WALKERS["let_tabulation"] = walk_tabulation
_QIEC_VALUE_WALKERS["let_reduction"] = walk_reduction


__all__ = [
    "walk_fin_type",
    "walk_reduction",
    "walk_tabulation",
    "walk_tensor_type",
]
