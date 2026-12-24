"""The objects a flat program declares for the types its object positions name.

A program's domain, codomain and step indices name objects. A type alias
named there (``family Pair : Type = Real[Fin 2]`` in ``Pair -> Pair``)
denotes the object whose elements are the type's values, so the flat
program declares that object under the alias's name, before the first
statement that names it. Every later reader then finds a declared object. A
name that declares a type itself, such as a record or a family, needs no
object of its own: each compiler reads it as the object of its values.
"""

from __future__ import annotations

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    ContinuousConstructor,
    DiscreteConstructor,
    ObjectExpr,
    ObjectOfType,
    QiecIndexLiteral,
    QiecTypeApplication,
    QiecTypeExpr,
    TypeFromExpr,
    TypeInitializer,
    TypeOfValues,
)
from quivers.dsl.ast_nodes.axes import QiecFinType
from quivers.dsl.spaces import SPACES


def type_initializer(type_expr: QiecTypeExpr) -> TypeInitializer:
    """What an object of a type's values is declared by.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        The type.

    Returns
    -------
    TypeInitializer
        ``FinSet n`` for ``Fin n``; the coordinate space ``Real n`` or
        ``Complex n`` for a vector ``Real[Fin n]`` or ``Complex[Fin n]``;
        and the type itself for any other type.
    """
    size = _literal_extent(type_expr)
    if size is not None:
        return TypeFromExpr(
            expr=DiscreteConstructor(constructor="FinSet", args=(size,))
        )
    if (
        isinstance(type_expr, QiecTypeApplication)
        and len(type_expr.static_arguments) == 1
        and not type_expr.indices
    ):
        spec = SPACES.get(type_expr.constructor)
        width = _literal_extent(type_expr.static_arguments[0])
        if (
            spec is not None
            and spec.coordinates == type_expr.constructor
            and width is not None
        ):
            return TypeFromExpr(
                expr=ContinuousConstructor(
                    constructor=type_expr.constructor, args=(width,)
                )
            )
    return TypeOfValues(type_expr=type_expr)


def type_object(expr: ObjectOfType) -> ObjectExpr | QiecTypeExpr:
    """The object a type names where an object stands.

    Parameters
    ----------
    expr : ObjectOfType
        The type, its aliases expanded.

    Returns
    -------
    ObjectExpr or QiecTypeExpr
        The finite set or coordinate space an object expression writes
        (`type_initializer`), or the type for any other type.
    """
    init = type_initializer(expr.type_expr)
    return init.expr if isinstance(init, TypeFromExpr) else expr.type_expr


def _literal_extent(argument: dx.Model) -> str | None:
    """The size of a positional type ``Fin n`` of a written size.

    Parameters
    ----------
    argument : didactic.api.Model
        A type or static argument.

    Returns
    -------
    str or None
        The size as an object declaration writes it, or None for any other
        type or an extent that is no literal.
    """
    if not isinstance(argument, QiecFinType) or not isinstance(
        argument.extent, QiecIndexLiteral
    ):
        return None
    return str(argument.extent.value)


__all__ = ["type_initializer", "type_object"]
