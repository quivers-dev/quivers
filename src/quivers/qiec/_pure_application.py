"""Admit closed expressions that cannot allocate or observe trace addresses."""

from __future__ import annotations

from quivers.qiec.identifiers import TypeId
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.terms import (
    Bind,
    Computation,
    LetValue,
    LiteralValue,
    PrimitiveApplication,
    Projection,
    Return,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, INT, REAL, UNIT, TypeApplication

_SCALARS = (BOOL, INT, REAL, UNIT)


def _pure_type(type_: object) -> bool:
    """Recognize ordinary scalars and their finite products.

    Parameters
    ----------
    type_ : object
        A candidate type or component of a type application.

    Returns
    -------
    bool
        Whether the type contains only supported scalars and products.
    """
    if type_ in _SCALARS:
        return True
    return (
        isinstance(type_, TypeApplication)
        and type_.constructor.id
        == TypeId.derive("builtin", "Product", len(type_.arguments))
        and all(_pure_type(item) for item in type_.arguments)
    )


def _address_inert(body: Computation) -> bool:
    """Check the term shape independently of its ordinary effect row.

    Parameters
    ----------
    body : Computation
        The named definition's actual lexical body. Ordinary type checking
        separately verifies that all variables are in scope.

    Returns
    -------
    bool
        Whether every step belongs to the scalar binding and return fragment
        and every primitive has its ordinary closed scalar signature.
    """
    pending: list[Computation | Value] = [body]
    while pending:
        node = pending.pop()
        if isinstance(node, Bind):
            pending.extend((node.then, node.first))
        elif isinstance(node, Return):
            pending.append(node.value)
        elif isinstance(node, Var):
            if not _pure_type(node.local.type):
                return False
        elif isinstance(node, LiteralValue):
            if node.type not in _SCALARS:
                return False
        elif isinstance(node, TupleValue):
            pending.extend(node.items)
        elif isinstance(node, Projection):
            pending.append(node.value)
        elif isinstance(node, LetValue):
            pending.append(node.body)
            pending.extend(binding.value for binding in node.bindings)
        elif isinstance(node, PrimitiveApplication):
            signature = PRIMITIVES.get(node.name)
            if (
                signature is None
                or signature.id != node.primitive
                or node.result_type != signature.result
                or signature.result not in _SCALARS
                or any(parameter not in _SCALARS for parameter in signature.parameters)
            ):
                return False
            pending.extend(node.arguments)
        else:
            return False
    return True
