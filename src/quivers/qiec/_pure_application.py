"""Admit closed expressions that cannot allocate or observe trace addresses."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId, TypeId
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.terms import (
    Bind,
    Computation,
    ConstructorValue,
    LetValue,
    LiteralValue,
    PrimitiveApplication,
    Projection,
    Return,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    UNIT,
    TypeApplication,
    TypeConstructorRef,
)

_SCALARS = (BOOL, INT, REAL, UNIT)


type _RecordLayouts = Mapping[TypeConstructorRef, ConstructorDecl]


def _product_application(type_: TypeApplication) -> bool:
    """Recognize the builtin product rather than a nominal record.

    Parameters
    ----------
    type_
        The applied type to inspect.

    Returns
    -------
    bool
        Whether the exact builtin identifies this arity of product.
    """
    return type_.constructor.id == TypeId.derive(
        "builtin", "Product", len(type_.arguments)
    )


def _pure_type(type_: object, records: _RecordLayouts | None = None) -> bool:
    """Recognize ordinary scalars, finite products and proved nominal records.

    Parameters
    ----------
    type_ : object
        A candidate type or component of a type application.
    records : mapping or None
        The recognized exact monomorphic records in the local namespace.

    Returns
    -------
    bool
        Whether the type contains only admitted ordinary data.
    """
    if type_ in _SCALARS:
        return True
    if not isinstance(type_, TypeApplication):
        return False
    if _product_application(type_):
        return all(_pure_type(item, records) for item in type_.arguments)
    return records is not None and not type_.arguments and type_.constructor in records


def _record_layouts(
    families: Iterable[FamilyDecl],
    constructors: Mapping[ConstructorId, ConstructorDecl],
) -> dict[TypeConstructorRef, ConstructorDecl]:
    """Recognize closed singleton records over the original ordinary types.

    Parameters
    ----------
    families, constructors
        The registered nominal declarations in the current namespace.

    Returns
    -------
    mapping
        Each admitted exact type reference and its sole constructor.
    """
    records = {}
    for family in families:
        if (
            not family.closed
            or family.parameters
            or family.indices
            or len(family.constructors) != 1
        ):
            continue
        constructor = constructors.get(family.constructors[0])
        if (
            constructor is not None
            and constructor.family == family.id
            and not constructor.telescope
            and not constructor.result_indices
            and all(_pure_type(field.type) for field in constructor.fields)
        ):
            records[family.type_constructor] = constructor
    return records


def _address_inert(body: Computation, records: _RecordLayouts | None = None) -> bool:
    """Check the term shape independently of its ordinary effect row.

    Parameters
    ----------
    body : Computation
        The named definition's actual lexical body. Ordinary type checking
        separately verifies that all variables are in scope.
    records : mapping or None
        The recognized exact monomorphic records in the local namespace.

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
        elif isinstance(node, ConstructorValue):
            type_ = node.result_type
            if (
                records is None
                or not isinstance(type_, TypeApplication)
                or type_.arguments
                or node.static_arguments
            ):
                return False
            record = records.get(type_.constructor)
            if (
                record is None
                or node.constructor != record.id
                or len(node.fields) != len(record.fields)
            ):
                return False
            pending.extend(node.fields)
        elif isinstance(node, Var):
            if not _pure_type(node.local.type, records):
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
