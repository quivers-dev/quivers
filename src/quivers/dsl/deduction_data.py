"""Describe the first-order data types a deduction's items hold.

An item constructor's slot holds a chart position (``Int``), an item
(``Item``), or a value of a declared data type, such as a logic's
``Formula`` or a functor parameter's ``F.Formula``. A data slot's type
must be *first-order data*: a closed application of a declared family
without indices, whose constructors bind nothing locally, return the family
at its own parameters, and have fields that are ``Int`` or first-order data
again. Such a value is a finite tree of constructors and integers, so
equality, hashing and rendering are determined by the description, and a
rule can match it by its constructors as it matches an item.

`describe_data` resolves every data slot of a deduction once, on the flat
program, and records the description closed under field types on the
deduction (`DeductionDecl.data`). Every engine reads that description: the
rule presentation adds the constructors to its closed term sort, the
checked elaboration types the item family's fields and derives equality
from it, and the witness bridge reads and writes values by it.

Every other type is refused, with the property it lacks: ``Real`` (its
equality is not reflexive), ``String`` (it has no constructor description,
so no rule presentation holds it as a term), ``Bool`` (a value, not a
constructor; a two-constructor family states the same data), and function,
tensor, record, variant, and indexed types.
"""

from __future__ import annotations

from collections.abc import Mapping

from quivers.dsl.ast_nodes import (
    DataSlot,
    DeductionDataConstructor,
    DeductionDataType,
    DeductionDecl,
    DeductionItemConstructor,
    QiecFamilyDecl,
    QiecTypeApplication,
    QiecTypeBinder,
    QiecTypeExpr,
    QiecTypeName,
    Statement,
)

#: The key of the ``Int`` field type.
INT_KEY = "Int"

#: The separator between a data type's key and a constructor's name in the
#: label of the constructor's term, which no identifier contains.
LABEL_SEPARATOR = "::"


class DataTypeError(ValueError):
    """A data slot whose type is not first-order data.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int
        Where.
    col : int
        Where.
    """

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.line = line
        self.col = col


def data_label(key: str, constructor: str) -> str:
    """Name a data constructor's term in a deduction's term sort.

    Parameters
    ----------
    key : str
        The data type's key.
    constructor : str
        The constructor's name.

    Returns
    -------
    str
        ``<key>::<constructor>``; the separator occurs in no identifier, so a
        label never names an atom or an item constructor.
    """
    return f"{key}{LABEL_SEPARATOR}{constructor}"


type _Where = tuple[int, int]
"""The source line and column a diagnostic blames."""


def type_key(type_expr: QiecTypeExpr, where: _Where) -> str:
    """Write a slot's type canonically.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        A type name or a type application.
    where : tuple[int, int]
        The declaration that writes the type, which a refusal blames.

    Returns
    -------
    str
        ``Name`` or ``Name[Arg, ...]`` with each argument written the same way.

    Raises
    ------
    DataTypeError
        If the type is neither a name nor an application of types.
    """
    if isinstance(type_expr, QiecTypeName):
        return type_expr.name
    if isinstance(type_expr, QiecTypeApplication) and not type_expr.indices:
        arguments: list[str] = []
        for argument in type_expr.static_arguments:
            if not isinstance(argument, QiecTypeExpr):
                raise DataTypeError(
                    f"{type_expr.constructor!r} is applied to an index, and a "
                    "deduction's data slot holds a type of values without indices",
                    *where,
                )
            arguments.append(type_key(argument, where))
        return f"{type_expr.constructor}[{', '.join(arguments)}]"
    raise DataTypeError(
        f"a deduction's data slot holds a declared family, not a "
        f"{type(type_expr).__name__}",
        *where,
    )


_REFUSED_PRIMITIVES: Mapping[str, str] = {
    "Real": "its equality is not reflexive (NaN differs from itself)",
    "String": (
        "it has no constructor description, so the checked rule presentation "
        "cannot hold it as a term"
    ),
    "Bool": (
        "it is a primitive value, not a constructor; declare a family with two "
        "constructors for the same data"
    ),
    "Nat": "it is an index sort; use Int",
}


class _Describer:
    """Resolve data types against one flat program's family declarations.

    Parameters
    ----------
    families : Mapping[str, QiecFamilyDecl]
        The program's families by name.
    """

    def __init__(self, families: Mapping[str, QiecFamilyDecl]) -> None:
        self.families = families
        self.described: dict[str, DeductionDataType] = {}

    def field_key(self, type_expr: QiecTypeExpr, culprit: str, where: _Where) -> str:
        """Resolve one field or slot type to its key, describing it if data.

        Parameters
        ----------
        type_expr : QiecTypeExpr
            The type.
        culprit : str
            The slot or field the type belongs to, for diagnostics.
        where : tuple[int, int]
            The declaration that writes the type, which a refusal blames.

        Returns
        -------
        str
            ``"Int"``, or the key of a described data type.

        Raises
        ------
        DataTypeError
            If the type is not first-order data.
        """
        if isinstance(type_expr, QiecTypeName) and type_expr.name == INT_KEY:
            return INT_KEY
        if (
            isinstance(type_expr, QiecTypeName)
            and type_expr.name in _REFUSED_PRIMITIVES
        ):
            raise DataTypeError(
                f"{culprit} has type {type_expr.name}, which a deduction's item "
                f"cannot hold: {_REFUSED_PRIMITIVES[type_expr.name]}",
                *where,
            )
        key = type_key(type_expr, where)
        if key not in self.described:
            self.describe(type_expr, key, culprit, where)
        return key

    def describe(
        self, type_expr: QiecTypeExpr, key: str, culprit: str, where: _Where
    ) -> None:
        """Describe a data type and, recursively, its field types.

        Parameters
        ----------
        type_expr : QiecTypeExpr
            The type.
        key : str
            Its key.
        culprit : str
            The slot or field the type belongs to, for diagnostics.
        where : tuple[int, int]
            The declaration that writes the type, which a refusal blames.

        Raises
        ------
        DataTypeError
            If the type, or a field type reached from it, is not first-order
            data.
        """
        name = (
            type_expr.name
            if isinstance(type_expr, QiecTypeName)
            else type_expr.constructor
            if isinstance(type_expr, QiecTypeApplication)
            else ""
        )
        arguments = (
            type_expr.static_arguments
            if isinstance(type_expr, QiecTypeApplication)
            else ()
        )
        family = self.families.get(name)
        if family is None:
            raise DataTypeError(
                f"{culprit} has type {key}, which is not a declared family; a "
                "deduction's item holds Int, Item, or first-order data",
                *where,
            )
        if family.indices:
            raise DataTypeError(
                f"{culprit} has type {key}, an indexed family, whose values are not "
                "first-order data of one type",
                *where,
            )
        if len(family.parameters) != len(arguments) or not all(
            isinstance(binder, QiecTypeBinder) for binder in family.parameters
        ):
            raise DataTypeError(
                f"{culprit} has type {key}, but {family.name!r} takes "
                f"{len(family.parameters)} type parameters",
                *where,
            )
        substitution = {
            binder.name: argument
            for binder, argument in zip(family.parameters, arguments, strict=True)
            if isinstance(binder, QiecTypeBinder) and isinstance(argument, QiecTypeExpr)
        }
        # Recorded before the fields are read, so a recursive field finds it.
        self.described[key] = DeductionDataType(key=key, type=type_expr)
        constructors: list[DeductionDataConstructor] = []
        for constructor in family.constructors:
            owner = f"constructor {constructor.name!r} of {key}"
            if constructor.binders:
                raise DataTypeError(
                    f"{culprit} has type {key}, whose {owner} binds static "
                    "variables of its own, so its values are not first-order data",
                    constructor.line,
                    constructor.col,
                )
            if _substituted(constructor.result, {}) != _substituted(
                _applied(family), {}
            ):
                raise DataTypeError(
                    f"{culprit} has type {key}, whose {owner} refines the family's "
                    "result type, so its values are not first-order data of one type",
                    constructor.line,
                    constructor.col,
                )
            constructors.append(
                DeductionDataConstructor(
                    name=constructor.name,
                    fields=tuple(
                        self.field_key(
                            _substituted(field, substitution),
                            f"field {position} of {owner}",
                            (constructor.line, constructor.col),
                        )
                        for position, field in enumerate(constructor.arguments, 1)
                    ),
                )
            )
        self.described[key] = DeductionDataType(
            key=key, type=type_expr, constructors=tuple(constructors)
        )


def _applied(family: QiecFamilyDecl) -> QiecTypeExpr:
    """The family applied to its own parameters.

    Parameters
    ----------
    family : QiecFamilyDecl
        The family.

    Returns
    -------
    QiecTypeExpr
        ``F`` or ``F[a, b]``.
    """
    if not family.parameters:
        return QiecTypeName(name=family.name)
    return QiecTypeApplication(
        constructor=family.name,
        static_arguments=tuple(
            QiecTypeName(name=binder.name)
            for binder in family.parameters
            if isinstance(binder, QiecTypeBinder)
        ),
    )


def _substituted(
    type_expr: QiecTypeExpr, substitution: Mapping[str, QiecTypeExpr]
) -> QiecTypeExpr:
    """Replace type parameters by arguments and drop source positions.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        A field type.
    substitution : Mapping[str, QiecTypeExpr]
        The family's parameters' arguments.

    Returns
    -------
    QiecTypeExpr
        The type at the arguments, without positions, so two equal types
        compare equal.
    """
    if isinstance(type_expr, QiecTypeName):
        found = substitution.get(type_expr.name)
        return QiecTypeName(name=type_expr.name) if found is None else found
    if isinstance(type_expr, QiecTypeApplication):
        return QiecTypeApplication(
            constructor=type_expr.constructor,
            static_arguments=tuple(
                _substituted(argument, substitution)
                if isinstance(argument, QiecTypeExpr)
                else argument
                for argument in type_expr.static_arguments
            ),
            indices=type_expr.indices,
        )
    return type_expr


def slot_key(slot: QiecTypeExpr, where: _Where) -> str:
    """The key a data slot's type is described under.

    Parameters
    ----------
    slot : QiecTypeExpr
        A data slot's type.
    where : tuple[int, int]
        The item constructor that declares the slot.

    Returns
    -------
    str
        Its canonical key.
    """
    return type_key(_substituted(slot, {}), where)


def describe_data(
    statements: tuple[Statement, ...], deduction: DeductionDecl
) -> DeductionDecl:
    """Record the data types a deduction's item slots hold.

    Parameters
    ----------
    statements : tuple[Statement, ...]
        The flat program's statements, which declare the families.
    deduction : DeductionDecl
        A deduction, composed.

    Returns
    -------
    DeductionDecl
        The deduction with ``data`` describing every data type its slots
        reach, in the order a depth-first walk from the slots reaches them;
        the deduction itself when no slot holds data.

    Raises
    ------
    DataTypeError
        If a data slot's type, or a field type reached from it, is not
        first-order data.
    """
    data_slots = [
        (constructor, position, slot.type)
        for constructor in deduction.item_constructors
        for position, slot in enumerate(constructor.slots, 1)
        if isinstance(slot, DataSlot)
    ]
    if not data_slots:
        return deduction
    describer = _Describer(
        {
            statement.name: statement
            for statement in statements
            if isinstance(statement, QiecFamilyDecl)
        }
    )
    for constructor, position, slot in data_slots:
        describer.field_key(
            _substituted(slot, {}),
            f"slot {position} of item constructor {constructor.name!r}",
            (constructor.line, constructor.col),
        )
    return deduction.with_(data=tuple(describer.described.values()))


def slot_data_keys(constructor: DeductionItemConstructor) -> tuple[str | None, ...]:
    """The data type key of each slot of an item constructor.

    Parameters
    ----------
    constructor : DeductionItemConstructor
        A declared item constructor.

    Returns
    -------
    tuple[str | None, ...]
        The key of each data slot's type, and ``None`` for ``Int`` and
        ``Item`` slots.
    """
    return tuple(
        slot_key(slot.type, (constructor.line, constructor.col))
        if isinstance(slot, DataSlot)
        else None
        for slot in constructor.slots
    )


__all__ = [
    "INT_KEY",
    "LABEL_SEPARATOR",
    "DataTypeError",
    "data_label",
    "describe_data",
    "slot_data_keys",
    "slot_key",
    "type_key",
]
