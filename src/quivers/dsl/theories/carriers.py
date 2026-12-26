"""Finite carriers of models: the values of finite QIEC types.

A model interprets a sort by a QIEC type whose values the checker can
list: ``Bool``, ``Unit``, and a closed data family without parameters or
indices whose constructors bind no static variables and whose fields are
of such types, with no constructor reaching the family again. Each value
is built as the reference machine holds it, so a model's operations run
on it unchanged, and is read into panproto's value records by its
constructors' source names.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product

import torch

from quivers._values import HeldValue
from quivers.gat import BoolValue, ConstructorValue, ListValue, Value
from quivers.gat.records import IntValue, MapValue, NullValue, StrValue
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.module import QiecModule
from quivers.qiec.types import BOOL, UNIT, TypeApplication, TypeExpr, render_static

type HostValue = bool | RuntimeConstructor | None
"""A value of a finite type as the reference machine holds it, ``None`` for
the unit value."""

type ResultValue = (
    torch.Tensor
    | bool
    | int
    | str
    | RuntimeConstructor
    | tuple[ResultValue, ...]
    | None
)
"""A value the reference machine returns from a model's operation."""


def _result_value(value: HeldValue) -> ResultValue:
    """Narrow a value the machine holds to the forms a model reads.

    Parameters
    ----------
    value : HeldValue
        A run's result, or a field of a data value.

    Returns
    -------
    ResultValue
        The value itself.

    Raises
    ------
    CarrierError
        If it is none of a tensor, a boolean, an integer, a string, the
        unit value, a data value, or a tuple of these.
    """
    if value is None or isinstance(
        value, torch.Tensor | bool | int | str | RuntimeConstructor
    ):
        return value
    if isinstance(value, tuple):
        return tuple(_result_value(item) for item in value)
    raise CarrierError(f"a model value is not finite data: {value!r}")


class CarrierError(ValueError):
    """A type whose values the checker cannot list, with the reason."""


def named_type(name: str, module: QiecModule) -> TypeExpr:
    """The QIEC type a model's sort interpretation names.

    Parameters
    ----------
    name : str
        ``Bool``, ``Unit``, or a data family's name.
    module : QiecModule
        The checked module.

    Returns
    -------
    TypeExpr
        The type.

    Raises
    ------
    CarrierError
        If the name is neither a builtin finite type nor a family of the
        module, or the family takes parameters or indices.
    """
    if name == "Bool":
        return BOOL
    if name == "Unit":
        return UNIT
    for family in module.families:
        if family.name == name:
            if family.parameters or family.indices:
                raise CarrierError(
                    f"family {name!r} takes parameters or indices; a carrier is a "
                    "closed type"
                )
            return TypeApplication(constructor=family.type_constructor, arguments=())
    raise CarrierError(f"{name!r} is not Bool, Unit, or a data family of the module")


def _family(type_: TypeApplication, module: QiecModule) -> FamilyDecl | None:
    """The family a type applies.

    Parameters
    ----------
    type_ : TypeApplication
        The type.
    module : QiecModule
        The checked module.

    Returns
    -------
    FamilyDecl or None
        The family, or ``None`` when the type is not a family's.
    """
    for family in module.families:
        if family.type_constructor == type_.constructor:
            return family
    return None


def finite_values(
    type_: TypeExpr, module: QiecModule, enclosing: tuple[TypeExpr, ...] = ()
) -> tuple[HostValue, ...]:
    """Every value of a finite type, constructors in declaration order.

    Parameters
    ----------
    type_ : TypeExpr
        The type.
    module : QiecModule
        The checked module declaring its families.
    enclosing : tuple of TypeExpr
        The families whose values are being built around this one.

    Returns
    -------
    tuple of HostValue
        The values.

    Raises
    ------
    CarrierError
        If the type is not finite: an opaque or indexed family, a
        constructor with static binders, a recursive family, or a type
        with infinitely many values.
    """
    if type_ == BOOL:
        return (False, True)
    if type_ == UNIT:
        return (None,)
    if isinstance(type_, TypeApplication):
        family = _family(type_, module)
        if family is not None:
            return _family_values(family, type_, module, enclosing)
    raise CarrierError(
        f"the type {render_static(type_)} does not have finitely many values"
    )


def _family_values(
    family: FamilyDecl,
    type_: TypeApplication,
    module: QiecModule,
    enclosing: tuple[TypeExpr, ...],
) -> tuple[HostValue, ...]:
    """Every value of a closed, finite data family.

    Parameters
    ----------
    family : FamilyDecl
        The family.
    type_ : TypeApplication
        Its type.
    module : QiecModule
        The checked module.
    enclosing : tuple of TypeExpr
        The families whose values are being built around this one.

    Returns
    -------
    tuple of HostValue
        The values.

    Raises
    ------
    CarrierError
        If the family is opaque, indexed, recursive, or has a constructor
        with static binders or a field of an infinite type.
    """
    if not family.closed:
        raise CarrierError(
            f"family {family.name!r} is opaque, so its values are unknown"
        )
    if family.parameters or family.indices:
        raise CarrierError(f"family {family.name!r} takes parameters or indices")
    if type_ in enclosing:
        raise CarrierError(f"family {family.name!r} is recursive, so it is infinite")
    constructors: Mapping[ConstructorId, ConstructorDecl] = {
        c.id: c for c in module.constructors
    }
    values: list[HostValue] = []
    for identity in family.constructors:
        constructor = constructors[identity]
        if constructor.telescope:
            raise CarrierError(
                f"constructor {constructor.name!r} binds static variables of its own"
            )
        fields = [
            finite_values(field.type, module, (*enclosing, type_))
            for field in constructor.fields
        ]
        for combination in product(*fields):
            values.append(
                RuntimeConstructor(
                    constructor=constructor.id,
                    static_arguments=(),
                    fields=tuple(combination),
                    result_type=type_,
                )
            )
    return tuple(values)


def value_record(value: ResultValue, module: QiecModule) -> Value:
    """A machine value as panproto's value record.

    Parameters
    ----------
    value : ResultValue
        A value of a finite type, or a result of an operation.
    module : QiecModule
        The checked module, for constructor names.

    Returns
    -------
    Value
        A constructor value tagged by the constructor's source name, a
        boolean (a truth tensor included), an integer, a string, or a list
        for a tuple, empty for the unit value.

    Raises
    ------
    CarrierError
        If the value is of none of these forms.
    """
    if isinstance(value, torch.Tensor):
        if value.dim() != 0:
            raise CarrierError(
                f"a tensor of shape {tuple(value.shape)} is not finite data"
            )
        if value.dtype == torch.bool:
            return BoolValue(value=bool(value.item()))
        if value.dtype.is_floating_point or value.dtype.is_complex:
            raise CarrierError(f"the real number {value.item()} is not finite data")
        return IntValue(value=int(value.item()))
    if value is None:
        return ListValue(items=())
    if isinstance(value, bool):
        return BoolValue(value=value)
    if isinstance(value, int):
        return IntValue(value=value)
    if isinstance(value, str):
        return StrValue(value=value)
    if isinstance(value, tuple):
        return ListValue(items=tuple(value_record(item, module) for item in value))
    if isinstance(value, RuntimeConstructor):
        names = {c.id: c.name for c in module.constructors}
        return ConstructorValue(
            tag=names[value.constructor],
            args=tuple(
                value_record(_result_value(field), module) for field in value.fields
            ),
        )
    raise CarrierError(f"a model value is not finite data: {value!r}")


def render_value(value: Value) -> str:
    """Render a value record as QVR writes it.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    str
        ``true``/``false``, a number, a string, a constructor applied to
        its fields, a tuple, ``unit``, a map ``{k = v}`` (an element of a
        right Kan extension), or ``null``.

    Raises
    ------
    CarrierError
        If the record is not a value variant.
    """
    if isinstance(value, BoolValue):
        return "true" if value.value else "false"
    if isinstance(value, IntValue):
        return str(value.value)
    if isinstance(value, StrValue):
        return repr(value.value)
    if isinstance(value, ListValue):
        if not value.items:
            return "unit"
        return "(" + ", ".join(render_value(v) for v in value.items) + ")"
    if isinstance(value, ConstructorValue):
        if not value.args:
            return value.tag
        return f"{value.tag}(" + ", ".join(render_value(v) for v in value.args) + ")"
    if isinstance(value, MapValue):
        entries = ", ".join(f"{e.key} = {render_value(e.value)}" for e in value.entries)
        return "{" + entries + "}"
    if isinstance(value, NullValue):
        return "null"
    raise CarrierError(f"not a model value: {value!r}")


__all__ = [
    "CarrierError",
    "HostValue",
    "ResultValue",
    "finite_values",
    "named_type",
    "render_value",
    "value_record",
]
