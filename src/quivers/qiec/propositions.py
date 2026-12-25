"""The sets a distribution family's parameters and samples lie in, as propositions.

A set is stated once, as a Boolean term of the core about a value, and every
reader evaluates that statement: the checker at a literal, the reference
machine and the compiled runtime at the numbers a program computes. A
proposition names the value it is about and the parameters it mentions, so
the support of a family whose endpoints are its own parameters is stated in
the same form as a set that depends on nothing.

`NAMED_SUPPORTS` states the sets that recur, each for one entry of a value:
a tensor lies in one exactly when each of its entries does. Every one of
them leaves out NaN, which no order relation holds of. ``real``,
``positive`` and ``nonnegative`` leave out both infinities, as sets of real
numbers; the ``extended_`` sets include the infinite endpoint their order
reaches.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.primitives import primitive
from quivers.qiec.terms import (
    LiteralData,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, COMPLEX, INT, REAL, TypeApplication

_ORIGIN = SourceOrigin(
    module="registry", structural_path=(), role="support", source_protocol="registry"
)
"""The origin of a registry term, which no source position states."""


class SupportProposition(ValueModel):
    """Membership of a value in a set, as a term of the core.

    Parameters
    ----------
    value : Local
        The variable standing for the value whose membership is stated.
    parameters : tuple[Local, ...]
        The variables standing for the family's parameters the set depends
        on, each named as the parameter is; empty for a set that depends on
        none.
    holds : Value
        A Boolean term over those variables, true exactly when the value is
        a member.
    """

    value: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: tuple[Local, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    holds: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def apply(name: str, *arguments: Value) -> PrimitiveApplication:
    """Apply a primitive of the core, for a registry term.

    Parameters
    ----------
    name : str
        The primitive.
    *arguments : Value
        Its arguments.

    Returns
    -------
    PrimitiveApplication
        The application.

    Raises
    ------
    KeyError
        If no primitive has the name.
    ValueError
        If the primitive takes another number of arguments.
    """
    signature = primitive(name)
    if len(signature.parameters) != len(arguments):
        raise ValueError(
            f"{name} takes {len(signature.parameters)} arguments, not {len(arguments)}"
        )
    return PrimitiveApplication(
        primitive=signature.id,
        name=name,
        arguments=arguments,
        result_type=signature.result,
        origin=_ORIGIN,
    )


def number(value: LiteralData) -> LiteralValue:
    """A literal of a registry term.

    Parameters
    ----------
    value : LiteralData
        An integer, a Boolean or a float.

    Returns
    -------
    LiteralValue
        The literal, at the type its Python value has.
    """
    type_ = BOOL if isinstance(value, bool) else INT if isinstance(value, int) else REAL
    return LiteralValue(value=value, type=type_)


def every(*conditions: Value) -> Value:
    """The conjunction of conditions.

    Parameters
    ----------
    *conditions : Value
        One or more Boolean terms.

    Returns
    -------
    Value
        Their conjunction, associated to the right.
    """
    first, *rest = conditions
    return apply("and", first, every(*rest)) if rest else first


INFINITY: Value = apply("neg_real", apply("log", number(0.0)))
"""Positive infinity, as the core writes it: ``-log(0)``."""


def _entry(type_: TypeApplication, *conditions: Value) -> SupportProposition:
    """The proposition that conditions hold of one entry named ``value``.

    Parameters
    ----------
    type_ : TypeApplication
        The entry's type.
    *conditions : Value
        Boolean terms over the entry.

    Returns
    -------
    SupportProposition
        Their conjunction, true of every entry when there is none.
    """
    return SupportProposition(
        value=Local(name="value", type=type_),
        holds=every(*conditions) if conditions else number(True),
    )


_REAL = Var(local=Local(name="value", type=REAL))
_INT = Var(local=Local(name="value", type=INT))
_COMPLEX = Var(local=Local(name="value", type=COMPLEX))
_ZERO = number(0.0)
_ONE = number(1.0)

NAMED_SUPPORTS: Mapping[str, SupportProposition] = MappingProxyType(
    {
        "real": _entry(REAL, apply("lt_real", apply("abs_real", _REAL), INFINITY)),
        "extended_real": _entry(REAL, apply("le_real", _REAL, INFINITY)),
        "positive": _entry(
            REAL,
            apply("lt_real", _ZERO, _REAL),
            apply("lt_real", _REAL, INFINITY),
        ),
        "extended_positive": _entry(REAL, apply("lt_real", _ZERO, _REAL)),
        "nonnegative": _entry(
            REAL,
            apply("le_real", _ZERO, _REAL),
            apply("lt_real", _REAL, INFINITY),
        ),
        "extended_nonnegative": _entry(REAL, apply("le_real", _ZERO, _REAL)),
        "unit_interval": _entry(
            REAL,
            apply("le_real", _ZERO, _REAL),
            apply("le_real", _REAL, _ONE),
        ),
        "unit_interval_open": _entry(
            REAL,
            apply("lt_real", _ZERO, _REAL),
            apply("lt_real", _REAL, _ONE),
        ),
        "unit_interval_half_open": _entry(
            REAL,
            apply("le_real", _ZERO, _REAL),
            apply("lt_real", _REAL, _ONE),
        ),
        "unit_interval_open_left": _entry(
            REAL,
            apply("lt_real", _ZERO, _REAL),
            apply("le_real", _REAL, _ONE),
        ),
        "complex": _entry(
            COMPLEX, apply("lt_real", apply("abs_complex", _COMPLEX), INFINITY)
        ),
        "integer": _entry(INT),
        "nonnegative_integer": _entry(INT, apply("le_int", number(0), _INT)),
        "boolean": _entry(BOOL),
    }
)
"""Membership of one entry in each set a constraint or a support names."""


class ParameterProposition(ValueModel):
    """A relation several parameters of a family satisfy together.

    Parameters
    ----------
    parameters : tuple[Local, ...]
        The variables standing for the parameters, each named as the
        parameter is.
    holds : Value
        A Boolean term over them, true exactly when they name a law.
    """

    parameters: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    holds: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


_LOW = Var(local=Local(name="low", type=REAL))
_HIGH = Var(local=Local(name="high", type=REAL))

NAMED_CONDITIONS: Mapping[str, ParameterProposition] = MappingProxyType(
    {
        "increasing_endpoints": ParameterProposition(
            parameters=(_LOW.local, _HIGH.local), holds=apply("lt_real", _LOW, _HIGH)
        ),
        "nondecreasing_endpoints": ParameterProposition(
            parameters=(_LOW.local, _HIGH.local), holds=apply("le_real", _LOW, _HIGH)
        ),
    }
)
"""The relations a record states between a family's numeric parameters."""


__all__ = [
    "INFINITY",
    "NAMED_CONDITIONS",
    "NAMED_SUPPORTS",
    "ParameterProposition",
    "SupportProposition",
    "apply",
    "every",
    "number",
]
