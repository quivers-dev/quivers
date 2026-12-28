"""Family arguments whose value the source fixes, judged when it is checked.

A family's record states one constraint per parameter, and some records a
relation between several. A run checks both at the numbers it computes
(`quivers._parameter_domains`). An argument whose value the source fixes, a
literal or arithmetic on literals, is checked when the module is, by the
same statement, so no consumer of a checked module meets one that names no
law.

A probability vector written as literals is judged exactly. Each decimal
stands for the rational it writes (``0.1`` is ``1/10``), as it does in an
exact run (`quivers.core.exact.decimal_fraction`), so the vector is a point
of the simplex exactly when its entries are nonnegative and each row along
its last axis sums to one. One written with arithmetic is judged within the
rounding of that arithmetic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from fractions import Fraction

import torch
from quivers._domain_errors import ParameterDomainError
from quivers._parameter_domains import (
    CONDITION_PARAMETERS,
    demand_condition,
    demand_parameter,
    evaluated,
    is_numeric,
)
from quivers._simplex import SIMPLEX_SETS
from quivers._values import ValueModel
from quivers.core.exact import decimal_fraction
from quivers._family_schemas import FAMILY_ALIASES, PARAMETER_ALIASES
from quivers.dsl.ast_nodes import (
    DrawArg,
    DrawArgDist,
    DrawArgList,
    DrawArgNamed,
    DrawArgScalar,
    Module,
    MorphismDecl,
)
from quivers.dsl.draw_args import argument_value, bind_family_arguments
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.families import DistributionFamily, FamilyParameter
from quivers.qiec.terms import (
    Comprehension,
    LiteralValue,
    PrimitiveApplication,
    TensorValue,
    Value,
)
from quivers.qiec.types import NAT, REAL, IndexLiteral

SIMPLEX_CODE = "qiec-simplex"
"""The code of a written probability vector off the simplex, whose remedy,
division by the sum, a migration applies."""

PARAMETER_CODE = "qiec-parameter"
"""The code of any other argument outside its parameter's set."""

type Rows = tuple[tuple[Fraction, ...], ...]
"""The rows of a literal vector or array along its last axis."""


class StaticRefusal(ValueModel):
    """Why arguments the source fixes name no law.

    Parameters
    ----------
    parameter : str
        The parameter to point at.
    message : str
        The refusal.
    code : str
        Its diagnostic code.
    """

    parameter: str
    message: str
    code: str


def static_tensor(value: Value) -> torch.Tensor | None:
    """The number or array a term denotes when the source fixes it.

    Parameters
    ----------
    value : Value
        A lowered argument.

    Returns
    -------
    torch.Tensor | None
        Its tensor value, or ``None`` when an integer is outside the
        machine's range, when it reads a variable
        or has a form other than a literal, a tensor of fixed entries, a
        fixed value repeated along a fixed extent, or a primitive defined
        at fixed numbers. If the primitive is undefined at these numbers,
        there is no parameter value to check.
    """
    if isinstance(value, LiteralValue):
        if not isinstance(value.value, bool | int | float):
            return None
        if type(value.value) is int:
            limits = torch.iinfo(torch.int64)
            if not limits.min <= value.value <= limits.max:
                # Leave an unrepresentable count to the family's shape
                # check, which names the argument and its allowed range.
                return None
        return evaluated(value)
    if isinstance(value, TensorValue):
        items = [static_tensor(item) for item in value.items]
        fixed = [item for item in items if item is not None]
        if not fixed or len(fixed) != len(items):
            return None
        if len({item.shape for item in fixed}) != 1:
            return None
        return torch.stack(fixed)
    if isinstance(value, Comprehension):
        body = static_tensor(value.body)
        if body is None or not isinstance(value.extent, IndexLiteral):
            return None
        return body.expand(int(value.extent.value), *body.shape)
    if isinstance(value, PrimitiveApplication):
        parts = [static_tensor(argument) for argument in value.arguments]
        if any(part is None or part.dim() for part in parts):
            return None
        try:
            return evaluated(value)
        except ArithmeticError, ValueError:
            # As in Evaluator._value, these signal a partial primitive. It
            # fails only if execution reaches it, in source operand order.
            return None
    return None


def written_value(argument: DrawArg) -> Value | None:
    """The term a draw argument written with literals denotes.

    Parameters
    ----------
    argument : DrawArg
        An initializer's argument, without its name.

    Returns
    -------
    Value | None
        The literal, or the tensor of literals; ``None`` for a name, a law
        or a ragged list.
    """
    if isinstance(argument, DrawArgScalar):
        return LiteralValue(value=float(argument.value), type=REAL)
    if not isinstance(argument, DrawArgList) or not argument.items:
        return None
    written = [written_value(item) for item in argument.items]
    items = tuple(item for item in written if item is not None)
    if len(items) != len(written):
        return None
    inner = (
        tensor_shape(items[0].result_type)
        if isinstance(items[0], TensorValue)
        else None
    )
    return TensorValue(
        items=items,
        result_type=tensor_type(
            REAL,
            (
                IndexLiteral(value=len(items), sort=NAT),
                *(inner[1] if inner is not None else ()),
            ),
        ),
    )


def _literal_rows(value: Value) -> Rows | None:
    """The rows of a term written as a literal vector or array.

    Parameters
    ----------
    value : Value
        A lowered argument.

    Returns
    -------
    Rows | None
        Each innermost list's entries, exactly; ``None`` when an entry is
        not a literal number.
    """
    if not isinstance(value, TensorValue):
        return None
    if all(isinstance(item, LiteralValue) for item in value.items):
        return (
            tuple(
                _exact(item.value)
                for item in value.items
                if isinstance(item, LiteralValue)
                and isinstance(item.value, int | float)
            ),
        )
    rows: list[tuple[Fraction, ...]] = []
    for item in value.items:
        inner = _literal_rows(item)
        if inner is None:
            return None
        rows.extend(inner)
    return tuple(rows)


def refused_argument(
    family: str, name: str, parameter: FamilyParameter, value: Value
) -> StaticRefusal | None:
    """Why an argument the source fixes is outside its parameter's set.

    Parameters
    ----------
    family : str
        The family as written.
    name : str
        The parameter as written.
    parameter : FamilyParameter
        The parameter.
    value : Value
        Its lowered argument.

    Returns
    -------
    StaticRefusal | None
        The refusal, or ``None`` when the argument is a member or its value
        is not fixed.
    """
    if not is_numeric(parameter.constraint):
        return None
    exact = parameter.constraint in SIMPLEX_SETS
    rows = _literal_rows(value) if exact else None
    if rows is not None:
        message = off_simplex(family, name, rows, parameter.constraint)
        return (
            None
            if message is None
            else StaticRefusal(parameter=name, message=message, code=SIMPLEX_CODE)
        )
    fixed = static_tensor(value)
    if fixed is None or fixed.dim() < parameter.rank:
        return None
    try:
        demand_parameter(fixed, family, name, parameter.constraint)
    except ParameterDomainError as error:
        return StaticRefusal(
            parameter=name,
            message=str(error),
            code=SIMPLEX_CODE if exact else PARAMETER_CODE,
        )
    return None


def refused_arguments(
    family: str, conditions: Iterable[str], arguments: Mapping[str, Value]
) -> StaticRefusal | None:
    """Why arguments the source fixes fail a relation their record states.

    Parameters
    ----------
    family : str
        The family as written.
    conditions : Iterable[str]
        The relations of the family's record.
    arguments : Mapping[str, Value]
        The lowered arguments, by the record's parameter names.

    Returns
    -------
    StaticRefusal | None
        The refusal, at the last parameter of the relation, or ``None``
        when each relation whose parameters are all fixed holds.
    """
    for condition in conditions:
        names = CONDITION_PARAMETERS[condition]
        given = [arguments.get(name) for name in names]
        fixed = [static_tensor(value) for value in given if value is not None]
        values = tuple(value for value in fixed if value is not None)
        if len(values) != len(names):
            continue
        try:
            demand_condition(family, condition, values)
        except ParameterDomainError as error:
            return StaticRefusal(
                parameter=names[-1], message=str(error), code=PARAMETER_CODE
            )
    return None


def off_simplex(
    family: str, parameter: str, rows: Rows, constraint: str = "simplex"
) -> str | None:
    """Why a written probability vector is not a point of the simplex.

    Parameters
    ----------
    family : str
        The family as written.
    parameter : str
        The parameter.
    rows : Rows
        The vector's rows along its last axis.
    constraint : str
        The set, a name of `SIMPLEX_SETS`.

    Returns
    -------
    str | None
        The refusal, naming the first entry of the wrong sign or the first row
        whose sum is not one, exactly; ``None`` when every row is a point.
    """
    interior = SIMPLEX_SETS[constraint] == "positive"
    for row in rows:
        if interior and 0 in row:
            return (
                f"{family} {parameter} must be a point of the probability "
                "simplex with no zero entry: its density does not exist where an "
                "entry is zero"
            )
        negative = next((entry for entry in row if entry < 0), None)
        if negative is not None:
            return (
                f"{family} {parameter} must be a point of the probability "
                f"simplex: the entry {exact_text(negative)} is negative"
            )
        total = sum(row, Fraction(0))
        if total != 1:
            return (
                f"{family} {parameter} must be a point of the probability "
                f"simplex: its entries sum to {exact_text(total)}, not one; pass "
                "unnormalized weights as logits, or divide them by their sum"
            )
    return None


def exact_text(value: Fraction) -> str:
    """A rational as a diagnostic writes it: its decimal, and the fraction.

    Parameters
    ----------
    value : Fraction
        The number.

    Returns
    -------
    str
        ``1/2`` is ``0.5 (exactly 1/2)``; an integer is itself; a rational
        with no finite decimal expansion is the fraction alone.
    """
    if value.denominator == 1:
        return str(value.numerator)
    remainder = value.denominator
    for prime in (2, 5):
        while remainder % prime == 0:
            remainder //= prime
    if remainder != 1:
        return str(value)
    return f"{_decimal_text(value)} (exactly {value})"


def _decimal_text(value: Fraction) -> str:
    """The finite decimal expansion of a rational that has one.

    Parameters
    ----------
    value : Fraction
        A rational whose denominator has no prime factor but 2 and 5.

    Returns
    -------
    str
        Its decimal digits, exactly.
    """
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    places = 0
    while (magnitude * 10**places).denominator != 1:
        places += 1
    digits = str((magnitude * 10**places).numerator).rjust(places + 1, "0")
    whole, fraction = digits[: len(digits) - places], digits[len(digits) - places :]
    return f"{sign}{whole}.{fraction}" if places else f"{sign}{whole}"


def _exact(value: int | float) -> Fraction:
    """A written number as the rational it writes.

    Parameters
    ----------
    value : int | float
        The parsed literal.

    Returns
    -------
    Fraction
        The integer, or the shortest decimal that rounds to the float.
    """
    return decimal_fraction(value) if isinstance(value, float) else Fraction(value)


def _checked_law(
    family: str,
    args: tuple[DrawArg, ...],
    place: tuple[int, int],
    families: Mapping[str, DistributionFamily],
    file_path: str,
) -> None:
    """Refuse written numbers that name no law of a family, nested laws first.

    Parameters
    ----------
    family : str
        The family as written.
    args : tuple[DrawArg, ...]
        Its arguments as written.
    place : tuple[int, int]
        The line and column of the initializer.
    families : Mapping[str, DistributionFamily]
        The families in scope.
    file_path : str
        The path recorded on diagnostics.

    Raises
    ------
    QiecDiagnosticError
        ``qiec-simplex`` or ``qiec-parameter``, at the argument.
    """
    for item in args:
        value = argument_value(item)
        for inner in value.items if isinstance(value, DrawArgList) else (value,):
            if isinstance(inner, DrawArgDist):
                _checked_law(inner.family, inner.args, place, families, file_path)
    record = families.get(FAMILY_ALIASES.get(family, family))
    if record is None:
        return
    try:
        bound = bind_family_arguments(
            family, args, record.parameter_names, allow_defaults=False
        )
    except TypeError:
        # The initializer's own check names the schemas it may take.
        return
    aliases = PARAMETER_ALIASES.get(family, {})
    values = {
        name: value
        for name, argument in bound
        if (value := written_value(argument)) is not None
    }
    refusal = next(
        (
            found
            for name, value in values.items()
            if (
                found := refused_argument(
                    family, name, record.parameter(aliases.get(name, name)), value
                )
            )
        ),
        None,
    ) or refused_arguments(
        family,
        record.conditions,
        {aliases.get(name, name): value for name, value in values.items()},
    )
    if refusal is None:
        return
    line, column = next(
        (
            (item.line, item.col)
            for item in args
            if isinstance(item, DrawArgNamed)
            and refusal.parameter in (item.parameter, aliases.get(item.parameter))
            and item.line
        ),
        place,
    )
    raise QiecDiagnosticError(
        refusal.message, code=refusal.code, file=file_path, line=line, column=column
    )


def check_initializers(
    syntax: Module, families: Mapping[str, DistributionFamily], file_path: str
) -> None:
    """Refuse a morphism whose initializer writes numbers that name no law.

    Parameters
    ----------
    syntax : Module
        The parsed module.
    families : Mapping[str, DistributionFamily]
        The distribution families in scope.
    file_path : str
        The path recorded on diagnostics.

    Raises
    ------
    QiecDiagnosticError
        ``qiec-simplex`` or ``qiec-parameter``, at the first argument, in
        declaration order, that is outside its parameter's set.
    """
    for statement in syntax.statements:
        if isinstance(statement, MorphismDecl) and statement.init_family is not None:
            init = statement.init_family
            place = (
                (init.line, init.col) if init.line else (statement.line, statement.col)
            )
            _checked_law(init.family, init.args, place, families, file_path)


__all__: list[str] = []
