"""Static arguments as syntax: their source spelling, their reading as sizes, and renaming.

A static argument is written with the type grammar in every position: a
computation's ``f[n + 1]``, a type application's ``Vec[A, 2 * n]``, a
program draw's ``p[k](x)``. It is resolved by the binder it instantiates,
so one written argument is a type at a type binder and a size at an index
binder. These helpers work on the written form, before that resolution:

* `static_as_index` reads it as an index term, a sum as ``nat_add`` and a
  product as ``nat_mul``, for a position known to be an index binder;
* `value_as_static` reads a value expression as the static argument with the
  same spelling, as the ``Int`` of ``None[Int]`` is written;
* `rename_static_argument` substitutes static arguments for the names
  inside one, as applying a template to its static arguments does;
* `rename_template_statics` renames the statics a template's body writes
  under the template's application, by one rule for every kind of
  template parameter.
"""

from __future__ import annotations

from collections.abc import Mapping

from quivers.dsl.ast_nodes.axes import QiecFinType, QiecTensorType
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBinOp,
    LetExprCall,
    LetExprIndex,
    LetExprLiteral,
    LetExprNode,
    LetExprVar,
)
from quivers.dsl.ast_nodes.qiec import (
    QiecConstructorValue,
    QiecFunctionType,
    QiecIndexApplication,
    QiecIndexExpr,
    QiecIndexLiteral,
    QiecIndexName,
    QiecProductType,
    QiecShapeIndex,
    QiecStaticArgument,
    QiecSumType,
    QiecTypeApplication,
    QiecTypeExpr,
    QiecTypeName,
)
from quivers.dsl.ast_nodes.rows import QiecRecordType, QiecRowField, QiecVariantType
from quivers.dsl.emit import EmitError, static_argument_to_source


class StaticIndexError(ValueError):
    """Raised when a static argument read at an index binder is not size syntax."""


def static_as_index(argument: QiecStaticArgument) -> QiecIndexExpr:
    """Read a static argument as an index term.

    A name is the index name, a literal the index literal, a sum the
    ``nat_add`` and a product the ``nat_mul`` of its operands, grouped as
    the argument is nested, and a type application with no static
    arguments the index application of its indices.

    Parameters
    ----------
    argument : QiecStaticArgument
        The argument, written at a position known to be an index binder.

    Returns
    -------
    QiecIndexExpr
        The index term.

    Raises
    ------
    StaticIndexError
        If the argument is type syntax with no reading as a size, such as
        a function type or ``Fin n``.
    """
    if isinstance(argument, QiecIndexLiteral):
        return argument
    if isinstance(argument, QiecTypeName):
        return QiecIndexName(name=argument.name, line=argument.line, col=argument.col)
    if isinstance(argument, QiecSumType | QiecProductType):
        operator = "nat_add" if isinstance(argument, QiecSumType) else "nat_mul"
        operands = (
            argument.summands
            if isinstance(argument, QiecSumType)
            else argument.components
        )
        term = static_as_index(operands[0])
        for operand in operands[1:]:
            term = QiecIndexApplication(
                constructor=operator,
                arguments=(term, static_as_index(operand)),
                line=argument.line,
                col=argument.col,
            )
        return term
    if isinstance(argument, QiecTypeApplication) and not argument.static_arguments:
        return QiecIndexApplication(
            constructor=argument.constructor,
            arguments=argument.indices,
            line=argument.line,
            col=argument.col,
        )
    try:
        written = static_argument_to_source(argument)
    except EmitError:
        written = argument.kind
    raise StaticIndexError(
        f"line {argument.line}, col {argument.col}: {written} is a type, but a "
        "size is expected here"
    )


def value_as_static(value: LetExprNode) -> QiecStaticArgument | None:
    """Read a value expression as the static argument spelled the same way.

    ``None[Int]`` has the form of a selection, so ``Int`` arrives as a value
    expression. A name is a type name, a literal an index literal, a selection
    or a call a type application, and a sum or a product the type of its
    operands. A chain ``A * B * C`` is no longer told from ``(A * B) * C``,
    which is another type, so a chain has no reading.

    Parameters
    ----------
    value : LetExprNode
        The expression between the brackets.

    Returns
    -------
    QiecStaticArgument or None
        The argument, or ``None`` when the expression spells no type and no
        size, or spells more than one.
    """
    line, col = getattr(value, "line", 0), getattr(value, "col", 0)
    if isinstance(value, LetExprVar):
        return QiecTypeName(name=value.name, line=line, col=col)
    if isinstance(value, LetExprLiteral):
        if not value.integral or value.value < 0:
            return None
        return QiecIndexLiteral(value=int(value.value), line=line, col=col)
    if isinstance(value, LetExprBinOp):
        if value.op not in ("+", "*") or (
            isinstance(value.left, LetExprBinOp) and value.left.op == value.op
        ):
            return None
        left, right = value_as_static(value.left), value_as_static(value.right)
        if left is None or right is None:
            return None
        if value.op == "+":
            return QiecSumType(summands=(left, right), line=line, col=col)
        return QiecProductType(components=(left, right), line=line, col=col)
    if isinstance(value, LetExprIndex) and isinstance(value.array, LetExprVar):
        name, statics, sizes = value.array.name, value.indices, ()
    elif isinstance(value, LetExprCall) and not value.arg_names:
        name, statics, sizes = value.func, (), value.args
    elif isinstance(value, QiecConstructorValue) and not value.field_names:
        name, statics, sizes = value.constructor, (), value.fields
    else:
        return None
    arguments = tuple(value_as_static(item) for item in statics)
    indices = tuple(value_as_static(item) for item in sizes)
    if None in arguments or None in indices:
        return None
    given = (
        value.static_arguments
        if isinstance(value, QiecConstructorValue)
        else tuple(item for item in arguments if item is not None)
    )
    try:
        return QiecTypeApplication(
            constructor=name,
            static_arguments=given,
            indices=tuple(
                static_as_index(item) for item in indices if item is not None
            ),
            line=line,
            col=col,
        )
    except StaticIndexError:
        return None


def rename_static_argument(
    argument: QiecStaticArgument, names: Mapping[str, QiecStaticArgument]
) -> QiecStaticArgument:
    """Substitute static arguments for the names inside a static argument.

    Parameters
    ----------
    argument : QiecStaticArgument
        The argument.
    names : Mapping[str, QiecStaticArgument]
        The argument each substituted name stands for.

    Returns
    -------
    QiecStaticArgument
        The argument with every substituted name replaced: in a type
        position by the argument itself, in an index position by its
        reading as a size.

    Raises
    ------
    StaticIndexError
        If a name in an index position stands for type syntax with no
        reading as a size.
    """
    if isinstance(argument, QiecIndexLiteral):
        return argument
    # a name replaced by a product or sum stays one operand of an enclosing
    # chain, a nested node, as a parenthesized operand is
    return _rename_type(argument, names)


def rename_template_statics(
    arguments: tuple[QiecStaticArgument, ...],
    objects: Mapping[str, str],
    morphisms: Mapping[str, str],
    statics: Mapping[str, QiecStaticArgument],
    *,
    line: int = 0,
    col: int = 0,
) -> tuple[QiecStaticArgument, ...]:
    """Rename the statics a step of a template writes under its application.

    A static the template's body writes, such as the ``q`` of a nested
    draw ``program inner[q]()``, may name any of the template's static
    parameters. An object parameter and a morphism parameter stand for the
    declared name each takes, as does a size that an axis ranges over, and
    every other static binder, a size or a type, for its argument. A runtime value has no static form, so a value
    parameter never enters a static.

    Parameters
    ----------
    arguments : tuple[QiecStaticArgument, ...]
        The statics the step writes.
    objects : Mapping[str, str]
        The declared object each object parameter takes.
    morphisms : Mapping[str, str]
        The declared morphism or program each morphism parameter takes.
    statics : Mapping[str, QiecStaticArgument]
        The argument each other static binder takes.
    line : int
        The line a substituted name is located at.
    col : int
        Its column.

    Returns
    -------
    tuple[QiecStaticArgument, ...]
        The statics with every parameter replaced by what it takes.

    Raises
    ------
    StaticIndexError
        If a parameter in an index position stands for type syntax with no
        reading as a size.
    """
    names: dict[str, QiecStaticArgument] = {
        name: QiecTypeName(name=target, line=line, col=col)
        for name, target in {**objects, **morphisms}.items()
    }
    # A binder with both an object and an argument is passed on by its object.
    # A name fits an object binder and, read by its extent, a size binder.
    for name, argument in statics.items():
        names.setdefault(name, argument)
    return tuple(rename_static_argument(argument, names) for argument in arguments)


def _rename_type(
    type_expr: QiecTypeExpr, names: Mapping[str, QiecStaticArgument]
) -> QiecStaticArgument:
    if isinstance(type_expr, QiecTypeName):
        return names.get(type_expr.name, type_expr)
    if isinstance(type_expr, QiecProductType):
        return type_expr.with_(
            components=tuple(
                rename_static_argument(c, names) for c in type_expr.components
            )
        )
    if isinstance(type_expr, QiecSumType):
        return type_expr.with_(
            summands=tuple(rename_static_argument(s, names) for s in type_expr.summands)
        )
    if isinstance(type_expr, QiecTypeApplication):
        return type_expr.with_(
            static_arguments=tuple(
                rename_static_argument(a, names) for a in type_expr.static_arguments
            ),
            indices=tuple(rename_index(i, names) for i in type_expr.indices),
        )
    if isinstance(type_expr, QiecFinType):
        return type_expr.with_(extent=rename_index(type_expr.extent, names))
    if isinstance(type_expr, QiecFunctionType):
        return type_expr.with_(
            parameter=_as_type(_rename_type(type_expr.parameter, names), type_expr),
            result=_as_type(_rename_type(type_expr.result, names), type_expr),
        )
    if isinstance(type_expr, QiecTensorType):
        return type_expr.with_(
            element=_as_type(_rename_type(type_expr.element, names), type_expr),
            axes=tuple(
                _as_type(_rename_type(a, names), type_expr) for a in type_expr.axes
            ),
        )
    if isinstance(type_expr, QiecRecordType | QiecVariantType):
        return type_expr.with_(
            fields=tuple(
                _rename_field(field, names, type_expr) for field in type_expr.fields
            )
        )
    return type_expr


def _rename_field(
    field: QiecRowField,
    names: Mapping[str, QiecStaticArgument],
    owner: QiecTypeExpr,
) -> QiecRowField:
    if field.type is None:
        return field
    return field.with_(type=_as_type(_rename_type(field.type, names), owner))


def _as_type(argument: QiecStaticArgument, owner: QiecTypeExpr) -> QiecTypeExpr:
    if isinstance(argument, QiecIndexLiteral):
        raise StaticIndexError(
            f"line {owner.line}, col {owner.col}: the size {argument.value} is "
            "substituted where a type is expected"
        )
    return argument


def rename_index(
    index: QiecIndexExpr, names: Mapping[str, QiecStaticArgument]
) -> QiecIndexExpr:
    """Substitute static arguments for the names inside an index term.

    Parameters
    ----------
    index : QiecIndexExpr
        The term.
    names : Mapping[str, QiecStaticArgument]
        The argument each substituted name stands for.

    Returns
    -------
    QiecIndexExpr
        The term, each name replaced by its argument's reading as a size.

    Raises
    ------
    StaticIndexError
        If a name stands for type syntax with no reading as a size.
    """
    if isinstance(index, QiecIndexName):
        replacement = names.get(index.name)
        return index if replacement is None else static_as_index(replacement)
    if isinstance(index, QiecIndexApplication):
        return index.with_(
            arguments=tuple(rename_index(a, names) for a in index.arguments)
        )
    if isinstance(index, QiecShapeIndex):
        return index.with_(
            dimensions=tuple(rename_index(d, names) for d in index.dimensions)
        )
    return index


__all__: list[str] = []
