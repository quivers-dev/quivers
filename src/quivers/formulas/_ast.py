"""Shared surface-expression constructors for formula lowering."""

from __future__ import annotations

from functools import lru_cache
from collections.abc import Iterable
from typing import Literal

from quivers.dsl._value_expressions import _parse_value_expression
from quivers.dsl.let_expr_traversal import free_let_names, substitute_let_expr
from quivers.dsl.ast_nodes import (
    AxisSpec,
    DrawArgNamed,
    ObserveStep,
    OptionEntry,
    OptionList,
    OptionName,
    OptionValue,
    SampleStep,
    atom_to_draw_arg,
    LetStep,
    Module,
    ObjectDecl,
    TypeFromExpr,
    DiscreteConstructor,
    LetExprNode,
    LetExprVar,
    LetExprLiteral,
    LetExprList,
    LetExprBinOp,
    LetExprCall,
    LetExprIndex,
    LetExprFactor,
    LetFactorBinder,
    LetFactorCase,
    QiecConstructorValue,
    QiecFinType,
    QiecIndexLiteral,
    TypeName,
)
from quivers.dsl.pure_builtins import BUILTIN_REGISTRY
from quivers.dsl.family_schemas import family_parameter_names, family_parameterizations
from quivers.family_catalog import FamilyCatalog


@lru_cache(maxsize=None)
def _expression(text: str) -> LetExprNode:
    """Parse one declared QVR expression, once per distinct text.

    Parameters
    ----------
    text : str
        A deterministic QVR expression over named quantities.

    Returns
    -------
    LetExprNode
        The parsed expression.

    Raises
    ------
    ValueError
        If the text is not exactly one expression.
    """
    return _parse_value_expression(text)


def _bind(text: str, **values: LetExprNode) -> LetExprNode:
    """Instantiate a declared expression at the given named quantities.

    Parameters
    ----------
    text : str
        A deterministic QVR expression over named quantities.
    **values : LetExprNode
        Replacement for each named quantity; other names are kept.

    Returns
    -------
    LetExprNode
        The expression with every named quantity replaced.
    """
    return (
        substitute_let_expr(_expression(text), values) if values else _expression(text)
    )


def _let(name: str, value: LetExprNode) -> LetStep:
    """Bind one deterministic surface expression.

    Parameters
    ----------
    name : str
        Result binder.
    value : LetExprNode
        Deterministic value.

    Returns
    -------
    LetStep
        Source binding without an invented source origin.
    """
    return LetStep(name=name, value=value)


def _var(name: str) -> LetExprVar:
    """Refer to one surface binder.

    Parameters
    ----------
    name : str
        Binder name.

    Returns
    -------
    LetExprVar
        Identifier expression.
    """
    return LetExprVar(name=name)


def _add(*terms: LetExprNode) -> LetExprNode:
    """Add expressions in authored order, using zero for an empty sum.

    Parameters
    ----------
    *terms : LetExprNode
        Summands in evaluation order.

    Returns
    -------
    LetExprNode
        Left-associated sum or its zero identity.
    """
    if not terms:
        return LetExprLiteral(value=0.0)
    out = terms[0]
    for t in terms[1:]:
        out = LetExprBinOp(op="+", left=out, right=t)
    return out


def _mul(left: LetExprNode, right: LetExprNode) -> LetExprNode:
    """Multiply two expressions.

    Parameters
    ----------
    left : LetExprNode
        Left operand.
    right : LetExprNode
        Right operand.

    Returns
    -------
    LetExprBinOp
        Multiplication expression.
    """
    return LetExprBinOp(op="*", left=left, right=right)


def _sub(left: LetExprNode, right: LetExprNode) -> LetExprNode:
    """Subtract one expression from another.

    Parameters
    ----------
    left : LetExprNode
        Minuend.
    right : LetExprNode
        Subtrahend.

    Returns
    -------
    LetExprBinOp
        Subtraction expression.
    """
    return LetExprBinOp(op="-", left=left, right=right)


def _div(left: LetExprNode, right: LetExprNode) -> LetExprNode:
    """Divide two expressions without changing checked domain semantics.

    Parameters
    ----------
    left : LetExprNode
        Numerator.
    right : LetExprNode
        Denominator.

    Returns
    -------
    LetExprBinOp
        Division expression.
    """
    return LetExprBinOp(op="/", left=left, right=right)


def _call(name: str, *args: LetExprNode) -> LetExprCall:
    """Apply one source function to ordered arguments.

    Parameters
    ----------
    name : str
        Function name.
    *args : LetExprNode
        Actual value arguments.

    Returns
    -------
    LetExprCall
        Application with default source metadata.
    """
    return LetExprCall(func=name, args=tuple(args))


def _positional(value: LetExprNode, extent: int) -> QiecConstructorValue:
    """Read a tensor's last axis by position, ``reindex_axis[Fin n](value)``.

    Parameters
    ----------
    value : LetExprNode
        A tensor whose last axis is a finite type of `extent` elements, such
        as the sum axis a ``concat`` returns.
    extent : int
        The number of elements of that axis.

    Returns
    -------
    QiecConstructorValue
        The same entries in the axis type's order, over ``Fin extent``, whose
        coordinates an integer selects.
    """
    return QiecConstructorValue(
        constructor="reindex_axis",
        static_arguments=(QiecFinType(extent=QiecIndexLiteral(value=extent)),),
        fields=(value,),
    )


def _index(name: str, *indices: LetExprNode) -> LetExprIndex:
    """Select coordinates from a named surface tensor.

    Parameters
    ----------
    name : str
        Tensor binder.
    *indices : LetExprNode
        Ordered coordinate expressions.

    Returns
    -------
    LetExprIndex
        Indexed expression retaining its coordinate order.
    """
    return LetExprIndex(array=_var(name), indices=tuple(indices))


def _factor(
    binders: tuple[tuple[str, str], ...],
    *,
    body: LetExprNode | None = None,
    cases: tuple[tuple[int, LetExprNode], ...] = (),
) -> LetExprFactor:
    """Construct a finite tensor from scoped coordinates or explicit cases.

    Parameters
    ----------
    binders : tuple[tuple[str, str], ...]
        Coordinate names and finite axis names.
    body : LetExprNode or None
        Expression evaluated at each coordinate.
    cases : tuple[tuple[int, LetExprNode], ...]
        Explicit labeled branches when no common body is supplied.

    Returns
    -------
    LetExprFactor
        Surface factor with the original binder and branch order.
    """
    return LetExprFactor(
        binders=tuple(
            LetFactorBinder(var=name, index=TypeName(name=index))
            for name, index in binders
        ),
        body=body,
        cases=tuple(LetFactorCase(label=label, value=value) for label, value in cases),
    )


def _pointfree(var: str, body: LetExprNode) -> LetExprNode | None:
    """Rewrite an expression pointwise in one coordinate over whole arrays.

    Arithmetic and scalar primitives lift elementwise and ``a[..., i]`` is the
    array ``a[...]``, so a body that reads the coordinate only as the last
    index of an array is the elementwise expression over those arrays. An
    array indexed by an integer array over the same axis, ``s[c[i]]``, is the
    gather ``s[c]``.

    Parameters
    ----------
    var : str
        Coordinate variable.
    body : LetExprNode
        Expression evaluated at the coordinate.

    Returns
    -------
    LetExprNode or None
        The expression without the coordinate, or None when the body reads
        it in another position.
    """
    if var not in free_let_names(body):
        return body
    if isinstance(body, LetExprBinOp):
        left, right = _pointfree(var, body.left), _pointfree(var, body.right)
        if left is None or right is None:
            return None
        return body.with_(left=left, right=right)
    if isinstance(body, LetExprCall):
        overloads = BUILTIN_REGISTRY[body.func].qiec_overloads
        if not any(len(signature) == len(body.args) for signature in overloads):
            return None
        args = [_pointfree(var, arg) for arg in body.args]
        lifted = tuple(arg for arg in args if arg is not None)
        return body.with_(args=lifted) if len(lifted) == len(args) else None
    if isinstance(body, LetExprIndex) and var not in free_let_names(body.array):
        *leading, last = body.indices
        if any(var in free_let_names(index) for index in leading):
            return None
        if isinstance(last, LetExprVar):
            return body.with_(indices=tuple(leading)) if leading else body.array
        if leading or not isinstance(last, LetExprIndex):
            return None
        gathered = _pointfree(var, last)
        return body.with_(indices=(gathered,)) if gathered is not None else None
    return None


def _over(var: str, axis: str, body: LetExprNode) -> LetExprNode:
    """Build the vector of a body's values over one finite axis.

    Parameters
    ----------
    var : str
        Coordinate variable.
    axis : str
        Finite axis name.
    body : LetExprNode
        Expression evaluated at each coordinate.

    Returns
    -------
    LetExprNode
        The elementwise expression over whole arrays when the body reads the
        coordinate only as a last index, otherwise a factor over the axis.
    """
    if var in free_let_names(body):
        lifted = _pointfree(var, body)
        if lifted is not None:
            return lifted
    return _factor(((var, axis),), body=body)


def _draw(
    var: str,
    family: str,
    args: tuple[str | float, ...],
    *,
    index: TypeName | None = None,
    mode: Literal["sample", "score", "marginal"] = "sample",
    weights: str | None = None,
    parameterization: tuple[str, ...] | None = None,
    family_catalog: FamilyCatalog | None = None,
) -> SampleStep | ObserveStep:
    """Build a surface program step for a draw of ``var`` from ``family``.

    ``mode="sample"`` / ``"marginal"`` map to `SampleStep`;
    ``mode="score"`` maps to `ObserveStep`. Marginalisation of
    formula draws is not currently emitted by the formula compiler,
    so the marginal mode collapses to sample here. Bare-string and
    bare-float ``args`` are lifted into the tagged
    [`DrawArg`][quivers.dsl.ast_nodes.DrawArg] shape the AST field
    expects. An explicit ``parameterization`` selects another complete schema
    from the shared constructor catalogue without rebuilding the draw AST.
    """
    parameters = parameterization or (
        family_catalog.parameter_names(family)
        if family_catalog is not None
        else family_parameter_names(family)
    )
    if (
        parameterization is not None
        and parameterization not in family_parameterizations(family, ())
    ):
        raise ValueError(
            f"formula family {family!r} has no parameterization {parameterization!r}"
        )
    if parameters is None:
        raise ValueError(f"formula family {family!r} has no QVR parameter schema")
    if len(args) != len(parameters):
        raise ValueError(
            f"formula {family} expects {len(parameters)} argument(s) "
            f"({', '.join(parameters)}), got {len(args)}"
        )
    tagged_args = tuple(
        DrawArgNamed(parameter=parameter, value=atom_to_draw_arg(argument))
        for parameter, argument in zip(parameters, args, strict=True)
    )
    if mode == "score":
        return ObserveStep(
            vars=(var,),
            morphism=family,
            args=tagged_args,
            index=index,
            options=()
            if weights is None
            else (OptionEntry(key="weights", value=OptionName(value=weights)),),
        )
    return SampleStep(
        vars=(var,),
        morphism=family,
        args=tagged_args,
        index=index,
    )


def stated_event(
    step: SampleStep, over: tuple[str, ...], iid_over: tuple[str, ...] = ()
) -> SampleStep:
    """State a draw's event axes with ``over``, and its batch with ``iid_over``.

    An annotation on a draw whose arguments are written as tensors is the
    plate its draws repeat over; a draw that means one variate over the
    annotated axes states them, ``[over=axis]``, and the annotation then
    restates them. The clause is written both as the step's axis roles,
    which the compiler reads, and as its options, which render.

    Parameters
    ----------
    step : SampleStep
        The draw.
    over : tuple[str, ...]
        The event axes.
    iid_over : tuple[str, ...]
        The batch axes, if any.

    Returns
    -------
    SampleStep
        The draw with its axis roles stated.
    """
    return step.with_(
        axes=AxisSpec(over=over, iid_over=iid_over),
        options=(
            *step.options,
            *(
                OptionEntry(key=key, value=_axes_option(axes))
                for key, axes in (("over", over), ("iid_over", iid_over))
                if axes
            ),
        ),
    )


def _axes_option(axes: tuple[str, ...]) -> OptionValue:
    """An axis-role option's value: one name, or a list of several.

    Parameters
    ----------
    axes : tuple[str, ...]
        The axes, at least one.

    Returns
    -------
    OptionValue
        ``axis`` for one axis, ``[a, b]`` for several.
    """
    if len(axes) == 1:
        return OptionName(value=axes[0])
    return OptionList(items=tuple(OptionName(value=axis) for axis in axes))


type Binder = tuple[str, str]
"""A bound variable and the finite axis it ranges over."""

ROW: Binder = ("response", "Resp")
"""Binder of the response rows."""


def row_zero(name: str, row: Binder = ROW) -> LetStep:
    """Bind a row vector of zeros, which broadcasts a scalar to the rows.

    Parameters
    ----------
    name : str
        Binding.
    row : Binder
        Row binder and axis.

    Returns
    -------
    LetStep
        The binding.
    """
    return _let(name, _factor((row,), body=LetExprLiteral(value=0.0)))


def stack_rows(
    name: str,
    rows: Iterable[tuple[int, LetExprNode]],
    coordinate: Binder,
    *,
    stem: str,
    row: Binder = ROW,
) -> tuple[LetStep, LetStep]:
    """Stack one row vector per coordinate along an axis.

    Parameters
    ----------
    name : str
        Binding of the value over the rows, then the axis.
    rows : Iterable[tuple[int, LetExprNode]]
        Coordinates of the axis and their row vectors.
    coordinate : Binder
        Coordinate binder and the axis.
    stem : str
        Binding of the value over the axis, then the rows.
    row : Binder
        Row binder and axis.

    Returns
    -------
    tuple[LetStep, LetStep]
        The stack by coordinate, and its arrangement by row.
    """
    return (
        _let(stem, _factor((coordinate,), cases=tuple(rows))),
        _let(
            name,
            _factor(
                (row, coordinate), body=_index(stem, _var(coordinate[0]), _var(row[0]))
            ),
        ),
    )


def _real_tensor_literal(values):
    """Retain a nested immutable numeric table as a Real source tensor.

    Parameters
    ----------
    values : tuple
        Nested numeric tuple, preserving structural axes.

    Returns
    -------
    LetExprList
        Nested Real literals without observation-row replication.
    """
    return LetExprList(
        items=tuple(
            _real_tensor_literal(value)
            if isinstance(value, tuple)
            else LetExprLiteral(value=float(value))
            for value in values
        )
    )


__all__ = []


def finite_object_sizes(module: Module) -> dict[str, int]:
    """Read explicit finite extents without identifying distinct nominal axes.

    Parameters
    ----------
    module : Module
        Formula-emitted literal finite object declarations.

    Returns
    -------
    dict[str, int]
        Original object names and their declared cardinalities.
    """
    sizes = {}
    for statement in module.statements:
        if not isinstance(statement, ObjectDecl) or not isinstance(
            statement.init, TypeFromExpr
        ):
            continue
        expression = statement.init.expr
        if (
            isinstance(expression, DiscreteConstructor)
            and expression.constructor == "FinSet"
            and len(expression.args) == 1
        ):
            value = expression.args[0]
        elif isinstance(expression, TypeName):
            value = expression.name
        else:
            continue
        try:
            extent = int(value)
        except TypeError, ValueError:
            continue
        sizes.update((name, extent) for name in statement.names)
    return sizes
