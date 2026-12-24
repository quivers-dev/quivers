"""Value calls written in the argument list of a draw.

The draw grammar reads ``f(a, b)`` in argument position as a nested
distribution, the form a measure operator such as ``Mixture`` takes. When
``f`` is a pure builtin, the same text is a value: ``complex(0.0, 1.0)``
filling the location of a ``ComplexNormal`` is the complex number, not a
distribution. This module decides which calls are values and turns an
argument holding them into the let expression it spells, so that a runtime
reads it as it reads any let-bound value.
"""

from __future__ import annotations

from quivers.dsl.ast_nodes import (
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    LetExprBool,
    LetExprCall,
    LetExprIndex,
    LetExprList,
    LetExprLiteral,
    LetExprNode,
    LetExprUnit,
    LetExprVar,
    LetStep,
    MarginalizeStep,
    ObserveStep,
    SampleStep,
)
from quivers.dsl.pure_builtins import BUILTIN_REGISTRY

__all__: list[str] = []


class NotAValue(ValueError):
    """A draw argument that spells no value: a distribution or a stray name.

    Parameters
    ----------
    message : str
        What the argument is instead.
    """


def plain_index(index: LetExprNode) -> str | None:
    """The name a step gathers at, when an index is one.

    Parameters
    ----------
    index : LetExprNode
        The index.

    Returns
    -------
    str | None
        The name; ``None`` for any other expression, an integer and a
        record's field included, whose value a let computes before the step.
    """
    if isinstance(index, LetExprVar) and "." not in index.name:
        return index.name
    return None


def plain_indices(argument: DrawArgIndex) -> tuple[str, ...]:
    """The indices of an argument whose computed indices are already bound.

    Parameters
    ----------
    argument : DrawArgIndex
        The argument.

    Returns
    -------
    tuple[str, ...]
        Each index's name.

    Raises
    ------
    TypeError
        If an index is an expression, which `hoist_value_calls` binds to
        a let before the draw.
    """
    texts = tuple(plain_index(index) for index in argument.indices)
    if any(text is None for text in texts):
        raise TypeError(f"an index of {argument.name!r} is an expression, not a name")
    return tuple(text for text in texts if text is not None)


def is_value_call(argument: DrawArg) -> bool:
    """Whether a draw argument is a value a let computes before the draw.

    Parameters
    ----------
    argument : DrawArg
        The argument.

    Returns
    -------
    bool
        ``True`` for a call-shaped argument whose callee is a pure builtin,
        and for an indexed name one of whose indices is no name.
    """
    if isinstance(argument, DrawArgIndex):
        return any(plain_index(index) is None for index in argument.indices)
    return isinstance(argument, DrawArgDist) and argument.family in BUILTIN_REGISTRY


def holds_value_call(argument: DrawArg) -> bool:
    """Whether a draw argument is or contains the call of a pure builtin.

    Parameters
    ----------
    argument : DrawArg
        The argument.

    Returns
    -------
    bool
        ``True`` when the argument, a named argument's value, or an entry
        of a list at any depth is a value call.
    """
    if isinstance(argument, DrawArgNamed):
        return holds_value_call(argument.value)
    if isinstance(argument, DrawArgList):
        return any(holds_value_call(item) for item in argument.items)
    return is_value_call(argument)


def _index_expression(text: str) -> LetExprNode:
    """The expression an index of a draw argument spells.

    Parameters
    ----------
    text : str
        The index text: an integer or a name.

    Returns
    -------
    LetExprNode
        The integer literal or the name.
    """
    if text.lstrip("-").isdigit():
        return LetExprLiteral(value=int(text), integral=True)
    return LetExprVar(name=text)


def _number(text: str) -> float | None:
    """The number a name-shaped argument spells, if it spells one.

    Parameters
    ----------
    text : str
        The text.

    Returns
    -------
    float | None
        The number, or ``None`` when the text is a name.
    """
    try:
        return float(text)
    except ValueError:
        return None


def argument_expression(argument: DrawArg) -> LetExprNode:
    """The let expression a positional draw argument spells.

    Parameters
    ----------
    argument : DrawArg
        A number, a name, an indexed name, a list, or a call.

    Returns
    -------
    LetExprNode
        The same value as an expression; a call becomes the call of its
        callee, with its positional arguments first and its named ones
        after, as the let grammar orders them.

    Raises
    ------
    NotAValue
        If the argument, or an entry or argument inside it, is a call of
        something other than a pure builtin (a distribution), or a named
        argument outside a call.
    """
    if isinstance(argument, DrawArgScalar):
        return LetExprLiteral(
            value=argument.value,
            integral=isinstance(argument.value, int),
            line=argument.line,
            col=argument.col,
        )
    if isinstance(argument, DrawArgName):
        if argument.text in {"true", "false"}:
            return LetExprBool(
                value=argument.text == "true", line=argument.line, col=argument.col
            )
        if argument.text == "unit":
            return LetExprUnit(line=argument.line, col=argument.col)
        if argument.text.lstrip("-").isdigit():
            return _index_expression(argument.text)
        number = _number(argument.text)
        if number is not None:
            return LetExprLiteral(value=number, line=argument.line, col=argument.col)
        return LetExprVar(name=argument.text, line=argument.line, col=argument.col)
    if isinstance(argument, DrawArgIndex):
        return LetExprIndex(
            array=LetExprVar(name=argument.name),
            indices=argument.indices,
            line=argument.line,
            col=argument.col,
        )
    if isinstance(argument, DrawArgList):
        return LetExprList(
            items=tuple(argument_expression(item) for item in argument.items),
            line=argument.line,
            col=argument.col,
        )
    if isinstance(argument, DrawArgDist):
        if not is_value_call(argument):
            raise NotAValue(f"{argument.family!r} is a distribution, not a value")
        named = tuple(item for item in argument.args if isinstance(item, DrawArgNamed))
        positional = tuple(
            argument_expression(item)
            for item in argument.args
            if not isinstance(item, DrawArgNamed)
        )
        return LetExprCall(
            func=argument.family,
            args=positional + tuple(argument_expression(item.value) for item in named),
            arg_names=tuple(item.parameter for item in named),
            line=argument.line,
            col=argument.col,
        )
    raise NotAValue(
        f"the named argument {argument.parameter!r} stands outside a call or a draw"
    )


def hoist_value_calls[Step: SampleStep | ObserveStep | MarginalizeStep](
    step: Step, prefix: str
) -> tuple[tuple[LetStep, ...], Step]:
    """Bind each draw argument holding a value call to a let before the draw.

    Parameters
    ----------
    step : SampleStep | ObserveStep | MarginalizeStep
        The draw.
    prefix : str
        The prefix of the generated let names, unique to the draw; the
        ``k``-th hoisted argument is bound to ``f"{prefix}{k}"``.

    Returns
    -------
    tuple[tuple[LetStep, ...], SampleStep | ObserveStep | MarginalizeStep]
        The let steps, in argument order, and the draw reading their names
        in place of the arguments; no lets and the draw itself when no
        argument holds a value call.
    """
    if not step.args or not any(holds_value_call(arg) for arg in step.args):
        return (), step
    lets: list[LetStep] = []
    arguments: list[DrawArg] = []
    for argument in step.args:
        value = argument.value if isinstance(argument, DrawArgNamed) else argument
        if not holds_value_call(value):
            arguments.append(argument)
            continue
        name = f"{prefix}{len(lets)}"
        lets.append(
            LetStep(
                name=name,
                value=argument_expression(value),
                line=step.line,
                col=step.col,
            )
        )
        reference = DrawArgName(text=name, line=value.line, col=value.col)
        arguments.append(
            DrawArgNamed(
                parameter=argument.parameter,
                value=reference,
                line=argument.line,
                col=argument.col,
            )
            if isinstance(argument, DrawArgNamed)
            else reference
        )
    return tuple(lets), step.with_(args=tuple(arguments))
