"""Value calls written in the argument list of a draw.

A call ``f(a, b)`` in argument position parses as a nested distribution,
the form a measure operator such as ``Mixture`` takes. When ``f`` is a pure
builtin, a computation, or a function the program binds, the same text is a
value: ``complex(0.0, 1.0)`` filling the location of a ``ComplexNormal`` is
the complex number, not a distribution. This module decides which calls are values and turns an
argument holding them into the let expression it spells, so that a runtime
reads it as it reads any let-bound value.
"""

from __future__ import annotations

from collections.abc import Callable

from quivers.dsl.ast_nodes import (
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    DrawArgValue,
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
from quivers.dsl.ast_nodes.program_steps import plain_index
from quivers.dsl.pure_builtins import BUILTIN_REGISTRY

__all__: list[str] = []


class NotAValue(ValueError):
    """A draw argument that spells no value: a distribution or a stray name.

    Parameters
    ----------
    message : str
        What the argument is instead.
    called : str
        The name the argument calls, or an empty string when it is no call.
    """

    def __init__(self, message: str, called: str = "") -> None:
        super().__init__(message)
        self.called = called


def is_value_call(argument: DrawArg) -> bool:
    """Whether a draw argument is a value a let computes before the draw.

    Parameters
    ----------
    argument : DrawArg
        The argument.

    Returns
    -------
    bool
        ``True`` for a value expression, for a call-shaped argument whose
        callee is a pure builtin, and for an indexed name one of whose
        indices is no name.
    """
    if isinstance(argument, DrawArgValue):
        return True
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
    if isinstance(argument, DrawArgValue):
        return argument.value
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
            raise NotAValue(
                f"{argument.family!r} is a distribution, not a value",
                called=argument.family,
            )
        return _call_expression(argument)
    raise NotAValue(
        f"the named argument {argument.parameter!r} stands outside a call or a draw"
    )


def _call_expression(argument: DrawArgDist) -> LetExprCall:
    """The let expression a call in a draw's argument spells.

    Parameters
    ----------
    argument : DrawArgDist
        The call, of a function and not of a distribution.

    Returns
    -------
    LetExprCall
        The call of its callee, with its positional arguments first and its
        named ones after, as the let grammar orders them.

    Raises
    ------
    NotAValue
        If an argument of the call is not a value.
    """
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


def applied_argument(argument: DrawArg, applies: Callable[[str], bool]) -> DrawArg:
    """A draw argument whose calls of functions are value expressions.

    The parse of ``loc=f(a)`` does not say whether ``f`` is a distribution or
    a function. Where the names in scope do, the call of a computation, or of
    a function the program binds, is the value the same call is in a ``let``.

    Parameters
    ----------
    argument : DrawArg
        The argument as parsed.
    applies : Callable[[str], bool]
        Whether a name in scope is a function's, not a distribution's.

    Returns
    -------
    DrawArg
        The argument, each such call within it a `DrawArgValue`.

    Raises
    ------
    NotAValue
        If the argument of such a call is a distribution.
    """
    if isinstance(argument, DrawArgNamed):
        return argument.with_(value=applied_argument(argument.value, applies))
    if isinstance(argument, DrawArgList):
        return argument.with_(
            items=tuple(applied_argument(item, applies) for item in argument.items)
        )
    if not isinstance(argument, DrawArgDist):
        return argument
    call = argument.with_(
        args=tuple(applied_argument(item, applies) for item in argument.args)
    )
    if not applies(argument.family):
        return call
    return DrawArgValue(
        value=_call_expression(call), line=argument.line, col=argument.col
    )


def hoist_value_calls[Step: SampleStep | ObserveStep | MarginalizeStep](
    step: Step, prefix: str
) -> tuple[tuple[LetStep, ...], Step]:
    """Bind each computed value in a draw's arguments to a let before the draw.

    An argument that is a value holding a value call is bound whole. A
    nested distribution, alone or in a list of them, is kept, and the
    values among its own arguments are bound.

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
    if not step.args:
        return (), step
    lets: list[LetStep] = []

    def bind(argument: DrawArg) -> DrawArg:
        """The argument with each computed value read from a let."""
        if isinstance(argument, DrawArgNamed):
            value = bind(argument.value)
            return argument if value is argument.value else argument.with_(value=value)
        if _holds_distribution(argument):
            if isinstance(argument, DrawArgDist):
                return argument.with_(args=tuple(map(bind, argument.args)))
            if isinstance(argument, DrawArgList):
                return argument.with_(items=tuple(map(bind, argument.items)))
        if not holds_value_call(argument):
            return argument
        name = f"{prefix}{len(lets)}"
        lets.append(
            LetStep(
                name=name,
                value=argument_expression(argument),
                line=step.line,
                col=step.col,
            )
        )
        return DrawArgName(text=name, line=argument.line, col=argument.col)

    arguments = tuple(map(bind, step.args))
    if not lets:
        return (), step
    return tuple(lets), step.with_(args=arguments)


def _holds_distribution(argument: DrawArg) -> bool:
    """Whether an argument is a distribution or a list holding one.

    Parameters
    ----------
    argument : DrawArg
        The argument, its calls of functions already value expressions.

    Returns
    -------
    bool
        ``True`` for a call that is no value, and for a list with such an
        entry at any depth.
    """
    if isinstance(argument, DrawArgList):
        return any(map(_holds_distribution, argument.items))
    return isinstance(argument, DrawArgDist) and not is_value_call(argument)
