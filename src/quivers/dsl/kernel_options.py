"""The literal static options of a tensor-kernel call.

A tensor kernel's options are static: each is a literal or, in a checked
module, a static ``Nat`` binder. Both the checked lowering and the compiled
runtime read the literals the same way, through
[`literal_option`][quivers.dsl.kernel_options.literal_option].
"""

from __future__ import annotations

from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBool,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprUnaryOp,
)

type LiteralOption = bool | int | float | str


def literal_option(argument: LetExprNode) -> LiteralOption | None:
    """The value of a literal option, or ``None`` when it is not a literal.

    Parameters
    ----------
    argument : LetExprNode
        The option's authored value.

    Returns
    -------
    LiteralOption | None
        A Boolean, string, or number literal (a negated number included);
        ``None`` for any other expression, such as a static binder's name.
    """
    if isinstance(argument, LetExprBool | LetExprString):
        return argument.value
    if isinstance(argument, LetExprLiteral):
        return int(argument.value) if argument.integral else float(argument.value)
    if (
        isinstance(argument, LetExprUnaryOp)
        and argument.op == "-"
        and isinstance(argument.operand, LetExprLiteral)
    ):
        literal = argument.operand
        return -int(literal.value) if literal.integral else -float(literal.value)
    return None


__all__ = ["LiteralOption", "literal_option"]
