"""Read the scalar arithmetic in a generated, checked vector field."""

from __future__ import annotations

import ast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.axes import product_components
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.types import REAL, TypeExpr


class ScalarFieldProgram(QiecModel):
    """Arithmetic on time, state, captured coordinates and binary64 constants.

    Parameters
    ----------
    instructions
        The operation and two operand positions at each step. The result of
        each instruction becomes available to its successors.
    constants
        Numeric literals in the field.
    result
        The position in the arithmetic program to return.
    """

    instructions: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constants: tuple[float, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result: int


_ADD, _SUBTRACT, _MULTIPLY, _NEGATE = range(4)
_BINARY: dict[type[ast.operator], int] = {
    ast.Add: _ADD,
    ast.Sub: _SUBTRACT,
    ast.Mult: _MULTIPLY,
}


class _UnsupportedScalarField(Exception):
    """The field uses more than scalar arithmetic."""


def scalar_field_program(
    source: str, parameter_type: TypeExpr
) -> ScalarFieldProgram | None:
    """Read a checked field whose generated body uses scalar arithmetic.

    Parameters
    ----------
    source
        The compiler's Python lowering of a checked function with a pair
        of time and a real vector state, followed by its explicit captures.
    parameter_type
        The checked type of the function's argument.

    Returns
    -------
    ScalarFieldProgram or None
        The native arithmetic program for supported operations. Each
        operand position names the time, state, one capture or literal,
        or the result of an earlier operation.
    """
    components = product_components(parameter_type)
    if components is None or len(components) != 2 or components[0] != REAL:
        return None
    state = tensor_shape(components[1])
    if state is None or state[0] != REAL or len(state[1]) != 1:
        return None

    (function,) = ast.parse(source).body
    if not isinstance(function, ast.FunctionDef):
        return None
    parameter, *captures = (argument.arg for argument in function.args.args)
    if len(captures) > 32:
        return None

    names = {name: index for index, name in enumerate(captures, 2)}
    first_instruction = 2 + len(captures)
    statements: list[tuple[int, int, int]] = []
    constants: list[float] = []

    def literal(value: float) -> int:
        """Use a temporary negative position for a constant.

        Parameters
        ----------
        value
            The literal value.

        Returns
        -------
        int
            Its temporary position, before the final register numbering.

        Raises
        ------
        _UnsupportedScalarField
            If the program exceeds the bound on the number of literals.
        """
        if len(constants) == 64:
            raise _UnsupportedScalarField
        constants.append(value)
        return -len(constants)

    def emit(operation: int, left: int, right: int) -> int:
        """Append one arithmetic operation to the program.

        Parameters
        ----------
        operation
            The operation code.
        left, right
            The operand positions.

        Returns
        -------
        int
            The temporary position of this operation's result.

        Raises
        ------
        _UnsupportedScalarField
            If the program exceeds the instruction bound.
        """
        if len(statements) == 64:
            raise _UnsupportedScalarField
        statements.append((operation, left, right))
        return first_instruction + len(statements) - 1

    def operand(node: ast.expr) -> int:
        """Read one generated arithmetic expression.

        Parameters
        ----------
        node
            The compiler's Python expression.

        Returns
        -------
        int
            The position that holds the resulting value.

        Raises
        ------
        _UnsupportedScalarField
            If the expression uses an operation outside the scalar fragment.
        """
        match node:
            case ast.Name(id=name) if name in names:
                return names[name]
            case ast.Subscript(
                value=ast.Name(id=name), slice=ast.Constant(value=index)
            ) if name == parameter and type(index) is int and index in (0, 1):
                return index
            case ast.Constant(value=value) if type(value) is float or (
                type(value) is int and abs(value) <= 2**53
            ):
                return literal(float(value))
            case ast.BinOp(left=left, op=binary, right=right) if (
                type(binary) in _BINARY
            ):
                return emit(_BINARY[type(binary)], operand(left), operand(right))
            case ast.UnaryOp(op=ast.USub(), operand=value):
                coordinate = operand(value)
                return emit(_NEGATE, coordinate, coordinate)
            case ast.Call(
                func=ast.Name(id="_at_least" | "_as_entry"), args=[value, *_]
            ):
                # Neither changes a value of the one precision and the one
                # entry the native recurrence computes in.
                return operand(value)
            case ast.Call(func=ast.Name(id="_add_scaled"), args=[left, scale, right]):
                multiplier = (
                    ast.literal_eval(scale)
                    if isinstance(scale, ast.Constant | ast.UnaryOp)
                    else None
                )
                if type(multiplier) not in (int, float) or multiplier not in (-1, 0, 1):
                    raise _UnsupportedScalarField
                # Only the exact scales have the same result with or
                # without a fused hardware multiply-add.
                base, scaled = operand(left), operand(right)
                weighted = emit(_MULTIPLY, literal(float(multiplier)), scaled)
                return emit(_ADD, base, weighted)
        raise _UnsupportedScalarField

    def position(index: int) -> int:
        """Number the arithmetic program's operands.

        Parameters
        ----------
        index
            The temporary position of a value.

        Returns
        -------
        int
            The final position after moving the constants before the operations.
        """
        if index < 0:
            return first_instruction - index - 1
        return index + len(constants) if index >= first_instruction else index

    try:
        for statement in function.body[:-1]:
            match statement:
                case ast.Assign(value=ast.Attribute(attr="real_dtype")):
                    # The working precision, which `_at_least` reads.
                    continue
                case ast.Assign(targets=[ast.Name(id=name)], value=value):
                    names[name] = operand(value)
                case _:
                    return None
        last = function.body[-1]
        if not isinstance(last, ast.Return) or last.value is None:
            return None
        result = operand(last.value)
    except _UnsupportedScalarField, ValueError:
        return None
    instructions = tuple(
        component
        for op, left, right in statements
        for component in (op, position(left), position(right))
    )
    return ScalarFieldProgram(
        instructions=instructions, constants=tuple(constants), result=position(result)
    )
