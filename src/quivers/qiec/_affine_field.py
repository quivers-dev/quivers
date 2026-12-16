"""Recognize affine vector fields in checked pure functions."""

from quivers.qiec.canonical import tensor_shape
from quivers.qiec.recurrences import diagonal_affine_field
from quivers.qiec.terms import (
    Comprehension,
    Gather,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Projection,
    Reduction,
    TensorValue,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import REAL


EULER_FIELD_BOUND = 2**20
"""Magnitude limit for the elementary arithmetic in a scanned Euler step."""


def bounded_diagonal_field(body: Value, parameter: Local) -> bool:
    """Recognize a small affine field whose real intermediates admit a bound."""
    if not diagonal_affine_field(body, parameter):
        return False
    arithmetic = {"add_real", "sub_real", "mul_real", "neg_real"}
    operations = 0
    pending = [body]
    while pending:
        value = pending.pop()
        if isinstance(value, PrimitiveApplication):
            operations += 1
            if value.name not in arithmetic or operations > 4:
                return False
            pending.extend(value.arguments)
        elif isinstance(value, LetValue):
            pending.append(value.body)
            pending.extend(binding.value for binding in value.bindings)
        elif isinstance(value, Projection):
            pending.append(value.value)
        elif isinstance(value, TensorValue | TupleValue):
            pending.extend(value.items)
        elif isinstance(value, LiteralValue):
            literal = value.value
            if (
                not isinstance(literal, int | float)
                or not abs(literal) <= EULER_FIELD_BOUND
            ):
                return False
        elif not isinstance(value, Var):
            return False
    return True


def affine_field_locals(body: Value, parameter: Local) -> tuple[str, str] | None:
    """Read the captured matrix and offset of a checked affine field.

    Parameters
    ----------
    body
        The returned value of the function.
    parameter
        The function's ``(time, state)`` parameter.

    Returns
    -------
    tuple[str, str] or None
        The captured locals when the expression is a matrix times the
        state plus an offset, with both operands independent of time.
    """
    match body:
        case PrimitiveApplication(
            name="add_real", arguments=(product, Var(local=offset))
        ):
            matrix = _state_matrix(product, parameter)
            if matrix is not None and body.result_type == offset.type:
                return matrix.name, offset.name
    return None


def _state_matrix(product: Value, parameter: Local) -> Local | None:
    """Read the matrix in a lowered product with the projected state.

    Parameters
    ----------
    product
        The value that may multiply the state.
    parameter
        The function's ``(time, state)`` parameter.

    Returns
    -------
    Local or None
        The captured matrix when the product uses the state projection
        and multiplies the full matrix, with both axes in order.
    """
    match product:
        case LetValue(
            bindings=(
                LetBinding(
                    binder=state,
                    value=Projection(value=Var(local=argument), position=1),
                ),
            ),
            body=Comprehension(
                binder=row,
                extent=rows,
                body=Reduction(
                    operator="sum",
                    value=Comprehension(binder=column, extent=columns, body=summand),
                ),
            ),
        ) if argument == parameter:
            matrix = _row_matrix(summand, state, row, column)
            if (
                matrix is not None
                and rows == columns
                and tensor_shape(matrix.type) == (REAL, (rows, columns))
                and tensor_shape(state.type) == (REAL, (columns,))
            ):
                return matrix
    return None


def _row_matrix(
    summand: Value, state: Local, row: Local, column: Local
) -> Local | None:
    """Recognize the checked summand ``matrix[row, column] * state[column]``.

    Parameters
    ----------
    summand
        One term of the matrix-vector product's reduction.
    state
        The local holding the state projection.
    row
        The result coordinate.
    column
        The contracted coordinate.

    Returns
    -------
    Local or None
        The captured matrix.
    """
    match summand:
        case PrimitiveApplication(
            name="mul_real",
            arguments=(
                Gather(
                    value=Gather(value=Var(local=matrix), index=Var(local=i)),
                    index=Var(local=j),
                ),
                Gather(value=Var(local=vector), index=Var(local=k)),
            ),
        ) if (vector, i, j, k) == (state, row, column, column):
            return matrix
    return None
