"""Dense linear algebra as tensor kernels.

Every kernel acts on the last one or two axes of its operands and is
batched over the leading axes, which broadcast by identity
([`broadcast_batch`][quivers.qiec.tensor_kernels.broadcast_batch]). Each
rule is generic over the scalar field ``F`` of
[`SCALAR_FIELDS`][quivers.qiec.tensor_kernels.SCALAR_FIELDS]; results that
are real whatever the field (eigenvalues of a self-adjoint matrix, singular
values, norms, log absolute determinants) are typed ``Real``.

Implementations call batched ``torch.linalg`` routines, so the reference
machine and the compiled runtime compute the same values. Reverse-mode
derivatives are Torch's, except for the spectral functions of
positive-definite matrices (``logm_spd``, ``sqrtm_spd``, ``powm_spd``),
whose derivative is the Daleckii-Krein formula with divided differences,
defined at repeated eigenvalues. A factorization or solve whose input has
no unique answer raises
[`SingularSystem`][quivers.qiec.tensor_kernels.SingularSystem]; no kernel
returns a NaN for it.

A right-hand side ``b`` of a solve is a tensor of vectors when it has one
axis, or exactly the matrices' axes without the last; otherwise it is a
tensor of matrices whose rows are the system's rows.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, cast

import torch

from quivers._lazy import lazy_module
from quivers._positions import demand, evaluating
from quivers._aten_graph import recording_aten
from quivers._traced import checked_factorization, known_lower_cholesky, opaque_call
from quivers.qiec.tensor_kernels import (
    HostOption,
    KernelCall,
    KernelExample,
    KernelNative,
    KernelSpelling,
    KernelTypeError,
    KernelTyping,
    OperandSpec,
    OptionSpec,
    SingularSystem,
    TensorKernelSpec,
    broadcast_batch,
    product_dimension,
    record,
    require_axis,
    same_field,
    smaller_axis,
    split_tensor,
    tensor,
)
from quivers.qiec.terms import KernelOptionValue
from quivers.qiec.types import INT, REAL, IndexTerm, TypeExpr
from quivers.qiec.phrases import mention_static, phrase

if TYPE_CHECKING:
    from quivers.special import _native_library
else:
    _native_library = lazy_module("quivers.special._native_library")

_FAMILY = "linalg"

type _Rule = Callable[[KernelTyping], TypeExpr]
type _Implementation = Callable[[KernelCall], torch.Tensor | tuple[torch.Tensor, ...]]


# ---------------------------------------------------------------------------
# Shape rules
# ---------------------------------------------------------------------------


def _matrices(
    kernel: str, operand: str, type_: TypeExpr | None
) -> tuple[TypeExpr, tuple[IndexTerm, ...], IndexTerm, IndexTerm]:
    """Split a tensor of matrices.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    type_ : TypeExpr | None
        The operand's type.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...], IndexTerm, IndexTerm]
        The field, the batch axes, the row axis, and the column axis.

    Raises
    ------
    KernelTypeError
        If the operand has fewer than two axes or its entries are not in a
        scalar field.
    """
    element, axes = split_tensor(kernel, operand, type_, rank=2)
    return same_field(kernel, element), axes[:-2], axes[-2], axes[-1]


def _square(
    kernel: str, operand: str, type_: TypeExpr | None
) -> tuple[TypeExpr, tuple[IndexTerm, ...], IndexTerm]:
    """Split a tensor of square matrices.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    type_ : TypeExpr | None
        The operand's type.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...], IndexTerm]
        The field, the batch axes, and the matrix axis.

    Raises
    ------
    KernelTypeError
        If the operand is not a tensor of matrices whose two axes are one
        axis, or its entries are not in a scalar field.
    """
    field, batch, rows, columns = _matrices(kernel, operand, type_)
    require_axis(kernel, f"{operand} to be square", columns, rows)
    return field, batch, rows


def _vectors(
    kernel: str, operand: str, type_: TypeExpr | None
) -> tuple[TypeExpr, tuple[IndexTerm, ...], IndexTerm]:
    """Split a tensor of vectors.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    type_ : TypeExpr | None
        The operand's type.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...], IndexTerm]
        The field, the batch axes, and the vector axis.

    Raises
    ------
    KernelTypeError
        If the operand has no axis or its entries are not in a scalar field.
    """
    element, axes = split_tensor(kernel, operand, type_, rank=1)
    return same_field(kernel, element), axes[:-1], axes[-1]


def _real_parameter(
    kernel: str, operand: str, type_: TypeExpr | None, batch: tuple[IndexTerm, ...]
) -> tuple[IndexTerm, ...]:
    """Require a real scalar, or a real tensor over batch axes, as a parameter.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    type_ : TypeExpr | None
        The operand's type.
    batch : tuple[IndexTerm, ...]
        The matrices' batch axes.

    Returns
    -------
    tuple[IndexTerm, ...]
        The batch axes joined with the parameter's.

    Raises
    ------
    KernelTypeError
        If the parameter is not real, or its axes do not broadcast against
        the batch axes.
    """
    if type_ == REAL:
        return batch
    element, axes = split_tensor(kernel, operand, type_)
    if element != REAL:
        raise KernelTypeError(
            f"kernel:{kernel}:operand",
            phrase(
                f"{kernel} takes {operand} as a Real, not ", mention_static(element)
            ),
            expected=REAL,
            actual=element,
        )
    return broadcast_batch(kernel, batch, axes)


def _same_type(kernel: str) -> _Rule:
    """The rule of a kernel that keeps a square operand's type.

    Parameters
    ----------
    kernel : str
        The kernel's name.

    Returns
    -------
    _Rule
        The rule.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type a square-matrix function.

        Parameters
        ----------
        typing : KernelTyping
            The field, matrix dimensions and batch axes of the operand.

        Returns
        -------
        TypeExpr
            Square results on the same field and batch axes.
        """
        field, batch, axis = _square(kernel, "a", typing.operands[0])
        return tensor(field, (*batch, axis, axis))

    return rule


def _solution(
    kernel: str,
    field: TypeExpr,
    batch: tuple[IndexTerm, ...],
    rows: IndexTerm,
    unknowns: IndexTerm,
    rhs: TypeExpr | None,
) -> TypeExpr:
    """The type of the solution of systems with a right-hand side.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    field : TypeExpr
        The matrices' field.
    batch : tuple[IndexTerm, ...]
        The matrices' batch axes.
    rows : IndexTerm
        The axis the right-hand side's rows must be.
    unknowns : IndexTerm
        The axis of the solution's rows.
    rhs : TypeExpr | None
        The right-hand side's type.

    Returns
    -------
    TypeExpr
        ``F[..., unknowns]`` for vectors, ``F[..., unknowns, K]`` for
        matrices with columns ``K``.

    Raises
    ------
    KernelTypeError
        If the right-hand side's rows are not ``rows``, or the fields or
        batch axes differ.
    """
    element, axes = split_tensor(kernel, "b", rhs, rank=1)
    same_field(kernel, field, element)
    if len(axes) == 1 or axes == (*batch, rows):
        require_axis(kernel, "b's entries to be indexed by a's rows", axes[-1], rows)
        joined = broadcast_batch(kernel, batch, axes[:-1])
        return tensor(field, (*joined, unknowns))
    require_axis(kernel, "b's rows to be a's rows", axes[-2], rows)
    joined = broadcast_batch(kernel, batch, axes[:-2])
    return tensor(field, (*joined, unknowns, axes[-1]))


def _square_solve_rule(kernel: str) -> _Rule:
    """``F[..., N, N]`` against ``F[..., N, K]`` or ``F[..., N]``.

    Parameters
    ----------
    kernel : str
        The kernel's name.

    Returns
    -------
    _Rule
        The rule: the solution has the right-hand side's type, its batch
        axes joined with the matrices'.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type a linear solve with square coefficients.

        Parameters
        ----------
        typing : KernelTyping
            The coefficient and right-hand-side types.

        Returns
        -------
        TypeExpr
            The broadcast batch of solutions on the column axis of the coefficient matrix.
        """
        field, batch, axis = _square(kernel, "a", typing.operands[0])
        return _solution(kernel, field, batch, axis, axis, typing.operands[1])

    return rule


def _lstsq_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` against ``F[..., M, K]`` or ``F[..., M]``, to ``N`` rows.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        ``F[..., N, K]`` or ``F[..., N]``.
    """
    field, batch, rows, columns = _matrices("lstsq", "a", typing.operands[0])
    _real_parameter("lstsq", "rtol", typing.operands[2], batch)
    return _solution("lstsq", field, batch, rows, columns, typing.operands[1])


def _transpose_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` to ``F[..., N, M]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The transposed type.
    """
    field, batch, rows, columns = _matrices("transpose", "a", typing.operands[0])
    return tensor(field, (*batch, columns, rows))


def _adjoint_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` to ``F[..., N, M]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The conjugate-transposed type.
    """
    field, batch, rows, columns = _matrices("adjoint", "a", typing.operands[0])
    return tensor(field, (*batch, columns, rows))


def _diag_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., N]`` to ``F[..., N, N]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The diagonal matrices' type.
    """
    field, batch, axis = _vectors("diag", "v", typing.operands[0])
    return tensor(field, (*batch, axis, axis))


def _diagonal_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` to ``F[..., K]``, ``K`` the shorter of ``M`` and ``N``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The diagonals' type.
    """
    field, batch, rows, columns = _matrices("diagonal", "a", typing.operands[0])
    return tensor(field, (*batch, smaller_axis("diagonal", rows, columns)))


def _trace_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., N, N]`` to ``F[...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The traces' type.
    """
    field, batch, _ = _square("trace", "a", typing.operands[0])
    return tensor(field, batch)


def _outer_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M]`` and ``F[..., N]`` to ``F[..., M, N]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The outer products' type.
    """
    field, left_batch, rows = _vectors("outer", "u", typing.operands[0])
    other, right_batch, columns = _vectors("outer", "v", typing.operands[1])
    same_field("outer", field, other)
    batch = broadcast_batch("outer", left_batch, right_batch)
    return tensor(field, (*batch, rows, columns))


def _kron_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., A, B]`` and ``F[..., C, D]`` to ``F[..., A * C, B * D]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The Kronecker products' type, over product axes.
    """
    field, left_batch, a, b = _matrices("kron", "a", typing.operands[0])
    other, right_batch, c, d = _matrices("kron", "b", typing.operands[1])
    same_field("kron", field, other)
    batch = broadcast_batch("kron", left_batch, right_batch)
    return tensor(
        field,
        (*batch, product_dimension("kron", a, c), product_dimension("kron", b, d)),
    )


def _scalar_rule(kernel: str, real: bool) -> _Rule:
    """``F[..., N, N]`` to one number per matrix.

    Parameters
    ----------
    kernel : str
        The kernel's name.
    real : bool
        Whether the number is real whatever the field.

    Returns
    -------
    _Rule
        The rule.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type a matrix statistic with scalar results.

        Parameters
        ----------
        typing : KernelTyping
            The coefficient field and matrix batch axes.

        Returns
        -------
        TypeExpr
            One scalar on each batch position, real when the statistic returns a norm.
        """
        field, batch, _ = _square(kernel, "a", typing.operands[0])
        return tensor(REAL if real else field, batch)

    return rule


def _slogdet_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., N, N]`` to ``{sign : F[...], logabs : Real[...]}``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The record of signs (unit-modulus phases for a complex field) and
        log absolute determinants.
    """
    field, batch, _ = _square("slogdet", "a", typing.operands[0])
    return record(sign=tensor(field, batch), logabs=tensor(REAL, batch))


def _eigh_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., N, N]`` to ``{values : Real[..., N], vectors : F[..., N, N]}``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The record of real eigenvalues and eigenvectors in columns.
    """
    field, batch, axis = _square("eigh", "a", typing.operands[0])
    return record(
        values=tensor(REAL, (*batch, axis)),
        vectors=tensor(field, (*batch, axis, axis)),
    )


def _eigvalsh_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., N, N]`` to ``Real[..., N]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The eigenvalues' type.
    """
    _, batch, axis = _square("eigvalsh", "a", typing.operands[0])
    return tensor(REAL, (*batch, axis))


def _svd_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` to ``{u, s, v}``.

    The reduced decomposition has ``u : F[..., M, K]``, ``s : Real[..., K]``
    and ``v : F[..., N, K]`` for ``K`` the shorter of ``M`` and ``N``; the
    full one has ``u : F[..., M, M]`` and ``v : F[..., N, N]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types and the ``full`` option.

    Returns
    -------
    TypeExpr
        The record of left singular vectors, singular values in descending
        order, and right singular vectors, all in columns.
    """
    field, batch, rows, columns = _matrices("svd", "a", typing.operands[0])
    rank = smaller_axis("svd", rows, columns)
    full = bool(typing.options["full"])
    return record(
        u=tensor(field, (*batch, rows, rows if full else rank)),
        s=tensor(REAL, (*batch, rank)),
        v=tensor(field, (*batch, columns, columns if full else rank)),
    )


def _svdvals_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` to ``Real[..., K]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The singular values' type.
    """
    _, batch, rows, columns = _matrices("svdvals", "a", typing.operands[0])
    return tensor(REAL, (*batch, smaller_axis("svdvals", rows, columns)))


def _qr_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` to ``{q, r}``.

    The reduced factorization has ``q : F[..., M, K]`` and
    ``r : F[..., K, N]``; the complete one ``q : F[..., M, M]`` and
    ``r : F[..., M, N]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types and the ``mode`` option.

    Returns
    -------
    TypeExpr
        The record of the orthonormal and the upper-triangular factor.
    """
    field, batch, rows, columns = _matrices("qr", "a", typing.operands[0])
    inner = (
        rows
        if typing.options["mode"] == "complete"
        else (smaller_axis("qr", rows, columns))
    )
    return record(
        q=tensor(field, (*batch, rows, inner)),
        r=tensor(field, (*batch, inner, columns)),
    )


def _pinv_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` with a real ``rtol`` to ``F[..., N, M]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The pseudo-inverses' type.
    """
    field, batch, rows, columns = _matrices("pinv", "a", typing.operands[0])
    joined = _real_parameter("pinv", "rtol", typing.operands[1], batch)
    return tensor(field, (*joined, columns, rows))


def _matrix_rank_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` with a real ``rtol`` to ``Int[...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The ranks' type.
    """
    _, batch, _, _ = _matrices("matrix_rank", "a", typing.operands[0])
    joined = _real_parameter("matrix_rank", "rtol", typing.operands[1], batch)
    return tensor(INT, joined)


def _powm_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., N, N]`` with a real exponent to ``F[..., N, N]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The powers' type.
    """
    field, batch, axis = _square("powm_spd", "a", typing.operands[0])
    joined = _real_parameter("powm_spd", "p", typing.operands[1], batch)
    return tensor(field, (*joined, axis, axis))


def _vector_norm_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., N]`` to ``Real[...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The norms' type.

    Raises
    ------
    KernelTypeError
        If the order of the vector norm is NaN.
    """
    _, batch, _ = _vectors("vector_norm", "v", typing.operands[0])
    if math.isnan(_order("vector_norm", typing.options["ord"])):
        raise KernelTypeError(
            "kernel:vector_norm:option", "vector_norm's ord is a number, not nan"
        )
    return tensor(REAL, batch)


def _matrix_norm_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` to ``Real[...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The norms' type.
    """
    _, batch, _, _ = _matrices("matrix_norm", "a", typing.operands[0])
    return tensor(REAL, batch)


def _cond_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., M, N]`` to ``Real[...]``, square unless the norm is spectral.

    The spectral condition number is the ratio of the extreme singular
    values of any matrix; the others multiply the norms of the matrix and
    its inverse, which only a square matrix has.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types and the ``ord`` option.

    Returns
    -------
    TypeExpr
        The condition numbers' type.
    """
    _, batch, rows, columns = _matrices("cond", "a", typing.operands[0])
    order = typing.options["ord"]
    if order not in ("2", "-2"):
        require_axis("cond", f"a to be square for ord {order!r}", columns, rows)
    return tensor(REAL, batch)


def _order(kernel: str, order: object) -> float:
    """Read a vector norm's order.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    order : object
        The ``ord`` option, a decimal or ``inf`` / ``-inf``.

    Returns
    -------
    float
        The order.

    Raises
    ------
    KernelTypeError
        If the option is not a number.
    """
    try:
        return float(str(order))
    except ValueError as error:
        raise KernelTypeError(
            f"kernel:{kernel}:option",
            f"{kernel}'s ord is a number, inf or -inf, not {order!r}",
        ) from error


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------


def _operand(call: KernelCall, position: int) -> torch.Tensor:
    """A required operand of a call.

    Parameters
    ----------
    call : KernelCall
        The call.
    position : int
        The operand's position.

    Returns
    -------
    torch.Tensor
        The operand.
    """
    operand = call.operands[position]
    assert operand is not None
    return operand


def _floating(*operands: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Promote operands to their common floating or complex dtype.

    Parameters
    ----------
    *operands : torch.Tensor
        The operands.

    Returns
    -------
    tuple[torch.Tensor, ...]
        The operands in one floating or complex dtype.
    """
    dtype = operands[0].dtype
    for operand in operands[1:]:
        dtype = torch.promote_types(dtype, operand.dtype)
    if not (dtype.is_floating_point or dtype.is_complex):
        dtype = torch.get_default_dtype()
    return tuple(
        operand if operand.dtype == dtype else operand.to(dtype=dtype)
        for operand in operands
    )


def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    """The real dtype of a floating or complex dtype.

    Parameters
    ----------
    dtype : torch.dtype
        A floating or complex dtype.

    Returns
    -------
    torch.dtype
        Its real counterpart.
    """
    return torch.empty((), dtype=dtype).real.dtype


def _parameter(call: KernelCall, position: int, like: torch.Tensor) -> torch.Tensor:
    """A real parameter operand in the real dtype of a matrix operand.

    Parameters
    ----------
    call : KernelCall
        The call.
    position : int
        The parameter's position.
    like : torch.Tensor
        The matrices it accompanies.

    Returns
    -------
    torch.Tensor
        The parameter, on the matrices' device and in their real dtype.
    """
    return _operand(call, position).to(
        device=like.device, dtype=_real_dtype(like.dtype)
    )


def _require(valid: torch.Tensor, kernel: str, detail: str) -> None:
    """Refuse an input the kernel has no value for.

    The check goes through [`demand`][quivers._positions.demand], so under
    an evaluation at many positions it is recorded per position instead of
    branching on a tensor.

    Parameters
    ----------
    valid : torch.Tensor
        Whether the input has a value, as a boolean tensor.
    kernel, detail : str
        For the diagnostic.

    Raises
    ------
    SingularSystem
        If ``valid`` fails.
    """
    demand(valid, lambda: SingularSystem(kernel, detail))


type _Reporting = Callable[..., tuple[torch.Tensor, torch.Tensor]]
"""A factorization returning its result and an error code per matrix."""


def _factored(
    factorization: _Reporting,
    kernel: str,
    detail: str,
    *operands: torch.Tensor,
) -> torch.Tensor:
    """Run a factorization, refusing a matrix it reports it has no result for.

    Outside an evaluation at many positions the factorization checks its
    own error codes (``check_errors``), in one pass inside torch with no
    host-side reduction; the error it raises is read as the kernel's
    refusal. Within one, the codes are handed to `_require`, which records
    them per position.

    Parameters
    ----------
    factorization : _Reporting
        A ``torch.linalg.*_ex`` function.
    kernel, detail : str
        For the diagnostic.
    *operands : torch.Tensor
        Its operands.

    Returns
    -------
    torch.Tensor
        Its result.

    Raises
    ------
    SingularSystem
        If the factorization reports an error for a matrix.
    """
    if evaluating():
        result, info = factorization(*operands)
        _require((info == 0).all(), kernel, detail)
        return result
    return checked_factorization(
        factorization, operands, lambda: SingularSystem(kernel, detail)
    )


type _NativeFinite = Callable[[torch.Tensor], bool]


@cache
def _native_finite() -> _NativeFinite | None:
    """Locate the shipped binary64 finiteness predicate.

    Returns
    -------
    callable or None
        The CPU predicate when the installed native library provides it.
    """
    try:
        return cast(
            _NativeFinite,
            _native_library.native_operator("quivers_linalg", "all_finite"),
        )
    except AttributeError, ImportError, OSError, RuntimeError:
        return None


def _finite(kernel: str, result: torch.Tensor, detail: str) -> torch.Tensor:
    """Require a result to be finite.

    Parameters
    ----------
    kernel, detail : str
        For the diagnostic.
    result : torch.Tensor
        The result.

    Returns
    -------
    torch.Tensor
        The result.

    Raises
    ------
    SingularSystem
        If an entry is infinite or NaN.
    """
    # The extrema are checked without differentiating a validation step.
    # A NaN propagates through aminmax and fails its comparison.
    if result.numel() == 0:
        return result
    values = result.detach()
    # LAPACK commonly returns column-major matrices. The CPU all-axis
    # aminmax would copy their strided views before reading them. An
    # extrema check can read the transpose in storage order instead.
    if values.device.type == "cpu" and values.ndim >= 2 and not values.is_contiguous():
        transposed = values.transpose(-2, -1)
        if transposed.is_contiguous():
            values = transposed
    if (
        type(values) is torch.Tensor
        and values.device.type == "cpu"
        and values.layout == torch.strided
        and values.dtype == torch.float64
        # The native operation returns a Python bool. An ATen recording
        # needs the tensor comparisons below to guard a later replay.
        and not recording_aten()
        and values.is_contiguous()
        and not values.is_neg()
        and not torch.is_grad_enabled()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
    ):
        native = _native_finite()
        if native is not None:
            if not opaque_call(native, values):
                raise SingularSystem(kernel, detail)
            return result
    real = torch.view_as_real(values) if values.is_complex() else values
    least, greatest = torch.aminmax(real)
    _require((least > -math.inf) & (greatest < math.inf), kernel, detail)
    return result


def _vector_rhs(matrix: torch.Tensor, rhs: torch.Tensor) -> bool:
    """Whether a right-hand side is a tensor of vectors for the matrices.

    Parameters
    ----------
    matrix, rhs : torch.Tensor
        The operands.

    Returns
    -------
    bool
        Whether ``rhs`` has one axis, or exactly the axes of ``matrix``
        without its last.
    """
    return rhs.dim() == 1 or rhs.shape == matrix.shape[:-1]


def _with_rhs(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    solve: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Apply a matrix-right-hand-side solver to vectors or matrices.

    Parameters
    ----------
    matrix, rhs : torch.Tensor
        The systems and their right-hand sides.
    solve : Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        A solver of ``matrix x = rhs`` for a tensor of matrices ``rhs``.

    Returns
    -------
    torch.Tensor
        The solutions, as vectors when ``rhs`` holds vectors.
    """
    if _vector_rhs(matrix, rhs):
        return solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
    return solve(matrix, rhs)


def _cholesky(call: KernelCall) -> torch.Tensor:
    """The lower Cholesky factor, reading the lower triangle.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The factors.

    Raises
    ------
    SingularSystem
        If a matrix is not numerically positive definite.
    """
    (matrix,) = _floating(_operand(call, 0))
    return _factored(
        torch.linalg.cholesky_ex,
        "cholesky",
        "a leading minor of the matrix is not positive definite",
        matrix,
    )


def _solve(call: KernelCall) -> torch.Tensor:
    """The solution of ``a x = b`` by LU with partial pivoting.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The solutions.

    Raises
    ------
    SingularSystem
        If a matrix is singular to working precision.
    """
    matrix, rhs = _floating(_operand(call, 0), _operand(call, 1))

    def solve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Solve a square system and check its factorization status.

        Parameters
        ----------
        a : torch.Tensor
            The coefficient matrices.
        b : torch.Tensor
            The right-hand sides.

        Returns
        -------
        torch.Tensor
            The solution of each batch member.
        """
        return _factored(torch.linalg.solve_ex, "solve", "the matrix is singular", a, b)

    solution = (
        solve(matrix, rhs)
        if matrix.ndim == 2 and rhs.ndim == 1
        else _with_rhs(matrix, rhs, solve)
    )
    return _finite("solve", solution, "the matrix is singular to working precision")


def _nonzero_diagonal(kernel: str, factor: torch.Tensor) -> None:
    """Require a triangular factor to have no zero on its diagonal.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    factor : torch.Tensor
        Triangular matrices.

    Raises
    ------
    SingularSystem
        If a diagonal entry is zero, which makes the factor singular.
    """
    if known_lower_cholesky(factor):
        return
    _require(
        (torch.diagonal(factor, dim1=-2, dim2=-1) != 0).all(),
        kernel,
        "the triangular factor has a zero on its diagonal",
    )


def _triangular_solve(call: KernelCall) -> torch.Tensor:
    """The solution of ``a x = b`` for triangular ``a`` by substitution.

    Parameters
    ----------
    call : KernelCall
        The call, with the ``lower`` and ``unit_diagonal`` options.

    Returns
    -------
    torch.Tensor
        The solutions. Only the declared triangle of ``a`` is read, and with
        ``unit_diagonal`` its diagonal is taken to be ones.

    Raises
    ------
    SingularSystem
        If a factor without a unit diagonal has a zero on its diagonal.
    """
    matrix, rhs = _floating(_operand(call, 0), _operand(call, 1))
    unit = bool(call.options["unit_diagonal"])
    if not unit:
        _nonzero_diagonal("triangular_solve", matrix)
    upper = not bool(call.options["lower"])

    def solve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Solve a triangular system.

        Parameters
        ----------
        a : torch.Tensor
            The coefficient matrices.
        b : torch.Tensor
            The right-hand sides.

        Returns
        -------
        torch.Tensor
            The solutions under the selected triangle and diagonal convention.
        """
        return torch.linalg.solve_triangular(a, b, upper=upper, unitriangular=unit)

    return _finite(
        "triangular_solve",
        _with_rhs(matrix, rhs, solve),
        "the triangular factor is singular to working precision",
    )


def _cholesky_solve(call: KernelCall) -> torch.Tensor:
    """The solution of ``(l l^*) x = b`` from a Cholesky factor ``l``.

    Parameters
    ----------
    call : KernelCall
        The call, with the ``lower`` option saying which triangle holds the
        factor.

    Returns
    -------
    torch.Tensor
        The solutions.

    Raises
    ------
    SingularSystem
        If the factor has a zero on its diagonal.
    """
    factor, rhs = _floating(_operand(call, 0), _operand(call, 1))
    _nonzero_diagonal("cholesky_solve", factor)
    upper = not bool(call.options["lower"])

    def solve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Solve a linear system from its Cholesky factor.

        Parameters
        ----------
        a : torch.Tensor
            The Cholesky factors in the selected triangle.
        b : torch.Tensor
            The right-hand sides.

        Returns
        -------
        torch.Tensor
            The solutions for the matrices represented by the factors.
        """
        if (
            type(a) is torch.Tensor
            and type(b) is torch.Tensor
            and a.device.type == "cpu"
            and a.dtype == torch.float64
            and a.layout == b.layout == torch.strided
            and a.ndim == b.ndim == 2
            and a.shape[-1] >= 128
            and not torch.is_grad_enabled()
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad._current_level < 0
        ):
            transpose = a.mT
            if a.is_contiguous() or transpose.is_contiguous():
                # POTRS applies these two substitutions after copying the
                # factor. The triangular solves can borrow either layout.
                first, second = (transpose, a) if upper else (a, transpose)
                middle = torch.linalg.solve_triangular(first, b, upper=False)
                return torch.linalg.solve_triangular(second, middle, upper=True)
        return torch.cholesky_solve(b, a, upper=upper)

    return _finite(
        "cholesky_solve",
        _with_rhs(factor, rhs, solve),
        "the factor is singular to working precision",
    )


def _inverse(call: KernelCall) -> torch.Tensor:
    """The inverse of each matrix.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The inverses.

    Raises
    ------
    SingularSystem
        If a matrix is singular.
    """
    (matrix,) = _floating(_operand(call, 0))
    inverse = _factored(
        torch.linalg.inv_ex, "inverse", "the matrix is singular", matrix
    )
    return _finite("inverse", inverse, "the matrix is singular to working precision")


def _det(call: KernelCall) -> torch.Tensor:
    """The determinant of each matrix.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The determinants.
    """
    (matrix,) = _floating(_operand(call, 0))
    return torch.linalg.det(matrix)


def _slogdet(call: KernelCall) -> tuple[torch.Tensor, torch.Tensor]:
    """The sign and log absolute determinant of each matrix.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The signs and the log absolute values.

    Raises
    ------
    SingularSystem
        If a matrix is singular, whose log absolute determinant is
        negative infinity.
    """
    (matrix,) = _floating(_operand(call, 0))
    sign, logabs = torch.linalg.slogdet(matrix)
    _finite("slogdet", logabs, "the matrix is singular")
    return sign, logabs


def _logdet_pd(call: KernelCall) -> torch.Tensor:
    """The log determinant of each positive-definite matrix, from its factor.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        ``2 sum log diag(l)`` for the Cholesky factor ``l``.

    Raises
    ------
    SingularSystem
        If a matrix is not numerically positive definite.
    """
    (matrix,) = _floating(_operand(call, 0))
    factor = _factored(
        torch.linalg.cholesky_ex,
        "logdet_pd",
        "the matrix is not positive definite",
        matrix,
    )
    return 2 * torch.log(torch.diagonal(factor, dim1=-2, dim2=-1).real).sum(-1)


def _eigh(call: KernelCall) -> tuple[torch.Tensor, torch.Tensor]:
    """The eigenvalues, ascending, and orthonormal eigenvectors in columns.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The values and the vectors.

    Raises
    ------
    SingularSystem
        If the iteration does not converge.
    """
    (matrix,) = _floating(_operand(call, 0))
    try:
        values, vectors = torch.linalg.eigh(matrix)
    except torch.linalg.LinAlgError as error:
        raise SingularSystem(
            "eigh", f"the eigenvalue iteration failed: {error}"
        ) from error
    return values, vectors


def _eigvalsh(call: KernelCall) -> torch.Tensor:
    """The eigenvalues of each self-adjoint matrix, ascending.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The eigenvalues.

    Raises
    ------
    SingularSystem
        If the iteration does not converge.
    """
    (matrix,) = _floating(_operand(call, 0))
    try:
        return torch.linalg.eigvalsh(matrix)
    except torch.linalg.LinAlgError as error:
        raise SingularSystem(
            "eigvalsh", f"the eigenvalue iteration failed: {error}"
        ) from error


def _svd(call: KernelCall) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The singular value decomposition ``a = u diag(s) v^*``.

    Parameters
    ----------
    call : KernelCall
        The call, with the ``full`` option.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``u``, ``s`` in descending order, and ``v`` (not its adjoint).

    Raises
    ------
    SingularSystem
        If the iteration does not converge.
    """
    (matrix,) = _floating(_operand(call, 0))
    try:
        u, s, vh = torch.linalg.svd(matrix, full_matrices=bool(call.options["full"]))
    except torch.linalg.LinAlgError as error:
        raise SingularSystem("svd", f"the iteration failed: {error}") from error
    return u, s, vh.mH


def _svdvals(call: KernelCall) -> torch.Tensor:
    """The singular values in descending order.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The singular values.

    Raises
    ------
    SingularSystem
        If the iteration does not converge.
    """
    (matrix,) = _floating(_operand(call, 0))
    try:
        return torch.linalg.svdvals(matrix)
    except torch.linalg.LinAlgError as error:
        raise SingularSystem("svdvals", f"the iteration failed: {error}") from error


def _qr(call: KernelCall) -> tuple[torch.Tensor, torch.Tensor]:
    """The QR factorization by Householder reflections.

    Parameters
    ----------
    call : KernelCall
        The call, with the ``mode`` option.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``q`` with orthonormal columns and upper-triangular ``r``.
    """
    (matrix,) = _floating(_operand(call, 0))
    q, r = torch.linalg.qr(matrix, mode=str(call.options["mode"]))
    return q, r


def _pinv(call: KernelCall) -> torch.Tensor:
    """The Moore-Penrose pseudo-inverse, cutting small singular values.

    Parameters
    ----------
    call : KernelCall
        The call: the matrices and ``rtol``; singular values below ``rtol``
        times the largest are treated as zero.

    Returns
    -------
    torch.Tensor
        The pseudo-inverses.
    """
    (matrix,) = _floating(_operand(call, 0))
    rtol = _parameter(call, 1, matrix)
    return torch.linalg.pinv(
        matrix, rtol=rtol, hermitian=bool(call.options["hermitian"])
    )


def _lstsq(call: KernelCall) -> torch.Tensor:
    """The minimum-norm least-squares solution through the pseudo-inverse.

    Parameters
    ----------
    call : KernelCall
        The call: matrices, right-hand sides, and ``rtol``.

    Returns
    -------
    torch.Tensor
        ``pinv(a, rtol) b``.
    """
    matrix, rhs = _floating(_operand(call, 0), _operand(call, 1))
    rtol = _parameter(call, 2, matrix)
    inverse = torch.linalg.pinv(matrix, rtol=rtol)
    if _vector_rhs(matrix, rhs):
        return (inverse @ rhs.unsqueeze(-1)).squeeze(-1)
    return inverse @ rhs


def _matrix_rank(call: KernelCall) -> torch.Tensor:
    """The number of singular values above ``rtol`` times the largest.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The ranks, as integers.
    """
    (matrix,) = _floating(_operand(call, 0))
    rtol = _parameter(call, 1, matrix)
    return torch.linalg.matrix_rank(matrix, rtol=rtol)


def _matrix_power(call: KernelCall) -> torch.Tensor:
    """The integer power of each matrix, through its inverse when negative.

    Parameters
    ----------
    call : KernelCall
        The call, with the exponent ``n``.

    Returns
    -------
    torch.Tensor
        ``a^n``, the identity for ``n = 0``.

    Raises
    ------
    SingularSystem
        If ``n`` is negative and a matrix is singular.
    """
    (matrix,) = _floating(_operand(call, 0))
    power = int(call.options["n"])
    if power < 0:
        inverse = _factored(
            torch.linalg.inv_ex,
            "matrix_power",
            "a negative power of a singular matrix",
            matrix,
        )
        return torch.linalg.matrix_power(inverse, -power)
    return torch.linalg.matrix_power(matrix, power)


def _expm(call: KernelCall) -> torch.Tensor:
    """The matrix exponential by scaling and squaring with Padé approximants.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        ``exp(a)``.

    Raises
    ------
    SingularSystem
        If the exponential overflows.
    """
    (matrix,) = _floating(_operand(call, 0))
    return _finite("expm", torch.linalg.matrix_exp(matrix), "the exponential overflows")


class _SpectralFunction(torch.autograd.Function):
    """``f(a) = v diag(f(w)) v^*`` for a positive-definite ``a = v diag(w) v^*``.

    The backward pass is the Daleckii-Krein formula: with ``g`` the
    incoming gradient projected onto the eigenbasis, the gradient is
    ``v (L o g) v^*`` where ``L[i, j]`` is the divided difference
    ``(f(w_i) - f(w_j)) / (w_i - w_j)``, and ``f'(w_i)`` where the two
    eigenvalues coincide. It is defined at repeated eigenvalues, where the
    derivative of ``eigh`` itself is not. The eigenvalues are returned as
    a second, non-differentiable output so the caller can require them to
    be positive without a second decomposition; the vectorizing rule is
    generated, so the function runs under ``torch.func.vmap``.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(  # type: ignore[override]
        matrix: torch.Tensor, exponent: torch.Tensor, kind: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the function to the eigenvalues.

        Parameters
        ----------
        matrix : torch.Tensor
            Self-adjoint matrices.
        exponent : torch.Tensor
            The exponent of ``"pow"``; unused by the other kinds.
        kind : str
            ``"log"``, ``"sqrt"`` or ``"pow"``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            The function of each matrix, then its eigenvalues, eigenvectors,
            mapped eigenvalues, and the derivative at each eigenvalue.
        """
        values, vectors = torch.linalg.eigh(matrix)
        mapped, slopes = _spectral(values, exponent, kind)
        result = (vectors * mapped.unsqueeze(-2).to(vectors.dtype)) @ vectors.mH
        return result, values, vectors, mapped, slopes

    @staticmethod
    def setup_context(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        inputs: tuple[torch.Tensor, torch.Tensor, str],
        output: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ],
    ) -> None:
        """Keep what the derivative reads.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            The autograd context.
        inputs : tuple[torch.Tensor, torch.Tensor, str]
            The matrices, the exponent, and the kind.
        output : tuple[torch.Tensor, ...]
            The forward outputs.
        """
        _, exponent, kind = inputs
        _, values, vectors, mapped, slopes = output
        ctx.mark_non_differentiable(values, vectors, mapped, slopes)
        ctx.save_for_backward(values, vectors, mapped, slopes, exponent)
        ctx.kind = kind  # type: ignore[attr-defined]

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad: torch.Tensor,
        *_: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, None]:
        """The Daleckii-Krein derivative.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            The autograd context.
        grad : torch.Tensor
            The gradient of the function's value.
        *_ : torch.Tensor
            The gradients of the non-differentiable outputs.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None, None]
            The gradients of the matrices and of the exponent.
        """
        values, vectors, mapped, slopes, exponent = ctx.saved_tensors  # type: ignore[attr-defined]
        kind = ctx.kind  # type: ignore[attr-defined]
        symmetric = (grad + grad.mH) / 2
        projected = vectors.mH @ symmetric @ vectors
        gaps = values.unsqueeze(-1) - values.unsqueeze(-2)
        differences = mapped.unsqueeze(-1) - mapped.unsqueeze(-2)
        scale = values.abs().amax(dim=-1, keepdim=True).unsqueeze(-1)
        close = gaps.abs() <= 64 * torch.finfo(values.dtype).eps * scale
        mean_slope = (slopes.unsqueeze(-1) + slopes.unsqueeze(-2)) / 2
        divided = torch.where(
            close, mean_slope, differences / torch.where(close, 1, gaps)
        )
        matrix_grad = vectors @ (divided.to(projected.dtype) * projected) @ vectors.mH
        exponent_grad = None
        if kind == "pow" and ctx.needs_input_grad[1]:  # type: ignore[attr-defined]
            weights = mapped * torch.log(values)
            diagonal = torch.diagonal(projected, dim1=-2, dim2=-1).real
            exponent_grad = (weights * diagonal).sum(-1)
            exponent_grad = exponent_grad.sum_to_size(exponent.shape)
        return matrix_grad, exponent_grad, None


def _spectral(
    values: torch.Tensor, exponent: torch.Tensor, kind: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """A spectral function and its derivative at positive eigenvalues.

    Parameters
    ----------
    values : torch.Tensor
        Positive eigenvalues.
    exponent : torch.Tensor
        The exponent of ``"pow"``, broadcast over the batch.
    kind : str
        ``"log"``, ``"sqrt"`` or ``"pow"``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``f(values)`` and ``f'(values)``.
    """
    if kind == "log":
        return torch.log(values), 1 / values
    if kind == "sqrt":
        root = torch.sqrt(values)
        return root, 1 / (2 * root)
    power = exponent.unsqueeze(-1)
    return values**power, power * values ** (power - 1)


def _spectral_kernel(kind: str) -> _Implementation:
    """The implementation of one spectral function of positive-definite matrices.

    Parameters
    ----------
    kind : str
        ``"log"``, ``"sqrt"`` or ``"pow"``.

    Returns
    -------
    _Implementation
        The implementation.
    """

    def implementation(call: KernelCall) -> torch.Tensor:
        """Evaluate the matrix function using a positive spectrum.

        Parameters
        ----------
        call : KernelCall
            The matrix and the scalar exponent for a matrix power.

        Returns
        -------
        torch.Tensor
            The matrix after applying the function to its eigenvalues.

        Raises
        ------
        SingularSystem
            If the eigenvalue iteration fails or the matrix is not positive definite.
        """
        (matrix,) = _floating(_operand(call, 0))
        exponent = (
            _parameter(call, 1, matrix)
            if kind == "pow"
            else torch.zeros((), dtype=_real_dtype(matrix.dtype), device=matrix.device)
        )
        name = {"log": "logm_spd", "sqrt": "sqrtm_spd", "pow": "powm_spd"}[kind]
        try:
            outputs = _SpectralFunction.apply(matrix, exponent, kind)
        except torch.linalg.LinAlgError as error:
            raise SingularSystem(
                name, f"the eigenvalue iteration failed: {error}"
            ) from error
        assert isinstance(outputs, tuple)
        result, values = outputs[0], outputs[1]
        _require((values > 0).all(), name, "the matrix is not positive definite")
        return result

    return implementation


def _vector_norm(call: KernelCall) -> torch.Tensor:
    """The ``ord``-norm of each vector.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The norms.
    """
    (vector,) = _floating(_operand(call, 0))
    return torch.linalg.vector_norm(
        vector, ord=_order("vector_norm", call.options["ord"]), dim=-1
    )


_ORDERS: dict[str, str | float] = {
    "fro": "fro",
    "nuc": "nuc",
    "1": 1.0,
    "-1": -1.0,
    "2": 2.0,
    "-2": -2.0,
    "inf": float("inf"),
    "-inf": float("-inf"),
}


def _matrix_norm(call: KernelCall) -> torch.Tensor:
    """The ``ord``-norm of each matrix.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The norms.
    """
    (matrix,) = _floating(_operand(call, 0))
    return torch.linalg.matrix_norm(matrix, ord=_ORDERS[str(call.options["ord"])])


def _cond(call: KernelCall) -> torch.Tensor:
    """The condition number of each matrix in the ``ord``-norm.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The condition numbers; infinite for a singular matrix.
    """
    (matrix,) = _floating(_operand(call, 0))
    return torch.linalg.cond(matrix, p=_ORDERS[str(call.options["ord"])])


def _transpose(call: KernelCall) -> torch.Tensor:
    """Swap the last two axes.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The transposes.
    """
    return _operand(call, 0).transpose(-2, -1)


def _adjoint(call: KernelCall) -> torch.Tensor:
    """Swap the last two axes and conjugate.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The conjugate transposes.
    """
    return _operand(call, 0).mH


def _diag(call: KernelCall) -> torch.Tensor:
    """The diagonal matrices of each vector.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The matrices.
    """
    return torch.diag_embed(_operand(call, 0))


def _diagonal(call: KernelCall) -> torch.Tensor:
    """The main diagonal of each matrix.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The diagonals.
    """
    return torch.diagonal(_operand(call, 0), dim1=-2, dim2=-1)


def _trace(call: KernelCall) -> torch.Tensor:
    """The trace of each matrix.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The traces.
    """
    return torch.diagonal(_operand(call, 0), dim1=-2, dim2=-1).sum(-1)


def _outer(call: KernelCall) -> torch.Tensor:
    """The outer product of each pair of vectors.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        ``u v^T`` (no conjugation).
    """
    left, right = _floating(_operand(call, 0), _operand(call, 1))
    return left.unsqueeze(-1) * right.unsqueeze(-2)


def _kron(call: KernelCall) -> torch.Tensor:
    """The Kronecker product of each pair of matrices.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The block matrices ``[a_ij b]``, rows of ``a`` major.
    """
    left, right = _floating(_operand(call, 0), _operand(call, 1))
    batch = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
    rows_a, columns_a = left.shape[-2:]
    rows_b, columns_b = right.shape[-2:]
    product = left[..., :, None, :, None] * right[..., None, :, None, :]
    return product.expand(*batch, rows_a, rows_b, columns_a, columns_b).reshape(
        *batch, rows_a * rows_b, columns_a * columns_b
    )


# ---------------------------------------------------------------------------
# Transpile spellings
# ---------------------------------------------------------------------------


def _native(
    *path: str,
    module: tuple[tuple[str, ...], str] | None = None,
    keywords: tuple[tuple[str, str], ...] = (),
    constants: tuple[tuple[str, HostOption], ...] = (),
    outputs: tuple[int, ...] = (),
    ranks: tuple[tuple[int, ...], ...] = (),
    positional: tuple[str, ...] = (),
    codes: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = (),
    numeric: tuple[str, ...] = (),
    fields: tuple[tuple[str, ...], ...] = (),
    real_operands: bool = False,
) -> KernelNative:
    """A native spelling.

    Parameters
    ----------
    *path : str
        The function's dotted path, outermost name first.
    module : tuple[tuple[str, ...], str] | None
        The module the path's first name aliases, and that alias, when the
        target's prelude does not import it already.
    keywords : tuple[tuple[str, str], ...]
        Each operand or option passed by keyword, with the target's
        keyword; options not listed are not passed.
    constants : tuple[tuple[str, HostOption], ...]
        Keyword arguments the call always passes.
    outputs : tuple[int, ...]
        For a record result, the position in the native tuple of each
        declared output, in declared order.
    ranks : tuple[tuple[int, ...], ...]
        For a function that takes no batch axes, the ranks each operand may
        have in declared order (empty for any rank).
    positional : tuple[str, ...]
        Options passed by position after the operands, in this order.
    codes : tuple[tuple[str, tuple[tuple[str, int], ...]], ...]
        For a named choice passed by position, the integer of each value.
    numeric : tuple[str, ...]
        Options passed by position as numbers.
    fields : tuple[tuple[str, ...], ...]
        For a record result on a target whose calls have one result, the
        function computing each declared output, in declared order.
    real_operands : bool
        Whether the function takes real operands only.

    Returns
    -------
    KernelNative
        The spelling.
    """
    import_path, alias = module if module is not None else ((), "")
    return KernelNative(
        path=path,
        import_path=import_path,
        import_alias=alias,
        keywords=keywords,
        constants=constants,
        outputs=outputs,
        ranks=ranks,
        positional=positional,
        codes=codes,
        numeric=numeric,
        fields=fields,
        real_operands=real_operands,
    )


_JAX_SCIPY_LINALG = (("jax", "scipy", "linalg"), "jsl")

#: The integer each target helper reads for a matrix norm's order.
_ORDER_CODES: tuple[tuple[str, int], ...] = tuple(
    (order, code)
    for code, order in enumerate(
        ("fro", "nuc", "1", "-1", "2", "-2", "inf", "-inf"), start=1
    )
)

#: The integer each target helper reads for a QR factorization's mode.
_MODE_CODES: tuple[tuple[str, int], ...] = (("reduced", 1), ("complete", 2))

_M = (2,)
_V = (1,)
_RHS = (1, 2)
_NUMBER = (0,)


def _helper(
    target: str,
    name: str,
    ranks: tuple[tuple[int, ...], ...],
    *,
    positional: tuple[str, ...] = (),
    codes: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = (),
    numeric: tuple[str, ...] = (),
    fields: tuple[str, ...] = (),
    real_on_stan: bool = False,
) -> KernelNative:
    """A spelling as a helper the target's runtime file defines.

    Parameters
    ----------
    target : str
        ``"stan"`` or ``"turing"``; a Turing helper reads a named choice as
        a string, where a Stan helper reads its integer code.
    name : str
        The kernel, which names the helper ``qvr_<name>``.
    ranks : tuple[tuple[int, ...], ...]
        The ranks each operand may have.
    positional : tuple[str, ...]
        The options the helper takes after the operands.
    codes : tuple[tuple[str, tuple[tuple[str, int], ...]], ...]
        The integer codes of named choices, which only Stan reads.
    numeric : tuple[str, ...]
        The options passed as numbers.
    fields : tuple[str, ...]
        For a record kernel, its outputs, each computed by the helper
        ``qvr_<name>_<output>``.
    real_on_stan : bool
        Whether Stan's library computes the kernel on real matrices only,
        so its helper takes real tables only; Julia's is generic.

    Returns
    -------
    KernelNative
        The spelling.
    """
    return _native(
        f"qvr_{name}",
        ranks=ranks,
        positional=positional,
        codes=codes if target == "stan" else (),
        numeric=numeric,
        fields=tuple((f"qvr_{name}_{output}",) for output in fields),
        real_operands=real_on_stan and target == "stan",
    )


def _both(
    name: str,
    ranks: tuple[tuple[int, ...], ...],
    *,
    positional: tuple[str, ...] = (),
    codes: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = (),
    numeric: tuple[str, ...] = (),
    fields: tuple[str, ...] = (),
    real_on_stan: bool = False,
) -> dict[str, KernelSpelling]:
    """The Stan and Turing spellings of a kernel as runtime helpers.

    Parameters
    ----------
    name : str
        The kernel.
    ranks, positional, codes, numeric, fields, real_on_stan
        As `_helper` takes them.

    Returns
    -------
    dict[str, KernelSpelling]
        The two spellings.
    """
    return {
        target: _helper(
            target,
            name,
            ranks,
            positional=positional,
            codes=codes,
            numeric=numeric,
            fields=fields,
            real_on_stan=real_on_stan,
        )
        for target in ("stan", "turing")
    }


def _pymc(
    name: str, *, keywords: tuple[str, ...] = (), outputs: int = 0
) -> KernelNative:
    """A PyMC spelling as a helper of its runtime file.

    Parameters
    ----------
    name : str
        The kernel, which names the helper ``_qvr_linalg_<name>``.
    keywords : tuple[str, ...]
        The options the helper takes by keyword, under their own names.
    outputs : int
        For a record kernel, how many outputs the helper returns, in
        declared order.

    Returns
    -------
    KernelNative
        The spelling.
    """
    return _native(
        f"_qvr_linalg_{name}",
        keywords=tuple((option, option) for option in keywords),
        outputs=tuple(range(outputs)),
    )


def _pt(
    *path: str,
    keywords: tuple[tuple[str, str], ...] = (),
    constants: tuple[tuple[str, HostOption], ...] = (),
    outputs: tuple[int, ...] = (),
    ranks: tuple[tuple[int, ...], ...] = (),
) -> KernelNative:
    """A spelling as a PyTensor function, reached through PyMC.

    Parameters
    ----------
    *path : str
        The function's path under ``pytensor.tensor``.
    keywords, constants, outputs, ranks
        As `_native` takes them.

    Returns
    -------
    KernelNative
        The spelling.
    """
    return _native(
        "pymc",
        "pytensorf",
        "pt",
        *path,
        keywords=keywords,
        constants=constants,
        outputs=outputs,
        ranks=ranks,
    )


#: Each kernel's spelling per transpile target. A spelling is recorded only
#: where the target's function computes the kernel exactly with the same
#: options and outputs. The Python targets pass options by keyword and read
#: a record from the tuple a function returns; Stan and Turing call helpers
#: their runtime files define, which read the arrays the program holds and
#: take options by position, and compute each field of a record by its own
#: helper. A function that takes no leading batch axes states its operands'
#: ranks, and a call passing others is refused. A target absent from a
#: kernel's table refuses it with the reason the declaration gives.
_SPELLINGS: dict[str, dict[str, KernelSpelling]] = {
    "adjoint": {
        "pyro": _native("torch", "adjoint"),
        "edward2": _native("tf", "linalg", "adjoint"),
        "pymc": _pymc("adjoint"),
        **_both("adjoint", (_M,)),
    },
    "transpose": {
        "numpyro": _native("jnp", "matrix_transpose"),
        "edward2": _native("tf", "linalg", "matrix_transpose"),
        "pymc": _pt("matrix_transpose"),
        **_both("transpose", (_M,)),
    },
    "diag": {
        "pyro": _native("torch", "diag_embed"),
        "edward2": _native("tf", "linalg", "diag"),
        "pymc": _pt("diag", ranks=(_V,)),
        **_both("diag", (_V,)),
    },
    "diagonal": {
        "edward2": _native("tf", "linalg", "diag_part"),
        "pymc": _pt("diagonal", constants=(("axis1", -2), ("axis2", -1))),
        **_both("diagonal", (_M,)),
    },
    "trace": {
        "edward2": _native("tf", "linalg", "trace"),
        "pymc": _pt("trace", constants=(("axis1", -2), ("axis2", -1))),
        **_both("trace", (_M,)),
    },
    "outer": {
        "pymc": _pymc("outer"),
        **_both("outer", (_V, _V)),
    },
    "kron": {
        "pymc": _pt("linalg", "kron", ranks=(_M, _M)),
        **_both("kron", (_M, _M)),
    },
    "cholesky": {
        "pyro": _native("torch", "linalg", "cholesky"),
        "numpyro": _native("jnp", "linalg", "cholesky"),
        "edward2": _native("tf", "linalg", "cholesky"),
        "pymc": _pt("linalg", "cholesky"),
        **_both("cholesky", (_M,), real_on_stan=True),
    },
    "solve": {
        "pyro": _native("torch", "linalg", "solve"),
        "pymc": _pt("linalg", "solve", ranks=(_M, ())),
        **_both("solve", (_M, _RHS), real_on_stan=True),
    },
    "triangular_solve": {
        "pymc": _pt(
            "linalg",
            "solve_triangular",
            keywords=(("lower", "lower"), ("unit_diagonal", "unit_diagonal")),
            ranks=(_M, ()),
        ),
        **_both(
            "triangular_solve",
            (_M, _RHS),
            positional=("lower", "unit_diagonal"),
            numeric=("lower", "unit_diagonal"),
            real_on_stan=True,
        ),
    },
    "cholesky_solve": {
        "pymc": _pymc("cholesky_solve", keywords=("lower",)),
        **_both(
            "cholesky_solve",
            (_M, _RHS),
            positional=("lower",),
            numeric=("lower",),
            real_on_stan=True,
        ),
    },
    "inverse": {
        "pyro": _native("torch", "linalg", "inv"),
        "numpyro": _native("jnp", "linalg", "inv"),
        "edward2": _native("tf", "linalg", "inv"),
        "pymc": _pt("linalg", "inv"),
        "bugs": _native("inverse", ranks=(_M,)),
        "jags": _native("inverse", ranks=(_M,)),
        **_both("inverse", (_M,), real_on_stan=True),
    },
    "det": {
        "pyro": _native("torch", "linalg", "det"),
        "numpyro": _native("jnp", "linalg", "det"),
        "edward2": _native("tf", "linalg", "det"),
        "pymc": _pt("linalg", "det"),
        **_both("det", (_M,), real_on_stan=True),
    },
    "logdet_pd": {
        "pyro": _native("torch", "logdet"),
        "edward2": _native("tf", "linalg", "logdet"),
        "pymc": _pymc("logdet_pd"),
        **_both("logdet_pd", (_M,)),
    },
    "eigvalsh": {
        "pyro": _native("torch", "linalg", "eigvalsh"),
        "numpyro": _native("jnp", "linalg", "eigvalsh"),
        "edward2": _native("tf", "linalg", "eigvalsh"),
        "pymc": _pt("linalg", "eigvalsh"),
        **_both("eigvalsh", (_M,)),
    },
    "svd": {
        "pymc": _pymc("svd", keywords=("full",), outputs=3),
        **_both(
            "svd",
            (_M,),
            positional=("full",),
            numeric=("full",),
            fields=("u", "s", "v"),
        ),
    },
    "svdvals": {
        "pyro": _native("torch", "linalg", "svdvals"),
        "numpyro": _native("jnp", "linalg", "svdvals"),
        "pymc": _pt("linalg", "svd", constants=(("compute_uv", False),)),
        **_both("svdvals", (_M,)),
    },
    "slogdet": {
        "pyro": _native("torch", "linalg", "slogdet", outputs=(0, 1)),
        "numpyro": _native("jnp", "linalg", "slogdet", outputs=(0, 1)),
        "edward2": _native("tf", "linalg", "slogdet", outputs=(0, 1)),
        "pymc": _pt("linalg", "slogdet", outputs=(0, 1)),
        **_both("slogdet", (_M,), fields=("sign", "logabs"), real_on_stan=True),
    },
    "eigh": {
        "pyro": _native("torch", "linalg", "eigh", outputs=(0, 1)),
        "numpyro": _native("jnp", "linalg", "eigh", outputs=(0, 1)),
        "edward2": _native("tf", "linalg", "eigh", outputs=(0, 1)),
        "pymc": _pt("linalg", "eigh", outputs=(0, 1)),
        **_both("eigh", (_M,), fields=("values", "vectors"), real_on_stan=True),
    },
    "qr": {
        "pyro": _native(
            "torch", "linalg", "qr", keywords=(("mode", "mode"),), outputs=(0, 1)
        ),
        "numpyro": _native(
            "jnp", "linalg", "qr", keywords=(("mode", "mode"),), outputs=(0, 1)
        ),
        "pymc": _pt("linalg", "qr", keywords=(("mode", "mode"),), outputs=(0, 1)),
        **_both(
            "qr",
            (_M,),
            positional=("mode",),
            codes=(("mode", _MODE_CODES),),
            fields=("q", "r"),
            real_on_stan=True,
        ),
    },
    "pinv": {
        "pyro": _native(
            "torch",
            "linalg",
            "pinv",
            keywords=(("rtol", "rtol"), ("hermitian", "hermitian")),
        ),
        "numpyro": _native(
            "jnp",
            "linalg",
            "pinv",
            keywords=(("rtol", "rtol"), ("hermitian", "hermitian")),
        ),
        "pymc": _pymc("pinv", keywords=("hermitian",)),
        **_both(
            "pinv",
            (_M, _NUMBER),
            positional=("hermitian",),
            numeric=("hermitian",),
        ),
    },
    "lstsq": {
        "pymc": _pymc("lstsq"),
        **_both("lstsq", (_M, _RHS, _NUMBER)),
    },
    "matrix_rank": {
        "pyro": _native("torch", "linalg", "matrix_rank", keywords=(("rtol", "rtol"),)),
        "pymc": _pymc("matrix_rank"),
        **_both("matrix_rank", (_M, _NUMBER)),
    },
    "matrix_power": {
        "pyro": _native("torch", "linalg", "matrix_power", keywords=(("n", "n"),)),
        "numpyro": _native("jnp", "linalg", "matrix_power", keywords=(("n", "n"),)),
        "pymc": _pt("linalg", "matrix_power", keywords=(("n", "n"),), ranks=(_M,)),
        **_both("matrix_power", (_M,), positional=("n",), real_on_stan=True),
    },
    "expm": {
        "pyro": _native("torch", "linalg", "matrix_exp"),
        "numpyro": _native("jsl", "expm", module=_JAX_SCIPY_LINALG),
        "edward2": _native("tf", "linalg", "expm"),
        "pymc": _pt("linalg", "expm"),
        **_both("expm", (_M,), real_on_stan=True),
    },
    "logm_spd": {
        "pymc": _pymc("logm_spd"),
        **_both("logm_spd", (_M,), real_on_stan=True),
    },
    "sqrtm_spd": {
        "pymc": _pymc("sqrtm_spd"),
        **_both("sqrtm_spd", (_M,), real_on_stan=True),
    },
    "powm_spd": {
        "pymc": _pymc("powm_spd"),
        **_both("powm_spd", (_M, _NUMBER), real_on_stan=True),
    },
    "vector_norm": {
        "pymc": _pymc("vector_norm", keywords=("ord",)),
        **_both("vector_norm", (_V,), positional=("ord",), numeric=("ord",)),
    },
    "matrix_norm": {
        "pymc": _pymc("matrix_norm", keywords=("ord",)),
        **_both(
            "matrix_norm", (_M,), positional=("ord",), codes=(("ord", _ORDER_CODES),)
        ),
    },
    "cond": {
        "pymc": _pymc("cond", keywords=("ord",)),
        **_both(
            "cond",
            (_M,),
            positional=("ord",),
            codes=(("ord", _ORDER_CODES),),
            real_on_stan=True,
        ),
    },
}


# ---------------------------------------------------------------------------
# The catalogue
# ---------------------------------------------------------------------------

_A = OperandSpec(name="a")
_B = OperandSpec(name="b")
_RTOL = OperandSpec(name="rtol")
_REPEATED = (
    "undefined where two eigenvalues coincide: the eigenvectors of a repeated "
    "eigenvalue are not unique, and the derivative divides by the gaps "
    "between eigenvalues"
)
_SINGULAR_REPEATED = (
    "undefined where two singular values coincide or a singular value is "
    "zero: the singular vectors there are not unique, and the derivative "
    "divides by the gaps between squared singular values"
)
_RANK_CHANGE = (
    "undefined where a singular value crosses the cut rtol times the largest, "
    "where the result jumps"
)


#: The matrix of the example call of each kernel of one matrix: symmetric
#: positive-definite, so square and invertible.
_EXAMPLE_SPD = torch.tensor(
    [
        [4.0, 1.0, 0.5, 0.0],
        [1.0, 3.0, 0.25, 0.5],
        [0.5, 0.25, 2.0, 0.75],
        [0.0, 0.5, 0.75, 5.0],
    ],
    dtype=torch.float64,
)


def _kernel(
    name: str,
    summary: str,
    operands: tuple[OperandSpec, ...],
    rule: _Rule,
    implementation: _Implementation,
    *,
    options: tuple[OptionSpec, ...] = (),
    outputs: tuple[str, ...] = (),
    gradient: str = "",
    example_options: tuple[tuple[str, KernelOptionValue], ...] = (),
) -> TensorKernelSpec:
    """Declare one linear-algebra kernel.

    Parameters
    ----------
    name, summary : str
        The builtin's name and one-sentence result.
    operands : tuple[OperandSpec, ...]
        Its operands.
    rule : _Rule
        Its shape and sort rule.
    implementation : _Implementation
        Its batched implementation.
    options : tuple[OptionSpec, ...]
        Its static options.
    outputs : tuple[str, ...]
        The labels of a record result.
    gradient : str
        Where its derivative is undefined.
    example_options : tuple[tuple[str, KernelOptionValue], ...]
        The options of its example call, for a kernel of one matrix.

    Returns
    -------
    TensorKernelSpec
        The declaration, with the spellings of ``_SPELLINGS``. A kernel of
        one matrix declares its example call on a symmetric
        positive-definite matrix, which every such kernel's domain holds.
    """
    return TensorKernelSpec(
        name=name,
        family=_FAMILY,
        summary=summary,
        operands=operands,
        options=options,
        rule=rule,
        implementation=implementation,
        outputs=outputs,
        spellings=_SPELLINGS.get(name, {}),
        gradient=gradient,
        example=(
            KernelExample(operands=(_EXAMPLE_SPD,), options=example_options)
            if operands == (_A,)
            else None
        ),
    )


KERNELS: tuple[TensorKernelSpec, ...] = (
    _kernel(
        "transpose",
        "each matrix with its rows and columns exchanged",
        (_A,),
        _transpose_rule,
        _transpose,
    ),
    _kernel(
        "adjoint",
        "the conjugate transpose of each matrix",
        (_A,),
        _adjoint_rule,
        _adjoint,
    ),
    _kernel(
        "diag",
        "the diagonal matrix of each vector",
        (OperandSpec(name="v"),),
        _diag_rule,
        _diag,
    ),
    _kernel(
        "diagonal",
        "the main diagonal of each matrix",
        (_A,),
        _diagonal_rule,
        _diagonal,
    ),
    _kernel(
        "trace",
        "the sum of the diagonal of each square matrix",
        (_A,),
        _trace_rule,
        _trace,
    ),
    _kernel(
        "outer",
        "the outer product u v^T of each pair of vectors",
        (OperandSpec(name="u"), OperandSpec(name="v")),
        _outer_rule,
        _outer,
    ),
    _kernel(
        "kron",
        "the Kronecker product of each pair of matrices",
        (_A, _B),
        _kron_rule,
        _kron,
    ),
    _kernel(
        "cholesky",
        "the lower Cholesky factor of each positive-definite matrix",
        (_A,),
        _same_type("cholesky"),
        _cholesky,
    ),
    _kernel(
        "solve",
        "the solution x of a x = b for each nonsingular matrix a",
        (_A, _B),
        _square_solve_rule("solve"),
        _solve,
    ),
    _kernel(
        "triangular_solve",
        "the solution x of a x = b for each triangular matrix a",
        (_A, _B),
        _square_solve_rule("triangular_solve"),
        _triangular_solve,
        options=(
            OptionSpec(name="lower", kind="bool"),
            OptionSpec(name="unit_diagonal", kind="bool", default=False),
        ),
    ),
    _kernel(
        "cholesky_solve",
        "the solution x of (l l^*) x = b from each Cholesky factor l",
        (OperandSpec(name="factor"), _B),
        _square_solve_rule("cholesky_solve"),
        _cholesky_solve,
        options=(OptionSpec(name="lower", kind="bool", default=True),),
    ),
    _kernel(
        "inverse",
        "the inverse of each nonsingular matrix",
        (_A,),
        _same_type("inverse"),
        _inverse,
    ),
    _kernel(
        "det",
        "the determinant of each square matrix",
        (_A,),
        _scalar_rule("det", real=False),
        _det,
    ),
    _kernel(
        "slogdet",
        "the sign and log absolute determinant of each nonsingular matrix",
        (_A,),
        _slogdet_rule,
        _slogdet,
        outputs=("sign", "logabs"),
    ),
    _kernel(
        "logdet_pd",
        "the log determinant of each positive-definite matrix",
        (_A,),
        _scalar_rule("logdet_pd", real=True),
        _logdet_pd,
    ),
    _kernel(
        "eigh",
        "the eigenvalues, ascending, and orthonormal eigenvectors of each "
        "self-adjoint matrix",
        (_A,),
        _eigh_rule,
        _eigh,
        outputs=("values", "vectors"),
        gradient=_REPEATED,
    ),
    _kernel(
        "eigvalsh",
        "the eigenvalues, ascending, of each self-adjoint matrix",
        (_A,),
        _eigvalsh_rule,
        _eigvalsh,
    ),
    _kernel(
        "svd",
        "the singular value decomposition a = u diag(s) v^* of each matrix",
        (_A,),
        _svd_rule,
        _svd,
        options=(OptionSpec(name="full", kind="bool", default=False),),
        outputs=("u", "s", "v"),
        gradient=_SINGULAR_REPEATED,
    ),
    _kernel(
        "svdvals",
        "the singular values, descending, of each matrix",
        (_A,),
        _svdvals_rule,
        _svdvals,
    ),
    _kernel(
        "qr",
        "the factorization a = q r with orthonormal q and upper-triangular r",
        (_A,),
        _qr_rule,
        _qr,
        options=(
            OptionSpec(
                name="mode",
                kind="str",
                choices=("reduced", "complete"),
                default="reduced",
            ),
        ),
        outputs=("q", "r"),
        gradient="undefined for the complete factorization of a matrix with more "
        "rows than columns, and where a has dependent columns",
    ),
    _kernel(
        "pinv",
        "the Moore-Penrose pseudo-inverse of each matrix, with singular values "
        "below rtol times the largest treated as zero",
        (_A, _RTOL),
        _pinv_rule,
        _pinv,
        options=(OptionSpec(name="hermitian", kind="bool", default=False),),
        gradient=_RANK_CHANGE,
    ),
    _kernel(
        "lstsq",
        "the minimum-norm least-squares solution of a x = b, with singular "
        "values below rtol times the largest treated as zero",
        (_A, _B, _RTOL),
        _lstsq_rule,
        _lstsq,
        gradient=_RANK_CHANGE,
    ),
    _kernel(
        "matrix_rank",
        "the number of singular values above rtol times the largest",
        (_A, _RTOL),
        _matrix_rank_rule,
        _matrix_rank,
    ),
    _kernel(
        "matrix_power",
        "the n-th power of each square matrix, through its inverse for negative n",
        (_A,),
        _same_type("matrix_power"),
        _matrix_power,
        options=(OptionSpec(name="n", kind="int"),),
        example_options=(("n", 2),),
    ),
    _kernel(
        "expm",
        "the matrix exponential of each square matrix",
        (_A,),
        _same_type("expm"),
        _expm,
    ),
    _kernel(
        "logm_spd",
        "the principal matrix logarithm of each positive-definite matrix",
        (_A,),
        _same_type("logm_spd"),
        _spectral_kernel("log"),
    ),
    _kernel(
        "sqrtm_spd",
        "the positive-definite square root of each positive-definite matrix",
        (_A,),
        _same_type("sqrtm_spd"),
        _spectral_kernel("sqrt"),
    ),
    _kernel(
        "powm_spd",
        "the real power p of each positive-definite matrix",
        (_A, OperandSpec(name="p")),
        _powm_rule,
        _spectral_kernel("pow"),
    ),
    _kernel(
        "vector_norm",
        "the ord-norm of each vector",
        (OperandSpec(name="v"),),
        _vector_norm_rule,
        _vector_norm,
        options=(OptionSpec(name="ord", kind="str", default="2"),),
        gradient="undefined at a zero vector for ord at most 1, and where two "
        "entries tie for the largest magnitude for ord infinity",
    ),
    _kernel(
        "matrix_norm",
        "the ord-norm of each matrix",
        (_A,),
        _matrix_norm_rule,
        _matrix_norm,
        options=(
            OptionSpec(name="ord", kind="str", choices=tuple(_ORDERS), default="fro"),
        ),
        gradient="for the spectral and nuclear norms, as for svd",
    ),
    _kernel(
        "cond",
        "the condition number of each matrix in the ord-norm",
        (_A,),
        _cond_rule,
        _cond,
        options=(
            OptionSpec(name="ord", kind="str", choices=tuple(_ORDERS), default="2"),
        ),
        gradient="for the 2-norms, as for svd",
    ),
)


__all__: list[str] = []
