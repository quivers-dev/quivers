"""Dense linear algebra as tensor kernels.

Every kernel acts on the last one or two axes of its operands and is
batched over the leading axes, which broadcast by identity
([`broadcast_batch`][quivers.qiec.tensor_kernels.broadcast_batch]). Each
rule is generic over the scalar field ``F`` of
[`SCALAR_FIELDS`][quivers.qiec.tensor_kernels.SCALAR_FIELDS]; results that
are real whatever the field (eigenvalues of a self-adjoint matrix, singular
values, norms, log absolute determinants) are typed ``Real``.

Implementations call one batched ``torch.linalg`` routine each, so the
reference machine and the compiled runtime compute the same values, and
reverse-mode derivatives are Torch's. A factorization or solve whose input
has no unique answer raises
[`SingularSystem`][quivers.qiec.tensor_kernels.SingularSystem].
"""

from __future__ import annotations

import torch

from quivers.qiec.tensor_kernels import (
    KernelCall,
    KernelTyping,
    OperandSpec,
    SingularSystem,
    TensorKernelSpec,
    broadcast_batch,
    record,
    require_axis,
    same_field,
    split_tensor,
    tensor,
)
from quivers.qiec.types import REAL, IndexTerm, TypeExpr

_FAMILY = "linalg"


# ---------------------------------------------------------------------------
# Shape rules
# ---------------------------------------------------------------------------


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
        If the operand is not a tensor of matrices over one axis, or its
        entries are not in a scalar field.
    """
    element, axes = split_tensor(kernel, operand, type_, rank=2)
    field = same_field(kernel, element)
    require_axis(kernel, f"{operand} to be square", axes[-1], axes[-2])
    return field, axes[:-2], axes[-1]


def _same_as_square(typing: KernelTyping, kernel: str) -> TypeExpr:
    """The rule of a kernel that keeps a square operand's type.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.
    kernel : str
        The kernel's name.

    Returns
    -------
    TypeExpr
        The operand's own type.
    """
    _square(kernel, "a", typing.operands[0])
    operand = typing.operands[0]
    assert operand is not None
    return operand


def _solve_rule(kernel: str, typing: KernelTyping) -> TypeExpr:
    """``F[..., N, N]`` against ``F[..., N, K]`` or ``F[..., N]``.

    The right-hand side is a tensor of vectors when its axes are the
    matrix's batch axes followed by ``N``, and a tensor of matrices with
    rows ``N`` otherwise; the batch axes broadcast.

    Parameters
    ----------
    kernel : str
        The kernel's name.
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The solution's type, which is the right-hand side's with the
        batch axes joined.

    Raises
    ------
    KernelTypeError
        If the right-hand side's rows are not the matrix's axis, or the
        fields or batch axes differ.
    """
    field, batch, axis = _square(kernel, "a", typing.operands[0])
    element, axes = split_tensor(kernel, "b", typing.operands[1], rank=1)
    same_field(kernel, field, element)
    if len(axes) < 2 or axes == (*batch, axis):
        # A tensor of vectors: one right-hand side per matrix.
        require_axis(kernel, "b's rows to be a's axis", axes[-1], axis)
        joined = broadcast_batch(kernel, batch, axes[:-1])
        return tensor(field, (*joined, axis))
    require_axis(kernel, "b's rows to be a's axis", axes[-2], axis)
    joined = broadcast_batch(kernel, batch, axes[:-2])
    return tensor(field, (*joined, axis, axes[-1]))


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
    """Promote operands to their common floating dtype.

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
    return tuple(operand.to(dtype=dtype) for operand in operands)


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
    if not bool(torch.isfinite(result).all()):
        raise SingularSystem(kernel, detail)
    return result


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
    factor, info = torch.linalg.cholesky_ex(matrix)
    if bool((info != 0).any()):
        raise SingularSystem(
            "cholesky", "a leading minor of the matrix is not positive definite"
        )
    return factor


def _vector_rhs(matrix: torch.Tensor, rhs: torch.Tensor) -> bool:
    """Whether a right-hand side is a tensor of vectors for the matrices.

    Parameters
    ----------
    matrix, rhs : torch.Tensor
        The operands.

    Returns
    -------
    bool
        Whether ``rhs`` has the matrices' batch shape followed by one
        axis, or is one vector.
    """
    return rhs.dim() == 1 or rhs.shape == matrix.shape[:-1]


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
    vector = _vector_rhs(matrix, rhs)
    solution, info = torch.linalg.solve_ex(matrix, rhs.unsqueeze(-1) if vector else rhs)
    if bool((info != 0).any()):
        raise SingularSystem("solve", "the matrix is singular")
    solution = solution.squeeze(-1) if vector else solution
    return _finite("solve", solution, "the matrix is singular to working precision")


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


_A = OperandSpec(name="a")
_B = OperandSpec(name="b")

KERNELS: tuple[TensorKernelSpec, ...] = (
    TensorKernelSpec(
        name="cholesky",
        family=_FAMILY,
        summary="the lower Cholesky factor of each positive-definite matrix",
        operands=(_A,),
        rule=lambda typing: _same_as_square(typing, "cholesky"),
        implementation=_cholesky,
        gradient="",
    ),
    TensorKernelSpec(
        name="solve",
        family=_FAMILY,
        summary="the solution x of a x = b for each nonsingular matrix a",
        operands=(_A, _B),
        rule=lambda typing: _solve_rule("solve", typing),
        implementation=_solve,
    ),
    TensorKernelSpec(
        name="eigh",
        family=_FAMILY,
        summary="the eigenvalues, ascending, and orthonormal eigenvectors of "
        "each self-adjoint matrix",
        operands=(_A,),
        rule=_eigh_rule,
        implementation=_eigh,
        outputs=("values", "vectors"),
        gradient="undefined where two eigenvalues coincide: the eigenvectors of a "
        "repeated eigenvalue are not unique, and the derivative divides by "
        "the gaps between eigenvalues",
    ),
)


__all__ = ["KERNELS"]
