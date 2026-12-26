"""Sparse matrices, Gaussian Markov random fields and stationary series as kernels.

A sparse matrix enters a source as coordinate triples: an ``Int[K]`` vector of
row indices, an ``Int[K]`` vector of column indices and a ``Real[..., K]``
tensor of values over the same static nonzero axis ``K``. Repeated
coordinates are summed. The pattern is the same for every batch member and
every evaluation; only the values carry derivatives.

The ``sparse`` family:

* ``sparse_matvec(rows, cols, values, x)`` is ``A x`` for a square ``A``;
* ``sparse_quadratic_form(rows, cols, values, x)`` is ``x^T A x``;
* ``sparse_solve(rows, cols, values, b)`` is ``A^{-1} b``, by a sparse
  Cholesky factor when ``positive_definite`` is set and by pivoted sparse LU
  otherwise;
* ``sparse_logdet(rows, cols, values)`` is ``log det A`` of a symmetric
  positive-definite ``A`` of order ``order``, whose derivative is the
  selected inverse;
* ``gmrf_log_density(x, loc, rows, cols, values)`` and its intrinsic form
  with a ``null_space`` operand are the densities of
  [`GaussianMarkov`][quivers.continuous.gmrf.GaussianMarkov].

The ``series`` family scores residual series with an ``observed`` mask and
``first`` segment starts, both ``Bool[N]``, through the laws of
[`quivers.continuous.stationary`][quivers.continuous.stationary]:
``arma_log_density``, ``series_covariance_log_density`` and
``sar_log_density``; it also gives the coefficient maps ``pacf_to_ar``,
``ar_to_pacf`` and ``pacf_to_ma``, ``arma_autocovariance``,
``arma_log_spectral_density`` and ``whittle_log_likelihood``.

A matrix that is not positive definite, or a singular system, raises
[`SingularSystem`][quivers.qiec.tensor_kernels.SingularSystem]; an index
outside the matrix raises a
[`KernelAbort`][quivers.qiec.tensor_kernels.KernelAbort] with code
``sparse:index``. No transpile target declares a spelling, so every target
refuses these kernels by name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from collections.abc import Callable

import torch

from quivers._lazy import lazy_module
from quivers._traced import opaque_call
from quivers.continuous.gmrf import GaussianMarkov
from quivers.continuous.stationary import (
    ArmaSeries,
    CovarianceSeries,
    SarSeries,
    ar_to_pacf,
    arma_autocovariance,
    arma_log_spectral_density,
    pacf_to_ar,
    pacf_to_ma,
    whittle_log_likelihood,
)
from quivers.qiec.tensor_kernels import (
    KernelAbort,
    KernelCall,
    KernelOutput,
    KernelTypeError,
    KernelTyping,
    OperandSpec,
    OptionSpec,
    SingularSystem,
    TensorKernelSpec,
    broadcast_batch,
    field_of,
    require_axis,
    split_tensor,
    tensor,
)
from quivers.qiec.types import BOOL, INT, REAL, IndexTerm, TypeExpr
from quivers.qiec.phrases import mention_static, phrase

if TYPE_CHECKING:
    import numpy as np

    from quivers.continuous import _sparse_factor
    from quivers.continuous import sparse as _sparse
    from quivers.continuous.sparse import SparseMatrix
else:
    _sparse = lazy_module("quivers.continuous.sparse")
    _sparse_factor = lazy_module("quivers.continuous._sparse_factor")

type _Rule = Callable[[KernelTyping], TypeExpr]
type _Implementation = Callable[[KernelCall], KernelOutput]


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def _typed(typing: KernelTyping, position: int) -> TypeExpr | None:
    """The type of an operand, ``None`` when an optional one is omitted.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.
    position : int
        The operand's position.

    Returns
    -------
    TypeExpr | None
        Its type.
    """
    return typing.operands[position] if position < len(typing.operands) else None


def _real(
    kernel: str, operand: str, type_: TypeExpr | None, rank: int
) -> tuple[tuple[IndexTerm, ...], tuple[IndexTerm, ...]]:
    """Split a real tensor into batch axes and its ``rank`` trailing axes.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    type_ : TypeExpr | None
        The operand's type.
    rank : int
        The number of trailing (intrinsic) axes.

    Returns
    -------
    tuple[tuple[IndexTerm, ...], tuple[IndexTerm, ...]]
        Batch axes and intrinsic axes.

    Raises
    ------
    KernelTypeError
        If the operand is not a real tensor of at least that rank (a real
        scalar is a tensor of rank zero).
    """
    if rank == 0 and type_ == REAL:
        return (), ()
    element, axes = split_tensor(kernel, operand, type_, rank=rank)
    field_of(kernel, operand, element)
    if element != REAL:
        raise KernelTypeError(
            f"kernel:{kernel}:field",
            phrase(
                f"{kernel} takes a real {operand}, not entries of ",
                mention_static(element),
            ),
            expected=REAL,
            actual=element,
        )
    cut = len(axes) - rank
    return axes[:cut], axes[cut:]


def _static_vector(
    kernel: str, operand: str, type_: TypeExpr | None, element: TypeExpr
) -> IndexTerm:
    """Require an unbatched vector of a given element type.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    type_ : TypeExpr | None
        The operand's type.
    element : TypeExpr
        The required element type.

    Returns
    -------
    IndexTerm
        The vector's axis.

    Raises
    ------
    KernelTypeError
        If the operand is not a vector of ``element`` with one axis.
    """
    found, axes = split_tensor(kernel, operand, type_, rank=1)
    if found != element or len(axes) != 1:
        raise KernelTypeError(
            f"kernel:{kernel}:operand",
            phrase(
                f"{kernel} takes {operand} as ",
                mention_static(element),
                " over one axis, not ",
                mention_static(found),
                f" over {len(axes)}",
            ),
            expected=element,
            actual=found,
        )
    return axes[0]


def _pattern(
    kernel: str, typing: KernelTyping, first: int
) -> tuple[tuple[IndexTerm, ...], IndexTerm]:
    """Check coordinate triples at operand positions ``first .. first + 2``.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    typing : KernelTyping
        The call's operand types.
    first : int
        Position of the row indices.

    Returns
    -------
    tuple[tuple[IndexTerm, ...], IndexTerm]
        The values' batch axes and the nonzero axis.

    Raises
    ------
    KernelTypeError
        If the indices are not ``Int[K]`` or the values not ``Real[..., K]``.
    """
    nonzero = _static_vector(kernel, "rows", typing.operands[first], INT)
    columns = _static_vector(kernel, "cols", typing.operands[first + 1], INT)
    require_axis(kernel, "one column per row index", columns, nonzero)
    batch, (values_axis,) = _real(kernel, "values", typing.operands[first + 2], 1)
    require_axis(kernel, "one value per coordinate", values_axis, nonzero)
    return batch, nonzero


def _matvec_rule(kernel: str) -> _Rule:
    """``(Int[K], Int[K], Real[..., K], Real[..., N])`` to ``Real[..., N]``.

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
        """Type a sparse matrix operation on a vector.

        Parameters
        ----------
        typing : KernelTyping
            The sparse pattern, weights and right-hand-side vector.

        Returns
        -------
        TypeExpr
            One real vector per broadcast pair of weights and input vectors.
        """
        batch, _ = _pattern(kernel, typing, 0)
        vector_batch, (axis,) = _real(kernel, "x", typing.operands[3], 1)
        return tensor(REAL, (*broadcast_batch(kernel, batch, vector_batch), axis))

    return rule


def _quadratic_rule(typing: KernelTyping) -> TypeExpr:
    """``(Int[K], Int[K], Real[..., K], Real[..., N])`` to ``Real[...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The quadratic forms' type.
    """
    batch, _ = _pattern("sparse_quadratic_form", typing, 0)
    vector_batch, _ = _real("sparse_quadratic_form", "x", typing.operands[3], 1)
    return tensor(REAL, broadcast_batch("sparse_quadratic_form", batch, vector_batch))


def _logdet_rule(typing: KernelTyping) -> TypeExpr:
    """``(Int[K], Int[K], Real[..., K])`` to ``Real[...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The log determinants' type.
    """
    batch, _ = _pattern("sparse_logdet", typing, 0)
    return tensor(REAL, batch)


def _gmrf_rule(typing: KernelTyping) -> TypeExpr:
    """``(Real[..., N], Real[..., N], Int[K], Int[K], Real[..., K][, Real[N, R]])``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        ``Real[...]``.

    Raises
    ------
    KernelTypeError
        If the null space is not a real ``N x R`` matrix.
    """
    kernel = "gmrf_log_density"
    value_batch, (axis,) = _real(kernel, "x", typing.operands[0], 1)
    loc_batch, (loc_axis,) = _real(kernel, "loc", typing.operands[1], 1)
    require_axis(kernel, "loc over x's axis", loc_axis, axis)
    batch, _ = _pattern(kernel, typing, 2)
    null_space = _typed(typing, 5)
    if null_space is not None:
        null_batch, (null_axis, _) = _real(kernel, "null_space", null_space, 2)
        if null_batch:
            raise KernelTypeError(
                f"kernel:{kernel}:operand",
                f"{kernel} takes one null space for every batch member",
            )
        require_axis(kernel, "a null space over x's axis", null_axis, axis)
    return tensor(REAL, broadcast_batch(kernel, value_batch, loc_batch, batch))


def _same_rule(kernel: str) -> _Rule:
    """A real tensor of at least one axis to the same type.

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
        """Type a transformation of autoregressive coefficients.

        Parameters
        ----------
        typing : KernelTyping
            The batch of real coefficient vectors.

        Returns
        -------
        TypeExpr
            The same coefficient type and axes.
        """
        _real(kernel, "coefficients", typing.operands[0], 1)
        operand = typing.operands[0]
        assert operand is not None
        return operand

    return rule


def _arma_batch(kernel: str, typing: KernelTyping, first: int) -> tuple[IndexTerm, ...]:
    """Check ``ar``, ``ma`` and ``scale`` at ``first .. first + 2``.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    typing : KernelTyping
        The call's operand types.
    first : int
        Position of ``ar``.

    Returns
    -------
    tuple[IndexTerm, ...]
        The joined batch axes.
    """
    ar_batch, _ = _real(kernel, "ar", typing.operands[first], 1)
    ma_batch, _ = _real(kernel, "ma", typing.operands[first + 1], 1)
    scale_batch, _ = _real(kernel, "scale", typing.operands[first + 2], 0)
    return broadcast_batch(kernel, ar_batch, ma_batch, scale_batch)


def _optional_scalars(
    kernel: str, typing: KernelTyping, positions: tuple[tuple[int, str], ...]
) -> tuple[tuple[IndexTerm, ...], ...]:
    """The batch axes of optional real parameters that are present.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    typing : KernelTyping
        The call's operand types.
    positions : tuple[tuple[int, str], ...]
        Positions and names of the optional operands.

    Returns
    -------
    tuple[tuple[IndexTerm, ...], ...]
        Their batch axes.
    """
    return tuple(
        _real(kernel, name, _typed(typing, position), 0)[0]
        for position, name in positions
        if _typed(typing, position) is not None
    )


def _series_axis(
    kernel: str, typing: KernelTyping
) -> tuple[tuple[IndexTerm, ...], IndexTerm]:
    """Check ``residual``, ``observed`` and ``first`` at positions 0 to 2.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    tuple[tuple[IndexTerm, ...], IndexTerm]
        The residual's batch axes and its series axis.
    """
    batch, (axis,) = _real(kernel, "residual", typing.operands[0], 1)
    for position, name in ((1, "observed"), (2, "first")):
        require_axis(
            kernel,
            f"{name} over the residual's axis",
            _static_vector(kernel, name, typing.operands[position], BOOL),
            axis,
        )
    return batch, axis


def _arma_density_rule(typing: KernelTyping) -> TypeExpr:
    """``(residual, observed, first, ar, ma, scale[, white[, df]])`` to ``Real[...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The log densities' type.
    """
    kernel = "arma_log_density"
    batch, _ = _series_axis(kernel, typing)
    parameters = _arma_batch(kernel, typing, 3)
    extra = _optional_scalars(kernel, typing, ((6, "white"), (7, "df")))
    return tensor(REAL, broadcast_batch(kernel, batch, parameters, *extra))


def _covariance_density_rule(typing: KernelTyping) -> TypeExpr:
    """``(residual, observed, first, Real[..., N, N][, df])`` to ``Real[...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The log densities' type.
    """
    kernel = "series_covariance_log_density"
    batch, axis = _series_axis(kernel, typing)
    covariance_batch, (rows, columns) = _real(
        kernel, "covariance", typing.operands[3], 2
    )
    require_axis(kernel, "covariance rows over the residual's axis", rows, axis)
    require_axis(kernel, "covariance columns over the residual's axis", columns, axis)
    extra = _optional_scalars(kernel, typing, ((4, "df"),))
    return tensor(REAL, broadcast_batch(kernel, batch, covariance_batch, *extra))


def _sar_density_rule(typing: KernelTyping) -> TypeExpr:
    """``(residual, observed, rows, cols, weights, rho, scale[, df])`` to ``Real[...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The log densities' type.

    Raises
    ------
    KernelTypeError
        If the spatial weight matrix carries batch axes.
    """
    kernel = "sar_log_density"
    batch, (axis,) = _real(kernel, "residual", typing.operands[0], 1)
    require_axis(
        kernel,
        "observed over the residual's axis",
        _static_vector(kernel, "observed", typing.operands[1], BOOL),
        axis,
    )
    weights_batch, _ = _pattern(kernel, typing, 2)
    if weights_batch:
        raise KernelTypeError(
            f"kernel:{kernel}:operand",
            f"{kernel} takes one weight matrix for every batch member",
        )
    rho_batch, _ = _real(kernel, "rho", typing.operands[5], 0)
    scale_batch, _ = _real(kernel, "scale", typing.operands[6], 0)
    extra = _optional_scalars(kernel, typing, ((7, "df"),))
    return tensor(REAL, broadcast_batch(kernel, batch, rho_batch, scale_batch, *extra))


def _autocovariance_rule(typing: KernelTyping) -> TypeExpr:
    """``(ar, ma, scale)`` with option ``lags`` to ``Real[..., lags]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types and options.

    Returns
    -------
    TypeExpr
        The autocovariances' type.

    Raises
    ------
    KernelTypeError
        If ``lags`` is not an index.
    """
    kernel = "arma_autocovariance"
    batch = _arma_batch(kernel, typing, 0)
    lags = typing.options["lags"]
    if isinstance(lags, (bool, int, float, str)):
        raise KernelTypeError(
            f"kernel:{kernel}:option", f"{kernel} takes lags as an index"
        )
    return tensor(REAL, (*batch, lags))


def _spectral_rule(typing: KernelTyping) -> TypeExpr:
    """``(ar, ma, scale, Real[F])`` to ``Real[..., F]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The log spectral densities' type.

    Raises
    ------
    KernelTypeError
        If the frequencies are a batch of vectors instead of one vector.
    """
    kernel = "arma_log_spectral_density"
    batch = _arma_batch(kernel, typing, 0)
    frequency_batch, (axis,) = _real(kernel, "frequencies", typing.operands[3], 1)
    if frequency_batch:
        raise KernelTypeError(
            f"kernel:{kernel}:operand", f"{kernel} takes one vector of frequencies"
        )
    return tensor(REAL, (*batch, axis))


def _whittle_rule(typing: KernelTyping) -> TypeExpr:
    """``(Real[..., N], Real[..., N])`` to ``Real[...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call's operand types.

    Returns
    -------
    TypeExpr
        The log likelihoods' type.
    """
    kernel = "whittle_log_likelihood"
    batch, (axis,) = _real(kernel, "y", typing.operands[0], 1)
    spectrum_batch, (spectrum_axis,) = _real(
        kernel, "log_spectral_density", typing.operands[1], 1
    )
    require_axis(
        kernel, "a spectral density at every Fourier frequency", spectrum_axis, axis
    )
    return tensor(REAL, broadcast_batch(kernel, batch, spectrum_batch))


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
    assert isinstance(operand, torch.Tensor)
    return operand


def _real_operand(call: KernelCall, position: int) -> torch.Tensor:
    """A real operand in a floating dtype.

    Parameters
    ----------
    call : KernelCall
        The call.
    position : int
        The operand's position.

    Returns
    -------
    torch.Tensor
        The operand, promoted to the default floating dtype when integral.
    """
    operand = _operand(call, position)
    if operand.dtype.is_floating_point:
        return operand
    return operand.to(torch.get_default_dtype())


def _optional(call: KernelCall, position: int) -> torch.Tensor | None:
    """An optional real operand, or ``None``.

    Parameters
    ----------
    call : KernelCall
        The call.
    position : int
        The operand's position.

    Returns
    -------
    torch.Tensor | None
        The operand in a floating dtype.
    """
    if position >= len(call.operands) or call.operands[position] is None:
        return None
    return _real_operand(call, position)


def _matrix(kernel: str, call: KernelCall, first: int, order: int) -> SparseMatrix:
    """The sparse matrix of the coordinate triples at ``first``.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    call : KernelCall
        The call.
    first : int
        Position of the row indices.
    order : int
        The matrix order.

    Returns
    -------
    SparseMatrix
        The matrix, repeated coordinates summed.

    Raises
    ------
    KernelAbort
        If an index is outside the matrix or not a whole number.
    """

    return _coordinate_matrix(
        kernel,
        _operand(call, first),
        _operand(call, first + 1),
        _real_operand(call, first + 2),
        order,
    )


def _coordinate_matrix(
    kernel: str,
    rows: torch.Tensor,
    cols: torch.Tensor,
    values: torch.Tensor,
    order: int,
) -> SparseMatrix:
    """Assemble and validate coordinate triples for a kernel.

    Parameters
    ----------
    kernel : str
        The kernel name for the diagnostic.
    rows, cols : torch.Tensor
        Coordinates of the stored entries.
    values : torch.Tensor
        Values at those coordinates.
    order : int
        The row and column count of the square matrix.

    Returns
    -------
    SparseMatrix
        The canonical coordinate pattern and its values.

    Raises
    ------
    KernelAbort
        If coordinates or their value layout do not describe the matrix.
    """
    sparse_coo = _sparse.sparse_coo
    try:
        return sparse_coo(rows, cols, values, order, order)
    except (_sparse.SparseStructureError, TypeError) as error:
        raise KernelAbort("sparse:index", f"{kernel}: {error}") from error


def _guarded(kernel: str, compute: Callable[[], torch.Tensor]) -> torch.Tensor:
    """Run a sparse computation, reporting factorization failures as kernel aborts.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    compute : Callable[[], torch.Tensor]
        The computation.

    Returns
    -------
    torch.Tensor
        Its result.

    Raises
    ------
    SingularSystem
        If a factorization fails.
    """

    not_positive_definite = _sparse_factor.NotPositiveDefinite
    singular_sparse_system = _sparse_factor.SingularSparseSystem
    try:
        return compute()
    except not_positive_definite as error:
        raise SingularSystem(
            kernel, f"the matrix is not positive definite: {error}"
        ) from error
    except singular_sparse_system as error:
        raise SingularSystem(kernel, f"the matrix is singular: {error}") from error


def _matvec(call: KernelCall) -> torch.Tensor:
    """``A x``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The products.
    """

    vector = _real_operand(call, 3)
    return _sparse.matvec(_matrix("sparse_matvec", call, 0, vector.shape[-1]), vector)


def _quadratic(call: KernelCall) -> torch.Tensor:
    """``x^T A x``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The quadratic forms.
    """

    vector = _real_operand(call, 3)
    matrix = _matrix("sparse_quadratic_form", call, 0, vector.shape[-1])
    return _sparse.quadratic_form(matrix, vector)


def _solve(call: KernelCall) -> torch.Tensor:
    """``A^{-1} b``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The solutions.
    """

    return opaque_call(
        _solve_coordinates,
        _operand(call, 0),
        _operand(call, 1),
        _real_operand(call, 2),
        _real_operand(call, 3),
        bool(call.options["positive_definite"]),
    )


def _solve_coordinates(
    rows: torch.Tensor,
    cols: torch.Tensor,
    values: torch.Tensor,
    rhs: torch.Tensor,
    positive: bool,
) -> torch.Tensor:
    """Recheck coordinates and solve with the values given on replay.

    Parameters
    ----------
    rows, cols : torch.Tensor
        Coordinates of the stored entries.
    values : torch.Tensor
        Values at those coordinates.
    rhs : torch.Tensor
        The vectors on the right-hand side.
    positive : bool
        Whether the solve requires a positive-definite matrix.

    Returns
    -------
    torch.Tensor
        The solution vectors.
    """
    sparse_solve = _sparse_factor.solve
    matrix = _coordinate_matrix("sparse_solve", rows, cols, values, rhs.shape[-1])
    return _guarded(
        "sparse_solve", lambda: sparse_solve(matrix, rhs, positive_definite=positive)
    )


def _logdet(call: KernelCall) -> torch.Tensor:
    """``log det A``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The log determinants.
    """

    sparse_logdet = _sparse_factor.logdet
    matrix = _matrix("sparse_logdet", call, 0, int(call.options["order"]))
    return _guarded("sparse_logdet", lambda: sparse_logdet(matrix))


def _gmrf(call: KernelCall) -> torch.Tensor:
    """The GMRF log density.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The log densities.
    """
    value = _real_operand(call, 0)
    loc = _real_operand(call, 1)
    matrix = _matrix("gmrf_log_density", call, 2, value.shape[-1])
    null_space = _optional(call, 5)
    return _guarded(
        "gmrf_log_density",
        lambda: GaussianMarkov(loc, matrix, null_space=null_space).log_prob(value),
    )


def _mask(call: KernelCall, position: int) -> np.ndarray:
    """A boolean mask operand as a host array.

    Parameters
    ----------
    call : KernelCall
        The call.
    position : int
        The operand's position.

    Returns
    -------
    numpy.ndarray
        Booleans.
    """
    return _operand(call, position).detach().cpu().numpy().astype(bool)


def _arma_density(call: KernelCall) -> torch.Tensor:
    """The ARMA series log density.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The log densities; minus infinity for nonstationary coefficients.
    """
    residual = _real_operand(call, 0)
    law = ArmaSeries(
        residual.new_zeros(residual.shape[-1]),
        _real_operand(call, 5),
        ar=_real_operand(call, 3),
        ma=_real_operand(call, 4),
        white=_optional(call, 6),
        observed=_mask(call, 1),
        first=_mask(call, 2),
        df=_optional(call, 7),
        validate_args=False,
    )
    return law.log_prob(residual)


def _covariance_density(call: KernelCall) -> torch.Tensor:
    """The covariance-structure series log density.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The log densities; minus infinity where a block is not positive definite.
    """
    residual = _real_operand(call, 0)
    law = CovarianceSeries(
        residual.new_zeros(residual.shape[-1]),
        _real_operand(call, 3),
        observed=_mask(call, 1),
        first=_mask(call, 2),
        df=_optional(call, 4),
        validate_args=False,
    )
    return law.log_prob(residual)


def _sar_density(call: KernelCall) -> torch.Tensor:
    """The SAR series log density.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The log densities.
    """
    residual = _real_operand(call, 0)
    weights = _matrix("sar_log_density", call, 2, residual.shape[-1])
    law = SarSeries(
        residual.new_zeros(residual.shape[-1]),
        _real_operand(call, 5),
        _real_operand(call, 6),
        weights=weights,
        observed=_mask(call, 1),
        df=_optional(call, 7),
        validate_args=False,
    )
    return _guarded("sar_log_density", lambda: law.log_prob(residual))


def _unary(function: Callable[[torch.Tensor], torch.Tensor]) -> _Implementation:
    """An implementation applying a function to the first operand.

    Parameters
    ----------
    function : Callable[[torch.Tensor], torch.Tensor]
        The function.

    Returns
    -------
    _Implementation
        The implementation.
    """

    def implementation(call: KernelCall) -> torch.Tensor:
        """Apply the structured transform along the coefficient axis.

        Parameters
        ----------
        call : KernelCall
            The real input coefficient vectors.

        Returns
        -------
        torch.Tensor
            The transformed coefficients at each batch position.
        """
        return function(_real_operand(call, 0))

    return implementation


def _autocovariance(call: KernelCall) -> torch.Tensor:
    """The ARMA autocovariances.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        ``(..., lags)``.
    """
    return arma_autocovariance(
        _real_operand(call, 0),
        _real_operand(call, 1),
        _real_operand(call, 2),
        int(call.options["lags"]),
    )


def _spectral(call: KernelCall) -> torch.Tensor:
    """The ARMA log spectral density.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        ``(..., F)``.
    """
    return arma_log_spectral_density(
        _real_operand(call, 0),
        _real_operand(call, 1),
        _real_operand(call, 2),
        _real_operand(call, 3),
    )


def _whittle(call: KernelCall) -> torch.Tensor:
    """The Whittle log likelihood.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        ``(...)``.
    """
    return whittle_log_likelihood(_real_operand(call, 0), _real_operand(call, 1))


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------


def _operands(*names: str, optional: tuple[str, ...] = ()) -> tuple[OperandSpec, ...]:
    """Operand declarations.

    Parameters
    ----------
    *names : str
        Required operands in order.
    optional : tuple[str, ...]
        Optional operands, after the required ones.

    Returns
    -------
    tuple[OperandSpec, ...]
        The declarations.
    """
    return tuple(OperandSpec(name=name) for name in names) + tuple(
        OperandSpec(name=name, optional=True) for name in optional
    )


def _kernel(
    name: str,
    family: str,
    summary: str,
    operands: tuple[OperandSpec, ...],
    rule: _Rule,
    implementation: _Implementation,
    *,
    options: tuple[OptionSpec, ...] = (),
    gradient: str = "",
    host: bool = False,
) -> TensorKernelSpec:
    """Declare one kernel; no target spells it.

    Parameters
    ----------
    name, family, summary : str
        The builtin's name, catalogue and one-sentence result.
    operands : tuple[OperandSpec, ...]
        Its operands.
    rule : _Rule
        Its shape and sort rule.
    implementation : _Implementation
        Its batched implementation.
    options : tuple[OptionSpec, ...]
        Its static options.
    gradient : str
        Where its derivative is undefined.
    host : bool
        Whether the implementation reads an operand on the host: the index
        pattern of a sparse matrix or a mask of a series.

    Returns
    -------
    TensorKernelSpec
        The declaration.
    """
    return TensorKernelSpec(
        name=name,
        family=family,
        summary=summary,
        operands=operands,
        options=options,
        rule=rule,
        implementation=implementation,
        gradient=gradient,
        host=host,
    )


_TRIPLES = ("rows", "cols", "values")
_INDICES = "the indices are constants; the derivative is in the values only"
_SERIES = (
    "the masks are constants; the derivative is in the residual and the parameters"
)

KERNELS: tuple[TensorKernelSpec, ...] = (
    _kernel(
        "sparse_matvec",
        "sparse",
        "the product of a square sparse matrix and each vector",
        _operands(*_TRIPLES, "x"),
        _matvec_rule("sparse_matvec"),
        _matvec,
        gradient=_INDICES,
        host=True,
    ),
    _kernel(
        "sparse_quadratic_form",
        "sparse",
        "x^T A x for a square sparse matrix A",
        _operands(*_TRIPLES, "x"),
        _quadratic_rule,
        _quadratic,
        gradient=_INDICES,
        host=True,
    ),
    _kernel(
        "sparse_solve",
        "sparse",
        "the solution of A x = b for a square sparse matrix A",
        _operands(*_TRIPLES, "b"),
        _matvec_rule("sparse_solve"),
        _solve,
        options=(OptionSpec(name="positive_definite", kind="bool", default=False),),
        gradient=_INDICES,
        host=True,
    ),
    _kernel(
        "sparse_logdet",
        "sparse",
        "the log determinant of a symmetric positive-definite sparse matrix",
        _operands(*_TRIPLES),
        _logdet_rule,
        _logdet,
        options=(OptionSpec(name="order", kind="index"),),
        gradient=_INDICES,
        host=True,
    ),
    _kernel(
        "gmrf_log_density",
        "sparse",
        "the log density of a Gaussian Markov random field with a sparse precision",
        _operands("x", "loc", *_TRIPLES, optional=("null_space",)),
        _gmrf_rule,
        _gmrf,
        gradient="the indices and the null space are constants",
        host=True,
    ),
    _kernel(
        "arma_log_density",
        "series",
        "the exact log density of an ARMA residual series with missing samples and restarts",
        _operands(
            "residual",
            "observed",
            "first",
            "ar",
            "ma",
            "scale",
            optional=("white", "df"),
        ),
        _arma_density_rule,
        _arma_density,
        gradient=_SERIES,
        host=True,
    ),
    _kernel(
        "series_covariance_log_density",
        "series",
        "the log density of a residual series with a given covariance within each segment",
        _operands("residual", "observed", "first", "covariance", optional=("df",)),
        _covariance_density_rule,
        _covariance_density,
        gradient=_SERIES,
        host=True,
    ),
    _kernel(
        "sar_log_density",
        "series",
        "the log density of a simultaneous autoregression with missing samples",
        _operands("residual", "observed", *_TRIPLES, "rho", "scale", optional=("df",)),
        _sar_density_rule,
        _sar_density,
        gradient=_SERIES + "; the weight indices are constants",
        host=True,
    ),
    _kernel(
        "pacf_to_ar",
        "series",
        "the stationary AR coefficients of partial autocorrelations",
        _operands("pacf"),
        _same_rule("pacf_to_ar"),
        _unary(pacf_to_ar),
    ),
    _kernel(
        "ar_to_pacf",
        "series",
        "the partial autocorrelations of AR coefficients",
        _operands("ar"),
        _same_rule("ar_to_pacf"),
        _unary(ar_to_pacf),
        gradient="undefined where a partial autocorrelation has modulus one",
    ),
    _kernel(
        "pacf_to_ma",
        "series",
        "the invertible MA coefficients of partial autocorrelations",
        _operands("pacf"),
        _same_rule("pacf_to_ma"),
        _unary(pacf_to_ma),
    ),
    _kernel(
        "arma_autocovariance",
        "series",
        "the exact autocovariances of a stationary ARMA series",
        _operands("ar", "ma", "scale"),
        _autocovariance_rule,
        _autocovariance,
        options=(OptionSpec(name="lags", kind="index"),),
    ),
    _kernel(
        "arma_log_spectral_density",
        "series",
        "the log spectral density of an ARMA series at angular frequencies",
        _operands("ar", "ma", "scale", "frequencies"),
        _spectral_rule,
        _spectral,
    ),
    _kernel(
        "whittle_log_likelihood",
        "series",
        "the Whittle approximation of a stationary Gaussian log likelihood",
        _operands("y", "log_spectral_density"),
        _whittle_rule,
        _whittle,
    ),
)


__all__: list[str] = []
