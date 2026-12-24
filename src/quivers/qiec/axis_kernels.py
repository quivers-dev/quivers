"""Axis-generic tensor kernels: reductions, scans, order statistics, indexing.

Each kernel acts along one axis of a tensor, given as a negative ``dim``
counted from the last axis, so that leading axes a caller adds (a batch
of positions under [`torch.func.vmap`][torch.func.vmap], a plate) never
shift it. The tensor implementations carry reverse-mode derivatives and
batching rules, and selected CPU calls use a native implementation. A check
of the data goes through the positions module's `demand`, which raises
over many positions as over one. A failed check raises
[`TensorKernelAbort`][quivers.qiec.axis_kernels.TensorKernelAbort] with a
stable code.

The kernels are the one implementation that the reference machine, the
compiled runtime, and the Python transpile targets call.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from functools import cache
from itertools import product
from typing import TYPE_CHECKING, Literal, cast

import torch
import torch.nn.functional as F
from torch._C._functorch import is_functorch_wrapped_tensor

from quivers._lazy import lazy_module
from quivers._positions import demand, depends_on_position
from quivers._traced import opaque_call
from quivers.core.algebras import LOG_PROB
from quivers.core.exact import RationalTensor
from quivers.qiec.tensor_kernels import KernelAbort

if TYPE_CHECKING:
    from quivers.special import _native_library
else:
    _native_library = lazy_module("quivers.special._native_library")

type AxisReduction = Literal["sum", "mean", "prod", "max", "min", "logsumexp", "median"]
"""The reductions of one axis to one number per remaining entry."""

type AxisScan = Literal[
    "cumsum",
    "cumprod",
    "cummax",
    "cummin",
    "softmax",
    "log_softmax",
    "normalize",
    "sort",
    "argsort",
]
"""The operations along one axis that keep the tensor's shape."""

type SegmentReduction = Literal["sum", "max", "min"]
"""The monoids a segment reduction combines its members with."""

type Padding = Literal["border", "zeros"]
"""How `interpolate` reads the grid outside its extent."""

type InterpolationOrder = Literal["linear", "nearest"]
"""The interpolation rule of `interpolate`."""


class TensorKernelAbort(KernelAbort):
    """A tensor kernel operand failed a data check.

    The diagnostic code and message are described by the parent
    class, `KernelAbort`.
    """


def _check_dim(value: torch.Tensor, dim: int) -> None:
    """Require ``dim`` to name an axis of ``value`` from the end.

    Parameters
    ----------
    value : torch.Tensor
        The operand.
    dim : int
        A negative axis position.

    Raises
    ------
    ValueError
        If ``dim`` is not negative or names no axis of ``value``.
    """
    if dim >= 0 or -dim > value.dim():
        raise ValueError(
            f"axis {dim} is not a negative position of a rank-{value.dim()} tensor"
        )


def _abort_unless(valid: torch.Tensor, code: str, message: str) -> None:
    """State a check of the data that aborts the run when it fails.

    Parameters
    ----------
    valid : torch.Tensor
        Whether each entry passes.
    code : str
        The diagnostic code.
    message : str
        What failed.

    Raises
    ------
    TensorKernelAbort
        When an entry fails.
    """
    demand(valid, lambda: TensorKernelAbort(code, message))


def _index_dtype(index: torch.Tensor, what: str) -> None:
    """Require an index operand to hold integers.

    Parameters
    ----------
    index : torch.Tensor
        The index operand.
    what : str
        The operation, for the diagnostic.

    Raises
    ------
    TypeError
        If the index holds reals or Booleans.
    """
    if index.dtype.is_floating_point or index.dtype == torch.bool:
        raise TypeError(f"{what} takes an Int index tensor, not {index.dtype}")


def _within(
    index: torch.Tensor, low: int, high: int, code: str, message: str
) -> torch.Tensor:
    """Require integer positions to lie in ``[low, high]``, before they are read.

    A tensor that every position of an evaluation shares is checked
    through its least and greatest entries, one pass over the data. A
    tensor that depends on the position is checked entry by entry, and the
    check is deferred to the end of the evaluation, so the positions are
    clamped into the range for the reads that precede it.

    Parameters
    ----------
    index : torch.Tensor
        Integer positions.
    low : int
        The least admitted position.
    high : int
        The greatest admitted position, at least ``low``.
    code : str
        The diagnostic code of a failure.
    message : str
        What failed.

    Returns
    -------
    torch.Tensor
        The positions, safe to read at.

    Raises
    ------
    TensorKernelAbort
        When a position is outside the range.
    """
    if depends_on_position(index):
        # an entry is in range exactly when clamping leaves it unchanged
        clamped = index.clamp(low, high)
        _abort_unless(clamped == index, code, message)
        return clamped
    if index.numel() > 0:
        least, greatest = torch.aminmax(index)
        _abort_unless((least >= low) & (greatest <= high), code, message)
    return index


def _axis_logsumexp(value: torch.Tensor, dim: int) -> torch.Tensor:
    """Reduce log weights with native derivatives where they agree.

    Parameters
    ----------
    value : torch.Tensor
        The log weights.
    dim : int
        The axis to reduce, checked by the caller.

    Returns
    -------
    torch.Tensor
        The log of the summed weights, with zero derivatives on empty mass.
    """
    if (
        type(value) is torch.Tensor
        and value.is_floating_point()
        and value.shape[dim] != 0
        and not torch.compiler.is_compiling()
        and not is_functorch_wrapped_tensor(value)
        and torch.autograd.forward_ad.unpack_dual(value).tangent is None
    ):
        if not torch.is_grad_enabled() or not value.requires_grad:
            return torch.logsumexp(value, dim=dim)
        if (
            value.device.type == "cpu"
            and value.numel() * value.element_size() <= 16_384
            and not bool(torch.isneginf(value.detach().amax(dim=dim)).any())
        ):
            # In a small CPU reduction, checking for empty mass costs less
            # than custom derivative dispatch. Replay checks the current terms.
            return torch.logsumexp(value, dim=dim)
    return LOG_PROB.join(value, dim)


def reduce_axis(operator: AxisReduction, value: torch.Tensor, dim: int) -> torch.Tensor:
    """Reduce one axis of a tensor.

    Parameters
    ----------
    operator : AxisReduction
        The reduction. ``median`` is the middle order statistic, or the mean
        of the two middle ones when the extent is even, as
        NumPy's `median` computes it.
    value : torch.Tensor
        The operand.
    dim : int
        The axis, negative.

    Returns
    -------
    torch.Tensor
        The tensor without the axis. An empty sum is zero, an empty product
        one, and an empty log-sum-exp negative infinity, with zero gradient.
        ``max`` and ``min`` pass the gradient to the first of tied entries.

    Raises
    ------
    ValueError
        If the axis is empty for ``mean``, ``max``, ``min``, or ``median``.
    """
    _check_dim(value, dim)
    if operator == "sum":
        return value.sum(dim)
    if operator == "prod":
        return value.prod(dim)
    if operator == "logsumexp":
        # Replay must read the current derivative mode, including forward AD.
        return opaque_call(_axis_logsumexp, value, dim)
    extent = int(value.shape[dim])
    if extent == 0:
        raise ValueError(f"{operator} of an empty axis")
    if operator == "mean":
        return value.mean(dim)
    if operator == "max":
        return value.max(dim).values
    if operator == "min":
        return value.min(dim).values
    if not value.is_floating_point():
        raise ValueError("median takes a real operand")
    return _interpolated_order_statistics(value, value.new_tensor(0.5), dim)


def quantile(value: torch.Tensor, level: torch.Tensor, dim: int) -> torch.Tensor:
    """Quantiles of one axis, by linear interpolation of order statistics.

    For an axis of ``n`` entries sorted as ``x_(0) <= ... <= x_(n-1)``, the
    ``q`` quantile is ``x_(j) + (h - j)(x_(j+1) - x_(j))`` with
    ``h = q (n - 1)`` and ``j = floor(h)``, NumPy's ``linear`` method.

    Parameters
    ----------
    value : torch.Tensor
        A real operand.
    level : torch.Tensor
        A real level ``q`` in ``[0, 1]``, or a vector of levels.
    dim : int
        The axis, negative.

    Returns
    -------
    torch.Tensor
        For a scalar level, the tensor without the axis; for a vector of
        ``m`` levels, the tensor with the axis replaced by one of extent
        ``m``. Differentiable in the operand and the level.

    Raises
    ------
    ValueError
        If the axis is empty or the level has rank above one.
    TensorKernelAbort
        ``tensor-quantile:level`` if a level is outside ``[0, 1]``.
    """
    _check_dim(value, dim)
    extent = int(value.shape[dim])
    if extent == 0:
        raise ValueError("quantile of an empty axis")
    if level.dim() > 1:
        raise ValueError("quantile takes a level or a vector of levels")
    _abort_unless(
        (level >= 0) & (level <= 1),
        "tensor-quantile:level",
        "a quantile level is outside [0, 1]",
    )
    levels = level.to(value.dtype)
    if depends_on_position(levels):
        levels = levels.clamp(0, 1)
    return _interpolated_order_statistics(value, levels, dim)


def _interpolated_order_statistics(
    value: torch.Tensor, level: torch.Tensor, dim: int
) -> torch.Tensor:
    """The linear interpolation of order statistics at levels in ``[0, 1]``.

    A value shared by every position of an evaluation is read by
    [`torch.quantile`][torch.quantile], which selects the two order
    statistics in linear time. A value that depends on the position is
    sorted along the axis, since sorting maps over positions as one call
    where a selection runs once per position; both compute
    ``x_(j) + (h - j)(x_(j+1) - x_(j))``.

    Parameters
    ----------
    value : torch.Tensor
        A real operand with a nonempty axis.
    level : torch.Tensor
        A level or a vector of levels, of the operand's dtype.
    dim : int
        The axis, negative.

    Returns
    -------
    torch.Tensor
        For a scalar level, the tensor without the axis; for a vector of
        levels, the tensor with the axis replaced by the levels' axis.
    """
    position = value.dim() + dim
    if not (depends_on_position(value) or depends_on_position(level)):
        result = torch.quantile(value, level, dim=dim)
        return result if level.dim() == 0 else result.movedim(0, position)
    extent = int(value.shape[dim])
    ordered = torch.sort(value, dim=dim).values.movedim(dim, -1)
    height = level.reshape(-1) * (extent - 1)
    lower = height.floor().clamp(0, extent - 1)
    upper = (lower + 1).clamp(max=extent - 1)
    below = ordered[..., lower.long()]
    above = ordered[..., upper.long()]
    result = torch.lerp(below, above, height - lower)
    if level.dim() == 0:
        return result.squeeze(-1)
    return result.movedim(-1, position)


type _NativeSlopeMedians = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@cache
def _native_slope_medians() -> _NativeSlopeMedians | None:
    """Locate the native repeated-median slope operator.

    Returns
    -------
    callable or None
        The stable-ABI operator when the installed library provides it.
    """
    try:
        return cast(
            _NativeSlopeMedians,
            _native_library.native_operator("quivers_axis", "slope_medians"),
        )
    except AttributeError, ImportError, OSError, RuntimeError:
        return None


def _slope_medians_exact(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Select each exact median from the slopes to distinct readings.

    Parameters
    ----------
    x, y : torch.Tensor
        The exact rational coordinates.

    Returns
    -------
    torch.Tensor
        Each row's median as an exact rational.
    """
    medians = []
    for i in range(x.numel()):
        valid = (x != x[i]).nonzero().squeeze(-1)
        width = x.index_select(0, valid) - x[i]
        height = y.index_select(0, valid) - y[i]
        values = torch.sort(height / width).values
        mid = values.numel() // 2
        medians.append((values[(values.numel() - 1) // 2] + values[mid]) / 2)
    return torch.stack(medians)


def _pairwise_slope_medians(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The median slope through each point and one with a distinct coordinate.

    Parameters
    ----------
    x, y : torch.Tensor
        Equally shaped real vectors of finite coordinates. At least two
        distinct source readings are required.

    Returns
    -------
    torch.Tensor
        A vector of the row medians, averaging the middle two slopes when
        the row has an even number of slopes. The differentiable path sorts
        the valid slopes with the same order-statistic policy as the axis
        operations. Ties in selected ranks can have a nonunique derivative.

    Raises
    ------
    TensorKernelAbort
        With ``slope-medians:coordinates`` for invalid coordinate tensors,
        or ``slope-medians:distinct`` for fewer than two distinct readings.
    """
    if (
        x.ndim != 1
        or x.shape != y.shape
        or x.device != y.device
        or not x.is_floating_point()
        or x.dtype != y.dtype
    ):
        raise TensorKernelAbort(
            "slope-medians:coordinates", "expected aligned real vectors"
        )
    if x.numel() < 2:
        raise TensorKernelAbort(
            "slope-medians:distinct",
            "at least two distinct source readings are required",
        )
    demand(
        ((x - x == 0.0) & (y - y == 0.0)).all(),
        lambda: TensorKernelAbort(
            "slope-medians:coordinates", "coordinate readings must be finite"
        ),
    )
    demand(
        (x[1:] != x[0]).any(),
        lambda: TensorKernelAbort(
            "slope-medians:distinct",
            "at least two distinct source readings are required",
        ),
    )
    if isinstance(x, RationalTensor):
        return _slope_medians_exact(x, y)
    if (
        x.device.type == "cpu"
        and x.dtype == torch.float64
        and not (torch.is_grad_enabled() and (x.requires_grad or y.requires_grad))
        and all(
            type(value) is torch.Tensor
            and value.layout == torch.strided
            and not value.is_neg()
            and not is_functorch_wrapped_tensor(value)
            and torch.autograd.forward_ad.unpack_dual(value).tangent is None
            for value in (x, y)
        )
    ):
        native = _native_slope_medians()
        if native is not None:
            return opaque_call(native, x.contiguous(), y.contiguous())

    block = max(1, min(128, (1 << 17) // x.numel()))
    medians = []
    for start in range(0, x.numel(), block):
        width = x[None, :] - x[start : start + block, None]
        height = y[None, :] - y[start : start + block, None]
        distinct = width != 0.0
        values = height / torch.where(distinct, width, 1.0)
        ordered = torch.sort(torch.where(distinct, values, float("inf")), dim=-1).values
        # A position's failed distinctness check can be deferred until the
        # mapped evaluation ends. Keep the eager gather in range meanwhile.
        count = distinct.sum(-1, keepdim=True).clamp_min(1)
        positions = (count - 1 + torch.arange(2, device=x.device)) // 2
        medians.append((0.5 * ordered.gather(-1, positions)).sum(-1))
    return torch.cat(medians)


class _BroadcastProduct(torch.autograd.Function):
    """Multiply by a fixed tensor without a full product in the adjoint."""

    @staticmethod
    def forward(ctx, value, factor, axis, count, reverse):  # type: ignore[override]
        """Multiply in operand order, retaining the unexpanded factor.

        Parameters
        ----------
        ctx
            PyTorch's autograd context.
        value, factor
            The differentiable operand and the fixed one.
        axis, count
            Axis to partition and maximum number of entries per tile.
        reverse
            Whether the fixed factor occurs on the left.

        Returns
        -------
        torch.Tensor
            The full broadcast product.
        """
        ctx.save_for_backward(factor)
        ctx.settings = value.shape, axis, count
        return factor * value if reverse else value * factor

    @staticmethod
    def backward(ctx, gradient):  # type: ignore[override]
        """Sum each independent tile over the original broadcast axes.

        Parameters
        ----------
        ctx
            The saved factor, input shape and tile layout.
        gradient
            Cotangent of the full product.

        Returns
        -------
        tuple
            The cotangent of the varying input and four absent derivatives.
        """
        (factor,) = ctx.saved_tensors
        shape, axis, count = ctx.settings
        result = gradient.new_empty(shape)
        for i, tile in enumerate(gradient.split(count, axis)):
            dest = result.narrow(axis, i * count, tile.size(axis))
            dest.copy_((tile * factor).sum_to_size(dest.shape))
        return result, None, None, None, None


_PRODUCT_TILE_BYTES = 64 << 20


def _bounded_product(
    left: torch.Tensor, right: torch.Tensor, limit: int = _PRODUCT_TILE_BYTES
) -> torch.Tensor:
    """Bound the derivative workspace of a real broadcast with one fixed factor.

    Parameters
    ----------
    left, right
        Operands of a pointwise product.
    limit
        Target bytes of scratch space per product tile.

    Returns
    -------
    torch.Tensor
        The Torch product. When one operand varies over an axis on which
        the fixed factor is constant, the adjoint can partition that axis
        without changing which terms contribute to any one input gradient.
    """
    if (
        type(left) is torch.Tensor
        and type(right) is torch.Tensor
        and left.requires_grad != right.requires_grad
        and left.ndim == right.ndim
        and left.dtype == right.dtype
        and left.dtype in (torch.float64, torch.float32)
        and torch.is_grad_enabled()
        and torch.autograd.forward_ad._current_level < 0
        and all(
            x.layout == torch.strided
            and not x.is_nested
            and not is_functorch_wrapped_tensor(x)
            for x in (left, right)
        )
    ):
        value, factor = (left, right) if left.requires_grad else (right, left)
        shape = torch.broadcast_shapes(value.shape, factor.shape)
        size = shape.numel() * value.element_size()
        if size > limit and shape != value.shape:
            for axis, width in enumerate(shape):
                if factor.size(axis) == 1 and width > 1:
                    count = max(1, limit * width // size)
                    return cast(
                        torch.Tensor,
                        _BroadcastProduct.apply(
                            value, factor, axis, count, value is right
                        ),
                    )
    return left * right


class _CumulativeSum(torch.autograd.Function):
    """Cumulative sum with a compact adjoint for a broadcast cotangent."""

    generate_vmap_rule = True

    @staticmethod
    def forward(value: torch.Tensor, dim: int) -> torch.Tensor:
        """Use the native inclusive cumulative sum.

        Parameters
        ----------
        value : torch.Tensor
            The operands of the cumulative sum.
        dim : int
            The axis of the sum, counted from the end.

        Returns
        -------
        torch.Tensor
            The inclusive cumulative sums along that axis.
        """
        return torch.cumsum(value, dim=dim)

    @staticmethod
    def setup_context(
        ctx: torch.autograd.function.FunctionCtx,
        inputs: tuple[torch.Tensor, int],
        output: torch.Tensor,
    ) -> None:
        """Retain only the scan axis for both derivatives.

        Parameters
        ----------
        ctx : FunctionCtx
            The context used by the derivatives.
        inputs : tuple of (torch.Tensor, int)
            The operand and its scan axis.
        output : torch.Tensor
            The cumulative sums, unused by the derivatives.
        """
        ctx.dim = inputs[1]  # type: ignore[attr-defined]

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, grad: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        """Return the suffix sum of the cotangent.

        Parameters
        ----------
        ctx : FunctionCtx
            The context holding the scan axis.
        grad : torch.Tensor
            The incoming cotangent.

        Returns
        -------
        tuple of (torch.Tensor, None)
            The suffix sums and the absent derivative of the axis.
        """
        dim: int = ctx.dim  # type: ignore[attr-defined]
        size = grad.shape[dim]
        if size > 1 and grad.stride(dim) == 0:
            # Each suffix repeats one value. Form it with one multiplication
            # and a count per position, without reversing and scanning the data.
            shape = [1] * grad.ndim
            shape[dim] = size
            counts = torch.arange(size, 0, -1, dtype=grad.dtype, device=grad.device)
            return grad.narrow(dim, 0, 1) * counts.reshape(shape), None
        return grad.flip(dim).cumsum(dim).flip(dim), None

    @staticmethod
    def jvp(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, tangent: torch.Tensor, _dim: None
    ) -> torch.Tensor:
        """Cumulatively sum the tangent along the same axis.

        Parameters
        ----------
        ctx : FunctionCtx
            The context holding the scan axis.
        tangent : torch.Tensor
            The direction in the operand.
        _dim : None
            The absent direction in the axis.

        Returns
        -------
        torch.Tensor
            The inclusive cumulative sums of the direction.
        """
        dim: int = ctx.dim  # type: ignore[attr-defined]
        return torch.cumsum(tangent, dim=dim)


def scan_axis(
    operator: AxisScan, value: torch.Tensor, dim: int, *, descending: bool = False
) -> torch.Tensor:
    """Apply an operation along one axis, keeping the shape.

    Parameters
    ----------
    operator : AxisScan
        The operation. ``sort`` and ``argsort`` are stable: equal entries
        keep their order, in both directions.
    value : torch.Tensor
        The operand.
    dim : int
        The axis, negative.
    descending : bool, optional
        Whether ``sort`` and ``argsort`` order from largest to smallest.

    Returns
    -------
    torch.Tensor
        The result, of the operand's shape; ``argsort`` gives ``int64``
        positions along the axis.

    Raises
    ------
    ValueError
        If ``descending`` is given for an operation that does not order.
    """
    _check_dim(value, dim)
    if descending and operator not in ("sort", "argsort"):
        raise ValueError(f"{operator} has no order to reverse")
    if operator == "cumsum":
        if (
            value.dtype == torch.float64
            and value.device.type == "cpu"
            and value.requires_grad
            and torch.is_grad_enabled()
        ):
            return cast("torch.Tensor", _CumulativeSum.apply(value, dim))
        return torch.cumsum(value, dim=dim)
    if operator == "cumprod":
        return torch.cumprod(value, dim=dim)
    if operator == "cummax":
        return torch.cummax(value, dim=dim).values
    if operator == "cummin":
        return torch.cummin(value, dim=dim).values
    if operator == "softmax":
        return torch.softmax(value, dim=dim)
    if operator == "log_softmax":
        return torch.log_softmax(value, dim=dim)
    if operator == "normalize":
        return value / value.sum(dim=dim, keepdim=True)
    ordered = torch.sort(value, dim=dim, descending=descending, stable=True)
    return ordered.values if operator == "sort" else ordered.indices


def topk(
    value: torch.Tensor, count: int, dim: int, *, largest: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``count`` largest (or smallest) entries along one axis, in order.

    Parameters
    ----------
    value : torch.Tensor
        The operand.
    count : int
        How many entries to keep, at most the axis's extent.
    dim : int
        The axis, negative.
    largest : bool, optional
        Whether to keep the largest entries, ordered from the largest, or
        the smallest, ordered from the smallest.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The kept entries and their ``int64`` positions along the axis, each
        with the axis's extent replaced by ``count``. Ties keep the order of
        their positions.

    Raises
    ------
    ValueError
        If ``count`` is negative or exceeds the extent.
    """
    _check_dim(value, dim)
    if not 0 <= count <= int(value.shape[dim]):
        raise ValueError(
            f"topk keeps {count} of an axis of {int(value.shape[dim])} entries"
        )
    ordered = torch.sort(value, dim=dim, descending=largest, stable=True)
    return ordered.values.narrow(dim, 0, count), ordered.indices.narrow(dim, 0, count)


def gather(value: torch.Tensor, index: torch.Tensor, dim: int) -> torch.Tensor:
    """Select entries along one axis at integer positions.

    ``result[..., i, ...] = value[..., index[..., i, ...], ...]`` along the
    axis, as [`torch.gather`][torch.gather] defines it.

    Parameters
    ----------
    value : torch.Tensor
        The operand.
    index : torch.Tensor
        Integer positions, of the operand's rank, with every extent but the
        axis's equal to the operand's.
    dim : int
        The axis, negative.

    Returns
    -------
    torch.Tensor
        The selection, of the index's shape; the gradient adds into the
        selected entries.

    Raises
    ------
    ValueError
        If the ranks or the other extents differ.
    TypeError
        If the index does not hold integers.
    TensorKernelAbort
        ``tensor-index:range`` if a position is outside the axis.
    """
    _check_dim(value, dim)
    _index_dtype(index, "gather")
    _same_frame(value, index, dim, "gather")
    extent = int(value.shape[dim])
    safe = _within(
        index,
        0,
        extent - 1,
        "tensor-index:range",
        f"a gather position is outside an axis of {extent} entries",
    )
    return torch.gather(value, dim, safe)


def scatter_add(
    target: torch.Tensor, index: torch.Tensor, values: torch.Tensor, dim: int
) -> torch.Tensor:
    """Add values into a tensor at integer positions along one axis.

    ``result = target`` with ``values[..., i, ...]`` added at
    ``target[..., index[..., i, ...], ...]``, as
    [`torch.Tensor.scatter_add`][torch.Tensor.scatter_add] defines it;
    several values at one position add.

    Parameters
    ----------
    target : torch.Tensor
        The tensor added into.
    index : torch.Tensor
        Integer positions along the axis, of the values' shape.
    values : torch.Tensor
        The values, of the target's rank, with every extent but the axis's
        equal to the target's.
    dim : int
        The axis, negative.

    Returns
    -------
    torch.Tensor
        A new tensor of the target's shape, differentiable in the target
        and the values.

    Raises
    ------
    ValueError
        If the shapes do not fit.
    TypeError
        If the index does not hold integers.
    TensorKernelAbort
        ``tensor-index:range`` if a position is outside the axis.
    """
    _check_dim(target, dim)
    _index_dtype(index, "scatter_add")
    if index.shape != values.shape:
        raise ValueError("scatter_add takes an index of the values' shape")
    _same_frame(target, values, dim, "scatter_add")
    values = values.to(target.dtype)
    if index.device.type == "cpu" and target.device.type == "cpu":
        return opaque_call(_scatter_add_cpu, target, index, values, dim)
    return target.scatter_add(dim, _scatter_index(target, index, dim), values)


def _scatter_add_cpu(
    target: torch.Tensor, index: torch.Tensor, values: torch.Tensor, dim: int
) -> torch.Tensor:
    """Scatter with the CPU kernel's own bounds check on the valid path.

    Parameters
    ----------
    target, index, values : torch.Tensor
        The output's initial values, destination positions and updates.
    dim : int
        The scatter axis.

    Returns
    -------
    torch.Tensor
        The updated result.

    Raises
    ------
    TensorKernelAbort
        If a position is outside its axis.
    RuntimeError or IndexError
        If the native operation refuses an operand for another reason.
    """
    try:
        return target.scatter_add(dim, index, values)
    except RuntimeError, IndexError:
        # A shared invalid index raises immediately. A positional
        # check records the bad row and gives the retry safe positions.
        safe = _scatter_index(target, index, dim)
        if safe is index:
            raise
        return target.scatter_add(dim, safe, values)


def _scatter_index(target: torch.Tensor, index: torch.Tensor, dim: int) -> torch.Tensor:
    """Check and, under a positional mapping, clamp the scatter index.

    Parameters
    ----------
    target : torch.Tensor
        The output whose shape bounds positions.
    index : torch.Tensor
        The destination positions.
    dim : int
        The scatter axis.

    Returns
    -------
    torch.Tensor
        The checked positions.
    """
    extent = int(target.shape[dim])
    return _within(
        index,
        0,
        extent - 1,
        "tensor-index:range",
        f"a scatter position is outside an axis of {extent} entries",
    )


def segment_reduce(
    operator: SegmentReduction,
    values: torch.Tensor,
    segments: torch.Tensor,
    count: int,
    dim: int,
) -> torch.Tensor:
    """Combine the entries of one axis that share a segment.

    Entry ``i`` of the axis belongs to segment ``segments[i]``; segment
    ``s`` of the result combines its members with ``operator``. An empty
    segment holds the operator's identity: zero for ``sum``, the least
    value of the element type for ``max`` (negative infinity for reals),
    and the greatest for ``min``.

    Parameters
    ----------
    operator : SegmentReduction
        The combination.
    values : torch.Tensor
        The operand.
    segments : torch.Tensor
        A vector of integer segment ids, one per entry of the axis.
    count : int
        The number of segments.
    dim : int
        The axis, negative.

    Returns
    -------
    torch.Tensor
        The operand with the axis replaced by one of ``count`` entries.
        ``sum`` passes the gradient to every member; ``max`` and ``min``
        share it equally among the members equal to the result.

    Raises
    ------
    ValueError
        If the ids are not one per entry or ``count`` is negative.
    TypeError
        If the ids are not integers.
    TensorKernelAbort
        ``tensor-index:range`` if an id is outside ``[0, count)``.
    """
    _check_dim(values, dim)
    _index_dtype(segments, f"segment_{operator}")
    if count < 0:
        raise ValueError("a segment reduction has a nonnegative segment count")
    if segments.dim() != 1 or int(segments.shape[0]) != int(values.shape[dim]):
        raise ValueError(
            f"segment_{operator} takes one segment id per entry of its axis"
        )
    if count == 0 and int(segments.shape[0]) > 0:
        raise TensorKernelAbort(
            "tensor-index:range", "an entry is assigned to one of no segments"
        )
    segments = _within(
        segments,
        0,
        count - 1,
        "tensor-index:range",
        f"a segment id is outside {count} segments",
    )
    position = values.dim() + dim
    shape = (*values.shape[:position], count, *values.shape[position + 1 :])
    if operator == "sum":
        if (
            values.ndim == 1
            and values.dtype in (torch.float32, torch.float64)
            and segments.dtype == torch.int64
            and not torch.is_grad_enabled()
            and torch.autograd.forward_ad._current_level < 0
            and all(
                type(tensor) is torch.Tensor
                and tensor.device.type == "cpu"
                and tensor.layout == torch.strided
                and tensor.is_contiguous()
                and not tensor.is_neg()
                and not is_functorch_wrapped_tensor(tensor)
                for tensor in (values, segments)
            )
        ):
            # Each id selects one scalar. The CPU vector scatter adds them
            # in input order without scaling each value by the unit weight.
            return values.new_zeros(shape).scatter_add(0, segments, values)
        return values.new_zeros(shape).index_add(position, segments, values)
    trailing = values.dim() - position - 1
    index = segments.reshape((*segments.shape, *(1 for _ in range(trailing)))).expand(
        values.shape[position:]
    )
    index = index.expand(values.shape)
    reduction = "amax" if operator == "max" else "amin"
    identity = _extreme(values.dtype, least=operator == "max")
    initial = values.new_full(shape, identity)
    return initial.scatter_reduce(position, index, values, reduction, include_self=True)


def _extreme(dtype: torch.dtype, *, least: bool) -> float | int | bool:
    """The least or greatest value of an element type.

    Parameters
    ----------
    dtype : torch.dtype
        The element type.
    least : bool
        Whether the least value is wanted.

    Returns
    -------
    float | int | bool
        Negative or positive infinity for reals, the integer bound for
        integers, and ``False`` or ``True`` for Booleans.
    """
    if dtype.is_floating_point:
        return float("-inf") if least else float("inf")
    if dtype == torch.bool:
        return not least
    bounds = torch.iinfo(dtype)
    return bounds.min if least else bounds.max


def window(
    value: torch.Tensor, start: torch.Tensor, length: int, dim: int
) -> torch.Tensor:
    """Windows of a static length along one axis, at positions read at run time.

    For a scalar ``start`` the result keeps ``value[..., start : start +
    length, ...]`` along the axis. For a tensor of starts of shape ``S``,
    the result holds one such window per start, with ``S`` leading.

    Parameters
    ----------
    value : torch.Tensor
        The operand.
    start : torch.Tensor
        An integer first position, or a tensor of them.
    length : int
        The window's extent, at least one.
    dim : int
        The axis, negative.

    Returns
    -------
    torch.Tensor
        ``S`` followed by the operand's shape with the axis's extent
        replaced by ``length``; the gradient adds into the windowed entries.

    Raises
    ------
    ValueError
        If ``length`` is below one or exceeds the axis.
    TypeError
        If ``start`` does not hold integers.
    TensorKernelAbort
        ``tensor-slice:range`` if a window starts before the axis or ends
        past it; checked before any entry is read.
    """
    _check_dim(value, dim)
    _index_dtype(start, "slice")
    extent = int(value.shape[dim])
    if not 1 <= length <= extent:
        raise ValueError(f"a slice of {length} entries of an axis of {extent}")
    first = _within(
        start,
        0,
        extent - length,
        "tensor-slice:range",
        f"a slice of {length} entries starts outside 0 to {extent - length} "
        f"on an axis of {extent}",
    )
    position = value.dim() + dim
    offsets = torch.arange(length, device=value.device, dtype=torch.long)
    rows = first.unsqueeze(-1) + offsets
    # On wasm32 avoid the general multidimensional indexing loop for a
    # dense vector. The adjoint of index_select accumulates repeated rows
    # directly, without allocating every possible sliding window.
    if (
        sys.platform == "emscripten"
        and value.ndim == 1
        and type(value) is torch.Tensor
        and value.layout == torch.strided
        and value.dtype in (torch.float32, torch.float64)
        and rows.dtype == torch.long
        and not is_functorch_wrapped_tensor(value)
        and not is_functorch_wrapped_tensor(rows)
    ):
        return torch.index_select(value, 0, rows.flatten()).reshape(rows.shape)
    if position == 0:
        return value[rows]
    return value.movedim(position, 0)[rows].movedim(start.dim(), start.dim() + position)


def concat(parts: Sequence[torch.Tensor], dim: int) -> torch.Tensor:
    """Join tensors along one axis.

    Parameters
    ----------
    parts : Sequence[torch.Tensor]
        Tensors of one rank whose other extents agree.
    dim : int
        The axis, negative.

    Returns
    -------
    torch.Tensor
        The joined tensor, whose axis's extent is the sum of the parts'.

    Raises
    ------
    ValueError
        If fewer than two parts are given, or their ranks differ.
    """
    if len(parts) < 2 or len({part.dim() for part in parts}) != 1:
        raise ValueError("concat joins two or more tensors of one rank")
    _check_dim(parts[0], dim)
    return torch.cat(tuple(parts), dim=dim)


def interpolate(
    grid: torch.Tensor,
    coordinates: torch.Tensor,
    *,
    padding: Padding,
    order: InterpolationOrder = "linear",
) -> torch.Tensor:
    """Read a grid of values at real coordinates.

    The grid's first ``d`` axes are sampled, where ``d`` is the extent of
    the coordinates' last axis; the remaining axes are carried as channels.
    A coordinate counts in index units, so ``k`` is the ``k``-th grid point
    of its axis. ``linear`` is the tensor-product (multilinear) rule
    ``sum_c prod_i w_i(c) g[c]`` over the ``2^d`` corners ``c`` of the cell
    holding the point, with ``w_i = 1 - t_i`` or ``t_i`` for the fractional
    part ``t_i``; ``nearest`` reads the closest grid point, rounding a half
    to even. ``border`` clamps each coordinate into the grid, and ``zeros``
    reads every grid point outside it as zero.

    Parameters
    ----------
    grid : torch.Tensor
        A real tensor of rank at least ``d``.
    coordinates : torch.Tensor
        Real coordinates whose last axis has ``d`` entries.
    padding : Padding
        The rule outside the grid.
    order : InterpolationOrder, optional
        The interpolation rule.

    Returns
    -------
    torch.Tensor
        The coordinates' leading shape followed by the grid's channel shape.
        ``linear`` is differentiable in the grid and in the coordinates
        (piecewise linear, with the derivative of the cell to the right at
        a grid point); ``nearest`` in the grid only.

    Raises
    ------
    ValueError
        If the coordinates have no axis, or more coordinates than the grid
        has axes, or a sampled axis is empty.
    """
    if coordinates.dim() == 0:
        raise ValueError("interpolate takes coordinates with a last axis")
    rank = int(coordinates.shape[-1])
    if rank == 0 or rank > grid.dim():
        raise ValueError(
            f"interpolate reads {rank} coordinates of a rank-{grid.dim()} grid"
        )
    extents = tuple(int(extent) for extent in grid.shape[:rank])
    if 0 in extents:
        raise ValueError("interpolate samples an empty grid axis")
    channels = tuple(grid.shape[rank:])
    flat = grid.reshape(-1, *channels)
    points = coordinates.to(
        grid.dtype if grid.is_floating_point() else coordinates.dtype
    )
    if order == "linear" and rank <= _FUSED_SAMPLER_RANK and grid.is_floating_point():
        return _fused_linear(grid, points, extents, channels, padding)
    if padding == "border":
        upper = points.new_tensor([extent - 1 for extent in extents])
        points = torch.minimum(torch.clamp(points, min=0), upper)
    strides = []
    stride = 1
    for extent in reversed(extents):
        strides.append(stride)
        stride *= extent
    strides.reverse()
    lead = (Ellipsis, *(None for _ in channels))

    def read(corner: torch.Tensor) -> torch.Tensor:
        """Grid values at integer corners, zero outside the grid.

        Parameters
        ----------
        corner : torch.Tensor
            Integer positions whose last axis has ``d`` entries.

        Returns
        -------
        torch.Tensor
            The values, with channels trailing.
        """
        inside = torch.ones(corner.shape[:-1], dtype=torch.bool, device=corner.device)
        offset = torch.zeros(corner.shape[:-1], dtype=torch.long, device=corner.device)
        for axis, (extent, step) in enumerate(zip(extents, strides, strict=True)):
            position = corner[..., axis]
            inside = inside & (position >= 0) & (position < extent)
            offset = offset + position.clamp(0, extent - 1) * step
        values = flat[offset]
        return values * inside[lead].to(values.dtype)

    if order == "nearest":
        return read(torch.round(points).long())
    base = torch.floor(points)
    fraction = points - base
    corners = base.long()
    result: torch.Tensor | None = None
    for choice in product((0, 1), repeat=rank):
        shift = corners.new_tensor(choice)
        weight = torch.ones_like(fraction[..., 0])
        for axis, high in enumerate(choice):
            part = fraction[..., axis]
            weight = weight * (part if high else 1 - part)
        term = weight[lead] * read(corners + shift)
        result = term if result is None else result + term
    assert result is not None
    return result


_FUSED_SAMPLER_RANK = 3
"""The most sampled axes PyTorch's fused grid samplers read."""


def _fused_linear(
    grid: torch.Tensor,
    points: torch.Tensor,
    extents: tuple[int, ...],
    channels: tuple[int, ...],
    padding: Padding,
) -> torch.Tensor:
    """Multilinear interpolation by PyTorch's fused grid sampler.

    [`torch.nn.functional.grid_sample`][torch.nn.functional.grid_sample]
    with aligned corners reads a coordinate ``k`` of an axis of ``n``
    points at the normalized position ``2k / (n - 1) - 1``, and its
    ``border`` and ``zeros`` padding are the rules of `interpolate`. An
    axis of one point has no normalized scale, so it is first widened to
    two points: a copy of the point under ``border``, which the clamp
    reads alone, and a zero under ``zeros``, the value beyond the grid. A
    single sampled axis is read as the second axis of a grid one point
    high. The normalization rounds, so a coordinate equal to a grid point
    reads the same value to rounding but may take the derivative of the
    cell on either side of it.

    Parameters
    ----------
    grid : torch.Tensor
        A real grid whose leading axes are sampled.
    points : torch.Tensor
        Coordinates of the grid's dtype, at most three per point.
    extents : tuple[int, ...]
        The sampled axes' extents, each at least one.
    channels : tuple[int, ...]
        The grid's remaining axes.
    padding : Padding
        The rule outside the grid.

    Returns
    -------
    torch.Tensor
        The points' leading shape followed by the channel shape.
    """
    rank = len(extents)
    sampled = grid
    widened = list(extents)
    for axis, extent in enumerate(extents):
        if extent == 1:
            beside = sampled if padding == "border" else torch.zeros_like(sampled)
            sampled = torch.cat((sampled, beside), dim=axis)
            widened[axis] = 2
    width = math.prod(channels)
    spatial = (1, *widened) if rank == 1 else tuple(widened)
    planes = (
        sampled.reshape(1, 1, *spatial)
        if width == 1
        else sampled.reshape(*spatial, width).movedim(-1, 0).unsqueeze(0)
    )
    if all(extent == widened[0] for extent in widened):
        normalized = (points.flip(-1) * (2.0 / (widened[0] - 1)) - 1.0).reshape(
            -1, rank
        )
    else:
        scale = points.new_tensor([2.0 / (extent - 1) for extent in widened])
        normalized = (points * scale - 1.0).flip(-1).reshape(-1, rank)
    count = int(normalized.shape[0])
    if rank == 1:
        normalized = torch.cat((normalized, -torch.ones_like(normalized)), dim=-1)
    layout = (1,) * (max(rank, 2) - 1)
    read = F.grid_sample(
        planes,
        normalized.reshape(1, *layout, count, max(rank, 2)),
        mode="bilinear",
        padding_mode=padding,
        align_corners=True,
    )
    result_shape = (*points.shape[:-1], *channels)
    if width == 1:
        return read.reshape(result_shape)
    return read.reshape(width, count).transpose(0, 1).reshape(result_shape)


def compact(
    mask: torch.Tensor, values: torch.Tensor, capacity: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the entries a mask selects, in order, at a static capacity.

    The mask's last axis names the entries; the values carry the mask's
    shape followed by trailing axes of their own. The kept entries come
    first, in their original order, and the remaining slots hold zeros.

    Parameters
    ----------
    mask : torch.Tensor
        A Boolean tensor whose last axis names the entries.
    values : torch.Tensor
        A tensor whose leading shape is the mask's.
    capacity : int
        The number of slots, nonnegative.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        The kept values, with the entry axis of extent ``capacity``; the
        ``int64`` number kept, of the mask's leading shape; and the Boolean
        validity of each slot. The gradient passes to the kept values.

    Raises
    ------
    ValueError
        If the mask is not Boolean, has no axis, or does not lead the
        values' shape, or the capacity is negative.
    TensorKernelAbort
        ``tensor-compact:capacity`` if more entries are kept than the
        capacity holds.
    """
    if mask.dtype != torch.bool or mask.dim() == 0:
        raise ValueError("compact takes a Boolean mask with an entry axis")
    if tuple(values.shape[: mask.dim()]) != tuple(mask.shape):
        raise ValueError("compact takes values whose leading shape is the mask's")
    if capacity < 0:
        raise ValueError("compact takes a nonnegative capacity")
    entries = int(mask.shape[-1])
    leading = tuple(mask.shape[:-1])
    trailing = tuple(values.shape[mask.dim() :])
    slots = torch.arange(
        capacity,
        device=mask.device,
        dtype=torch.int32 if capacity < 2**31 else torch.int64,
    )
    if entries == 0:
        kept = mask.new_zeros(leading, dtype=torch.long)
        shape = (*leading, capacity, *trailing)
        return values.new_zeros(shape), kept, slots < kept.unsqueeze(-1)
    # Each kept entry's slot is the number of kept entries before it; a
    # dropped entry is written to one spare slot past the capacity, which
    # the result leaves out.
    # The ranks become the slots in place: no other tensor of the entries'
    # length is made but the result.
    slot = torch.cumsum(mask, dim=-1)
    kept = slot[..., -1].clone()
    if capacity < entries:
        _abort_unless(
            kept <= capacity,
            "tensor-compact:capacity",
            f"more entries are kept than a capacity of {capacity} holds",
        )
        if depends_on_position(slot):
            slot.clamp_(max=capacity + 1)
    slot.sub_(1).masked_fill_(~mask, capacity)
    rows = math.prod(leading)
    if rows > 1:
        # Row r's slots follow the capacity + 1 slots of the rows before it.
        slot.view(rows, entries).add_(
            torch.arange(rows, device=mask.device).unsqueeze(-1) * (capacity + 1)
        )
    flat = values.reshape(rows * entries, *trailing) if leading else values
    flat_slot = slot.reshape(rows * entries) if leading else slot
    if trailing:
        flat_slot = flat_slot.reshape(rows * entries, *(1 for _ in trailing)).expand_as(
            flat
        )
    # Retained entries have distinct destinations. Only the unseen spill
    # slot receives multiple writes, so they do not need a reduction.
    placed = flat.new_zeros((rows * (capacity + 1), *trailing)).scatter(
        0, flat_slot, flat
    )
    placed = placed.view(*leading, capacity + 1, *trailing) if leading else placed
    return (
        placed.narrow(len(leading), 0, capacity),
        kept,
        slots < kept.unsqueeze(-1),
    )


def runs(
    labels: torch.Tensor, capacity: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run-length encoding of the last axis at a static capacity.

    A run is a maximal stretch of equal consecutive labels. Real labels
    compare with ``==``, so each NaN is a run of its own.

    Parameters
    ----------
    labels : torch.Tensor
        A tensor whose last axis holds the sequence; leading axes are
        independent sequences.
    capacity : int
        The number of run slots, nonnegative.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        Each run's ``int64`` first position, its ``int64`` length, and its
        label, each with the last axis of extent ``capacity`` and zeros in
        unused slots; the ``int64`` number of runs; and the Boolean validity
        of each slot. The gradient of real labels passes to each run's
        first entry.

    Raises
    ------
    ValueError
        If the labels have no axis or the capacity is negative.
    TensorKernelAbort
        ``tensor-runs:capacity`` if there are more runs than the capacity
        holds.
    """
    if labels.dim() == 0:
        raise ValueError("runs takes labels with a last axis")
    if capacity < 0:
        raise ValueError("runs takes a nonnegative capacity")
    entries = int(labels.shape[-1])
    first = torch.ones(
        (*labels.shape[:-1], min(entries, 1)), dtype=torch.bool, device=labels.device
    )
    boundary = torch.cat((first, labels[..., 1:] != labels[..., :-1]), dim=-1)
    _abort_unless(
        boundary.sum(-1) <= capacity,
        "tensor-runs:capacity",
        f"more runs than a capacity of {capacity} holds",
    )
    positions = torch.arange(entries, device=labels.device).expand(labels.shape)
    starts, count, valid = compact(boundary, positions, capacity)
    values, _, _ = compact(boundary, labels, capacity)
    following = torch.cat(
        (
            starts[..., 1:],
            starts.new_full((*starts.shape[:-1], min(capacity, 1)), entries),
        ),
        dim=-1,
    )[..., :capacity]
    slots = torch.arange(capacity, device=labels.device)
    following = torch.where(
        slots + 1 < count.unsqueeze(-1), following, torch.full_like(following, entries)
    )
    lengths = torch.where(valid, following - starts, torch.zeros_like(starts))
    return starts, lengths, values, count, valid


def _same_frame(value: torch.Tensor, other: torch.Tensor, dim: int, what: str) -> None:
    """Require two tensors to share a rank and every extent but one axis's.

    Parameters
    ----------
    value : torch.Tensor
        The first tensor.
    other : torch.Tensor
        The second tensor.
    dim : int
        The axis whose extents may differ, negative.
    what : str
        The operation, for the diagnostic.

    Raises
    ------
    ValueError
        If the ranks or another extent differ.
    """
    if value.dim() != other.dim():
        raise ValueError(f"{what} takes operands of one rank")
    position = value.dim() + dim
    for axis, (left, right) in enumerate(zip(value.shape, other.shape, strict=True)):
        if axis != position and int(left) != int(right):
            raise ValueError(f"{what} takes operands whose other extents agree")


__all__ = [
    "AxisReduction",
    "AxisScan",
    "InterpolationOrder",
    "Padding",
    "SegmentReduction",
    "TensorKernelAbort",
    "compact",
    "concat",
    "gather",
    "interpolate",
    "quantile",
    "reduce_axis",
    "runs",
    "scan_axis",
    "scatter_add",
    "segment_reduce",
    "topk",
    "window",
]
