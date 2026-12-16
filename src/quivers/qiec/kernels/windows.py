"""Ordered reductions of a pure basis over the support of a lag window."""

from __future__ import annotations

from typing import cast

import torch
from torch._C._functorch import is_functorch_wrapped_tensor

from quivers._positions import depends_on_position, map_position_values
from quivers._traced import GraphCache, opaque_call, signature
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.kernel_functions import KernelFunction
from quivers.qiec.numbers import PositionDependentControl
from quivers.qiec.tensor_kernels import (
    KernelCall,
    KernelTypeError,
    KernelTyping,
    OperandSpec,
    TensorKernelSpec,
    split_tensor,
    tensor,
)
from quivers.qiec.types import BOOL, REAL, FunctionType, IndexTerm, TypeExpr
from quivers.special._native_library import native_operator

_NAME = "ordered_window_sum"
_CALLBACK_REPLAY = GraphCache(8, aten_fallback=False)
_WINDOW_INDICES = native_operator("quivers_axis", "window_indices")


def _axis(typing: KernelTyping, name: str, position: int) -> IndexTerm:
    """Read the only axis of a real vector operand."""
    element, axes = split_tensor(_NAME, name, typing.operands[position])
    if element != REAL or len(axes) != 1:
        raise KernelTypeError(
            f"kernel:{_NAME}:operands", f"{name} must be a one-axis Real tensor"
        )
    return axes[0]


def _callback_type(typing: KernelTyping) -> FunctionType:
    """The type of a pure basis or its antiderivative at a scalar lag."""
    width = _axis(typing, "initial", 8)
    return FunctionType(
        parameter=REAL,
        result=tensor(REAL, (width,)),
        effects=EMPTY_ROW,
    )


def _rule(typing: KernelTyping) -> TypeExpr:
    """Require aligned event columns and return a row per query."""
    event = _axis(typing, "starts", 0)
    stop = _axis(typing, "stops", 1)
    weight = _axis(typing, "weights", 2)
    query = _axis(typing, "queries", 3)
    width = _axis(typing, "initial", 8)
    if event != stop or event != weight:
        raise KernelTypeError(f"kernel:{_NAME}:axes", "event columns must use one axis")
    if typing.operands[4:8] != (REAL, REAL, REAL, BOOL):
        raise KernelTypeError(
            f"kernel:{_NAME}:bounds", "scale, bounds and mode must be scalars"
        )
    if typing.operands[9] != _callback_type(typing):
        raise KernelTypeError(
            f"kernel:{_NAME}:function",
            "the pure callback takes a real lag and returns one row",
        )
    return tensor(REAL, (query, width))


def _window_indices(
    starts: torch.Tensor,
    stops: torch.Tensor,
    queries: torch.Tensor,
    scale: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    held: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select supported query and event positions in query-major order."""
    operands = (starts, stops, queries, scale, low, high)
    if starts.numel() * queries.numel() >= 2048 and all(
        type(x) is torch.Tensor
        and x.device.type == "cpu"
        and x.dtype == torch.float64
        and x.is_contiguous()
        and not x.is_neg()
        and not is_functorch_wrapped_tensor(x)
        for x in operands
    ):
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            _WINDOW_INDICES(
                starts,
                stops,
                queries,
                scale,
                low,
                high,
                held,
            ),
        )
    upper = (queries[:, None] - starts[None, :]) * scale
    if held:
        lower = (queries[:, None] - stops[None, :]) * scale
        mask = (upper > low) & (lower < high)
    else:
        mask = (upper >= low) & (upper <= high)
    return mask.nonzero(as_tuple=True)


def _basis_rows(
    function: KernelFunction,
    lags: torch.Tensor,
    parameters: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Evaluate active lags together, with scalar checks in their original order."""

    def mapped(active: torch.Tensor, *held: torch.Tensor) -> torch.Tensor:
        def at(lag: torch.Tensor) -> torch.Tensor:
            return cast(torch.Tensor, function(lag, held))

        try:
            rows, accepted = map_position_values(at, active)
            if bool(accepted.all()):
                return rows
        except PositionDependentControl, ValueError, RuntimeError:
            # A host choice or validation check may require individual lags.
            # The retry visits them in order, so the first failure is preserved.
            pass
        return torch.stack([at(lag) for lag in active.unbind()])

    inputs = (lags, *parameters)
    forward_ad = torch.autograd.forward_ad
    dual_level = forward_ad._current_level >= 0
    if any(
        type(value) is not torch.Tensor
        or value.is_neg()
        or value.is_conj()
        or is_functorch_wrapped_tensor(value)
        or (torch.is_grad_enabled() and value.requires_grad)
        or (dual_level and forward_ad.unpack_dual(value).tangent is not None)
        for value in inputs
    ):
        return mapped(*inputs)
    return _CALLBACK_REPLAY.call_flat(
        function, signature(inputs), mapped, inputs, physical=True
    )


def _accumulate(
    initial: torch.Tensor,
    rows: torch.Tensor,
    weights: torch.Tensor,
    query: torch.Tensor,
    event: torch.Tensor,
    events: int,
) -> torch.Tensor:
    """Fold event contributions without reordering additions within a query."""
    queries, width = initial.shape
    if initial.device.type == "cpu" and initial.dtype in (torch.float32, torch.float64):
        # The rank-one CPU index_add visits updates in source order. Flatten
        # each destination so that the per-entry recurrence uses that path.
        flat = initial.reshape(-1)
        if width == 1:
            return flat.index_add(0, query, rows.flatten() * weights).unsqueeze(-1)
        contributions = rows * weights[:, None]
        column = torch.arange(width, device=initial.device)
        destination = query[:, None] * width + column
        return flat.index_add(
            0, destination.flatten(), contributions.flatten()
        ).reshape(queries, width)
    # One event has at most one contribution for each query. A backend that
    # can reorder repeated destinations can still update this slice at once.
    contributions = rows * weights[:, None]
    for position in range(events):
        selected = event == position
        target = query[selected]
        replacement = initial.index_select(0, target) + contributions[selected]
        initial = initial.index_copy(0, target, replacement)
    return initial


def _apply_window(
    starts: torch.Tensor,
    stops: torch.Tensor,
    weights: torch.Tensor,
    queries: torch.Tensor,
    scale: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    held: torch.Tensor,
    initial: torch.Tensor,
    function: KernelFunction,
    parameters: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Select and gather active lags, apply the basis, and fold in event order."""
    if any(
        depends_on_position(value)
        for value in (
            starts,
            stops,
            weights,
            queries,
            scale,
            low,
            high,
            held,
            *parameters,
        )
    ):
        raise PositionDependentControl("the active interval support")
    interval = bool(held)
    query, event = _window_indices(starts, stops, queries, scale, low, high, interval)
    at = torch.index_select(queries, 0, query)
    upper = (at - torch.index_select(starts, 0, event)) * scale
    if interval:
        lower = (at - torch.index_select(stops, 0, event)) * scale
        end = torch.where(upper <= high, upper, high)
        begin = torch.where(lower >= low, lower, low)
        lags = torch.stack((end, begin), dim=-1).flatten()
    else:
        lags = upper
    output = initial.expand(queries.numel(), initial.numel())
    if query.numel() == 0:
        # Retain zero tangents without adding +0 to the initializer or
        # evaluating a basis outside its declared support.
        link = lags.sum() + weights[:0].sum()
        for parameter in parameters:
            if parameter.is_floating_point():
                link = link + parameter.reshape(-1)[:0].sum()
        return output.index_add(0, query, link.expand(0, initial.numel()))
    rows = _basis_rows(function, lags, parameters)
    if interval:
        end, begin = rows.reshape(query.numel(), 2, initial.numel()).unbind(1)
        rows = end - begin
    selected = torch.index_select(weights, 0, event)
    return _accumulate(output, rows, selected, query, event, starts.numel())


def _execute(call: KernelCall) -> torch.Tensor:
    """Record the fixed-output reduction with its live callback captures."""
    function = cast(KernelFunction, call.operands[-1])
    return opaque_call(
        _apply_window, *call.operands[:-1], function, function.parameters
    )


KERNELS = (
    TensorKernelSpec(
        name=_NAME,
        family="window",
        summary="Apply a pure basis within temporal support and add contributions in event order.",
        operands=(
            *(
                OperandSpec(name=name)
                for name in (
                    "starts",
                    "stops",
                    "weights",
                    "queries",
                    "scale",
                    "low",
                    "high",
                    "held",
                    "initial",
                )
            ),
            OperandSpec(
                name="basis",
                kind="function",
                expects=_callback_type,
                capture_all_tensors=True,
            ),
        ),
        rule=_rule,
        implementation=_execute,
        gradient="The active set is discrete, so its changes at the edges have no derivative.",
    ),
)
"""Checked window reductions."""

__all__ = ["KERNELS"]
