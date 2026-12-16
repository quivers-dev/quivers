"""Tensor capabilities for native differential equation solvers."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, cast

import torch
from torch.overrides import _get_current_function_mode_stack
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

from quivers._lazy import lazy_module
from quivers._traced import _Provenance, _Recorder

if TYPE_CHECKING:
    from quivers.special import _native_library
else:
    _native_library = lazy_module("quivers.special._native_library")


def ordinary_binary64(tensor: torch.Tensor) -> bool:
    """Check whether native reads see a tensor's logical coordinates.

    Parameters
    ----------
    tensor
        The tensor the native operator would read.

    Returns
    -------
    bool
        Whether its coordinates are stored as ordinary CPU binary64 values.
    """
    return (
        type(tensor) is torch.Tensor
        and tensor.device.type == "cpu"
        and tensor.layout == torch.strided
        and tensor.dtype == torch.float64
        and not tensor.is_neg()
    )


def native_modes() -> bool:
    """Check the active tensor modes around the opaque solve.

    Returns
    -------
    bool
        Whether only the ordinary runtime and its own recorder are active.
    """
    return (
        not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
        and all(
            isinstance(mode, _Provenance) for mode in _get_current_dispatch_mode_stack()
        )
        and all(
            isinstance(mode, _Recorder) for mode in _get_current_function_mode_stack()
        )
    )


type FiniteState = Callable[[torch.Tensor], bool | None]
"""A CPU finiteness predicate, or ``None`` for an unsupported operand."""

type SmallErrorRatio = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, float, float], float | None
]
"""A CPU scaled RMS error, or ``None`` for an unsupported operand."""

type WeightedUpdate = Callable[
    [torch.Tensor | None, torch.Tensor, list[torch.Tensor], tuple[float, ...]],
    torch.Tensor | None,
]
"""An ordered CPU stage combination, or ``None`` for unsupported operands."""


@cache
def finite_state_cpu() -> FiniteState:
    """Return the stable-ABI CPU predicate for a contiguous binary64 state.

    Returns
    -------
    FiniteState
        Whether all coordinates are finite. Other layouts and dtypes
        return ``None`` so the solver can use its tensor predicate.
    """
    return cast(
        FiniteState, _native_library.native_operator("quivers_ode", "finite_state")
    )


@cache
def small_error_ratio_cpu() -> SmallErrorRatio:
    """Return the CPU scaled RMS error of one or two binary64 coordinates.

    Returns
    -------
    SmallErrorRatio
        The error ratio, a nonfinite value when the step must be rejected,
        or ``None`` when the solver must use the tensor calculation.
    """
    return cast(
        SmallErrorRatio,
        _native_library.native_operator("quivers_ode", "small_error_ratio"),
    )


@cache
def weighted_update_cpu() -> WeightedUpdate:
    """Return the CPU stage update for small binary64 states.

    Returns
    -------
    WeightedUpdate
        The same weighted combination as the tensor solver, or ``None``
        when the operands cannot use the native combination.
    """
    return cast(
        WeightedUpdate,
        _native_library.native_operator("quivers_ode", "weighted_update"),
    )
