"""Tensor capabilities for native differential equation solvers."""

from __future__ import annotations

import torch
from torch.overrides import _get_current_function_mode_stack
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

from quivers._traced import _Provenance, _Recorder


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
