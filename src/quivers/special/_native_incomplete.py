"""LibTorch dispatch for the CPU incomplete beta and gamma evaluators."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
from torch import library

from quivers.special._native_library import native_operator

type NativeResult = tuple[torch.Tensor, torch.Tensor | None]
type SpecialOperator = Callable[..., NativeResult]
type FakeRegistration = Callable[[str], Callable[[SpecialOperator], SpecialOperator]]

_register_fake = cast(FakeRegistration, getattr(library, "register_fake"))


@_register_fake("quivers_special::gamma")
def _gamma_fake(
    a: torch.Tensor,
    x: torch.Tensor,
    upper: bool,
    logarithm: bool,
    density: bool,
) -> NativeResult:
    """Describe a native gamma call during graph capture.

    Parameters
    ----------
    a, x : torch.Tensor
        The equally shaped inputs.
    upper, logarithm : bool
        Which tail and whether its logarithm is requested.
    density : bool
        Whether to return the derivative in the point.

    Returns
    -------
    NativeResult
        Contiguous output metadata, with a second tensor for the derivative
        when requested.
    """
    torch._check(a.dtype == x.dtype == torch.float64)
    torch._check(a.shape == x.shape)
    return torch.empty(x.shape, dtype=x.dtype, device=x.device), (
        torch.empty(x.shape, dtype=x.dtype, device=x.device) if density else None
    )


@_register_fake("quivers_special::beta")
def _beta_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    x: torch.Tensor,
    upper: bool,
    logarithm: bool,
    density: bool,
) -> NativeResult:
    """Describe a native beta call during graph capture.

    Parameters
    ----------
    a, b, x : torch.Tensor
        The equally shaped inputs.
    upper, logarithm : bool
        Which tail and whether its logarithm is requested.
    density : bool
        Whether to return the derivative in the point.

    Returns
    -------
    NativeResult
        Contiguous output metadata, with a second tensor for the derivative
        when requested.
    """
    torch._check(b.dtype == x.dtype)
    torch._check(b.shape == x.shape)
    return _gamma_fake(a, x, upper, logarithm, density)


gamma_cpu = cast(SpecialOperator, native_operator("quivers_special", "gamma"))
beta_cpu = cast(SpecialOperator, native_operator("quivers_special", "beta"))
