"""Native recurrence for a checked scalar RK4 field."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
from torch.autograd import Function
from torch.autograd.function import FunctionCtx
from torch.overrides import _get_current_function_mode_stack
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

from quivers._traced import _Provenance, _Recorder
from quivers.ode.solvers import (
    Field,
    IntegrationAbort,
    Parameters,
    _integrate_rk4,
    check_times,
)
from quivers.ode.tableaus import RK4
from quivers.qiec._scalar_field import ScalarFieldProgram
from quivers.special._native_library import native_operator

type NativePath = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        Parameters,
        tuple[int, ...],
        tuple[float, ...],
        int,
        tuple[float, ...],
        bool,
    ],
    tuple[torch.Tensor, torch.Tensor | None, int],
]
type NativeAdjoint = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
_scalar_path = cast(NativePath, native_operator("quivers_ode", "scalar_rk4"))
_scalar_adjoint = cast(
    NativeAdjoint, native_operator("quivers_ode", "scalar_rk4_adjoint")
)


def _ordinary(tensor: torch.Tensor) -> bool:
    """Whether native reads see this tensor's logical binary64 coordinates."""
    return (
        type(tensor) is torch.Tensor
        and tensor.device.type == "cpu"
        and tensor.layout == torch.strided
        and tensor.dtype == torch.float64
        and not tensor.is_neg()
    )


def _native_modes() -> bool:
    """Allow the ordinary runtime and its recorder around the opaque solve."""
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


def _paths(
    program: ScalarFieldProgram,
    initial: torch.Tensor,
    times: torch.Tensor,
    parameters: Parameters,
    differentiate: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run a validated scalar field, reporting the original first failed step."""
    path, slopes, failure = _scalar_path(
        initial,
        times,
        parameters,
        program.instructions,
        program.constants,
        program.result,
        RK4.b,
        differentiate,
    )
    if failure >= 0:
        moment = float(times[failure].detach())
        raise IntegrationAbort(
            "ode:non-finite", f"the solution is not finite at t = {moment:g}"
        )
    return path, slopes


class _InitialStatePath(Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: FunctionCtx,
        program: ScalarFieldProgram,
        initial: torch.Tensor,
        times: torch.Tensor,
        parameters: Parameters,
        field: Field,
    ) -> torch.Tensor | None:
        """Integrate the scalar states and save the derivative of each step."""
        path, slopes = _paths(program, initial, times, parameters, True)
        if slopes is None:
            return None
        ctx.save_for_backward(initial, times, slopes, *parameters)
        ctx.field = field  # pyright: ignore[reportAttributeAccessIssue]
        return path

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: FunctionCtx, gradient: torch.Tensor
    ) -> tuple[None, torch.Tensor, None, None, None]:
        """Propagate path cotangents or rebuild the differentiable Torch path."""
        initial, times, slopes, *parameters = ctx.saved_tensors  # pyright: ignore[reportAttributeAccessIssue]
        higher = torch.is_grad_enabled()
        if not higher and _ordinary(gradient) and _native_modes():
            derivative = _scalar_adjoint(slopes, gradient)
        else:
            with torch.enable_grad():
                rows = _integrate_rk4(ctx.field, initial, times, tuple(parameters))  # pyright: ignore[reportAttributeAccessIssue]
                (derivative,) = torch.autograd.grad(
                    rows, initial, gradient, create_graph=higher
                )
        return None, derivative, None, None, None


def scalar_rk4(
    program: ScalarFieldProgram,
    initial: torch.Tensor,
    times: torch.Tensor,
    parameters: Parameters,
    field: Field,
) -> torch.Tensor | None:
    """Integrate a supported scalar field in the native recurrence.

    Parameters
    ----------
    program
        Scalar arithmetic derived from the compiled field.
    initial
        One binary64 coordinate.
    times
        Evaluation times, monotone in either direction.
    parameters
        Captured binary64 scalars or width-one tensors.
    field
        The same checked function as a callable on Torch tensors, for a
        gradient that needs to retain its graph.

    Returns
    -------
    torch.Tensor or None
        The trajectory for an ordinary scalar call. The Torch integrator
        handles other layouts, transforms and gradients in time or captures.

    Raises
    ------
    IntegrationAbort
        With the fixed integrator's time or nonfinite-state diagnostic.
    """
    if (
        initial.shape != (1,)
        or not all(_ordinary(tensor) for tensor in (initial, times, *parameters))
        or any(value.shape not in ((), (1,)) for value in parameters)
        or not _native_modes()
    ):
        return None
    grad = torch.is_grad_enabled()
    if grad and (
        times.requires_grad or any(value.requires_grad for value in parameters)
    ):
        return None
    check_times(times)
    if grad and initial.requires_grad:
        return cast(
            "torch.Tensor | None",
            _InitialStatePath.apply(program, initial, times, parameters, field),
        )
    return _paths(program, initial, times, parameters, False)[0]
