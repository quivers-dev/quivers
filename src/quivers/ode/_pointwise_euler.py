"""Native pointwise Euler-Maruyama and its local adjoint."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
from torch.autograd import Function
from torch.autograd.function import FunctionCtx

from quivers.ode._native import native_modes, ordinary_binary64
from quivers.ode.solvers import IntegrationAbort, Parameters, check_times
from quivers.qiec._scalar_field import ScalarFieldProgram
from quivers.special._native_library import native_operator

type Sequential = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, Parameters], torch.Tensor
]
type Instructions = tuple[
    int,
    tuple[int, ...],
    tuple[float, ...],
    int,
    tuple[int, ...],
    tuple[float, ...],
    int,
]
type Gradients = tuple[torch.Tensor | None, ...]

_forward = native_operator("quivers_ode", "pointwise_euler")
_adjoint = native_operator("quivers_ode", "pointwise_euler_adjoint")


def _uses_parameters(
    program: ScalarFieldProgram, capture_count: int
) -> tuple[bool, ...]:
    """Read the captures that can affect a pointwise field's result.

    Parameters
    ----------
    program
        The numbered instructions of the checked field.
    capture_count
        The number of capture positions before its literal positions.

    Returns
    -------
    tuple[bool, ...]
        Whether each capture is read by the returned value.
    """
    live = {program.result}
    instructions = program.instructions
    start = 2 + capture_count + len(program.constants)
    for index in range(len(instructions) - 3, -1, -3):
        if start + index // 3 in live:
            _, left, right = instructions[index : index + 3]
            live.update((left, right))
    return tuple(index + 2 in live for index in range(capture_count))


class EulerFields:
    """Two checked pointwise coefficients for one diagonal Euler transition.

    Parameters
    ----------
    drift, diffusion
        The independent per-coordinate arithmetic programs.
    drift_count, diffusion_count
        The numbers of captures read by the two fields.
    """

    def __init__(
        self,
        drift: ScalarFieldProgram,
        diffusion: ScalarFieldProgram,
        drift_count: int,
        diffusion_count: int,
    ) -> None:
        self.instructions: Instructions = (
            drift_count,
            drift.instructions,
            drift.constants,
            drift.result,
            diffusion.instructions,
            diffusion.constants,
            diffusion.result,
        )
        self.uses = (
            True,
            True,
            True,
            *_uses_parameters(drift, drift_count),
            *_uses_parameters(diffusion, diffusion_count),
        )
        self.slots = (
            4
            + drift_count
            + diffusion_count
            + len(drift.constants)
            + len(diffusion.constants)
            + (len(drift.instructions) + len(diffusion.instructions)) // 3
        )

    def path(
        self,
        initial: torch.Tensor,
        times: torch.Tensor,
        noise: torch.Tensor,
        captures: Parameters,
    ) -> torch.Tensor:
        """Integrate two pointwise fields along a validated grid.

        Parameters
        ----------
        initial
            The initial state.
        times
            The strictly increasing time grid.
        noise
            The supplied standard normals, one per time step and coordinate.
        captures
            The drift's captures followed by the diffusion's captures.

        Returns
        -------
        torch.Tensor
            The path at the requested times.

        Raises
        ------
        IntegrationAbort
            If the path leaves the reals at a step boundary.
        """
        path, failure = cast(
            tuple[torch.Tensor, int],
            _forward(initial, times, noise, captures, *self.instructions),
        )
        if failure >= 0:
            moment = float(times[failure].detach())
            raise IntegrationAbort(
                "ode:non-finite", f"the path is not finite at t = {moment:g}"
            )
        return path


class _PointwiseEulerPath(Function):
    """A pointwise Euler path with differentiable operands."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: FunctionCtx,
        fields: EulerFields,
        sequential: Sequential,
        initial: torch.Tensor,
        times: torch.Tensor,
        noise: torch.Tensor,
        *captures: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate the path and keep its states for the adjoint.

        Parameters
        ----------
        ctx
            The autograd context.
        fields
            The two native field programs.
        sequential
            The corresponding Torch integrator for differentiated adjoints.
        initial, times, noise
            The initial state, evaluation times, and independent normals.
        captures
            The coefficients' captured tensors.

        Returns
        -------
        torch.Tensor
            The states at the requested times.
        """
        path = fields.path(initial, times, noise, captures)
        ctx.save_for_backward(path, initial, times, noise, *captures)
        ctx.fields = fields  # pyright: ignore[reportAttributeAccessIssue]
        ctx.sequential = sequential  # pyright: ignore[reportAttributeAccessIssue]
        return path

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: FunctionCtx, gradient: torch.Tensor
    ) -> Gradients:
        """Propagate the path cotangent to the solver's operands.

        Parameters
        ----------
        ctx
            The recorded path, coordinates and two checked field programs.
        gradient
            The cotangent of the path at each coordinate and time.

        Returns
        -------
        Gradients
            The gradients of the operands that the execution differentiated.
        """
        path, initial, times, noise, *captures = ctx.saved_tensors  # pyright: ignore[reportAttributeAccessIssue]
        fields: EulerFields = ctx.fields  # pyright: ignore[reportAttributeAccessIssue]
        sequential: Sequential = ctx.sequential  # pyright: ignore[reportAttributeAccessIssue]
        higher = torch.is_grad_enabled()
        needs = ctx.needs_input_grad[2:]  # pyright: ignore[reportAttributeAccessIssue]
        requested = tuple(
            need and used for need, used in zip(needs, fields.uses, strict=True)
        )
        if not higher and ordinary_binary64(gradient) and native_modes():
            start_bar, time_bar, noise_bar, capture_bars, finite = cast(
                tuple[
                    torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], bool
                ],
                _adjoint(
                    path, times, noise, gradient, tuple(captures), *fields.instructions
                ),
            )
            if finite:
                outputs = (start_bar, time_bar, noise_bar, *capture_bars)
                return (
                    None,
                    None,
                    *(
                        value if need else None
                        for value, need in zip(outputs, requested, strict=True)
                    ),
                )

        operands = (initial, times, noise, *captures)
        coordinates = tuple(
            value for value, need in zip(operands, requested, strict=True) if need
        )
        if not coordinates:
            return (None, None, *(None for _ in operands))
        with torch.enable_grad():
            rebuilt = sequential(initial, times, noise, tuple(captures))
            values = iter(
                torch.autograd.grad(
                    rebuilt,
                    coordinates,
                    gradient,
                    create_graph=higher,
                    allow_unused=True,
                )
            )
        return (None, None, *(next(values) if need else None for need in requested))


def pointwise_euler(
    fields: EulerFields,
    initial: torch.Tensor,
    times: torch.Tensor,
    noise: torch.Tensor,
    captures: Parameters,
    sequential: Sequential,
) -> torch.Tensor | None:
    """Integrate an eligible checked diagonal Euler call in the native operator.

    Parameters
    ----------
    fields
        The two programs that evaluate the drift and diffusion per coordinate.
    initial, times, noise
        The initial state, evaluation grid, and independent normals.
    captures
        The captured tensors, in the two programs' order.
    sequential
        The corresponding Torch integration for higher-order derivatives.

    Returns
    -------
    torch.Tensor or None
        The path when the recurrence can run directly on the input coordinates.

    Raises
    ------
    IntegrationAbort
        If the grid or path fails the sequential integrator's domain checks.
    """
    width = initial.numel()
    if (
        initial.ndim != 1
        or width < 1
        or times.ndim != 1
        or times.numel() < 2
        or noise.shape != (times.numel() - 1, width)
        or fields.slots * width > 2**20
        or any(value.shape not in ((), (1,), (width,)) for value in captures)
        or not all(
            ordinary_binary64(tensor) for tensor in (initial, times, noise, *captures)
        )
        or not native_modes()
    ):
        return None
    if check_times(times) < 0:
        raise IntegrationAbort("ode:times", "a stochastic path runs forward in time")
    if torch.is_grad_enabled() and any(
        value.requires_grad for value in (initial, times, noise, *captures)
    ):
        return cast(
            torch.Tensor,
            _PointwiseEulerPath.apply(
                fields, sequential, initial, times, noise, *captures
            ),
        )
    return fields.path(initial, times, noise, captures)
