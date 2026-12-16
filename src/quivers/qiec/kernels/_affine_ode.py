"""Classical Runge–Kutta integration of a checked affine field."""

import torch

from quivers.ode.solvers import check_times
from quivers.qiec.recurrences import blocked_scan


def affine_rk4(
    initial: torch.Tensor,
    times: torch.Tensor,
    matrix: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor | None:
    """Integrate ``matrix @ state + offset`` by classical RK4.

    For a step of width ``h``, the matrix part is the degree-four Taylor
    polynomial of ``exp(h * matrix)``. The constant part is the same
    polynomial applied to a homogeneous coordinate held at one. The
    step maps compose in visit order, with gradients through their
    coefficients, times, and initial value.

    Parameters
    ----------
    initial
        The state at the first requested time.
    times
        The strictly monotone requested times.
    matrix
        The shared matrix of the affine field.
    offset
        The shared intercept of the affine field.

    Returns
    -------
    torch.Tensor or None
        The state trajectory, including the initial value. None lets the
        stage-by-stage integrator handle nonfinite intermediate results.

    Raises
    ------
    IntegrationAbort
        If the time axis is invalid.
    """
    check_times(times)
    if times.numel() == 1:
        return initial.unsqueeze(0)
    step = (times[1:] - times[:-1]).view(-1, 1, 1)
    identity = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
    scaled = step * matrix
    squared = scaled @ scaled
    polynomial = identity + scaled / 2 + squared @ (identity / 6 + scaled / 24)
    coefficient = identity + scaled @ polynomial
    shift = (polynomial @ (step * offset.reshape(1, -1, 1))).squeeze(-1)
    rows = blocked_scan("dense", (coefficient, shift), initial, collect=True)
    if not bool(torch.isfinite(rows.detach()).all()):
        return None
    return torch.cat((initial.unsqueeze(0), rows), dim=0)
