"""Euler–Maruyama integration of checked diagonal-affine fields."""

import torch
from torch.func import vmap

from quivers.ode.sde import Coefficient
from quivers.ode.solvers import Parameters, check_times
from quivers.qiec._affine_field import EULER_FIELD_BOUND
from quivers.qiec.recurrences import blocked_scan, diagonal_maps, scan_pays


def affine_euler(
    drift: Coefficient,
    diffusion: Coefficient,
    initial: torch.Tensor,
    times: torch.Tensor,
    innovations: torch.Tensor,
    parameters: Parameters,
) -> torch.Tensor | None:
    """Scan the Euler maps of bounded, diagonal-affine Itô fields.

    Parameters
    ----------
    drift, diffusion
        The checked coefficient functions.
    initial
        The initial vector of real coordinates.
    times
        The requested time grid.
    innovations
        The standard normals for each step and coordinate.
    parameters
        The fields' explicit captured tensors.

    Returns
    -------
    torch.Tensor or None
        The realised path, including the initial value, or an indication
        that sequential integration should handle this input.
    """
    steps = times.numel() - 1
    size = initial.numel()
    if (
        times.ndim != 1
        or steps < 1
        or initial.ndim != 1
        or size < 1
        or innovations.shape != (steps, size)
        or steps * size > 2**20
        or not scan_pays("diagonal", steps, size, step_calls=12, collect=True)
    ):
        return None
    data = (initial, times, innovations, *parameters)
    if any(
        type(value) is not torch.Tensor
        or value.device.type != "cpu"
        or value.dtype != torch.float64
        or value.layout != torch.strided
        for value in data
    ):
        return None
    if check_times(times) < 0:
        return None

    def step(
        state: torch.Tensor,
        time: torch.Tensor,
        width: torch.Tensor,
        increment: torch.Tensor,
    ) -> torch.Tensor:
        """Take the ordinary diagonal Euler–Maruyama step."""
        slope = drift(time, state, parameters)
        spread = diffusion(time, state, parameters)
        return state + width * slope + spread * increment

    try:
        if any(
            not bool((value.detach().abs() <= EULER_FIELD_BOUND).all())
            for value in data
        ):
            return None
        widths = times.diff()
        increments = widths.sqrt().unsqueeze(-1) * innovations
        inputs = (times[:-1], widths, increments)
        maps = diagonal_maps(step, torch.zeros_like(initial), inputs)
        a, c = maps
        with torch.no_grad():
            nonexpansive = (a.abs() <= 1).all()
            # Each nonexpansive map adds at most the magnitude of its offset.
            bound = initial.abs().amax() + c.abs().sum(0).amax()
            bounded = bound <= EULER_FIELD_BOUND / 2
            if not bool(nonexpansive & bounded):
                return None
        rows = blocked_scan("diagonal", maps, initial, collect=True)
        with torch.no_grad():
            if not bool((rows.abs() <= EULER_FIELD_BOUND).all()):
                return None
            preceding = torch.cat((initial.unsqueeze(0), rows[:-1]))
            expected = vmap(step)(preceding, *inputs)
            eps = torch.finfo(initial.dtype).eps
            if not torch.allclose(rows, expected, rtol=64 * eps, atol=64 * eps):
                return None
    except RuntimeError, ValueError:
        return None
    return torch.cat((initial.unsqueeze(0), rows))
