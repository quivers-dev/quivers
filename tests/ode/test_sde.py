"""Stochastic schemes against exact solutions at fixed innovations.

Strong errors are measured against the exact solution driven by the same
Brownian path: one fine path of innovations is aggregated to every
coarser grid (the increment of a coarse step is the sum of its fine
increments, and its iterated integral ``\\Delta Z`` is the sum of the
fine ones plus the fine increments' lever arms), so every grid sees the
same path. The observed strong orders are pinned at a fixed seed, and the
weak behaviour is pinned on the moments of the Ornstein-Uhlenbeck process.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from quivers.ode.sde import SCHEMES, StochasticMethod, sdeint
from quivers.ode.solvers import IntegrationAbort

_PATHS = 2000
_FINE = 1024


def _fine(brownians: int, seed: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(_PATHS, _FINE, 2, brownians, generator=generator)


def _aggregate(fine: torch.Tensor, steps: int, span: float = 1.0) -> torch.Tensor:
    """The innovations of ``steps`` equal steps driven by the fine path."""
    fine_step = span / _FINE
    step = span / steps
    ratio = _FINE // steps
    increments = fine[:, :, 0, :] * math.sqrt(fine_step)
    iterated = (
        0.5 * fine_step**1.5 * (fine[:, :, 0, :] + fine[:, :, 1, :] / math.sqrt(3.0))
    )
    shape = (_PATHS, steps, ratio, fine.shape[-1])
    increments = increments.reshape(shape)
    iterated = iterated.reshape(shape)
    before = torch.cumsum(increments, dim=2) - increments
    coarse = increments.sum(2)
    coarse_iterated = (before * fine_step + iterated).sum(2)
    first = coarse / math.sqrt(step)
    second = math.sqrt(3.0) * (2.0 * coarse_iterated / step**1.5 - first)
    return torch.stack([first, second], dim=-2)


def _brownian_end(fine: torch.Tensor) -> torch.Tensor:
    return fine[:, :, 0, :].sum(1) * math.sqrt(1.0 / _FINE)


def _order(errors: list[float], grids: tuple[int, ...]) -> float:
    return float(-np.polyfit(np.log(grids), np.log(errors), 1)[0])


_MU, _SIGMA = 0.4, 0.6


def _gbm_drift(
    time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    del time
    return parameters[0] * state


def _gbm_diffusion(
    time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    del time
    return parameters[1] * state


def _strong_errors(
    scheme: str,
    calculus: str,
    exact: torch.Tensor,
    fine: torch.Tensor,
    grids: tuple[int, ...],
) -> list[float]:
    chosen = SCHEMES[scheme]
    errors = []
    for steps in grids:
        innovations = _aggregate(fine, steps)
        if chosen.normals == 1:
            innovations = innovations[..., 0, :]
        path = sdeint(
            _gbm_drift,
            _gbm_diffusion,
            torch.ones(_PATHS, 1),
            torch.linspace(0.0, 1.0, steps + 1),
            innovations,
            (torch.tensor(_MU), torch.tensor(_SIGMA)),
            StochasticMethod(scheme=chosen, calculus=calculus),  # type: ignore[arg-type]
        )
        errors.append(float((path[:, -1, 0] - exact).abs().mean()))
    return errors


# Observed strong orders on geometric Brownian motion, pinned at seed 7.
_ITO_ORDERS = {
    "euler_maruyama": (0.4, 0.6),
    "milstein": (0.9, 1.1),
    "platen": (0.9, 1.1),
    "sriw1": (1.35, 1.65),
}


@pytest.mark.parametrize("scheme", sorted(_ITO_ORDERS))
def test_ito_strong_order(scheme: str) -> None:
    fine = _fine(1)
    exact = torch.exp((_MU - 0.5 * _SIGMA**2) + _SIGMA * _brownian_end(fine)[:, 0])
    grids = (8, 16, 32, 64, 128)
    low, high = _ITO_ORDERS[scheme]
    assert low < _order(_strong_errors(scheme, "ito", exact, fine, grids), grids) < high


@pytest.mark.parametrize(
    ("scheme", "low"),
    [
        ("heun", 0.9),
        ("milstein", 0.9),
        ("platen", 0.9),
        ("sriw1", 1.35),
        ("euler_maruyama", 0.4),
    ],
)
def test_stratonovich_strong_order(scheme: str, low: float) -> None:
    # Read in the Stratonovich sense, dX = mu X dt + sigma X o dW has
    # X = exp(mu t + sigma W); the Ito schemes integrate the corrected drift.
    fine = _fine(1)
    exact = torch.exp(_MU + _SIGMA * _brownian_end(fine)[:, 0])
    grids = (8, 16, 32, 64, 128)
    errors = _strong_errors(scheme, "stratonovich", exact, fine, grids)
    assert low < _order(errors, grids) < low + 0.35
    assert errors[-1] < 0.05


def test_calculus_matters() -> None:
    # The Stratonovich reading of the same coefficients is a different
    # process; integrating it in the Ito sense misses by the drift term.
    fine = _fine(1)
    exact = torch.exp(_MU + _SIGMA * _brownian_end(fine)[:, 0])
    wrong = _strong_errors("milstein", "ito", exact, fine, (128,))
    assert wrong[0] > 0.1


def _additive_drift(
    time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    del parameters
    return -torch.sin(state) + torch.cos(time)


def _additive_diffusion(
    time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    del parameters
    return 0.5 * (1.0 + 0.5 * torch.sin(time)) * torch.ones_like(state)


@pytest.mark.parametrize(
    ("scheme", "low"), [("euler_maruyama", 0.9), ("sra1", 1.45), ("sriw1", 1.45)]
)
def test_additive_noise_strong_order(scheme: str, low: float) -> None:
    fine = _fine(1)
    method = StochasticMethod(scheme=SCHEMES["sra1"], additive=True)
    reference = sdeint(
        _additive_drift,
        _additive_diffusion,
        torch.ones(_PATHS, 1),
        torch.linspace(0.0, 1.0, _FINE + 1),
        _aggregate(fine, _FINE),
        (),
        method,
    )[:, -1, 0]
    chosen = SCHEMES[scheme]
    grids = (4, 8, 16, 32)
    errors = []
    for steps in grids:
        innovations = _aggregate(fine, steps)
        if chosen.normals == 1:
            innovations = innovations[..., 0, :]
        path = sdeint(
            _additive_drift,
            _additive_diffusion,
            torch.ones(_PATHS, 1),
            torch.linspace(0.0, 1.0, steps + 1),
            innovations,
            (),
            StochasticMethod(scheme=chosen, additive=True),
        )
        errors.append(float((path[:, -1, 0] - reference).abs().mean()))
    assert low < _order(errors, grids) < low + 0.5


def test_general_commutative_noise() -> None:
    # dY = mu Y dt + sum_j s_j Y dW_j on two coordinates and three motions:
    # the columns commute, so Milstein reaches order 1.
    scales = torch.tensor([0.3, 0.2, 0.4])

    def diffusion(
        time: torch.Tensor, state: torch.Tensor, parameters: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        del time
        return parameters[1].unsqueeze(-1) * state.unsqueeze(-2)

    fine = _fine(3)
    ends = _brownian_end(fine)
    initial = torch.tensor([1.0, 2.0])
    exact = initial * torch.exp(
        (_MU - 0.5 * (scales**2).sum()) + (ends * scales).sum(-1, keepdim=True)
    )
    grids = (8, 16, 32, 64)
    for scheme, low in (("euler_maruyama", 0.4), ("milstein", 0.9)):
        errors = []
        for steps in grids:
            path = sdeint(
                _gbm_drift,
                diffusion,
                initial.expand(_PATHS, 2),
                torch.linspace(0.0, 1.0, steps + 1),
                _aggregate(fine, steps)[..., 0, :],
                (torch.tensor(_MU), scales),
                StochasticMethod(scheme=SCHEMES[scheme], noise="general"),
            )
            errors.append(float((path[:, -1, :] - exact).abs().mean()))
        assert low < _order(errors, grids) < low + 0.3, (scheme, errors)


def test_ornstein_uhlenbeck_moments() -> None:
    # dX = -theta X dt + sigma dW: E X_T = x0 e^{-theta T}, Var X_T =
    # sigma^2 (1 - e^{-2 theta T}) / (2 theta).
    theta, sigma, paths, steps = 1.5, 0.8, 40000, 100
    generator = torch.Generator().manual_seed(3)
    for scheme in ("euler_maruyama", "sra1"):
        chosen = SCHEMES[scheme]
        shape = (paths, steps, 2, 1) if chosen.normals == 2 else (paths, steps, 1)
        path = sdeint(
            lambda time, state, parameters: -theta * state,
            lambda time, state, parameters: sigma * torch.ones_like(state),
            torch.ones(paths, 1),
            torch.linspace(0.0, 2.0, steps + 1),
            torch.randn(*shape, generator=generator),
            (),
            StochasticMethod(scheme=chosen, additive=True),
        )[:, -1, 0]
        mean = math.exp(-theta * 2.0)
        variance = sigma**2 * (1 - math.exp(-4.0 * theta)) / (2 * theta)
        # Weak order 1 bounds the bias by about h = 0.02 for EM.
        assert abs(float(path.mean()) - mean) < 4 * math.sqrt(variance / paths) + 0.02
        assert abs(float(path.var()) - variance) < 0.03 * variance + 0.02


def test_substeps_refine_between_requested_times() -> None:
    fine = _fine(1)
    exact = torch.exp((_MU - 0.5 * _SIGMA**2) + _SIGMA * _brownian_end(fine)[:, 0])
    innovations = _aggregate(fine, 64)[..., 0, :]
    path = sdeint(
        _gbm_drift,
        _gbm_diffusion,
        torch.ones(_PATHS, 1),
        torch.linspace(0.0, 1.0, 5),
        innovations,
        (torch.tensor(_MU), torch.tensor(_SIGMA)),
        StochasticMethod(scheme=SCHEMES["milstein"], substeps=16),
    )
    assert path.shape == (_PATHS, 5, 1)
    assert float((path[:, -1, 0] - exact).abs().mean()) < 0.01


def test_gradient_through_the_path() -> None:
    rate = torch.tensor(_MU, requires_grad=True)
    innovations = torch.randn(4, 50, 2, 1, generator=torch.Generator().manual_seed(1))
    path = sdeint(
        _gbm_drift,
        _gbm_diffusion,
        torch.ones(4, 1),
        torch.linspace(0.0, 1.0, 51),
        innovations,
        (rate, torch.tensor(_SIGMA)),
        StochasticMethod(scheme=SCHEMES["sriw1"], calculus="stratonovich"),
    )
    (gradient,) = torch.autograd.grad(path[:, -1].sum(), rate)
    # d/dmu exp(mu + sigma W) = exp(mu + sigma W) at T = 1.
    assert math.isclose(
        float(gradient), float(path[:, -1].detach().sum()), rel_tol=2e-2
    )


def _abort(**changes: object) -> str:
    arguments: dict[str, object] = {
        "drift": _gbm_drift,
        "diffusion": _gbm_diffusion,
        "initial": torch.ones(3, 2),
        "times": torch.linspace(0.0, 1.0, 5),
        "innovations": torch.zeros(3, 4, 2),
        "parameters": (torch.tensor(_MU), torch.tensor(_SIGMA)),
        "method": StochasticMethod(scheme=SCHEMES["euler_maruyama"]),
    }
    arguments.update(changes)
    with pytest.raises(IntegrationAbort) as caught:
        sdeint(**arguments)  # type: ignore[arg-type]
    return caught.value.code


def test_rejections() -> None:
    assert _abort(times=torch.tensor([1.0, 0.5, 0.0, -1.0, -2.0])) == "ode:times"
    assert _abort(innovations=torch.zeros(3, 3, 2)) == "sde:innovations"
    assert _abort(innovations=torch.zeros(3, 4, 3)) == "sde:innovations"
    assert _abort(method=StochasticMethod(scheme=SCHEMES["sriw1"])) == "sde:innovations"
    assert (
        _abort(
            method=StochasticMethod(scheme=SCHEMES["sra1"]),
            innovations=torch.zeros(3, 4, 2, 2),
        )
        == "sde:noise"
    )
    assert (
        _abort(
            method=StochasticMethod(scheme=SCHEMES["sriw1"], noise="general"),
            innovations=torch.zeros(3, 4, 2, 2),
            diffusion=lambda time, state, parameters: torch.ones(
                *state.shape[:-1], 2, 2
            ),
        )
        == "sde:noise"
    )
    assert (
        _abort(method=StochasticMethod(scheme=SCHEMES["euler_maruyama"], substeps=0))
        == "sde:options"
    )


def test_batched_euler_increments_keep_time_and_noise_gradients() -> None:
    times = torch.tensor([0.0, 0.1, 0.35, 0.6, 1.0], requires_grad=True)
    innovations = torch.randn(
        2, 4, 3, generator=torch.Generator().manual_seed(62), requires_grad=True
    )
    initial = torch.full((2, 3), 0.2, requires_grad=True)
    rate = torch.tensor(0.4, requires_grad=True)
    scale = torch.tensor(0.6, requires_grad=True)
    coordinates = (times, innovations, initial, rate, scale)
    method = StochasticMethod(scheme=SCHEMES["euler_maruyama"])
    reference = sdeint(
        _gbm_drift, _gbm_diffusion, initial, times, innovations, (rate, scale), method
    )
    batched = sdeint(
        _gbm_drift,
        _gbm_diffusion,
        initial,
        times,
        innovations,
        (rate, scale),
        method,
        _batch_increments=True,
    )

    torch.testing.assert_close(batched, reference, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(batched.square().sum(), coordinates),
        torch.autograd.grad(reference.square().sum(), coordinates),
        rtol=1e-13,
        atol=1e-13,
    )
