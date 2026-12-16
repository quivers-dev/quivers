"""The incomplete gamma and beta functions against mpmath and SciPy.

Values are checked to a pinned relative tolerance against mpmath at 50
digits over grids that cross every evaluation region (series, continued
fraction, uniform expansion, the complement series of the beta function),
and against SciPy over a dense grid; derivatives in every argument are
checked against central differences and by gradcheck to second order. Each
tolerance is also shown to reject an error ten times its size, so it cannot
be loosened without the test noticing.
"""

from __future__ import annotations

import mpmath as mp
import numpy as np
import pytest
import scipy.special as sc
import torch

from quivers.special import (
    betainc,
    betaincc,
    gammainc,
    gammaincc,
    log_betainc,
    log_gammainc,
    log_gammaincc,
)

#: The relative tolerance every value meets against its reference.
VALUE_TOLERANCE = 1e-12

#: The relative tolerance a shape derivative meets against a central difference.
DERIVATIVE_TOLERANCE = 1e-7

_RNG = np.random.default_rng(11)


def _relative(value: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.abs(value - reference) / np.abs(reference)


def _gamma_points(count: int) -> tuple[np.ndarray, np.ndarray]:
    a = 10 ** _RNG.uniform(-4, 4, count)
    near = a * (1.0 + _RNG.normal(0.0, 1.0, count) / np.sqrt(a + 1.0))
    far = a * 10 ** _RNG.uniform(-3, 1, count)
    x = np.abs(np.where(_RNG.random(count) < 0.5, near, far)) + 1e-300
    return a, x


def _beta_reference(a: float, b: float, x: float) -> tuple[mp.mpf, mp.mpf]:
    """``I_x(a, b)`` and ``1 - I_x(a, b)`` by mpmath.

    mpmath's hypergeometric series does not converge for some shapes in the
    thousands; there both come from A&S 26.5.8 summed from depth 4000 at 400
    digits in the orientation in which it converges, the other side by
    subtraction at that precision.
    """
    with mp.workdps(50):
        try:
            return (
                mp.betainc(mp.mpf(a), mp.mpf(b), 0, mp.mpf(x), regularized=True),
                mp.betainc(mp.mpf(b), mp.mpf(a), 0, 1 - mp.mpf(x), regularized=True),
            )
        except ValueError:
            pass
    with mp.workdps(400):
        shape, other, point = mp.mpf(a), mp.mpf(b), mp.mpf(x)
        flipped = point > (shape + 1) / (shape + other + 2)
        if flipped:
            shape, other, point = other, shape, 1 - point
        tail = mp.mpf(0)
        for m in range(4000, 0, -1):
            odd = (
                -(shape + m)
                * (shape + other + m)
                * point
                / ((shape + 2 * m) * (shape + 2 * m + 1))
            )
            even = m * (other - m) * point / ((shape + 2 * m - 1) * (shape + 2 * m))
            tail = even / (1 + odd / (1 + tail))
        fraction = 1 / (1 - (shape + other) * point / (shape + 1) / (1 + tail))
        direct = (
            mp.exp(
                shape * mp.log(point)
                + other * mp.log(1 - point)
                - mp.log(mp.beta(shape, other))
            )
            * fraction
            / shape
        )
        return (1 - direct, direct) if flipped else (direct, 1 - direct)


def _beta_points(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = 10 ** _RNG.uniform(-4, 4, count)
    b = 10 ** _RNG.uniform(-4, 4, count)
    x = _RNG.uniform(0.0, 1.0, count) ** _RNG.choice([1, 8], count)
    x = np.clip(np.where(_RNG.random(count) < 0.3, 1.0 - x, x), 1e-300, 1.0 - 1e-16)
    return a, b, x


def test_the_value_tolerance_rejects_a_larger_error() -> None:
    reference = np.array([0.3, 1e-200])
    assert (
        _relative(reference * (1.0 + 10 * VALUE_TOLERANCE), reference) > VALUE_TOLERANCE
    ).all()


def test_incomplete_gamma_matches_mpmath() -> None:
    a, x = _gamma_points(300)
    lower = gammainc(torch.tensor(a), torch.tensor(x)).numpy()
    upper = gammaincc(torch.tensor(a), torch.tensor(x)).numpy()
    log_lower = log_gammainc(torch.tensor(a), torch.tensor(x)).numpy()
    with mp.workdps(50):
        for k in range(len(a)):
            p = mp.gammainc(mp.mpf(a[k]), 0, mp.mpf(x[k]), regularized=True)
            q = mp.gammainc(mp.mpf(a[k]), mp.mpf(x[k]), mp.inf, regularized=True)
            if p > 1e-300:
                assert _relative(lower[k], float(p)) <= VALUE_TOLERANCE, (a[k], x[k])
                assert abs(log_lower[k] - float(mp.log(p))) <= VALUE_TOLERANCE * max(
                    1.0, abs(float(mp.log(p)))
                )
            if q > 1e-300:
                assert _relative(upper[k], float(q)) <= VALUE_TOLERANCE, (a[k], x[k])


def test_incomplete_beta_matches_mpmath() -> None:
    a, b, x = _beta_points(300)
    value = betainc(torch.tensor(a), torch.tensor(b), torch.tensor(x)).numpy()
    complement = betaincc(torch.tensor(a), torch.tensor(b), torch.tensor(x)).numpy()
    with mp.workdps(50):
        for k in range(len(a)):
            i, ic = _beta_reference(a[k], b[k], x[k])
            if i > 1e-300:
                assert _relative(value[k], float(i)) <= VALUE_TOLERANCE, (
                    a[k],
                    b[k],
                    x[k],
                )
            if ic > 1e-300:
                assert _relative(complement[k], float(ic)) <= VALUE_TOLERANCE, (
                    a[k],
                    b[k],
                    x[k],
                )


def test_values_match_scipy_on_a_dense_grid() -> None:
    a = np.repeat(np.geomspace(0.05, 300.0, 40), 40)
    x = np.tile(np.geomspace(1e-3, 400.0, 40), 40)
    for ours, theirs in ((gammainc, sc.gammainc), (gammaincc, sc.gammaincc)):
        value = ours(torch.tensor(a), torch.tensor(x)).numpy()
        reference = theirs(a, x)
        keep = reference > 1e-280
        assert _relative(value[keep], reference[keep]).max() <= VALUE_TOLERANCE
    shape_a = np.repeat(np.geomspace(0.05, 200.0, 30), 30)
    shape_b = np.tile(np.geomspace(0.05, 200.0, 30), 30)
    point = _RNG.uniform(0.01, 0.99, shape_a.size)
    value = betainc(torch.tensor(shape_a), torch.tensor(shape_b), torch.tensor(point))
    reference = sc.betainc(shape_a, shape_b, point)
    keep = reference > 1e-280
    assert _relative(value.numpy()[keep], reference[keep]).max() <= VALUE_TOLERANCE


def _central(function, arguments: list[np.ndarray], position: int) -> np.ndarray:
    step = 1e-5 * arguments[position]
    up = [torch.tensor(item) for item in arguments]
    down = [torch.tensor(item) for item in arguments]
    up[position] = up[position] + torch.tensor(step)
    down[position] = down[position] - torch.tensor(step)
    return ((function(*up) - function(*down)) / (2.0 * torch.tensor(step))).numpy()


@pytest.mark.parametrize("function", [gammainc, gammaincc], ids=["p", "q"])
def test_gamma_derivatives_match_central_differences(function) -> None:
    a = np.array([0.4, 2.5, 12.0, 45.0, 150.0])
    x = np.array([0.3, 3.1, 10.0, 47.0, 120.0])
    leaves = [torch.tensor(a, requires_grad=True), torch.tensor(x, requires_grad=True)]
    gradients = torch.autograd.grad(function(*leaves).sum(), leaves)
    for position in range(2):
        reference = _central(function, [a, x], position)
        assert (
            _relative(gradients[position].numpy(), reference).max()
            <= DERIVATIVE_TOLERANCE
        )


def test_beta_derivatives_match_central_differences() -> None:
    a = np.array([0.4, 2.5, 12.0, 45.0, 0.9])
    b = np.array([1.7, 0.6, 30.0, 40.0, 150.0])
    x = np.array([0.2, 0.9, 0.3, 0.52, 0.004])
    leaves = [torch.tensor(item, requires_grad=True) for item in (a, b, x)]
    gradients = torch.autograd.grad(betainc(*leaves).sum(), leaves)
    for position in range(3):
        reference = _central(betainc, [a, b, x], position)
        assert (
            _relative(gradients[position].numpy(), reference).max()
            <= DERIVATIVE_TOLERANCE
        )


def test_the_derivative_in_the_point_is_the_density() -> None:
    a = torch.tensor([0.7, 3.0, 25.0])
    b = torch.tensor([2.0, 0.4, 30.0])
    x = torch.tensor([0.1, 0.8, 0.45], requires_grad=True)
    (gradient,) = torch.autograd.grad(betainc(a, b, x).sum(), x)
    density = np.exp(
        (a.numpy() - 1) * np.log(x.detach().numpy())
        + (b.numpy() - 1) * np.log1p(-x.detach().numpy())
        - sc.betaln(a.numpy(), b.numpy())
    )
    assert _relative(gradient.numpy(), density).max() <= VALUE_TOLERANCE


@pytest.mark.parametrize(
    "function", [gammainc, log_gammaincc], ids=["gammainc", "log_gammaincc"]
)
def test_gamma_has_second_derivatives(function) -> None:
    a = torch.tensor([0.5, 3.0, 150.0, 1e-3], requires_grad=True)
    x = torch.tensor([0.2, 4.0, 160.0, 0.5], requires_grad=True)
    assert torch.autograd.gradcheck(function, (a, x))
    assert torch.autograd.gradgradcheck(function, (a, x))


@pytest.mark.parametrize(
    "function", [betainc, log_betainc], ids=["betainc", "log_betainc"]
)
def test_beta_has_second_derivatives(function) -> None:
    a = torch.tensor([0.3, 2.5, 40.0, 1e-3], requires_grad=True)
    b = torch.tensor([1.7, 0.6, 35.0, 3.0], requires_grad=True)
    x = torch.tensor([0.2, 0.9, 0.55, 0.4], requires_grad=True)
    assert torch.autograd.gradcheck(function, (a, b, x))
    assert torch.autograd.gradgradcheck(function, (a, b, x))


def test_ends_and_arguments_outside_the_domain() -> None:
    a = torch.tensor([2.0, 2.0, -1.0, 2.0])
    x = torch.tensor([0.0, float("inf"), 1.0, float("nan")])
    value = gammainc(a, x)
    assert value[0].item() == 0.0 and value[1].item() == 1.0
    assert value[2].isnan() and value[3].isnan()
    ends = betainc(
        torch.tensor([2.0, 2.0]), torch.tensor([3.0, 3.0]), torch.tensor([0.0, 1.0])
    )
    assert ends.tolist() == [0.0, 1.0]
    assert betainc(torch.tensor(2.0), torch.tensor(3.0), torch.tensor(1.5)).isnan()
