"""Spline and polynomial bases: values, calculus, and the formula interface.

A spline basis here has the knot convention of the formula interface's
``bs()`` and ``ns()``: the boundary knots repeated ``degree + 1`` times
around the interior knots. The tests prove the design matrices equal those
the formula interface builds.
"""

from __future__ import annotations

import numpy as np
import scipy.interpolate as si
import torch

from quivers.formulas._r_transforms import BSplineBasis, NaturalSpline
from quivers.special import (
    bernstein_basis,
    bspline_basis,
    cyclic_bspline_basis,
    fourier_basis,
    ispline_basis,
    mspline_basis,
    natural_spline_basis,
)

_INTERIOR = (0.2, 0.35, 0.6, 0.8)
_KNOTS = torch.tensor((0.0,) * 4 + _INTERIOR + (1.0,) * 4, dtype=torch.float64)
_POINTS = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)


def test_a_uniform_cubic_bspline_at_its_knots() -> None:
    # On the knots 0, ..., 10 the basis domain is [3, 7]; B_3 is the cubic
    # supported on [3, 7], centred at 5.
    knots = torch.arange(0.0, 11.0, dtype=torch.float64)
    basis = bspline_basis(torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64), knots, 3)
    torch.testing.assert_close(
        basis[:, 3],
        torch.tensor([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], dtype=torch.float64),
        rtol=0,
        atol=2e-16,
    )


def test_the_basis_is_a_partition_of_unity() -> None:
    for degree in range(5):
        knots = torch.tensor(
            (0.0,) * (degree + 1) + _INTERIOR + (1.0,) * (degree + 1),
            dtype=torch.float64,
        )
        total = bspline_basis(_POINTS, knots, degree).sum(-1)
        torch.testing.assert_close(total, torch.ones_like(total), rtol=0, atol=1e-15)


def test_derivatives_and_antiderivatives_match_scipy() -> None:
    x = _POINTS.numpy()
    knots = _KNOTS.numpy()
    count = len(knots) - 4
    for derivative in (1, 2, 3):
        reference = np.stack(
            [
                si.BSpline(knots, np.eye(count)[j], 3).derivative(derivative)(x)
                for j in range(count)
            ],
            axis=-1,
        )
        np.testing.assert_allclose(
            bspline_basis(_POINTS, _KNOTS, 3, derivative).numpy(), reference, atol=1e-11
        )


def test_the_antiderivative_differentiates_back_to_the_basis() -> None:
    step = 1e-5
    inside = _POINTS[1:-1]
    up = bspline_basis(inside + step, _KNOTS, 3, -1)
    down = bspline_basis(inside - step, _KNOTS, 3, -1)
    central = (up - down) / (2.0 * step)
    torch.testing.assert_close(
        central, bspline_basis(inside, _KNOTS, 3), rtol=0, atol=1e-6
    )


def test_m_and_i_splines() -> None:
    widths = (_KNOTS[4:] - _KNOTS[:-4]) / 4.0
    torch.testing.assert_close(
        mspline_basis(_POINTS, _KNOTS, 3), bspline_basis(_POINTS, _KNOTS, 3) / widths
    )
    integral = ispline_basis(_POINTS, _KNOTS, 3)
    # Each I-spline rises from zero to one.
    torch.testing.assert_close(
        integral[0], torch.zeros_like(integral[0]), rtol=0, atol=1e-15
    )
    torch.testing.assert_close(
        integral[-1], torch.ones_like(integral[-1]), rtol=0, atol=1e-14
    )
    assert bool((integral[1:] - integral[:-1] >= -1e-15).all())


def test_the_design_matrices_equal_the_formula_interfaces() -> None:
    x = _POINTS.numpy()
    with_intercept = BSplineBasis()(
        x, knots=list(_INTERIOR), degree=3, intercept=True, Boundary_knots=(0.0, 1.0)
    )
    np.testing.assert_allclose(
        bspline_basis(_POINTS, _KNOTS, 3).numpy(), with_intercept, atol=1e-15
    )
    without = BSplineBasis()(
        x, knots=list(_INTERIOR), degree=3, Boundary_knots=(0.0, 1.0)
    )
    np.testing.assert_allclose(
        bspline_basis(_POINTS, _KNOTS, 3).numpy()[:, 1:], without, atol=1e-15
    )
    for intercept in (False, True):
        reference = NaturalSpline()(
            x, knots=list(_INTERIOR), intercept=intercept, Boundary_knots=(0.0, 1.0)
        )
        ours = natural_spline_basis(_POINTS, (0.0, 1.0), _INTERIOR, intercept=intercept)
        np.testing.assert_allclose(ours.numpy(), reference, atol=1e-13)


def test_cyclic_fourier_and_bernstein_bases() -> None:
    knots = torch.linspace(0.0, 1.0, 7, dtype=torch.float64)
    cyclic = cyclic_bspline_basis(_POINTS, knots, 3)
    torch.testing.assert_close(cyclic.sum(-1), torch.ones(101, dtype=torch.float64))
    # The basis is periodic: the two ends of the period agree.
    torch.testing.assert_close(cyclic[0], cyclic[-1], rtol=0, atol=1e-15)
    fourier = fourier_basis(_POINTS, 1.0, 6)
    assert fourier.shape == (101, 6)
    torch.testing.assert_close(fourier[0], fourier[-1], rtol=0, atol=1e-14)
    bernstein = bernstein_basis(_POINTS, 5)
    torch.testing.assert_close(bernstein.sum(-1), torch.ones(101, dtype=torch.float64))
