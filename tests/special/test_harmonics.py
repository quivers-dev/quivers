"""Legendre functions and real spherical harmonics against SciPy.

The associated Legendre functions carry the Condon-Shortley phase, as SciPy's
``lpmv`` does; the real spherical harmonics do not, as is usual for a real
basis, so ``Y_{l m}`` is ``sqrt(2) (-1)^m`` times the real (``m > 0``) or
imaginary (``m < 0``) part of SciPy's complex harmonic of order ``|m|``.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.special as sc
import torch

from quivers.special import (
    assoc_legendre,
    assoc_legendre_normalized,
    assoc_legendre_table,
    legendre,
    legendre_table,
    sph_harm_real,
    sph_harm_real_table,
)

_DEGREES = 9


def _scipy_real(
    degree: int, order: int, theta: np.ndarray, phi: np.ndarray
) -> np.ndarray:
    value = sc.sph_harm_y(degree, abs(order), theta, phi)
    if order > 0:
        return math.sqrt(2.0) * (-1.0) ** order * value.real
    if order < 0:
        return math.sqrt(2.0) * (-1.0) ** order * value.imag
    return value.real


def test_the_first_zonal_harmonic_at_the_pole() -> None:
    # sqrt(3 / (4 pi)) = 0.48860251190291992..., whose binary64 rounding is
    # 0.4886025119029199; the recurrence's roundings leave at most two units
    # in the last place.
    value = sph_harm_real(1, 0, torch.tensor(0.0), torch.tensor(1.3))
    assert abs(value.item() - 0.4886025119029199) <= 2 * math.ulp(0.4886025119029199)
    table = sph_harm_real_table(torch.tensor([0.0]), torch.tensor([1.3]), 2)
    assert abs(table[0, 2].item() - 0.4886025119029199) <= 2 * math.ulp(
        0.4886025119029199
    )


def test_real_harmonics_match_scipy_to_degree_eight() -> None:
    rng = np.random.default_rng(3)
    theta = rng.uniform(0.0, math.pi, 64)
    phi = rng.uniform(-math.pi, math.pi, 64)
    table = sph_harm_real_table(
        torch.tensor(theta), torch.tensor(phi), _DEGREES
    ).numpy()
    for degree in range(_DEGREES):
        for order in range(-degree, degree + 1):
            reference = _scipy_real(degree, order, theta, phi)
            pointwise = sph_harm_real(
                degree, order, torch.tensor(theta), torch.tensor(phi)
            ).numpy()
            np.testing.assert_allclose(pointwise, reference, rtol=0, atol=1e-13)
            np.testing.assert_allclose(
                table[:, degree * degree + degree + order],
                reference,
                rtol=0,
                atol=1e-13,
            )


def test_real_harmonics_are_orthonormal_on_the_sphere() -> None:
    # Gauss-Legendre in cos(theta) and the trapezoid rule in phi integrate
    # products of harmonics of degree below 9 exactly.
    nodes, weights = np.polynomial.legendre.leggauss(_DEGREES + 1)
    count = 2 * _DEGREES + 2
    phi = 2.0 * math.pi * np.arange(count) / count
    theta = np.repeat(np.arccos(nodes), count)
    azimuth = np.tile(phi, _DEGREES + 1)
    area = np.repeat(weights, count) * 2.0 * math.pi / count
    table = sph_harm_real_table(
        torch.tensor(theta), torch.tensor(azimuth), _DEGREES
    ).numpy()
    gram = table.T @ (area[:, None] * table)
    np.testing.assert_allclose(gram, np.eye(_DEGREES * _DEGREES), rtol=0, atol=1e-13)


def test_harmonics_are_differentiable_in_both_angles() -> None:
    theta = torch.tensor([0.3, 1.2, 2.5], dtype=torch.float64, requires_grad=True)
    phi = torch.tensor([0.1, -2.0, 4.0], dtype=torch.float64, requires_grad=True)
    for degree, order in ((1, 0), (2, -1), (3, 2), (5, -4)):
        assert torch.autograd.gradcheck(
            lambda t, p: sph_harm_real(degree, order, t, p), (theta, phi)
        )
    assert torch.autograd.gradcheck(
        lambda t, p: sph_harm_real_table(t, p, 4), (theta, phi)
    )


def test_legendre_functions_match_scipy() -> None:
    x = np.linspace(-0.99, 0.99, 41)
    table = legendre_table(torch.tensor(x), _DEGREES).numpy()
    assoc = assoc_legendre_table(torch.tensor(x), _DEGREES).numpy()
    for degree in range(_DEGREES):
        np.testing.assert_allclose(
            table[:, degree], sc.eval_legendre(degree, x), atol=1e-14
        )
        np.testing.assert_allclose(
            legendre(degree, torch.tensor(x)).numpy(),
            sc.eval_legendre(degree, x),
            atol=1e-14,
        )
        for order in range(degree + 1):
            reference = sc.lpmv(order, degree, x)
            scale = max(1.0, np.abs(reference).max())
            np.testing.assert_allclose(
                assoc_legendre(degree, order, torch.tensor(x)).numpy(),
                reference,
                atol=1e-13 * scale,
            )
            np.testing.assert_allclose(
                assoc[:, degree, order], reference, atol=1e-13 * scale
            )


def test_normalized_legendre_functions_have_unit_norm() -> None:
    nodes, weights = np.polynomial.legendre.leggauss(_DEGREES + 1)
    for order in range(_DEGREES):
        columns = np.stack(
            [
                assoc_legendre_normalized(degree, order, torch.tensor(nodes)).numpy()
                for degree in range(order, _DEGREES)
            ],
            axis=-1,
        )
        gram = columns.T @ (weights[:, None] * columns)
        np.testing.assert_allclose(gram, np.eye(_DEGREES - order), rtol=0, atol=1e-13)
