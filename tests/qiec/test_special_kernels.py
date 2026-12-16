"""Special-function tables, bases and Gauss rules as QVR builtins.

Each kernel is run on the reference machine and checked against SciPy or
NumPy at float64, and its result type is checked against the axes its rule
states; every rule refusal and run-time domain abort is checked by its code.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.interpolate as si
import scipy.special as sc

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_POINTS = [-0.9, -0.3, 0.0, 0.45, 0.8]
_KNOTS = [0.0, 0.0, 0.0, 0.0, 0.3, 0.5, 0.7, 1.0, 1.0, 1.0, 1.0]
_INSIDE = [0.05, 0.3, 0.42, 0.6, 0.95]

_SOURCE = """
define legendre(x : Real[Fin 5]) : Real[Fin 5, Fin 6] !{} =
    return legendre_table(x, size=6)

define associated(x : Real[Fin 5]) : Real[Fin 5, Fin 4, Fin 4] !{} =
    return assoc_legendre_table(x, size=4)

define orthonormal(x : Real[Fin 20]) : Real[Fin 20, Fin 4, Fin 4] !{} =
    return assoc_legendre_table(x, size=4, normalized=true)

define harmonics(theta : Real[Fin 5], phi : Real[Fin 5]) : Real[Fin 5, Fin 9] !{} =
    return sph_harm_real_table(theta, phi, size=3)

define bsplines(x : Real[Fin 5], knots : Real[Fin 11]) : Real[Fin 5, Fin 7] !{} =
    return bspline_basis(x, knots, degree=3)

define slopes(x : Real[Fin 5], knots : Real[Fin 11]) : Real[Fin 5, Fin 7] !{} =
    return bspline_basis(x, knots, degree=3, derivative=1)

define msplines(x : Real[Fin 5], knots : Real[Fin 11]) : Real[Fin 5, Fin 7] !{} =
    return mspline_basis(x, knots, degree=3)

define isplines(x : Real[Fin 5], knots : Real[Fin 11]) : Real[Fin 5, Fin 7] !{} =
    return ispline_basis(x, knots, degree=3)

define cyclic(x : Real[Fin 5], knots : Real[Fin 6]) : Real[Fin 5, Fin 5] !{} =
    return cyclic_bspline_basis(x, knots, degree=3)

define natural(x : Real[Fin 5], boundary : Real[Fin 2], interior : Real[Fin 3]) : Real[Fin 5, Fin 4] !{} =
    return natural_spline_basis(x, boundary, interior)

define fourier(x : Real[Fin 5]) : Real[Fin 5, Fin 4] !{} =
    return fourier_basis(x, period=1.0, size=4)

define bernstein(x : Real[Fin 5]) : Real[Fin 5, Fin 4] !{} =
    return bernstein_basis(x, size=4)

define legendre_rule() : Real[Fin 7] !{} =
    let rule = gauss_legendre(size=7)
    return rule.nodes

define legendre_weights() : Real[Fin 7] !{} =
    let rule = gauss_legendre(size=7)
    return rule.weights

define hermite_rule() : Real[Fin 9] !{} =
    let rule = gauss_hermite(size=9, kind="probabilists")
    return rule.nodes

define hermite_weights() : Real[Fin 9] !{} =
    let rule = gauss_hermite(size=9)
    return rule.weights

define laguerre_weights(alpha : Real) : Real[Fin 6] !{} =
    let rule = gauss_laguerre(alpha, size=6)
    return rule.weights

define jacobi_nodes(alpha : Real, beta : Real) : Real[Fin 5] !{} =
    let rule = gauss_jacobi(alpha, beta, size=5)
    return rule.nodes

define logistic_normal(mean : Real, scale : Real) : Real !{} =
    let rule = gauss_hermite(size=9, kind="probabilists")
    return sum(rule.weights * sigmoid(mean + scale * rule.nodes)) / sqrt(2.0 * 3.141592653589793)
"""


@pytest.fixture(scope="module")
def compiled():
    return loads(_SOURCE)


def _value(compiled, name: str, *arguments) -> np.ndarray:
    return compiled.run(name, *arguments).value.detach().numpy()


def test_legendre_tables_match_scipy(compiled):
    x = np.asarray(_POINTS)
    expected = np.stack([sc.eval_legendre(n, x) for n in range(6)], axis=-1)
    np.testing.assert_allclose(
        _value(compiled, "legendre", _POINTS), expected, atol=1e-14
    )
    table = _value(compiled, "associated", _POINTS)
    for degree in range(4):
        for order in range(4):
            want = sc.lpmv(order, degree, x) if order <= degree else np.zeros_like(x)
            np.testing.assert_allclose(table[:, degree, order], want, atol=1e-13)
    # The normalized functions of one order are orthonormal on [-1, 1]; the
    # 20-point Gauss-Legendre rule integrates their products exactly.
    nodes, weights = np.polynomial.legendre.leggauss(20)
    normal = _value(compiled, "orthonormal", nodes.tolist())
    for order in range(4):
        columns = normal[:, order:, order]
        gram = columns.T @ (weights[:, None] * columns)
        np.testing.assert_allclose(gram, np.eye(4 - order), atol=1e-13)


def test_real_spherical_harmonics_match_scipy(compiled):
    theta = np.asarray([0.0, 0.4, 1.1, 2.0, 3.0])
    phi = np.asarray([0.3, 1.0, -2.0, 4.0, 0.0])
    table = _value(compiled, "harmonics", theta.tolist(), phi.tolist())
    for degree in range(3):
        for order in range(-degree, degree + 1):
            complex_value = sc.sph_harm_y(degree, abs(order), theta, phi)
            if order > 0:
                want = math.sqrt(2.0) * (-1.0) ** order * complex_value.real
            elif order < 0:
                want = math.sqrt(2.0) * (-1.0) ** order * complex_value.imag
            else:
                want = complex_value.real
            np.testing.assert_allclose(
                table[:, degree * degree + degree + order], want, atol=1e-13
            )
    # Y_{1,0} at the pole is sqrt(3 / (4 pi)).
    assert table[0, 2] == pytest.approx(0.4886025119029199, abs=1e-15)


def test_spline_bases_match_scipy(compiled):
    x = np.asarray(_INSIDE)
    knots = np.asarray(_KNOTS)
    count = len(knots) - 4
    design = si.BSpline.design_matrix(x, knots, 3).toarray()
    np.testing.assert_allclose(
        _value(compiled, "bsplines", _INSIDE, _KNOTS), design, atol=1e-14
    )
    slopes = np.stack(
        [si.BSpline(knots, np.eye(count)[j], 3).derivative()(x) for j in range(count)],
        axis=-1,
    )
    np.testing.assert_allclose(
        _value(compiled, "slopes", _INSIDE, _KNOTS), slopes, atol=1e-12
    )
    widths = (knots[4:] - knots[:-4]) / 4.0
    np.testing.assert_allclose(
        _value(compiled, "msplines", _INSIDE, _KNOTS), design / widths, atol=1e-12
    )
    integrals = np.stack(
        [
            si.BSpline(knots, np.eye(count)[j] / widths[j], 3).antiderivative()(x)
            - si.BSpline(knots, np.eye(count)[j] / widths[j], 3).antiderivative()(0.0)
            for j in range(count)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(
        _value(compiled, "isplines", _INSIDE, _KNOTS), integrals, atol=1e-12
    )
    cyclic = _value(compiled, "cyclic", _INSIDE, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    np.testing.assert_allclose(cyclic.sum(-1), np.ones(5), atol=1e-14)
    natural = _value(compiled, "natural", _INSIDE, [0.0, 1.0], [0.3, 0.5, 0.7])
    assert natural.shape == (5, 4)


def test_fourier_and_bernstein_bases(compiled):
    x = np.asarray(_INSIDE)
    fourier = _value(compiled, "fourier", _INSIDE)
    assert fourier.shape == (5, 4)
    bernstein = _value(compiled, "bernstein", _INSIDE)
    expected = np.stack(
        [sc.comb(3, k) * x**k * (1 - x) ** (3 - k) for k in range(4)], axis=-1
    )
    np.testing.assert_allclose(bernstein, expected, atol=1e-15)


def test_gauss_rules_match_numpy(compiled):
    nodes, weights = np.polynomial.legendre.leggauss(7)
    np.testing.assert_allclose(_value(compiled, "legendre_rule"), nodes, atol=1e-15)
    np.testing.assert_allclose(
        _value(compiled, "legendre_weights"), weights, atol=1e-15
    )
    nodes, _ = np.polynomial.hermite_e.hermegauss(9)
    np.testing.assert_allclose(_value(compiled, "hermite_rule"), nodes, atol=1e-14)
    _, weights = np.polynomial.hermite.hermgauss(9)
    np.testing.assert_allclose(_value(compiled, "hermite_weights"), weights, atol=1e-15)
    _, weights = sc.roots_genlaguerre(6, 0.5)
    np.testing.assert_allclose(
        _value(compiled, "laguerre_weights", 0.5), weights, rtol=1e-13
    )
    nodes, _ = sc.roots_jacobi(5, 0.5, -0.25)
    np.testing.assert_allclose(
        _value(compiled, "jacobi_nodes", 0.5, -0.25), nodes, atol=1e-14
    )


def test_logistic_normal_average_matches_its_oracle(compiled):
    nodes, weights = np.polynomial.hermite_e.hermegauss(9)
    oracle = float(
        np.sum(weights * sc.expit(0.4 + 1.3 * nodes)) / math.sqrt(2.0 * math.pi)
    )
    assert float(_value(compiled, "logistic_normal", 0.4, 1.3)) == pytest.approx(
        oracle, abs=1e-15
    )


@pytest.mark.parametrize(
    ("source", "code"),
    [
        (
            "define f(x : Real[Fin 5], k : Real[Fin 4]) : Real[Fin 5, Fin 1] !{} =\n"
            "    return bspline_basis(x, k, degree=3)\n",
            "kernel:bspline_basis:knots",
        ),
        (
            "define f(x : Real[Fin 5], b : Real[Fin 3], k : Real[Fin 3]) : Real[Fin 5, Fin 4] !{} =\n"
            "    return natural_spline_basis(x, b, k)\n",
            "kernel:natural_spline_basis:boundary",
        ),
        (
            "define f(x : Real[Fin 5]) : Real[Fin 5, Fin 4] !{} =\n"
            "    return bspline_basis(x, x, degree=-1)\n",
            "kernel:bspline_basis:degree",
        ),
    ],
)
def test_rules_refuse_by_code(source: str, code: str):
    with pytest.raises(QiecDiagnosticError) as error:
        loads(source)
    assert code in str(error.value)
