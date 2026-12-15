"""Stationary series laws against dense Gaussian and Student references."""

import math

import numpy as np
import pytest
import torch
from scipy.stats import multivariate_normal, multivariate_t

from quivers.continuous import sparse as sp
from quivers.continuous.stationary import (
    ArmaSeries,
    CovarianceSeries,
    SarSeries,
    ar_to_pacf,
    arma_autocovariance,
    arma_log_spectral_density,
    compound_symmetry_covariance,
    components_covariance,
    pacf_to_ar,
    pacf_to_ma,
    segments,
    stationary_state_covariance,
    toeplitz_covariance,
    whittle_log_likelihood,
)
from quivers.formulas._residual_dependence import (
    ResidualLayout,
    ResidualResponse,
    stationary_arma_covariance,
)

DTYPE = torch.float64


def _t(values):
    return torch.tensor(values, dtype=DTYPE)


def _dense_reference(covariance, value, observed, first, df=None):
    """Sum of per-segment Gaussian or Student densities of the observed samples."""
    segment = segments(len(value), first)
    total = 0.0
    for s in range(segment.max() + 1):
        rows = np.flatnonzero((segment == s) & observed)
        if rows.size == 0:
            continue
        block = covariance[np.ix_(rows, rows)]
        if df is None:
            total += multivariate_normal.logpdf(value[rows], np.zeros(rows.size), block)
        else:
            total += multivariate_t.logpdf(
                value[rows], np.zeros(rows.size), block, df=df
            )
    return total


def _psi_covariance(ar, ma, scale, n, terms=4000):
    """Autocovariances from a long truncation of the MA(infinity) weights."""
    psi = np.zeros(terms)
    psi[0] = 1.0
    for j in range(1, terms):
        value = ma[j - 1] if j <= len(ma) else 0.0
        for i in range(1, min(j, len(ar)) + 1):
            value += ar[i - 1] * psi[j - i]
        psi[j] = value
    gamma = np.array([scale**2 * (psi[: terms - k] * psi[k:]).sum() for k in range(n)])
    return gamma


def test_pacf_maps_are_inverse_and_land_in_the_stationary_region():
    torch.manual_seed(0)
    pacf = torch.rand(50, 4, dtype=DTYPE) * 1.98 - 0.99
    ar = pacf_to_ar(pacf)
    torch.testing.assert_close(ar_to_pacf(ar), pacf, rtol=0, atol=1e-12)
    for row in ar.numpy():
        roots = np.roots(np.r_[-row[::-1], 1.0])
        assert np.all(np.abs(roots) > 1.0)
    ma = pacf_to_ma(pacf)
    for row in ma.numpy():
        roots = np.roots(np.r_[row[::-1], 1.0])
        assert np.all(np.abs(roots) > 1.0)


@pytest.mark.parametrize(
    ("ar", "ma"),
    [
        ([0.5], []),
        ([0.6, -0.3], [0.4]),
        ([], [0.5, -0.2]),
        ([0.3, 0.2, -0.1], [-0.4, 0.2]),
    ],
)
def test_autocovariance_matches_the_ma_infinity_sum(ar, ma):
    gamma = arma_autocovariance(_t(ar).reshape(-1), _t(ma).reshape(-1), _t(1.3), 8)
    expected = _psi_covariance(ar, ma, 1.3, 8)
    np.testing.assert_allclose(gamma.numpy(), expected, rtol=1e-12, atol=1e-12)


def test_arma11_covariance_is_shared_with_the_residual_formula_layer():
    phi, theta = _t([0.4, -0.7]), _t([-0.3, 0.5])
    shared = stationary_arma_covariance(phi, theta, 5)
    for b in range(2):
        gamma = arma_autocovariance(phi[b : b + 1], theta[b : b + 1], _t(1.0), 5)
        torch.testing.assert_close(
            shared[b], toeplitz_covariance(gamma, 5), rtol=1e-13, atol=1e-13
        )


def test_state_covariance_reproduces_the_autocovariance():
    ar, ma, scale = _t([0.6, -0.3]), _t([0.4, 0.25]), _t(0.8)
    state = stationary_state_covariance(ar, ma, scale)
    gamma = arma_autocovariance(ar, ma, scale, 1)
    torch.testing.assert_close(state[0, 0], gamma[0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("df", [None, 4.0])
@pytest.mark.parametrize(
    ("ar", "ma", "white"),
    [
        ([0.6, -0.3], [0.4], None),
        ([0.7], [], 0.5),
        ([], [0.5], None),
        ([0.5, 0.2], [], None),
    ],
)
def test_kalman_density_matches_dense_reference_with_missing_samples_and_restarts(
    ar, ma, white, df
):
    torch.manual_seed(1)
    n = 13
    observed = np.ones(n, dtype=bool)
    observed[[2, 7, 8]] = False
    first = np.zeros(n, dtype=bool)
    first[[0, 6]] = True
    value = torch.randn(n, dtype=DTYPE)
    law = ArmaSeries(
        n,
        _t(ar).reshape(-1),
        _t(ma).reshape(-1),
        _t(0.9),
        white=None if white is None else _t(white),
        observed=observed,
        first=first,
        df=None if df is None else _t(df),
    )
    gamma = arma_autocovariance(
        _t(ar).reshape(-1), _t(ma).reshape(-1), _t(0.9), n
    ).numpy()
    covariance = gamma[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
    if white is not None:
        covariance = covariance + white**2 * np.eye(n)
    expected = _dense_reference(covariance, value.numpy(), observed, first, df)
    np.testing.assert_allclose(
        float(law.log_prob(value)), expected, rtol=1e-11, atol=1e-11
    )


@pytest.mark.parametrize("df", [None, 6.0])
def test_closed_form_ar_matches_kalman_and_dense(df):
    torch.manual_seed(2)
    n = 20
    first = np.zeros(n, dtype=bool)
    first[[0, 2, 9]] = True  # the second segment is shorter than p
    ar = pacf_to_ar(_t([0.5, -0.4, 0.3]))
    value = torch.randn(4, n, dtype=DTYPE)
    nu = None if df is None else _t(df)
    closed = ArmaSeries(n, ar, ar[:0], _t(1.1), first=first, df=nu).log_prob(value)
    # A zero white-noise scale takes the Kalman path; the law is the same.
    kalman = ArmaSeries(
        n, ar, ar[:0], _t(1.1), white=_t(0.0), first=first, df=nu
    ).log_prob(value)
    torch.testing.assert_close(closed, kalman, rtol=1e-12, atol=1e-12)
    gamma = arma_autocovariance(ar, ar[:0], _t(1.1), n).numpy()
    covariance = gamma[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
    expected = [
        _dense_reference(covariance, row, np.ones(n, bool), first, df)
        for row in value.numpy()
    ]
    np.testing.assert_allclose(closed.numpy(), expected, rtol=1e-11, atol=1e-11)


def test_ar_of_order_one_equals_the_ar1_formula():
    torch.manual_seed(3)
    n, phi, sigma = 50, 0.73, 0.6
    y = torch.randn(n, dtype=DTYPE)
    law = ArmaSeries(n, _t([phi]), _t([]), _t(sigma))
    stationary = torch.distributions.Normal(
        _t(0.0), _t(sigma / math.sqrt(1 - phi**2))
    ).log_prob(y[0])
    innovations = (
        torch.distributions.Normal(_t(0.0), _t(sigma))
        .log_prob(y[1:] - phi * y[:-1])
        .sum()
    )
    torch.testing.assert_close(
        law.log_prob(y), stationary + innovations, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("white", [None, 0.3])
def test_student_with_huge_degrees_of_freedom_is_gaussian(white):
    torch.manual_seed(4)

    def gap(n, df, observed):
        args = (n, _t([0.6]), _t([0.2]), _t(1.0))
        kwargs = {"white": None if white is None else _t(white), "observed": observed}
        y = torch.randn(n, dtype=DTYPE)
        gaussian = ArmaSeries(*args, **kwargs).log_prob(y)
        return float(ArmaSeries(*args, **kwargs, df=_t(df)).log_prob(y) - gaussian), y

    # A five-sample series with one missing sample, the size of the series fixtures.
    observed = np.array([True, True, False, True, True])
    torch.manual_seed(4)
    difference, _ = gap(5, 1e8, observed)
    assert abs(difference) < 1e-6
    # The gap is O(m^2 / nu): on 30 samples it shrinks tenfold per decade of nu,
    # which the stable normalizer resolves down to nu = 1e12.
    observed = np.ones(30, dtype=bool)
    observed[5] = False
    gaps = []
    for df in (1e8, 1e9, 1e12):
        torch.manual_seed(5)
        gaps.append(gap(30, df, observed)[0])
    assert abs(gaps[0] / gaps[1] - 10.0) < 0.01
    assert abs(gaps[2]) < 1e-9


@pytest.mark.parametrize("student", [False, True])
def test_stationary_arma_and_compound_symmetry_equal_residual_response(student):
    rows = 9
    order = (4, 0, 7, 1, 2, 8, 3, 5, 6)
    starts, lengths = (0, 4), (4, 5)
    y = _t([0.3, -1.2, 0.8, 2.1, -0.4, 1.5, 0.9, -0.7, 0.2])
    eta = torch.zeros(rows, dtype=DTYPE)
    nu = _t(5.0) if student else None
    first = np.zeros(rows, dtype=bool)
    first[list(starts)] = True
    sorted_y = y[list(order)]
    for kind, coefficients in (
        ("arma", {"ar_1": _t(0.4), "ma_1": _t(-0.3)}),
        ("cosy", {"cosy": _t(0.35)}),
    ):
        layout = ResidualLayout(
            kind=kind,
            rows=rows,
            order=order,
            starts=starts,
            lengths=lengths,
            p=1,
            q=1,
            stationary=True,
            student=student,
        )
        reference = ResidualResponse(
            layout, eta, torch.full((rows,), 0.9, dtype=DTYPE), coefficients, nu
        )
        expected = reference.log_prob(y).sum()
        if kind == "arma":
            law = ArmaSeries(rows, _t([0.4]), _t([-0.3]), _t(0.9), first=first, df=nu)
        else:
            covariance = compound_symmetry_covariance(rows, _t(0.35), _t(0.9))
            law = CovarianceSeries(covariance, first=first, df=nu)
        torch.testing.assert_close(
            law.log_prob(sorted_y), expected, rtol=1e-12, atol=1e-12
        )


def test_covariance_series_matches_dense_reference_and_components():
    torch.manual_seed(5)
    n = 8
    components = torch.stack([torch.eye(n, dtype=DTYPE), torch.ones(n, n, dtype=DTYPE)])
    covariance = components_covariance(_t([1.5, 0.4]), components)
    torch.testing.assert_close(covariance, 1.5 * torch.eye(n, dtype=DTYPE) + 0.4)
    observed = np.array([1, 1, 0, 1, 1, 1, 0, 1], dtype=bool)
    first = np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=bool)
    y = torch.randn(n, dtype=DTYPE)
    for df in (None, 3.0):
        law = CovarianceSeries(
            covariance,
            observed=observed,
            first=first,
            df=None if df is None else _t(df),
        )
        expected = _dense_reference(covariance.numpy(), y.numpy(), observed, first, df)
        np.testing.assert_allclose(
            float(law.log_prob(y)), expected, rtol=1e-12, atol=1e-12
        )
    indefinite = CovarianceSeries(-covariance)
    assert torch.isneginf(indefinite.log_prob(y))


def _path_weights(n):
    rows = np.r_[np.arange(n - 1), np.arange(1, n)]
    cols = np.r_[np.arange(1, n), np.arange(n - 1)]
    degree = np.bincount(rows, minlength=n).astype(float)
    return sp.sparse_coo(
        rows, cols, torch.as_tensor(1.0 / degree[rows], dtype=DTYPE), n, n
    )


@pytest.mark.parametrize("df", [None, 4.0])
def test_sar_matches_dense_reference_with_missing_samples(df):
    torch.manual_seed(6)
    n = 12
    weights = _path_weights(n)
    observed = np.ones(n, dtype=bool)
    observed[[3, 4, 10]] = False
    y = torch.randn(n, dtype=DTYPE)
    operator = torch.eye(n, dtype=DTYPE) - 0.6 * sp.to_dense(weights)
    covariance = 0.8**2 * torch.linalg.inv(operator.T @ operator)
    nu = None if df is None else _t(df)
    for mask in (np.ones(n, dtype=bool), observed):
        law = SarSeries(weights, _t(0.6), _t(0.8), observed=mask, df=nu)
        expected = _dense_reference(covariance.numpy(), y.numpy(), mask, None, df)
        np.testing.assert_allclose(
            float(law.log_prob(y)), expected, rtol=1e-11, atol=1e-11
        )


def test_gradients_match_dense_autograd():
    torch.manual_seed(7)
    n = 9
    observed = np.ones(n, dtype=bool)
    observed[4] = False
    y = torch.randn(n, dtype=DTYPE)

    def kalman(ar, ma, scale, white):
        return ArmaSeries(n, ar, ma, scale, white=white, observed=observed).log_prob(y)

    params = (_t([0.5, -0.2]), _t([0.3]), _t(0.9), _t(0.4))
    assert torch.autograd.gradcheck(
        kalman, tuple(p.clone().requires_grad_(True) for p in params)
    )

    def closed(ar, scale):
        return ArmaSeries(n, ar, ar[:0], scale).log_prob(y)

    assert torch.autograd.gradcheck(
        closed, (_t([0.5, -0.2]).requires_grad_(True), _t(0.9).requires_grad_(True))
    )

    weights = _path_weights(n)

    def sar(rho, scale):
        return SarSeries(weights, rho, scale, observed=observed).log_prob(y)

    assert torch.autograd.gradcheck(
        sar, (_t(0.4).requires_grad_(True), _t(0.7).requires_grad_(True))
    )


def test_sampling_reproduces_the_autocovariance():
    torch.manual_seed(8)
    n = 6
    ar, ma = _t([0.6, -0.3]), _t([0.4])
    first = np.array([1, 0, 0, 1, 0, 0], dtype=bool)
    law = ArmaSeries(n, ar, ma, _t(0.7), first=first)
    draws = law.sample((60000,))
    gamma = arma_autocovariance(ar, ma, _t(0.7), 3)
    block = toeplitz_covariance(gamma, 3)
    expected = torch.block_diag(block, block)
    torch.testing.assert_close(torch.cov(draws.T), expected, rtol=0, atol=0.02)
    student = ArmaSeries(n, ar, ma, _t(0.7), df=_t(5.0)).sample((60000,))
    full = toeplitz_covariance(arma_autocovariance(ar, ma, _t(0.7), n), n)
    torch.testing.assert_close(
        torch.cov(student.T), 5.0 / 3.0 * full, rtol=0, atol=0.05
    )
    weights = _path_weights(5)
    sar = SarSeries(weights, _t(0.5), _t(1.0)).sample((60000,))
    operator = torch.eye(5, dtype=DTYPE) - 0.5 * sp.to_dense(weights)
    torch.testing.assert_close(
        torch.cov(sar.T), torch.linalg.inv(operator.T @ operator), rtol=0, atol=0.03
    )
    covariance = compound_symmetry_covariance(4, _t(0.3), _t(1.2))
    cs = CovarianceSeries(covariance).sample((60000,))
    torch.testing.assert_close(torch.cov(cs.T), covariance, rtol=0, atol=0.03)


def test_whittle_spectral_density_and_likelihood():
    ar, ma, scale = _t([0.5, -0.2]), _t([0.3]), _t(1.0)
    frequencies = torch.linspace(0.1, 3.0, 7, dtype=DTYPE)
    gamma = arma_autocovariance(ar, ma, scale, 400)
    lags = torch.arange(1, 400, dtype=DTYPE)
    series = gamma[0] + 2.0 * (
        gamma[1:, None] * torch.cos(lags[:, None] * frequencies[None, :])
    ).sum(0)
    torch.testing.assert_close(
        arma_log_spectral_density(ar, ma, scale, frequencies),
        torch.log(series / (2 * math.pi)),
        rtol=1e-10,
        atol=1e-10,
    )
    torch.manual_seed(9)
    n = 2000
    y = ArmaSeries(n, ar, ma, scale).sample()
    fourier = 2 * math.pi * torch.arange(n, dtype=DTYPE) / n
    whittle = whittle_log_likelihood(
        y, arma_log_spectral_density(ar, ma, scale, fourier)
    )
    exact = ArmaSeries(n, ar, ma, scale).log_prob(y)
    # The circulant approximation errs by O(1), not O(n).
    assert abs(float(whittle - exact)) < 3.0
    with pytest.raises(ValueError, match="Fourier frequencies"):
        whittle_log_likelihood(y, fourier[:-1])


def test_refusals_and_invalid_parameters():
    with pytest.raises(ValueError, match="stationary"):
        ArmaSeries(5, _t([1.2]), _t([]), _t(1.0), validate_args=True)
    law = ArmaSeries(5, _t([[0.5], [1.2]]), _t([]), _t(1.0))
    scores = law.log_prob(torch.zeros(5, dtype=DTYPE))
    assert torch.isfinite(scores[0]) and torch.isneginf(scores[1])
    with pytest.raises(ValueError, match="invalid parameters"):
        law.sample()
    with pytest.raises(ValueError, match="observed mask"):
        ArmaSeries(5, _t([0.5]), _t([]), _t(1.0), observed=np.ones(4, dtype=bool))
    with pytest.raises(ValueError, match="segment starts"):
        ArmaSeries(5, _t([0.5]), _t([]), _t(1.0), first=np.ones(6, dtype=bool))
    with pytest.raises(ValueError, match="degrees of freedom"):
        ArmaSeries(5, _t([0.5]), _t([]), _t(1.0), df=_t(-1.0))
    with pytest.raises(ValueError, match="scores"):
        ArmaSeries(5, _t([0.5]), _t([]), _t(1.0)).log_prob(torch.zeros(4, dtype=DTYPE))
    with pytest.raises(ValueError, match="square"):
        CovarianceSeries(torch.zeros(3, 4, dtype=DTYPE))
