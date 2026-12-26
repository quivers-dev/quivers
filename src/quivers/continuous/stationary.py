"""Stationary series laws: ARMA, AR plus white noise, covariance structures, SAR.

Every law here scores a residual series $y \\in \\mathbb{R}^n$ that may have
*missing samples* (an ``observed`` mask) and *restarts* (a ``first`` mask
marking the first sample of each segment). Segments are independent and each
starts from the stationary distribution; a missing sample is integrated out,
so the density is the exact marginal density of the observed samples.

**Gaussian and Student innovations.** Within a segment $s$ with $m_s$
observed samples, a Gaussian law has

$$\\log p(y_s) = -\\tfrac{1}{2}\\bigl(m_s \\log 2\\pi + \\log\\det\\Sigma_s
+ \\delta_s\\bigr), \\qquad \\delta_s = y_s^\\top \\Sigma_s^{-1} y_s,$$

with $\\Sigma_s$ the covariance of the observed samples. Student innovations
with $\\nu$ degrees of freedom make each segment
[multivariate Student](https://en.wikipedia.org/wiki/Multivariate_t-distribution)
with the same scale matrix (a Gaussian segment divided by one
$\\sqrt{\\chi^2_\\nu / \\nu}$), whose log density

$$\\log\\Gamma\\bigl(\\tfrac{\\nu + m_s}{2}\\bigr) - \\log\\Gamma\\bigl(\\tfrac{\\nu}{2}\\bigr)
- \\tfrac{m_s}{2}\\log(\\nu\\pi) - \\tfrac{1}{2}\\log\\det\\Sigma_s
- \\tfrac{\\nu + m_s}{2}\\log\\bigl(1 + \\delta_s / \\nu\\bigr)$$

needs the same two numbers. It factors by the chain rule into one-step
Student conditionals with $\\nu + i - 1$ degrees of freedom, the formulation of
[`ResidualResponse`][quivers.formulas._residual_dependence.ResidualResponse].
Each law below computes $(m_s, \\log\\det\\Sigma_s, \\delta_s)$ per segment and
[`segment_log_density`][quivers.continuous.stationary.segment_log_density]
turns them into a density.

**ARMA.** An ARMA($p$, $q$) series $\\phi(B) y_t = \\theta(B)\\varepsilon_t$,
$\\varepsilon_t \\sim N(0, \\sigma^2)$, optionally observed with white noise
$y^{\\text{obs}}_t = y_t + w_t$, $w_t \\sim N(0, \\sigma_w^2)$, is scored exactly by
the Kalman filter in the state-space form of
[Harvey and Phillips (1979)](https://doi.org/10.1093/biomet/66.1.49): the state
$\\alpha_t \\in \\mathbb{R}^r$, $r = \\max(p, q + 1)$, evolves by the companion
matrix $T$ with first column $\\phi$, innovation loading
$R = (1, \\theta_1, \\ldots, \\theta_{r-1})^\\top$, and $y_t = \\alpha_{t,1}$. Each
segment starts at the stationary state covariance $P_\\infty = T P_\\infty T^\\top
+ \\sigma^2 R R^\\top$; a missing sample skips the update. The innovations $v_t$
and their variances $F_t$ give $\\log\\det\\Sigma_s = \\sum \\log F_t$ and
$\\delta_s = \\sum v_t^2 / F_t$.

For a pure AR($p$) series without missing samples or white noise the density
has the closed form $N(y_{1:k}; 0, \\Gamma_k) \\prod_{t > k} N(e_t; 0, \\sigma^2)$
with $k = \\min(p, m_s)$, $\\Gamma_k$ the stationary autocovariance and
$e_t = y_t - \\sum_i \\phi_i y_{t-i}$, evaluated for every sample at once.

**Stationarity.** AR coefficients are stationary exactly when the partial
autocorrelations of the step-down (Durbin-Levinson) recursion lie in
$(-1, 1)$; [`pacf_to_ar`][quivers.continuous.stationary.pacf_to_ar] maps
any point of $(-1, 1)^p$ to stationary coefficients
([Barndorff-Nielsen and Schou 1973](https://doi.org/10.1016/0047-259x(73)90030-4);
[Monahan 1984](https://doi.org/10.1093/biomet/71.2.403)), and MA coefficients
are invertible exactly when their negation is stationary.

**Spectral approximation.** The
[Whittle likelihood](https://doi.org/10.1007/bf02590998) replaces the
covariance by the circulant one with eigenvalues $2\\pi f(\\omega_j)$ at the
Fourier frequencies:
$\\ell_W = -\\tfrac{n}{2}\\log 2\\pi - \\tfrac{1}{2}\\sum_{j=0}^{n-1}
\\bigl(\\log 2\\pi f(\\omega_j) + I(\\omega_j) / f(\\omega_j)\\bigr)$ with periodogram
$I(\\omega) = |\\sum_t y_t e^{-i\\omega t}|^2 / (2\\pi n)$.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
import math
from abc import abstractmethod
from collections.abc import Callable
from functools import cached_property

import torch
from torch import Tensor
from torch.distributions import Chi2, Distribution, constraints

from quivers._lazy import lazy_module
from quivers._numpy_indices import _indices
from quivers._traced import opaque_call

if TYPE_CHECKING:
    import numpy as np
    from quivers.continuous import _host_laws, _sparse_factor, sparse as sp
    from quivers.continuous._host_laws import LawArgument
else:
    np = lazy_module("numpy")
    sp = lazy_module("quivers.continuous.sparse")
    _host_laws = lazy_module("quivers.continuous._host_laws")
    _sparse_factor = lazy_module("quivers.continuous._sparse_factor")

__all__ = [
    "ArmaSeries",
    "CovarianceSeries",
    "SarSeries",
    "ar_to_pacf",
    "arma_autocovariance",
    "arma_log_spectral_density",
    "compound_symmetry_covariance",
    "components_covariance",
    "pacf_to_ar",
    "pacf_to_ma",
    "segment_log_density",
    "segments",
    "stationary_state_covariance",
    "toeplitz_covariance",
    "whittle_log_likelihood",
]

_LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Coefficients
# ---------------------------------------------------------------------------


def pacf_to_ar(pacf: Tensor) -> Tensor:
    """Stationary AR coefficients from partial autocorrelations.

    The Durbin-Levinson step-up recursion
    $\\phi^{(k)}_k = r_k$, $\\phi^{(k)}_j = \\phi^{(k-1)}_j - r_k \\phi^{(k-1)}_{k-j}$
    is a diffeomorphism from $(-1, 1)^p$ onto the stationary region.

    Parameters
    ----------
    pacf : torch.Tensor
        Partial autocorrelations ``(..., p)`` in ``(-1, 1)``.

    Returns
    -------
    torch.Tensor
        AR coefficients ``(..., p)``, lag order.
    """
    coefficients = pacf[..., :0]
    for order in range(pacf.shape[-1]):
        reflection = pacf[..., order : order + 1]
        coefficients = torch.cat(
            [coefficients - reflection * coefficients.flip(-1), reflection], dim=-1
        )
    return coefficients


def ar_to_pacf(ar: Tensor) -> Tensor:
    """Partial autocorrelations of AR coefficients, by the step-down recursion.

    $\\phi^{(k-1)}_j = (\\phi^{(k)}_j + r_k \\phi^{(k)}_{k-j}) / (1 - r_k^2)$ with
    $r_k = \\phi^{(k)}_k$. The coefficients are stationary exactly when every
    $|r_k| < 1$; at a nonstationary point the recursion may produce values of
    modulus at least one or non-finite values.

    Parameters
    ----------
    ar : torch.Tensor
        AR coefficients ``(..., p)``.

    Returns
    -------
    torch.Tensor
        Partial autocorrelations ``(..., p)``.
    """
    reflections: list[Tensor] = []
    coefficients = ar
    for order in range(ar.shape[-1], 0, -1):
        reflection = coefficients[..., order - 1 : order]
        reflections.append(reflection)
        head = coefficients[..., : order - 1]
        coefficients = (head + reflection * head.flip(-1)) / (1.0 - reflection.square())
    if not reflections:
        return ar
    return torch.cat(reflections[::-1], dim=-1)


def pacf_to_ma(pacf: Tensor) -> Tensor:
    """Invertible MA coefficients from partial autocorrelations.

    $\\theta(z) = 1 + \\sum_j \\theta_j z^j$ is invertible exactly when
    $-\\theta$ is a stationary AR coefficient vector.

    Parameters
    ----------
    pacf : torch.Tensor
        Values ``(..., q)`` in ``(-1, 1)``.

    Returns
    -------
    torch.Tensor
        MA coefficients ``(..., q)``.
    """
    return -pacf_to_ar(pacf)


def _stationary(ar: Tensor) -> Tensor:
    """Whether AR coefficients are stationary.

    Parameters
    ----------
    ar : torch.Tensor
        AR coefficients ``(..., p)``.

    Returns
    -------
    torch.Tensor
        Booleans ``(...)``.
    """
    if ar.shape[-1] == 0:
        return torch.ones(ar.shape[:-1], dtype=torch.bool, device=ar.device)
    with torch.no_grad():
        reflections = ar_to_pacf(ar)
    return (torch.isfinite(reflections) & (reflections.abs() < 1)).all(-1)


def _psi_weights(ar: Tensor, ma: Tensor, count: int) -> Tensor:
    """The first MA(infinity) weights ``psi_0 .. psi_{count-1}``.

    Parameters
    ----------
    ar, ma : torch.Tensor
        Coefficients ``(..., p)`` and ``(..., q)``.
    count : int
        How many weights.

    Returns
    -------
    torch.Tensor
        Weights ``(..., count)``.
    """
    p, q = ar.shape[-1], ma.shape[-1]
    weights = [torch.ones_like(ar[..., 0] if p else ma[..., 0])]
    for j in range(1, count):
        value = ma[..., j - 1] if j <= q else torch.zeros_like(weights[0])
        for i in range(1, min(j, p) + 1):
            value = value + ar[..., i - 1] * weights[j - i]
        weights.append(value)
    return torch.stack(weights, dim=-1)


def arma_autocovariance(ar: Tensor, ma: Tensor, scale: Tensor, lags: int) -> Tensor:
    """The exact autocovariances ``gamma_0 .. gamma_{lags-1}`` of a stationary ARMA.

    $\\gamma_0, \\ldots, \\gamma_p$ solve
    $\\gamma_k - \\sum_i \\phi_i \\gamma_{|k-i|} = \\sigma^2 \\sum_{j=k}^{q}
    \\theta_j \\psi_{j-k}$ ($\\theta_0 = 1$); later lags follow the same recursion.

    Parameters
    ----------
    ar, ma : torch.Tensor
        Coefficients ``(..., p)`` and ``(..., q)`` with equal batch shapes.
    scale : torch.Tensor
        Innovation standard deviation ``(...)``.
    lags : int
        Number of lags.

    Returns
    -------
    torch.Tensor
        Autocovariances ``(..., lags)``.
    """
    batch = torch.broadcast_shapes(ar.shape[:-1], ma.shape[:-1], scale.shape)
    ar = ar.expand(*batch, ar.shape[-1])
    ma = ma.expand(*batch, ma.shape[-1])
    variance = scale.expand(batch).square()
    p, q = ar.shape[-1], ma.shape[-1]
    psi = _psi_weights(ar, ma, q + 1) if p or q else variance.new_ones((*batch, 1))
    theta = torch.cat([torch.ones_like(variance)[..., None], ma], dim=-1)
    # Right-hand sides sigma^2 sum_{j=k}^{q} theta_j psi_{j-k} for k = 0 .. max(p, q).
    span = max(p, q) + 1
    right = []
    for k in range(span):
        total = torch.zeros_like(variance)
        for j in range(k, q + 1):
            total = total + theta[..., j] * psi[..., j - k]
        right.append(variance * total)
    right_hand = torch.stack(right, dim=-1)
    # Linear system for gamma_0 .. gamma_p.
    system = torch.zeros(
        *batch, p + 1, p + 1, dtype=variance.dtype, device=variance.device
    )
    eye = torch.eye(p + 1, dtype=variance.dtype, device=variance.device)
    system = system + eye
    for k in range(p + 1):
        for i in range(1, p + 1):
            system[..., k, abs(k - i)] = system[..., k, abs(k - i)] - ar[..., i - 1]
    head = torch.linalg.solve(system, right_hand[..., : p + 1, None])[..., 0]
    values = [head[..., k] for k in range(min(p + 1, lags))]
    for k in range(p + 1, lags):
        value = right_hand[..., k] if k < span else torch.zeros_like(variance)
        for i in range(1, p + 1):
            value = value + ar[..., i - 1] * values[k - i]
        values.append(value)
    return torch.stack(values[:lags], dim=-1)


def stationary_state_covariance(ar: Tensor, ma: Tensor, scale: Tensor) -> Tensor:
    """The stationary covariance ``P`` of the ARMA state, ``P = T P T^T + s^2 R R^T``.

    Parameters
    ----------
    ar, ma : torch.Tensor
        Coefficients ``(..., p)`` and ``(..., q)``.
    scale : torch.Tensor
        Innovation standard deviation ``(...)``.

    Returns
    -------
    torch.Tensor
        ``(..., r, r)`` with ``r = max(p, q + 1)``.
    """
    transition, loading = _state_space(ar, ma, scale)
    r = transition.shape[-1]
    eye = torch.eye(r * r, dtype=transition.dtype, device=transition.device)
    kron = (
        transition[..., :, None, :, None] * transition[..., None, :, None, :]
    ).reshape(*transition.shape[:-2], r * r, r * r)
    noise = (loading[..., :, None] * loading[..., None, :]).reshape(
        *loading.shape[:-1], r * r
    )
    solution = torch.linalg.solve(eye - kron, noise[..., None])[..., 0]
    covariance = solution.reshape(*solution.shape[:-1], r, r)
    return 0.5 * (covariance + covariance.transpose(-1, -2))


def _state_space(ar: Tensor, ma: Tensor, scale: Tensor) -> tuple[Tensor, Tensor]:
    """The companion transition and the scaled innovation loading.

    Parameters
    ----------
    ar, ma : torch.Tensor
        Coefficients ``(..., p)`` and ``(..., q)``.
    scale : torch.Tensor
        Innovation standard deviation ``(...)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``T`` of shape ``(..., r, r)`` and ``sigma R`` of shape ``(..., r)``.
    """
    batch = torch.broadcast_shapes(ar.shape[:-1], ma.shape[:-1], scale.shape)
    p, q = ar.shape[-1], ma.shape[-1]
    r = max(p, q + 1)
    dtype, device = scale.dtype, scale.device
    first_column = torch.zeros(*batch, r, dtype=dtype, device=device)
    first_column[..., :p] = ar.expand(*batch, p)
    shift = torch.diag(torch.ones(r - 1, dtype=dtype, device=device), 1)
    transition = shift.expand(*batch, r, r).clone()
    transition[..., :, 0] = first_column
    loading = torch.zeros(*batch, r, dtype=dtype, device=device)
    loading[..., 0] = 1.0
    loading[..., 1 : q + 1] = ma.expand(*batch, q)
    return transition, loading * scale.expand(batch)[..., None]


def arma_log_spectral_density(
    ar: Tensor, ma: Tensor, scale: Tensor, frequencies: Tensor
) -> Tensor:
    """``log f(w) = log(s^2 / 2 pi) + log|theta(e^{-iw})|^2 - log|phi(e^{-iw})|^2``.

    Parameters
    ----------
    ar, ma : torch.Tensor
        Coefficients ``(..., p)`` and ``(..., q)``.
    scale : torch.Tensor
        Innovation standard deviation ``(...)``.
    frequencies : torch.Tensor
        Angular frequencies ``(f,)``.

    Returns
    -------
    torch.Tensor
        Log spectral densities ``(..., f)``.
    """

    def log_power(coefficients: Tensor, sign: float) -> Tensor:
        lags = torch.arange(
            1,
            coefficients.shape[-1] + 1,
            dtype=frequencies.dtype,
            device=frequencies.device,
        )
        angle = frequencies[:, None] * lags[None, :]
        real = 1.0 + sign * (coefficients[..., None, :] * torch.cos(angle)).sum(-1)
        imaginary = -sign * (coefficients[..., None, :] * torch.sin(angle)).sum(-1)
        return torch.log(real.square() + imaginary.square())

    return (
        (2.0 * scale.log() - _LOG_2PI)[..., None]
        + log_power(ma, 1.0)
        - log_power(ar, -1.0)
    )


def whittle_log_likelihood(values: Tensor, log_spectral_density: Tensor) -> Tensor:
    """The Whittle approximation of a zero-mean stationary Gaussian log likelihood.

    Parameters
    ----------
    values : torch.Tensor
        Series ``(..., n)``.
    log_spectral_density : torch.Tensor
        ``log f`` at the Fourier frequencies ``2 pi j / n``, ``j = 0 .. n-1``,
        shape ``(..., n)``.

    Returns
    -------
    torch.Tensor
        ``(...)``.

    Raises
    ------
    ValueError
        If the spectral density does not cover the ``n`` Fourier frequencies.
    """
    n = values.shape[-1]
    if log_spectral_density.shape[-1] != n:
        raise ValueError(
            f"the Whittle likelihood of a length-{n} series needs the spectral density "
            f"at {n} Fourier frequencies, not {log_spectral_density.shape[-1]}"
        )
    periodogram = torch.fft.fft(values, dim=-1).abs().square() / (2.0 * math.pi * n)
    return -0.5 * n * _LOG_2PI - 0.5 * (
        _LOG_2PI + log_spectral_density + periodogram * torch.exp(-log_spectral_density)
    ).sum(-1)


# ---------------------------------------------------------------------------
# Segments and densities
# ---------------------------------------------------------------------------


def segments(length: int, first: Tensor | np.ndarray | None) -> np.ndarray:
    """The segment index of every sample.

    Parameters
    ----------
    length : int
        Series length.
    first : torch.Tensor, numpy.ndarray or None
        Booleans ``(n,)`` marking the first sample of each segment; the first
        sample always starts one. ``None`` for one segment.

    Returns
    -------
    numpy.ndarray
        Segment indices ``(n,)``, starting at zero.

    Raises
    ------
    ValueError
        If ``first`` is not of length ``n``.
    """

    if first is None:
        return np.zeros(length, dtype=np.int64)
    marks = np.asarray(
        first.detach().cpu().numpy() if isinstance(first, Tensor) else first, dtype=bool
    )
    if marks.shape != (length,):
        raise ValueError(
            f"segment starts of a length-{length} series, got {marks.shape}"
        )
    marks = marks.copy()
    marks[0] = True
    return np.cumsum(marks) - 1


def _boolean_mask(
    mask: Tensor | np.ndarray | None,
    length: int,
    default: bool,
    subject: str,
    device: torch.device,
) -> Tensor:
    """A per-sample mask as booleans.

    Parameters
    ----------
    mask : torch.Tensor, numpy.ndarray or None
        Booleans, or numbers read as nonzero, of shape ``(..., n)``; ``None``
        for ``default`` everywhere.
    length : int
        Series length ``n``.
    default : bool
        The value of an absent mask.
    subject : str
        What the mask is, for the diagnostic.
    device : torch.device
        The device of the result.

    Returns
    -------
    torch.Tensor
        Booleans ``(..., n)``.

    Raises
    ------
    ValueError
        If the mask's trailing axis is not of length ``n``.
    """
    if mask is None:
        return torch.full((length,), default, dtype=torch.bool, device=device)
    tensor = torch.as_tensor(mask, device=device)
    if tensor.dtype != torch.bool:
        tensor = tensor != 0
    if tensor.dim() < 1 or tensor.shape[-1] != length:
        raise ValueError(
            f"{subject} of a length-{length} series, got shape {tuple(tensor.shape)}"
        )
    return tensor


def segment_log_density(
    counts: Tensor, log_determinant: Tensor, quadratic: Tensor, df: Tensor | None
) -> Tensor:
    """Gaussian or multivariate Student log densities of segments.

    Parameters
    ----------
    counts : torch.Tensor
        Observed samples per segment ``(S,)``.
    log_determinant : torch.Tensor
        ``log det Sigma_s``, shape ``(..., S)``.
    quadratic : torch.Tensor
        ``delta_s``, shape ``(..., S)``.
    df : torch.Tensor or None
        Student degrees of freedom ``(...)``; ``None`` for Gaussian.

    Returns
    -------
    torch.Tensor
        Total log density ``(...)`` over segments.
    """
    counts = counts.to(dtype=quadratic.dtype)
    if df is None:
        terms = -0.5 * (counts * _LOG_2PI + log_determinant + quadratic)
        return terms.sum(-1)
    nu = df[..., None]
    half = 0.5 * counts
    terms = (
        _log_gamma_ratio(0.5 * nu, half)
        - half * _LOG_2PI
        - 0.5 * log_determinant
        - 0.5 * (nu + counts) * torch.log1p(quadratic / nu)
    )
    return terms.sum(-1)


def _log_gamma_ratio(a: Tensor, h: Tensor) -> Tensor:
    """``log Gamma(a + h) - log Gamma(a) - h log a``, accurate for large ``a``.

    The difference of two log-gamma values near ``a log a`` loses every digit
    of a result that tends to zero as ``a`` grows, so for ``a >= 1000`` it is
    taken from Stirling's series,
    ``(a + h - 1/2) log1p(h / a) - h + (1/12)(1/(a+h) - 1/a)
    - (1/360)(1/(a+h)^3 - 1/a^3)``, whose next term is below ``a^{-5} / 1260``.

    Parameters
    ----------
    a : torch.Tensor
        Positive values.
    h : torch.Tensor
        Nonnegative increments, broadcastable with ``a``.

    Returns
    -------
    torch.Tensor
        The ratio.
    """
    large = a >= 1000.0
    safe = torch.where(large, a, torch.full_like(a, 1000.0))
    stirling = (
        (safe + h - 0.5) * torch.log1p(h / safe)
        - h
        + ((safe + h).reciprocal() - safe.reciprocal()) / 12.0
        - ((safe + h).pow(-3) - safe.pow(-3)) / 360.0
    )
    small = torch.where(large, torch.ones_like(a), a)
    direct = torch.lgamma(small + h) - torch.lgamma(small) - h * small.log()
    return torch.where(large, stirling, direct)


def _student_radius(df: Tensor, shape: torch.Size) -> Tensor:
    """Draw ``sqrt(nu / chi2_nu)`` multipliers.

    Parameters
    ----------
    df : torch.Tensor
        Degrees of freedom, broadcastable to ``shape``.
    shape : torch.Size
        The multipliers' shape.

    Returns
    -------
    torch.Tensor
        Multipliers of ``shape``.
    """
    nu = df.expand(shape)
    return (nu / Chi2(nu).sample()).sqrt()


type _Parameters = dict[str, Tensor]
"""Flattened law parameters: each tensor's leading axis runs over the batch."""

type _Pattern = tuple[np.ndarray, np.ndarray, np.ndarray]
"""An observed mask ``(n,)``, segment indices ``(n,)`` and the flat batch
members that share them."""


def _student_draws(draws: Tensor, df: Tensor | None, segment: np.ndarray) -> Tensor:
    """Divide each segment of Gaussian draws by one Student radius.

    Parameters
    ----------
    draws : torch.Tensor
        Gaussian draws ``(count, b, n)``.
    df : torch.Tensor or None
        Degrees of freedom ``(b,)``; ``None`` for Gaussian draws.
    segment : numpy.ndarray
        Segment indices ``(n,)``.

    Returns
    -------
    torch.Tensor
        Draws of the Student law.
    """
    if df is None:
        return draws
    radius = _student_radius(
        df[:, None].to(draws.dtype),
        torch.Size((*draws.shape[:-1], int(segment[-1]) + 1)),
    )
    return draws * radius[..., torch.as_tensor(segment, device=draws.device)]


def _segment_counts(observed: np.ndarray, segment: np.ndarray) -> Tensor:
    """Observed samples per segment.

    Parameters
    ----------
    observed : numpy.ndarray
        Observed mask ``(n,)``.
    segment : numpy.ndarray
        Segment indices ``(n,)``.

    Returns
    -------
    torch.Tensor
        Counts ``(S,)``.
    """

    return torch.as_tensor(
        np.bincount(_indices(segment[observed]), minlength=int(segment[-1]) + 1)
    )


class _SeriesLaw(Distribution):
    """Shared plumbing of the series laws: location, masks, segments, batching.

    The observed mask and the segment starts may differ across the batch.
    Batch members are grouped by their masks; each group is scored with the
    segment structure its members share, so a mask is static structure
    within a group and the cost is that of the distinct masks. The grouping
    reads the masks on the host, so scoring and drawing run as one recorded
    call that rebuilds the law from the arguments in ``_arguments``, which
    every subclass sets to the keywords it was constructed with.

    Parameters
    ----------
    loc : torch.Tensor
        Mean series ``(..., n)``.
    batch_shape : torch.Size
        The batch shape of the law's other parameters.
    observed, first : torch.Tensor, numpy.ndarray or None
        Observed mask and segment starts, each ``(..., n)``; ``None`` for
        every sample observed and for one segment.
    df : torch.Tensor or None
        Student degrees of freedom ``(...)``.
    validate_args : bool or None
        Check arguments.

    Raises
    ------
    ValueError
        If the location has no samples, a mask has the wrong length, or a
        degree of freedom is not positive.
    """

    has_rsample = False

    def __init__(
        self,
        loc: Tensor,
        batch_shape: torch.Size,
        observed: Tensor | np.ndarray | None,
        first: Tensor | np.ndarray | None,
        df: Tensor | None,
        validate_args: bool | None,
    ) -> None:
        if loc.dim() < 1 or loc.shape[-1] < 1:
            raise ValueError(
                "a series law needs a location with at least one sample, "
                f"not shape {tuple(loc.shape)}"
            )
        n = loc.shape[-1]
        observed_mask = _boolean_mask(observed, n, True, "observed mask", loc.device)
        first_mask = _boolean_mask(first, n, False, "segment starts", loc.device)
        shapes = [
            batch_shape,
            loc.shape[:-1],
            observed_mask.shape[:-1],
            first_mask.shape[:-1],
        ]
        if df is not None:
            shapes.append(df.shape)
            if validate_args is not False and bool((df <= 0).any()):
                raise ValueError("Student degrees of freedom must be positive")
        batch = torch.broadcast_shapes(*shapes)
        self.length = int(n)
        self.loc = loc.expand(*batch, n)
        self.observed = observed_mask.expand(*batch, n)
        starts = first_mask.expand(*batch, n).clone()
        starts[..., 0] = True
        self.first = starts
        self.df = None if df is None else df.expand(batch)
        self._arguments: dict[str, LawArgument] = {}
        super().__init__(batch, torch.Size((n,)), validate_args=validate_args)

    @cached_property
    def _patterns(self) -> tuple[_Pattern, ...]:
        """The distinct mask rows: observed mask, segments, members.

        Returns
        -------
        tuple[_Pattern, ...]
            Per distinct ``(observed, first)`` row, the observed mask, the
            segment indices and the flat batch members having it.
        """

        n = self.length
        if self.batch_shape.numel() == 1:
            observed = self.observed.reshape(n).cpu().numpy()
            first = self.first.reshape(n).cpu().numpy()
            return ((observed, np.cumsum(first) - 1, np.arange(1)),)
        rows = (
            torch.cat([self.observed, self.first], -1).reshape(-1, 2 * n).cpu().numpy()
        )
        # Use one unstructured byte key per row. NumPy's axis-wise unique
        # otherwise builds a structured dtype with one field per sample.
        packed = np.packbits(rows, axis=-1)
        keys = packed.view(np.dtype((np.void, packed.shape[-1]))).reshape(-1)
        _, distinct, member = np.unique(keys, return_index=True, return_inverse=True)
        return tuple(
            (
                rows[row, :n],
                np.cumsum(rows[row, n:]) - 1,
                np.flatnonzero(member == group),
            )
            for group, row in enumerate(distinct)
        )

    @property
    def arg_constraints(self) -> dict[str, constraints.Constraint]:
        """The tensor arguments are validated on construction.

        Returns
        -------
        dict[str, Constraint]
            Empty.
        """
        return {}

    support = constraints.real_vector  # pyright: ignore[reportIncompatibleMethodOverride, reportAssignmentType]

    @property
    def mean(self) -> Tensor:
        """The mean series.

        Returns
        -------
        torch.Tensor
            ``(..., n)``.
        """
        return self.loc

    @abstractmethod
    def _parameters(self) -> _Parameters:
        """The law's parameters other than the location, masks and ``df``.

        Returns
        -------
        dict[str, torch.Tensor]
            Tensors whose leading axes are the full batch shape.
        """

    @abstractmethod
    def _score(
        self,
        residual: Tensor,
        parameters: _Parameters,
        observed: np.ndarray,
        segment: np.ndarray,
    ) -> Tensor:
        """Score residuals of the batch members that share one mask.

        Parameters
        ----------
        residual : torch.Tensor
            ``(count, b, n)``, zero at unobserved samples.
        parameters : dict[str, torch.Tensor]
            The members' parameters, each with leading axis ``b``; ``df``
            when the law is Student.
        observed : numpy.ndarray
            The shared observed mask ``(n,)``.
        segment : numpy.ndarray
            The shared segment indices ``(n,)``.

        Returns
        -------
        torch.Tensor
            Log densities ``(count, b)``.
        """

    @abstractmethod
    def _draw(self, count: int, parameters: _Parameters, segment: np.ndarray) -> Tensor:
        """Draw zero-mean series of the batch members that share one mask.

        Parameters
        ----------
        count : int
            Draws per member.
        parameters : dict[str, torch.Tensor]
            The members' parameters, each with leading axis ``b``.
        segment : numpy.ndarray
            The shared segment indices ``(n,)``.

        Returns
        -------
        torch.Tensor
            Draws ``(count, b, n)``.
        """

    def _flat_parameters(self) -> _Parameters:
        """Every parameter with the batch axes flattened into one.

        Returns
        -------
        dict[str, torch.Tensor]
            Tensors with leading axis ``prod(batch_shape)``.
        """
        batch = self.batch_shape
        size = math.prod(batch)
        flat: _Parameters = {}
        for name, tensor in self._parameters().items():
            event = tensor.shape[len(batch) :]
            flat[name] = tensor.expand((*batch, *event)).reshape(size, *event)
        if self.df is not None:
            flat["df"] = self.df.reshape(size)
        return flat

    def _by_pattern(
        self,
        parameters: _Parameters,
        compute: Callable[[_Parameters, np.ndarray, np.ndarray, Tensor], Tensor],
        device: torch.device,
    ) -> Tensor:
        """Apply ``compute`` to each mask group and restore the batch order.

        Parameters
        ----------
        parameters : dict[str, torch.Tensor]
            Flat parameters.
        compute : Callable
            ``compute(chosen, observed, segment, index)`` returning a tensor
            whose axis 1 runs over the group's members ``index``.
        device : torch.device
            The device of the index tensors.

        Returns
        -------
        torch.Tensor
            The pieces concatenated along axis 1 in flat batch order.
        """

        if len(self._patterns) == 1:
            observed, segment, member = self._patterns[0]
            index = torch.as_tensor(member, device=device)
            return compute(parameters, observed, segment, index)
        pieces: list[Tensor] = []
        for observed, segment, member in self._patterns:
            index = torch.as_tensor(member, device=device)
            chosen = {name: tensor[index] for name, tensor in parameters.items()}
            pieces.append(compute(chosen, observed, segment, index))
        order = np.argsort(
            np.concatenate([member for _, _, member in self._patterns]), kind="stable"
        )
        return torch.cat(pieces, 1)[:, torch.as_tensor(order, device=device)]

    def log_prob(self, value: Tensor) -> Tensor:
        """The exact log density of the observed samples.

        Parameters
        ----------
        value : torch.Tensor
            Series ``(..., n)``; unobserved samples are ignored and may hold
            any value, ``nan`` included.

        Returns
        -------
        torch.Tensor
            ``(...)``; minus infinity where the parameters are invalid.

        Raises
        ------
        ValueError
            If the series has the wrong length.
        """

        n = self.length
        if value.dim() < 1 or value.shape[-1] != n:
            raise ValueError(
                f"a law of a length-{n} series scores (..., {n}), "
                f"not {tuple(value.shape)}"
            )
        return _host_laws.host_log_prob(type(self), self._arguments, value)

    def _host_log_prob(self, value: Tensor) -> Tensor:
        """Score eagerly, grouping the batch by mask on the host.

        Parameters
        ----------
        value : torch.Tensor
            Series ``(..., n)`` of the checked length.

        Returns
        -------
        torch.Tensor
            ``(...)``.
        """
        n = self.length
        full = torch.broadcast_shapes(value.shape[:-1], self.batch_shape)
        residual = torch.where(
            self.observed,
            value - self.loc,
            torch.zeros((), dtype=value.dtype, device=value.device),
        ).expand(*full, n)
        size = math.prod(self.batch_shape)
        flat = residual.reshape(-1, size, n)

        def compute(
            chosen: _Parameters,
            observed: np.ndarray,
            segment: np.ndarray,
            index: Tensor,
        ) -> Tensor:
            members = flat if len(self._patterns) == 1 else flat[:, index]
            return self._score(members, chosen, observed, segment)

        return self._by_pattern(self._flat_parameters(), compute, value.device).reshape(
            full
        )

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draw series, every sample included.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            ``(*sample_shape, *batch, n)``.
        """

        return _host_laws.host_sample(
            type(self), self._arguments, torch.Size(sample_shape)
        )

    def _host_sample(self, sample_shape: torch.Size) -> Tensor:
        """Draw eagerly, grouping the batch by mask on the host.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            ``(*sample_shape, *batch, n)``.
        """
        count = math.prod(sample_shape)

        def compute(
            chosen: _Parameters,
            observed: np.ndarray,
            segment: np.ndarray,
            index: Tensor,
        ) -> Tensor:
            return self._draw(count, chosen, segment)

        with torch.no_grad():
            draws = self._by_pattern(self._flat_parameters(), compute, self.loc.device)
            shape = (*sample_shape, *self.batch_shape, self.length)
            return draws.reshape(shape) + self.loc


# ---------------------------------------------------------------------------
# ARMA
# ---------------------------------------------------------------------------


def _ar2_head(ar: Tensor, scale: Tensor) -> Tensor:
    """Solve the first two autocovariances of a pure AR(2) series.

    Parameters
    ----------
    ar : torch.Tensor
        The two stationary coefficients along the last axis.
    scale : torch.Tensor
        Innovation standard deviations with the same batch shape.

    Returns
    -------
    torch.Tensor
        The lag-zero and lag-one autocovariances, in that order.
    """
    # Stack the three Yule-Walker equations in the same order as
    # arma_autocovariance. No indexed writes are needed for this system.
    # Preserve the batch expansion in the graph. The scale also
    # contributes to the innovations after the first two samples.
    variance = scale.expand(ar.shape[:-1]).square()
    zero, one = torch.zeros_like(variance), torch.ones_like(variance)
    first, second = ar.unbind(-1)
    system = torch.stack(
        (
            torch.stack((one, zero - first, zero - second), -1),
            torch.stack((zero - first, one - second, zero), -1),
            torch.stack((zero - second, zero - first, one), -1),
        ),
        -2,
    )
    right = torch.stack((variance * one, variance * zero, variance * zero), -1)
    return torch.linalg.solve(system, right[..., None])[..., :2, 0]


def _low_order_ar_terms(
    value: Tensor, ar: Tensor, scale: Tensor
) -> tuple[Tensor, Tensor]:
    """Score one fully observed AR(1) or AR(2) segment by shifted slices.

    Parameters
    ----------
    value
        Series with its time axis last, broadcasting over the parameters.
    ar
        Stationary AR coefficients with one or two trailing entries.
    scale
        Innovation standard deviations.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Covariance log determinant and quadratic, with one segment last.
    """
    n, order = value.shape[-1], ar.shape[-1]
    head = min(n, order)
    gamma = (
        # The repeated subtractions must remain separate in the
        # backward pass, including after a recorded run is replayed.
        opaque_call(_ar2_head, ar, scale)
        if head == order == 2
        and ar.dtype == scale.dtype in (torch.float32, torch.float64)
        and ar.shape[:-1] == scale.shape
        and ar.device.type == scale.device.type == "cpu"
        else arma_autocovariance(ar, ar[..., :0], scale, head)
    )
    index = torch.arange(head, device=value.device)
    factor = torch.linalg.cholesky(gamma[..., (index[:, None] - index).abs()])
    whitened = torch.linalg.solve_triangular(
        factor, value[..., :head, None], upper=False
    )[..., 0]
    quadratic = whitened.square().sum(-1)
    log_det = 2.0 * torch.diagonal(factor, dim1=-2, dim2=-1).log().sum(-1)
    if n > order:
        # Fuse each lag's multiply and subtract. Whiten before squaring
        # so a large innovation and scale need not fit after squaring.
        innovation = torch.addcmul(
            value[..., order:], value[..., order - 1 : -1], ar[..., 0, None], value=-1
        )
        if order == 2:
            innovation = torch.addcmul(
                innovation, value[..., :-2], ar[..., 1, None], value=-1
            )
        standardized = innovation / scale[..., None]
        if standardized.numel() == standardized.shape[-1]:
            series = standardized.reshape(-1)
            quadratic = quadratic + torch.dot(series, series)
        else:
            quadratic = quadratic + torch.linalg.vecdot(standardized, standardized)
        log_det = log_det + (n - order) * (2.0 * scale.log())
    return log_det.expand_as(quadratic).unsqueeze(-1), quadratic.unsqueeze(-1)


def _autoregressive_terms(
    value: Tensor, ar: Tensor, scale: Tensor, segment: np.ndarray
) -> tuple[Tensor, Tensor]:
    """Closed-form segment numbers of a fully observed pure AR series.

    Parameters
    ----------
    value : torch.Tensor
        Series ``(count, b, n)``.
    ar : torch.Tensor
        Stationary coefficients ``(b, p)``, ``p > 0``.
    scale : torch.Tensor
        Innovation standard deviations ``(b,)``.
    segment : numpy.ndarray
        Segment indices ``(n,)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``log det Sigma_s`` and ``delta_s``, each ``(count, b, S)``.
    """

    p = ar.shape[-1]
    n, device = segment.size, value.device
    segment_count = int(segment[-1]) + 1
    if (
        segment_count == 1
        and p in (1, 2)
        and value.dtype == ar.dtype == scale.dtype
        and value.dtype in (torch.float32, torch.float64)
    ):
        return _low_order_ar_terms(value, ar, scale)
    starts = np.flatnonzero(np.r_[True, np.diff(segment) != 0])
    position = np.arange(n) - starts[segment]
    lengths = np.diff(np.r_[starts, n])
    gamma = arma_autocovariance(ar, ar[..., :0], scale, p + 1)
    variance = scale.square()
    batch = value.shape[:-1]
    log_det = value.new_zeros(*batch, segment_count)
    quadratic = value.new_zeros(*batch, segment_count)
    # Head: the first k = min(p, m_s) samples of each segment, grouped by k.
    heads = np.minimum(lengths, p)
    for k in np.unique(heads):
        members = np.flatnonzero(heads == k)
        index = torch.as_tensor(
            starts[members, None] + np.arange(k)[None, :], device=device
        )
        lag = torch.as_tensor(
            np.abs(np.arange(k)[:, None] - np.arange(k)[None, :]), device=device
        )
        factor = torch.linalg.cholesky(gamma[..., lag])
        whitened = torch.linalg.solve_triangular(
            factor[..., None, :, :], value[..., index][..., None], upper=False
        )[..., 0]
        chosen = torch.as_tensor(members, device=device)
        log_det[..., chosen] = (
            2.0 * torch.diagonal(factor, dim1=-2, dim2=-1).log().sum(-1)
        )[..., None].expand(*batch, len(members))
        quadratic[..., chosen] = whitened.square().sum(-1)
    # Tail: one-step innovations.
    tail = np.flatnonzero(position >= p)
    if tail.size:
        lagged = torch.as_tensor(
            tail[:, None] - np.arange(1, p + 1)[None, :], device=device
        )
        index = torch.as_tensor(tail, device=device)
        innovation = value[..., index] - (value[..., lagged] * ar[..., None, :]).sum(-1)
        members = torch.as_tensor(segment[tail], device=device)
        quadratic = quadratic.index_add(
            -1, members, innovation.square() / variance[..., None]
        )
        counts = torch.as_tensor(
            np.bincount(_indices(segment[tail]), minlength=segment_count),
            dtype=value.dtype,
            device=device,
        )
        log_det = log_det + counts * variance.log()[..., None]
    return log_det, quadratic


def _kalman_terms(
    value: Tensor,
    ar: Tensor,
    ma: Tensor,
    scale: Tensor,
    white: Tensor | None,
    observed: np.ndarray,
    segment: np.ndarray,
) -> tuple[Tensor, Tensor]:
    """Segment numbers from the Kalman filter.

    Parameters
    ----------
    value : torch.Tensor
        Series ``(count, b, n)``.
    ar, ma : torch.Tensor
        Coefficients ``(b, p)`` and ``(b, q)``, the AR part stationary.
    scale : torch.Tensor
        Innovation standard deviations ``(b,)``.
    white : torch.Tensor or None
        White-noise standard deviations ``(b,)``.
    observed : numpy.ndarray
        Observed mask ``(n,)``.
    segment : numpy.ndarray
        Segment indices ``(n,)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``log det Sigma_s`` and ``delta_s``, each ``(count, b, S)``.
    """

    transition, loading = _state_space(ar, ma, scale)
    stationary = stationary_state_covariance(ar, ma, scale)
    noise = loading[..., :, None] * loading[..., None, :]
    white_variance = None if white is None else white.square()
    batch = value.shape[:-1]
    n = segment.size
    segment_count = int(segment[-1]) + 1
    r = transition.shape[-1]
    log_det = value.new_zeros(*batch, segment_count)
    quadratic = value.new_zeros(*batch, segment_count)
    state = value.new_zeros(*batch, r)
    covariance = stationary.expand(*batch, r, r)
    starts = np.r_[True, np.diff(segment) != 0]
    log_terms: list[Tensor] = []
    quad_terms: list[Tensor] = []
    observed_index: list[int] = []
    for t in range(n):
        if starts[t]:
            state = value.new_zeros(*batch, r)
            covariance = stationary.expand(*batch, r, r)
        if observed[t]:
            variance = (
                covariance[..., 0, 0]
                if white_variance is None
                else covariance[..., 0, 0] + white_variance
            )
            innovation = value[..., t] - state[..., 0]
            gain = covariance[..., :, 0] / variance[..., None]
            state = state + gain * innovation[..., None]
            covariance = covariance - gain[..., :, None] * covariance[..., None, 0, :]
            log_terms.append(variance.log())
            quad_terms.append(innovation.square() / variance)
            observed_index.append(t)
        state = (transition @ state[..., None])[..., 0]
        covariance = transition @ covariance @ transition.transpose(-1, -2) + noise
    if observed_index:
        members = torch.as_tensor(segment[observed_index], device=value.device)
        log_det = log_det.index_add(-1, members, torch.stack(log_terms, -1))
        quadratic = quadratic.index_add(-1, members, torch.stack(quad_terms, -1))
    return log_det, quadratic


class ArmaSeries(_SeriesLaw):
    """A stationary ARMA(``p``, ``q``) series about a mean, optionally plus white noise.

    Parameters
    ----------
    loc : torch.Tensor
        Mean series ``(..., n)``.
    scale : torch.Tensor
        Innovation standard deviation ``(...)``, positive.
    ar : torch.Tensor or None
        AR coefficients ``(..., p)``, stationary; ``None`` for ``p = 0``.
    ma : torch.Tensor or None
        MA coefficients ``(..., q)``; ``None`` for ``q = 0``.
    white : torch.Tensor or None
        White-noise standard deviation ``(...)``; ``None`` for none.
    observed : torch.Tensor, numpy.ndarray or None
        Observed samples ``(..., n)``; ``None`` for all.
    first : torch.Tensor, numpy.ndarray or None
        Segment starts ``(..., n)``; ``None`` for one segment.
    df : torch.Tensor or None
        Student degrees of freedom ``(...)``; ``None`` for Gaussian innovations.
    validate_args : bool or None
        Refuse nonstationary coefficients and nonpositive scales on
        construction; otherwise such batch members score minus infinity.

    Raises
    ------
    ValueError
        If validation fails or the shapes do not conform.
    """

    def __init__(
        self,
        loc: Tensor,
        scale: Tensor,
        *,
        ar: Tensor | None = None,
        ma: Tensor | None = None,
        white: Tensor | None = None,
        observed: Tensor | np.ndarray | None = None,
        first: Tensor | np.ndarray | None = None,
        df: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        arguments: dict[str, LawArgument] = {
            "loc": loc,
            "scale": scale,
            "ar": ar,
            "ma": ma,
            "white": white,
            "observed": observed,
            "first": first,
            "df": df,
            "validate_args": validate_args,
        }
        ar = scale.new_zeros(0) if ar is None else ar
        ma = scale.new_zeros(0) if ma is None else ma
        if ar.dim() < 1 or ma.dim() < 1:
            raise ValueError("ARMA coefficients need a trailing lag axis")
        shapes = [ar.shape[:-1], ma.shape[:-1], scale.shape]
        if white is not None:
            shapes.append(white.shape)
        super().__init__(
            loc,
            torch.broadcast_shapes(*shapes),
            observed,
            first,
            df,
            validate_args,
        )
        self._arguments = arguments
        batch = self.batch_shape
        self.ar = ar.expand(*batch, ar.shape[-1])
        self.ma = ma.expand(*batch, ma.shape[-1])
        self.scale = scale.expand(batch)
        self.white = None if white is None else white.expand(batch)
        valid = _stationary(self.ar) & (self.scale > 0)
        if self.white is not None:
            valid = valid & (self.white >= 0)
        self._valid = valid
        if validate_args and not bool(valid.all()):
            raise ValueError(
                "ARMA coefficients must be stationary and the scales positive"
            )

    @property
    def order(self) -> tuple[int, int]:
        """The ARMA orders.

        Returns
        -------
        tuple[int, int]
            ``(p, q)``.
        """
        return self.ar.shape[-1], self.ma.shape[-1]

    def autocovariance(self, lags: int) -> Tensor:
        """The autocovariances of the series without white noise.

        Parameters
        ----------
        lags : int
            Number of lags.

        Returns
        -------
        torch.Tensor
            ``(..., lags)``.
        """
        return arma_autocovariance(self.ar, self.ma, self.scale, lags)

    def log_prob(self, value: Tensor) -> Tensor:
        """Score a series, using a tensor-only path for low-order Gaussian AR.

        Parameters
        ----------
        value
            Series with the law's time axis last.

        Returns
        -------
        torch.Tensor
            Log densities, with minus infinity for invalid coefficients.
        """
        arguments = self._arguments
        loc, scale, ar = (arguments.get(name) for name in ("loc", "scale", "ar"))
        if not (
            type(self) is ArmaSeries
            and isinstance(loc, Tensor)
            and isinstance(scale, Tensor)
            and isinstance(ar, Tensor)
            and loc.ndim > 0
            and value.ndim > 0
            and loc.shape[-1] == value.shape[-1] == self.length
            and ar.ndim > 0
            and ar.shape[-1] in (1, 2)
            and value.dtype == loc.dtype == scale.dtype == ar.dtype
            and value.dtype in (torch.float32, torch.float64)
            and all(
                arguments[name] is None
                for name in ("ma", "white", "df", "observed", "first")
            )
        ):
            return super().log_prob(value)

        # Read the live constructor operands just as the host-law path
        # does, including its validation after mutation.
        law = ArmaSeries(
            loc,
            scale,
            ar=ar,
            validate_args=cast(bool | None, arguments["validate_args"]),
        )
        residual = value - law.loc
        valid = law._valid
        log_det, quadratic = _low_order_ar_terms(
            residual,
            torch.where(valid[..., None], law.ar, 0.0),
            torch.where(valid, law.scale, 1.0),
        )
        count = residual.new_full((), law.length)
        score = segment_log_density(count, log_det, quadratic, None)
        return torch.where(valid, score, -math.inf)

    def _parameters(self) -> _Parameters:
        """AR, MA, scale, validity and white noise.

        Returns
        -------
        dict[str, torch.Tensor]
            The parameters.
        """
        parameters = {
            "ar": self.ar,
            "ma": self.ma,
            "scale": self.scale,
            "valid": self._valid,
        }
        if self.white is not None:
            parameters["white"] = self.white
        return parameters

    def _score(
        self,
        residual: Tensor,
        parameters: _Parameters,
        observed: np.ndarray,
        segment: np.ndarray,
    ) -> Tensor:
        """Score one mask group by the closed AR form or the Kalman filter.

        Parameters
        ----------
        residual : torch.Tensor
            ``(count, b, n)``.
        parameters : dict[str, torch.Tensor]
            The group's parameters.
        observed, segment : numpy.ndarray
            The group's mask and segments.

        Returns
        -------
        torch.Tensor
            ``(count, b)``.
        """
        valid = parameters["valid"]
        ar = torch.where(valid[:, None], parameters["ar"], 0.0)
        scale = torch.where(valid, parameters["scale"], 1.0)
        ma = parameters["ma"]
        white = parameters.get("white")
        p, q = ar.shape[-1], ma.shape[-1]
        if q == 0 and white is None and bool(observed.all()) and p > 0:
            log_det, quadratic = _autoregressive_terms(residual, ar, scale, segment)
        else:
            log_det, quadratic = _kalman_terms(
                residual, ar, ma, scale, white, observed, segment
            )
        counts = _segment_counts(observed, segment).to(residual.device)
        score = segment_log_density(counts, log_det, quadratic, parameters.get("df"))
        return torch.where(valid, score, -math.inf)

    def _draw(self, count: int, parameters: _Parameters, segment: np.ndarray) -> Tensor:
        """Simulate the state of one mask group.

        Parameters
        ----------
        count : int
            Draws per member.
        parameters : dict[str, torch.Tensor]
            The group's parameters.
        segment : numpy.ndarray
            The group's segments.

        Returns
        -------
        torch.Tensor
            ``(count, b, n)``.

        Raises
        ------
        ValueError
            If a member's parameters are invalid.
        """

        if not bool(parameters["valid"].all()):
            raise ValueError("cannot sample an ARMA law with invalid parameters")
        ar, ma, scale = parameters["ar"], parameters["ma"], parameters["scale"]
        transition, loading = _state_space(ar, ma, scale)
        stationary = stationary_state_covariance(ar, ma, scale)
        values, vectors = torch.linalg.eigh(stationary)
        root = vectors * values.clamp_min(0).sqrt()[..., None, :]
        shape = (count, scale.shape[0])
        r = transition.shape[-1]
        dtype, device = scale.dtype, scale.device
        starts = np.r_[True, np.diff(segment) != 0]
        state = torch.zeros(*shape, r, dtype=dtype, device=device)
        outputs = []
        for t in range(segment.size):
            if starts[t]:
                fresh = torch.randn(*shape, r, 1, dtype=dtype, device=device)
                state = (root @ fresh)[..., 0]
            outputs.append(state[..., 0])
            shock = torch.randn(*shape, 1, dtype=dtype, device=device)
            state = (transition @ state[..., None])[..., 0] + loading * shock
        draws = torch.stack(outputs, -1)
        white = parameters.get("white")
        if white is not None:
            draws = draws + white[:, None] * torch.randn_like(draws)
        # The Student radius scales a whole segment, white noise included,
        # as the elliptical density does.
        return _student_draws(draws, parameters.get("df"), segment)


# ---------------------------------------------------------------------------
# Covariance structures
# ---------------------------------------------------------------------------


def toeplitz_covariance(autocovariance: Tensor, length: int) -> Tensor:
    """The Toeplitz covariance of a stationary series from its autocovariances.

    Parameters
    ----------
    autocovariance : torch.Tensor
        ``(..., L)`` with ``L >= length``.
    length : int
        Matrix order.

    Returns
    -------
    torch.Tensor
        ``(..., length, length)``.
    """
    positions = torch.arange(length, device=autocovariance.device)
    return autocovariance[..., (positions[:, None] - positions[None, :]).abs()]


def compound_symmetry_covariance(length: int, rho: Tensor, scale: Tensor) -> Tensor:
    """``scale^2 ((1 - rho) I + rho 1 1^T)``.

    Parameters
    ----------
    length : int
        Matrix order.
    rho : torch.Tensor
        Common correlation ``(...)`` in ``(-1 / (length - 1), 1)``.
    scale : torch.Tensor
        Standard deviation ``(...)``.

    Returns
    -------
    torch.Tensor
        ``(..., length, length)``.
    """
    eye = torch.eye(length, dtype=rho.dtype, device=rho.device)
    correlation = eye + rho[..., None, None] * (1.0 - eye)
    return scale.square()[..., None, None] * correlation


def components_covariance(weights: Tensor, components: Tensor) -> Tensor:
    """A covariance-components model ``sum_k lambda_k C_k``.

    Parameters
    ----------
    weights : torch.Tensor
        ``lambda`` of shape ``(..., K)``.
    components : torch.Tensor
        Fixed symmetric components ``(K, n, n)``.

    Returns
    -------
    torch.Tensor
        ``(..., n, n)``.
    """
    return torch.einsum("...k,kij->...ij", weights, components.to(weights.dtype))


class CovarianceSeries(_SeriesLaw):
    """A Gaussian or Student series about a mean with a given covariance.

    Samples of different segments are independent, whatever the covariance
    says; within a segment the covariance of the observed samples is the
    corresponding block. Compound symmetry, unstructured, fixed, ARMA
    Toeplitz and covariance-components structures are covariances built by
    the functions of this module.

    Parameters
    ----------
    loc : torch.Tensor
        Mean series ``(..., n)``.
    covariance : torch.Tensor
        ``(..., n, n)``, symmetric positive definite on each segment's
        observed samples.
    observed, first : torch.Tensor, numpy.ndarray or None
        Observed mask and segment starts, each ``(..., n)``.
    df : torch.Tensor or None
        Student degrees of freedom ``(...)``.
    validate_args : bool or None
        Check arguments.

    Raises
    ------
    ValueError
        If the covariance is not square of the location's length.
    """

    def __init__(
        self,
        loc: Tensor,
        covariance: Tensor,
        *,
        observed: Tensor | np.ndarray | None = None,
        first: Tensor | np.ndarray | None = None,
        df: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        n = loc.shape[-1] if loc.dim() else 0
        if covariance.dim() < 2 or covariance.shape[-2:] != (n, n):
            raise ValueError(
                f"a covariance of a length-{n} series is ({n}, {n}), "
                f"not {tuple(covariance.shape)}"
            )
        super().__init__(loc, covariance.shape[:-2], observed, first, df, validate_args)
        self._arguments = {
            "loc": loc,
            "covariance": covariance,
            "observed": observed,
            "first": first,
            "df": df,
            "validate_args": validate_args,
        }
        self.covariance = covariance.expand(*self.batch_shape, n, n)

    def _parameters(self) -> _Parameters:
        """The covariance.

        Returns
        -------
        dict[str, torch.Tensor]
            The parameters.
        """
        return {"covariance": self.covariance}

    def _score(
        self,
        residual: Tensor,
        parameters: _Parameters,
        observed: np.ndarray,
        segment: np.ndarray,
    ) -> Tensor:
        """Score one mask group block by block.

        Parameters
        ----------
        residual : torch.Tensor
            ``(count, b, n)``.
        parameters : dict[str, torch.Tensor]
            The group's parameters.
        observed, segment : numpy.ndarray
            The group's mask and segments.

        Returns
        -------
        torch.Tensor
            ``(count, b)``; minus infinity where a block is not positive
            definite.
        """

        covariance = parameters["covariance"]
        batch = residual.shape[:-1]
        log_dets, quadratics = [], []
        valid = torch.ones(batch, dtype=torch.bool, device=residual.device)
        for s in range(int(segment[-1]) + 1):
            block = np.flatnonzero((segment == s) & observed)
            if block.size == 0:
                log_dets.append(residual.new_zeros(batch))
                quadratics.append(residual.new_zeros(batch))
                continue
            index = torch.as_tensor(block, device=residual.device)
            sub = covariance[..., index, :][..., :, index]
            factor, info = torch.linalg.cholesky_ex(sub)
            valid = valid & (info == 0).expand(batch)
            eye = torch.eye(block.size, dtype=sub.dtype, device=sub.device)
            factor = torch.where((info == 0)[..., None, None], factor, eye)
            whitened = torch.linalg.solve_triangular(
                factor, residual[..., index, None], upper=False
            )[..., 0]
            log_dets.append(
                (2.0 * torch.diagonal(factor, dim1=-2, dim2=-1).log().sum(-1)).expand(
                    batch
                )
            )
            quadratics.append(whitened.square().sum(-1).expand(batch))
        counts = _segment_counts(observed, segment).to(residual.device)
        score = segment_log_density(
            counts,
            torch.stack(log_dets, -1),
            torch.stack(quadratics, -1),
            parameters.get("df"),
        )
        return torch.where(valid, score, -math.inf)

    def _draw(self, count: int, parameters: _Parameters, segment: np.ndarray) -> Tensor:
        """Draw each segment from its full block.

        Parameters
        ----------
        count : int
            Draws per member.
        parameters : dict[str, torch.Tensor]
            The group's parameters.
        segment : numpy.ndarray
            The group's segments.

        Returns
        -------
        torch.Tensor
            ``(count, b, n)``.
        """

        covariance = parameters["covariance"]
        shape = (count, covariance.shape[0])
        draws = covariance.new_zeros(*shape, segment.size)
        for s in range(int(segment[-1]) + 1):
            block = torch.as_tensor(np.flatnonzero(segment == s), device=draws.device)
            factor = torch.linalg.cholesky(covariance[..., block, :][..., :, block])
            noise = torch.randn(
                *shape, block.numel(), 1, dtype=draws.dtype, device=draws.device
            )
            draws[..., block] = (factor @ noise)[..., 0]
        return _student_draws(draws, parameters.get("df"), segment)


# ---------------------------------------------------------------------------
# Simultaneous autoregression
# ---------------------------------------------------------------------------


class SarSeries(_SeriesLaw):
    """A simultaneous autoregression ``(I - rho W)(y - mu) = e``, ``e ~ N(0, s^2 I)``.

    The precision ``Q = (I - rho W)^T (I - rho W) / s^2`` is sparse; a
    missing sample is integrated out through the identity
    ``log p(y_O) = log p(y_O, y*_M) - log p(y*_M | y_O)`` at the conditional
    mean ``y*_M = -Q_MM^{-1} Q_MO y_O``, where the second term is
    ``(1/2) log det Q_MM - (|M| / 2) log 2 pi``. All of it runs on the sparse
    factorization, so the cost is that of a few sparse Cholesky factors.
    The whole series is one segment.

    Parameters
    ----------
    loc : torch.Tensor
        Mean ``(..., n)``.
    rho : torch.Tensor
        Autoregression parameter ``(...)``.
    scale : torch.Tensor
        Innovation standard deviation ``(...)``.
    weights : SparseMatrix or None
        Spatial weights ``W`` of order ``n``.
    rows, cols, values : torch.Tensor or None
        The weights as coordinate triples, in place of ``weights``; the
        coordinates may differ across the batch.
    observed : torch.Tensor, numpy.ndarray or None
        Observed mask ``(..., n)``.
    df : torch.Tensor or None
        Student degrees of freedom ``(...)``.
    validate_args : bool or None
        Check arguments.

    Raises
    ------
    ValueError
        If neither or both forms of the weights are given, or the weights
        are not of order ``n``.
    """

    def __init__(
        self,
        loc: Tensor,
        rho: Tensor,
        scale: Tensor,
        *,
        weights: sp.SparseMatrix | None = None,
        rows: Tensor | None = None,
        cols: Tensor | None = None,
        values: Tensor | None = None,
        observed: Tensor | np.ndarray | None = None,
        df: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        n = loc.shape[-1] if loc.dim() else 0
        if weights is None:
            if rows is None or cols is None or values is None:
                raise ValueError(
                    "SAR weights are a sparse matrix or rows, cols and values"
                )
            if values.dim() < 1:
                raise ValueError("SAR weight values need a trailing entry axis")
            weights_batch = torch.broadcast_shapes(rows.shape[:-1], values.shape[:-1])
        elif any(item is not None for item in (rows, cols, values)):
            raise ValueError("SAR weights are given once, as a matrix or as triples")
        elif weights.shape != (n, n):
            raise ValueError(
                f"SAR weights of a length-{n} series are ({n}, {n}), "
                f"not {weights.shape}"
            )
        else:
            weights_batch = weights.batch_shape
        super().__init__(
            loc,
            torch.broadcast_shapes(weights_batch, rho.shape, scale.shape),
            observed,
            None,
            df,
            validate_args,
        )
        self._arguments = {
            "loc": loc,
            "rho": rho,
            "scale": scale,
            "weights": weights,
            "rows": rows,
            "cols": cols,
            "values": values,
            "observed": observed,
            "df": df,
            "validate_args": validate_args,
        }
        self._given_weights = weights
        self._triples = (rows, cols, values)
        batch = self.batch_shape
        self.rho = rho.expand(batch)
        self.scale = scale.expand(batch)

    @cached_property
    def weights(self) -> sp.SparseMatrix:
        """The spatial weights, broadcast to the batch.

        Coordinate triples are assembled here, on first use, since reading
        their indices is host work.

        Returns
        -------
        SparseMatrix
            ``W`` with values ``(*batch, nnz)``.
        """

        weights = self._given_weights
        if weights is None:
            rows, cols, values = self._triples
            if rows is None or cols is None or values is None:
                raise ValueError(
                    "SAR weights are a sparse matrix or rows, cols and values"
                )
            weights = sp.sparse_coo(rows, cols, values, self.length, self.length)
        return weights.with_values(
            weights.values.expand(*self.batch_shape, weights.pattern.nnz)
        )

    def operator(self) -> sp.SparseMatrix:
        """``I - rho W``.

        Returns
        -------
        SparseMatrix
            The SAR operator.
        """
        return _sar_operator(self.weights, self.rho)

    def precision(self) -> sp.SparseMatrix:
        """``(I - rho W)^T (I - rho W) / s^2``.

        Returns
        -------
        SparseMatrix
            The precision.
        """
        return _sar_precision(self.weights, self.rho, self.scale)

    def _parameters(self) -> _Parameters:
        """Weight values, ``rho`` and scale.

        Returns
        -------
        dict[str, torch.Tensor]
            The parameters.
        """
        return {"weights": self.weights.values, "rho": self.rho, "scale": self.scale}

    def _score(
        self,
        residual: Tensor,
        parameters: _Parameters,
        observed: np.ndarray,
        segment: np.ndarray,
    ) -> Tensor:
        """Score one mask group on the sparse factorization.

        Parameters
        ----------
        residual : torch.Tensor
            ``(count, b, n)``.
        parameters : dict[str, torch.Tensor]
            The group's parameters.
        observed, segment : numpy.ndarray
            The group's mask and segments.

        Returns
        -------
        torch.Tensor
            ``(count, b)``.
        """

        weights = self.weights.with_values(parameters["weights"])
        precision = _sar_precision(weights, parameters["rho"], parameters["scale"])
        if bool(observed.all()):
            quadratic = sp.quadratic_form(precision, residual)
            log_determinant = -_sparse_factor.logdet(precision)
        else:
            keep_o = np.flatnonzero(observed)
            keep_m = np.flatnonzero(~observed)
            q_oo = sp.principal_submatrix(precision, tuple(int(i) for i in keep_o))
            q_mm = sp.principal_submatrix(precision, tuple(int(i) for i in keep_m))
            index_o = torch.as_tensor(keep_o, device=residual.device)
            index_m = torch.as_tensor(keep_m, device=residual.device)
            coupling = sp.matvec(precision, residual)[..., index_m]
            correction = _sparse_factor.solve(q_mm, coupling, positive_definite=True)
            quadratic = sp.quadratic_form(q_oo, residual[..., index_o]) - (
                coupling * correction
            ).sum(-1)
            log_determinant = _sparse_factor.logdet(q_mm) - _sparse_factor.logdet(
                precision
            )
        counts = _segment_counts(observed, segment).to(residual.device)
        return segment_log_density(
            counts,
            log_determinant.expand(quadratic.shape)[..., None],
            quadratic[..., None],
            parameters.get("df"),
        )

    def _draw(self, count: int, parameters: _Parameters, segment: np.ndarray) -> Tensor:
        """Draw ``(I - rho W)^{-1} e``.

        Parameters
        ----------
        count : int
            Draws per member.
        parameters : dict[str, torch.Tensor]
            The group's parameters.
        segment : numpy.ndarray
            The group's segments.

        Returns
        -------
        torch.Tensor
            ``(count, b, n)``.
        """

        weights = self.weights.with_values(parameters["weights"])
        scale = parameters["scale"]
        noise = torch.randn(
            count, scale.shape[0], segment.size, dtype=scale.dtype, device=scale.device
        )
        operator = _sar_operator(weights, parameters["rho"])
        draws = _sparse_factor.solve(
            operator, noise * scale[:, None], positive_definite=False
        )
        return _student_draws(draws, parameters.get("df"), segment)


def _sar_operator(weights: sp.SparseMatrix, rho: Tensor) -> sp.SparseMatrix:
    """``I - rho W``.

    Parameters
    ----------
    weights : SparseMatrix
        Spatial weights.
    rho : torch.Tensor
        Autoregression parameters, batched like the weights.

    Returns
    -------
    SparseMatrix
        The operator.
    """

    return sp.add_diagonal(sp.scale(weights, -rho), 1.0)


def _sar_precision(
    weights: sp.SparseMatrix, rho: Tensor, scale: Tensor
) -> sp.SparseMatrix:
    """``(I - rho W)^T (I - rho W) / s^2``.

    Parameters
    ----------
    weights : SparseMatrix
        Spatial weights.
    rho, scale : torch.Tensor
        Autoregression parameters and innovation scales.

    Returns
    -------
    SparseMatrix
        The precision.
    """

    operator = _sar_operator(weights, rho)
    product = sp.sparse_product(sp.transpose(operator), operator)
    return sp.scale(product, scale.square().reciprocal())
