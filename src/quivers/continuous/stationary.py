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

import math

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Chi2, Distribution, constraints

from quivers.continuous import sparse as sp
from quivers.continuous._sparse_factor import logdet as sparse_logdet
from quivers.continuous._sparse_factor import solve as sparse_solve
from quivers.continuous.sparse import SparseMatrix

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


def _mask(length: int, observed: Tensor | np.ndarray | None) -> np.ndarray:
    """The observed mask as booleans.

    Parameters
    ----------
    length : int
        Series length.
    observed : torch.Tensor, numpy.ndarray or None
        Booleans ``(n,)``; ``None`` when every sample is observed.

    Returns
    -------
    numpy.ndarray
        Booleans ``(n,)``.

    Raises
    ------
    ValueError
        If the mask is not of length ``n``.
    """
    if observed is None:
        return np.ones(length, dtype=bool)
    mask = np.asarray(
        observed.detach().cpu().numpy() if isinstance(observed, Tensor) else observed,
        dtype=bool,
    )
    if mask.shape != (length,):
        raise ValueError(
            f"an observed mask of a length-{length} series, got {mask.shape}"
        )
    return mask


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


class _SeriesLaw(Distribution):
    """Shared plumbing of the series laws: masks, segments, Student mixing.

    Parameters
    ----------
    length : int
        Series length ``n``.
    batch_shape : torch.Size
        The law's batch shape.
    observed, first : torch.Tensor, numpy.ndarray or None
        Observed mask and segment starts, each ``(n,)``.
    df : torch.Tensor or None
        Student degrees of freedom.
    validate_args : bool or None
        Check arguments.
    """

    has_rsample = False

    def __init__(
        self,
        length: int,
        batch_shape: torch.Size,
        observed: Tensor | np.ndarray | None,
        first: Tensor | np.ndarray | None,
        df: Tensor | None,
        validate_args: bool | None,
    ) -> None:
        if length < 1:
            raise ValueError(f"a series needs at least one sample, not {length}")
        self.length = int(length)
        self.observed = _mask(self.length, observed)
        self.segment = segments(self.length, first)
        self.segment_count = int(self.segment[-1]) + 1
        self._counts = torch.as_tensor(
            np.bincount(self.segment[self.observed], minlength=self.segment_count)
        )
        self.df = df
        if df is not None and validate_args is not False and bool((df <= 0).any()):
            raise ValueError("Student degrees of freedom must be positive")
        super().__init__(
            batch_shape, torch.Size((self.length,)), validate_args=validate_args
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

    @property
    def support(self) -> constraints.Constraint:
        """Real series.

        Returns
        -------
        Constraint
            Real vectors.
        """
        return constraints.real_vector

    def _student(self, draws: Tensor) -> Tensor:
        """Divide each segment of Gaussian draws by one Student radius.

        Parameters
        ----------
        draws : torch.Tensor
            Gaussian draws ``(..., n)``.

        Returns
        -------
        torch.Tensor
            Draws of the Student law.
        """
        if self.df is None:
            return draws
        radius = _student_radius(
            self.df[..., None].to(draws.dtype),
            torch.Size((*draws.shape[:-1], self.segment_count)),
        )
        return draws * radius[..., torch.as_tensor(self.segment, device=draws.device)]

    def _finish(self, log_determinant: Tensor, quadratic: Tensor) -> Tensor:
        """Combine per-segment numbers into the log density.

        Parameters
        ----------
        log_determinant, quadratic : torch.Tensor
            ``(..., S)``.

        Returns
        -------
        torch.Tensor
            ``(...)``.
        """
        df = None if self.df is None else self.df.to(quadratic.dtype)
        return segment_log_density(
            self._counts.to(quadratic.device), log_determinant, quadratic, df
        )


# ---------------------------------------------------------------------------
# ARMA
# ---------------------------------------------------------------------------


class ArmaSeries(_SeriesLaw):
    """A zero-mean stationary ARMA(``p``, ``q``) series, optionally plus white noise.

    Parameters
    ----------
    length : int
        Series length ``n``.
    ar : torch.Tensor
        AR coefficients ``(..., p)``, stationary.
    ma : torch.Tensor
        MA coefficients ``(..., q)``.
    scale : torch.Tensor
        Innovation standard deviation ``(...)``, positive.
    white : torch.Tensor or None
        White-noise standard deviation ``(...)``; ``None`` for none.
    observed : torch.Tensor, numpy.ndarray or None
        Observed samples ``(n,)``; ``None`` for all.
    first : torch.Tensor, numpy.ndarray or None
        Segment starts ``(n,)``; ``None`` for one segment.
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
        length: int,
        ar: Tensor,
        ma: Tensor,
        scale: Tensor,
        *,
        white: Tensor | None = None,
        observed: Tensor | np.ndarray | None = None,
        first: Tensor | np.ndarray | None = None,
        df: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        if ar.dim() < 1 or ma.dim() < 1:
            raise ValueError("ARMA coefficients need a trailing lag axis")
        shapes = [ar.shape[:-1], ma.shape[:-1], scale.shape]
        if white is not None:
            shapes.append(white.shape)
        if df is not None:
            shapes.append(df.shape)
        batch = torch.broadcast_shapes(*shapes)
        self.ar = ar.expand(*batch, ar.shape[-1])
        self.ma = ma.expand(*batch, ma.shape[-1])
        self.scale = scale.expand(batch)
        self.white = None if white is None else white.expand(batch)
        self._valid = _stationary(self.ar) & (self.scale > 0)
        if self.white is not None:
            self._valid = self._valid & (self.white >= 0)
        if validate_args and not bool(self._valid.all()):
            raise ValueError(
                "ARMA coefficients must be stationary and the scales positive"
            )
        super().__init__(
            length,
            batch,
            observed,
            first,
            None if df is None else df.expand(batch),
            validate_args,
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

    def _safe(self) -> tuple[Tensor, Tensor, Tensor]:
        """Parameters with invalid batch members replaced by a white series.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            AR, MA and scale.
        """
        valid = self._valid
        ar = torch.where(valid[..., None], self.ar, torch.zeros_like(self.ar))
        scale = torch.where(valid, self.scale, torch.ones_like(self.scale))
        return ar, self.ma, scale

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
        """The exact log density of the observed samples.

        Parameters
        ----------
        value : torch.Tensor
            Series ``(..., n)``; unobserved samples are ignored.

        Returns
        -------
        torch.Tensor
            ``(...)``; minus infinity for invalid parameters.
        """
        if value.shape[-1] != self.length:
            raise ValueError(
                f"an ARMA law of a length-{self.length} series scores (..., {self.length}), "
                f"not {tuple(value.shape)}"
            )
        p, q = self.order
        if q == 0 and self.white is None and bool(self.observed.all()) and p > 0:
            log_determinant, quadratic = self._autoregressive(value)
        else:
            log_determinant, quadratic = self._kalman(value)
        score = self._finish(log_determinant, quadratic)
        return torch.where(self._valid, score, torch.full_like(score, -math.inf))

    def _autoregressive(self, value: Tensor) -> tuple[Tensor, Tensor]:
        """Closed-form segment numbers of a fully observed pure AR series.

        Parameters
        ----------
        value : torch.Tensor
            Series ``(..., n)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``log det Sigma_s`` and ``delta_s``, each ``(..., S)``.
        """
        ar, _, scale = self._safe()
        p = ar.shape[-1]
        n, device = self.length, value.device
        segment = torch.as_tensor(self.segment, device=device)
        starts = np.flatnonzero(np.r_[True, np.diff(self.segment) != 0])
        position = np.arange(n) - starts[self.segment]
        lengths = np.diff(np.r_[starts, n])
        gamma = arma_autocovariance(ar, ar[..., :0], scale, p + 1)
        variance = scale.square()
        batch = torch.broadcast_shapes(value.shape[:-1], self.batch_shape)
        value = value.expand(*batch, n)
        log_det = value.new_zeros(*batch, self.segment_count)
        quadratic = value.new_zeros(*batch, self.segment_count)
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
            covariance = gamma[..., lag]
            factor = torch.linalg.cholesky(covariance)
            head = value[..., index]
            whitened = torch.linalg.solve_triangular(
                factor[..., None, :, :], head[..., None], upper=False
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
            innovation = value[..., index] - (
                value[..., lagged] * ar[..., None, :]
            ).sum(-1)
            members = segment[index]
            quadratic = quadratic.index_add(
                -1, members, innovation.square() / variance[..., None]
            )
            counts = torch.as_tensor(
                np.bincount(self.segment[tail], minlength=self.segment_count),
                dtype=value.dtype,
                device=device,
            )
            log_det = log_det + counts * variance.log()[..., None]
        return log_det, quadratic

    def _kalman(self, value: Tensor) -> tuple[Tensor, Tensor]:
        """Segment numbers from the Kalman filter.

        Parameters
        ----------
        value : torch.Tensor
            Series ``(..., n)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``log det Sigma_s`` and ``delta_s``, each ``(..., S)``.
        """
        ar, ma, scale = self._safe()
        transition, loading = _state_space(ar, ma, scale)
        stationary = stationary_state_covariance(ar, ma, scale)
        noise = loading[..., :, None] * loading[..., None, :]
        white = None if self.white is None else self.white.square()
        batch = torch.broadcast_shapes(value.shape[:-1], self.batch_shape)
        value = value.expand(*batch, self.length)
        r = transition.shape[-1]
        log_det = value.new_zeros(*batch, self.segment_count)
        quadratic = value.new_zeros(*batch, self.segment_count)
        state = value.new_zeros(*batch, r)
        covariance = stationary.expand(*batch, r, r)
        starts = np.r_[True, np.diff(self.segment) != 0]
        log_terms: list[Tensor] = []
        quad_terms: list[Tensor] = []
        observed_index: list[int] = []
        for t in range(self.length):
            if starts[t]:
                state = value.new_zeros(*batch, r)
                covariance = stationary.expand(*batch, r, r)
            if self.observed[t]:
                variance = (
                    covariance[..., 0, 0]
                    if white is None
                    else covariance[..., 0, 0] + white
                )
                innovation = value[..., t] - state[..., 0]
                gain = covariance[..., :, 0] / variance[..., None]
                state = state + gain * innovation[..., None]
                covariance = (
                    covariance - gain[..., :, None] * covariance[..., None, 0, :]
                )
                log_terms.append(variance.log())
                quad_terms.append(innovation.square() / variance)
                observed_index.append(t)
            state = (transition @ state[..., None])[..., 0]
            covariance = transition @ covariance @ transition.transpose(-1, -2) + noise
        if observed_index:
            members = torch.as_tensor(self.segment[observed_index], device=value.device)
            log_det = log_det.index_add(-1, members, torch.stack(log_terms, -1))
            quadratic = quadratic.index_add(-1, members, torch.stack(quad_terms, -1))
        return log_det, quadratic

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draw series, every sample included, by simulating the state.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            ``(*sample_shape, *batch, n)``.

        Raises
        ------
        ValueError
            If a batch member's parameters are invalid.
        """
        if not bool(self._valid.all()):
            raise ValueError("cannot sample an ARMA law with invalid parameters")
        with torch.no_grad():
            transition, loading = _state_space(self.ar, self.ma, self.scale)
            stationary = stationary_state_covariance(self.ar, self.ma, self.scale)
            values, vectors = torch.linalg.eigh(stationary)
            root = vectors * values.clamp_min(0).sqrt()[..., None, :]
            shape = torch.Size((*sample_shape, *self.batch_shape))
            r = transition.shape[-1]
            dtype = self.scale.dtype
            starts = np.r_[True, np.diff(self.segment) != 0]
            state = torch.zeros(*shape, r, dtype=dtype)
            outputs = []
            for t in range(self.length):
                if starts[t]:
                    state = (root @ torch.randn(*shape, r, 1, dtype=dtype))[..., 0]
                outputs.append(state[..., 0])
                shock = torch.randn(*shape, 1, dtype=dtype)
                state = (transition @ state[..., None])[..., 0] + loading * shock
            draws = torch.stack(outputs, -1)
            draws = self._student(draws)
            if self.white is not None:
                draws = draws + self.white[..., None] * torch.randn_like(draws)
            return draws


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
    """A zero-mean Gaussian or Student series with a given covariance.

    Samples of different segments are independent, whatever the covariance
    says; within a segment the covariance of the observed samples is the
    corresponding block. Compound symmetry, unstructured, fixed, ARMA
    Toeplitz and covariance-components structures are covariances built by
    the functions of this module.

    Parameters
    ----------
    covariance : torch.Tensor
        ``(..., n, n)``, symmetric positive definite on each segment's
        observed samples.
    observed, first : torch.Tensor, numpy.ndarray or None
        Observed mask and segment starts, each ``(n,)``.
    df : torch.Tensor or None
        Student degrees of freedom ``(...)``.
    validate_args : bool or None
        Check arguments.

    Raises
    ------
    ValueError
        If the covariance is not square.
    """

    def __init__(
        self,
        covariance: Tensor,
        *,
        observed: Tensor | np.ndarray | None = None,
        first: Tensor | np.ndarray | None = None,
        df: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        if covariance.dim() < 2 or covariance.shape[-1] != covariance.shape[-2]:
            raise ValueError(
                f"a covariance must be square, not {tuple(covariance.shape)}"
            )
        batch = covariance.shape[:-2]
        if df is not None:
            batch = torch.broadcast_shapes(batch, df.shape)
        self.covariance = covariance
        super().__init__(
            covariance.shape[-1],
            batch,
            observed,
            first,
            None if df is None else df.expand(batch),
            validate_args,
        )
        self._blocks = [
            np.flatnonzero((self.segment == s) & self.observed)
            for s in range(self.segment_count)
        ]

    def log_prob(self, value: Tensor) -> Tensor:
        """The log density of the observed samples, segment by segment.

        Parameters
        ----------
        value : torch.Tensor
            Series ``(..., n)``.

        Returns
        -------
        torch.Tensor
            ``(...)``; minus infinity where a block is not positive definite.
        """
        batch = torch.broadcast_shapes(value.shape[:-1], self.batch_shape)
        log_dets, quadratics = [], []
        valid = torch.ones(batch, dtype=torch.bool, device=value.device)
        for block in self._blocks:
            if block.size == 0:
                log_dets.append(value.new_zeros(batch))
                quadratics.append(value.new_zeros(batch))
                continue
            index = torch.as_tensor(block, device=value.device)
            sub = self.covariance[..., index, :][..., :, index]
            factor, info = torch.linalg.cholesky_ex(sub)
            valid = valid & (info == 0).expand(batch)
            eye = torch.eye(block.size, dtype=sub.dtype, device=sub.device)
            factor = torch.where((info == 0)[..., None, None], factor, eye)
            whitened = torch.linalg.solve_triangular(
                factor, value[..., index, None], upper=False
            )[..., 0]
            log_dets.append(
                (2.0 * torch.diagonal(factor, dim1=-2, dim2=-1).log().sum(-1)).expand(
                    batch
                )
            )
            quadratics.append(whitened.square().sum(-1).expand(batch))
        score = self._finish(torch.stack(log_dets, -1), torch.stack(quadratics, -1))
        return torch.where(valid, score, torch.full_like(score, -math.inf))

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draw series; unobserved samples come from the segment's full block.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            ``(*sample_shape, *batch, n)``.
        """
        with torch.no_grad():
            shape = torch.Size((*sample_shape, *self.batch_shape))
            draws = torch.zeros(*shape, self.length, dtype=self.covariance.dtype)
            for s in range(self.segment_count):
                block = torch.as_tensor(np.flatnonzero(self.segment == s))
                factor = torch.linalg.cholesky(
                    self.covariance[..., block, :][..., :, block]
                )
                noise = torch.randn(
                    *shape, block.numel(), 1, dtype=self.covariance.dtype
                )
                draws[..., block] = (factor @ noise)[..., 0]
            return self._student(draws)


# ---------------------------------------------------------------------------
# Simultaneous autoregression
# ---------------------------------------------------------------------------


class SarSeries(_SeriesLaw):
    """A simultaneous autoregression ``(I - rho W) y = e``, ``e ~ N(0, s^2 I)``.

    The precision ``Q = (I - rho W)^T (I - rho W) / s^2`` is sparse; a
    missing sample is integrated out through the identity
    ``log p(y_O) = log p(y_O, y*_M) - log p(y*_M | y_O)`` at the conditional
    mean ``y*_M = -Q_MM^{-1} Q_MO y_O``, where the second term is
    ``(1/2) log det Q_MM - (|M| / 2) log 2 pi``. All of it runs on the sparse
    factorization, so the cost is that of a few sparse Cholesky factors.
    The whole series is one segment.

    Parameters
    ----------
    weights : SparseMatrix
        Spatial weights ``W`` of order ``n``.
    rho : torch.Tensor
        Autoregression parameter ``(...)``.
    scale : torch.Tensor
        Innovation standard deviation ``(...)``.
    observed : torch.Tensor, numpy.ndarray or None
        Observed mask ``(n,)``.
    df : torch.Tensor or None
        Student degrees of freedom ``(...)``.
    validate_args : bool or None
        Check arguments.

    Raises
    ------
    ValueError
        If the weights are not square.
    """

    def __init__(
        self,
        weights: SparseMatrix,
        rho: Tensor,
        scale: Tensor,
        *,
        observed: Tensor | np.ndarray | None = None,
        df: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        n, n_cols = weights.shape
        if n != n_cols:
            raise ValueError(f"SAR weights must be square, not {weights.shape}")
        shapes = [weights.batch_shape, rho.shape, scale.shape]
        if df is not None:
            shapes.append(df.shape)
        batch = torch.broadcast_shapes(*shapes)
        self.weights = weights
        self.rho = rho.expand(batch)
        self.scale = scale.expand(batch)
        super().__init__(
            n,
            batch,
            observed,
            None,
            None if df is None else df.expand(batch),
            validate_args,
        )

    def operator(self) -> SparseMatrix:
        """``I - rho W``.

        Returns
        -------
        SparseMatrix
            The SAR operator.
        """
        return sp.add_diagonal(sp.scale(self.weights, -self.rho), 1.0)

    def precision(self) -> SparseMatrix:
        """``(I - rho W)^T (I - rho W) / s^2``.

        Returns
        -------
        SparseMatrix
            The precision.
        """
        operator = self.operator()
        product = sp.sparse_product(sp.transpose(operator), operator)
        return sp.scale(product, self.scale.square().reciprocal())

    def log_prob(self, value: Tensor) -> Tensor:
        """The exact log density of the observed samples.

        Parameters
        ----------
        value : torch.Tensor
            Series ``(..., n)``.

        Returns
        -------
        torch.Tensor
            ``(...)``.
        """
        precision = self.precision()
        observed = self.observed
        if bool(observed.all()):
            quadratic = sp.quadratic_form(precision, value)
            log_determinant = -sparse_logdet(precision)
        else:
            keep_o = np.flatnonzero(observed)
            keep_m = np.flatnonzero(~observed)
            q_oo = sp.principal_submatrix(precision, tuple(int(i) for i in keep_o))
            q_mm = sp.principal_submatrix(precision, tuple(int(i) for i in keep_m))
            observed_values = torch.zeros_like(value)
            index_o = torch.as_tensor(keep_o, device=value.device)
            index_m = torch.as_tensor(keep_m, device=value.device)
            observed_values[..., index_o] = value[..., index_o]
            coupling = sp.matvec(precision, observed_values)[..., index_m]
            correction = sparse_solve(q_mm, coupling, positive_definite=True)
            quadratic = sp.quadratic_form(q_oo, value[..., index_o]) - (
                coupling * correction
            ).sum(-1)
            log_determinant = sparse_logdet(q_mm) - sparse_logdet(precision)
        return self._finish(log_determinant[..., None], quadratic[..., None])

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draw ``y = (I - rho W)^{-1} e``.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            ``(*sample_shape, *batch, n)``.
        """
        with torch.no_grad():
            shape = torch.Size((*sample_shape, *self.batch_shape))
            noise = torch.randn(*shape, self.length, dtype=self.scale.dtype)
            noise = noise * self.scale[..., None]
            draws = sparse_solve(self.operator(), noise, positive_definite=False)
            return self._student(draws)
