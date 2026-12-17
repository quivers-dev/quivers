"""Gaussian messages: the operations of the Kalman filter and smoother in torch.

A Gaussian message is a mean ``m`` and a covariance ``P`` over a real state
``x``. One position of a linear-Gaussian state-space model

.. math::

    x_t = F_t x_{t-1} + c_t + \\varepsilon_t, \\quad \\varepsilon_t \\sim
    \\mathcal{N}(0, Q_t), \\qquad
    y_t = H_t x_t + d_t + \\eta_t, \\quad \\eta_t \\sim \\mathcal{N}(0, R_t),

maps the filtering message of ``x_{t-1}`` to that of ``x_t`` in two steps.
:func:`predict` pushes it through the transition, ``m = F m + c`` and
``P = F P F^T + Q``. :func:`update` conditions it on ``y_t`` and returns
the position's log evidence ``log N(y_t; H m + d, H P H^T + R)``. The
innovation covariance is factored by Cholesky, and the updated covariance
is formed in Joseph's form, ``(I - K H) P (I - K H)^T + K R K^T``, which
stays symmetric positive semi-definite under rounding.

The square-root forms :func:`predict_factor` and :func:`update_factor`
carry a lower-triangular factor ``S`` with ``P = S S^T`` instead of ``P``,
and form each new factor by a QR decomposition of a stacked array, so the
covariance is never formed and stays positive semi-definite by
construction.

:func:`smooth_step` is one backward step of the Rauch-Tung-Striebel
smoother, and :func:`smooth` runs it over a filtered sequence.

An observation may be tempered by a weight ``w >= 0``, scoring
``w log N(y; H x + d, R)``. As a function of ``x`` this is a Gaussian with
covariance ``R / w`` times a constant, so the update is exact: the message
is conditioned on ``y`` under ``R / w``, and the evidence gains

.. math::

    \\kappa(w) = \\tfrac{1}{2} \\log \\lvert 2 \\pi R / w \\rvert
    - \\tfrac{w}{2} \\log \\lvert 2 \\pi R \\rvert.

A weight of zero leaves the message unchanged and adds nothing, which is
how a missing observation is scored.

Every function is batched over the leading axes of its operands, and
gradients flow to every operand. A covariance that is not positive
definite where a factorization needs it raises
[`SingularSystem`][quivers.qiec.tensor_kernels.SingularSystem].
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import Literal

import torch

from quivers._positions import demand, evaluating
from quivers._traced import opaque_call
from quivers.qiec.tensor_kernels import SingularSystem

type SpreadForm = Literal["covariance", "precision", "scale_tril", "scale"]
"""How a spread parameter determines a covariance."""

_LOG_TWO_PI = math.log(2.0 * math.pi)


def _cholesky(matrix: torch.Tensor, operation: str, what: str) -> torch.Tensor:
    """The lower Cholesky factor of each matrix, refusing an indefinite one.

    Parameters
    ----------
    matrix : torch.Tensor
        Symmetric matrices, ``(..., n, n)``.
    operation : str
        The operation that needs the factor, for the diagnostic.
    what : str
        The matrix, as the diagnostic names it.

    Returns
    -------
    torch.Tensor
        The factors.

    Raises
    ------
    SingularSystem
        If a matrix is not positive definite.
    """
    detail = f"{what} is not positive definite"
    if evaluating():
        # At many positions the refusal is recorded per position.
        factor, info = torch.linalg.cholesky_ex(matrix)
        demand(info == 0, lambda: SingularSystem(operation, detail))
        return factor
    try:
        factor, _ = torch.linalg.cholesky_ex(matrix, check_errors=True)
    except torch.linalg.LinAlgError as error:
        raise SingularSystem(operation, detail) from error
    return factor


def covariance_of(form: SpreadForm, value: torch.Tensor, width: int) -> torch.Tensor:
    """The covariance matrix a spread parameter's value gives.

    Parameters
    ----------
    form : SpreadForm
        How the value determines the covariance.
    value : torch.Tensor
        The value: a matrix ``(..., width, width)`` for the matrix forms,
        or a standard deviation per coordinate ``(..., width)`` or one
        shared by every coordinate ``(...,)`` for ``"scale"``.
    width : int
        The dimension of the vector the covariance is over.

    Returns
    -------
    torch.Tensor
        The covariance, ``(..., width, width)``.

    Raises
    ------
    ValueError
        If a matrix value is not square of the width.
    SingularSystem
        If a precision is not positive definite.
    """
    if form == "scale":
        if value.dim() == 0 or int(value.shape[-1]) != width:
            value = value.unsqueeze(-1).expand(*value.shape, width)
        return torch.diag_embed(value * value)
    if value.dim() < 2 or tuple(value.shape[-2:]) != (width, width):
        raise ValueError(
            f"a {form} of a {width}-dimensional Gaussian is a {width} x {width} "
            f"matrix, not a value of shape {tuple(value.shape)}"
        )
    if form == "covariance":
        return value
    if form == "scale_tril":
        lower = torch.tril(value)
        return lower @ lower.transpose(-1, -2)
    factor = _cholesky(value, "covariance_of", "a precision matrix")
    identity = torch.eye(width, dtype=value.dtype, device=value.device).expand_as(value)
    return torch.cholesky_solve(identity, factor)


@functools.cache
def _identity(width: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """The identity matrix of a width, made once per dtype and device.

    Parameters
    ----------
    width : int
        The number of rows.
    dtype : torch.dtype
        Its dtype.
    device : torch.device
        Its device.

    Returns
    -------
    torch.Tensor
        ``I``, ``(width, width)``; never written to.
    """
    return torch.eye(width, dtype=dtype, device=device)


def _symmetric(matrix: torch.Tensor) -> torch.Tensor:
    """The symmetric part of each matrix.

    Parameters
    ----------
    matrix : torch.Tensor
        ``(..., n, n)``.

    Returns
    -------
    torch.Tensor
        ``(M + M^T) / 2``.
    """
    return 0.5 * (matrix + matrix.transpose(-1, -2))


def _apply(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Each matrix times each vector.

    Parameters
    ----------
    matrix : torch.Tensor
        ``(..., m, n)``.
    vector : torch.Tensor
        ``(..., n)``.

    Returns
    -------
    torch.Tensor
        ``(..., m)``.
    """
    if matrix.dim() == 2 and vector.dim() == 1:
        return matrix @ vector
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def predict(
    mean: torch.Tensor,
    covariance: torch.Tensor,
    transition: torch.Tensor,
    offset: torch.Tensor,
    noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Push a Gaussian message through an affine-Gaussian transition.

    Parameters
    ----------
    mean : torch.Tensor
        The message's mean, ``(..., d)``.
    covariance : torch.Tensor
        The message's covariance, ``(..., d, d)``.
    transition : torch.Tensor
        The transition matrix ``F``, ``(..., e, d)``.
    offset : torch.Tensor
        The transition's offset ``c``, ``(..., e)``.
    noise : torch.Tensor
        The transition noise's covariance ``Q``, ``(..., e, e)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The predicted mean ``F m + c`` and covariance ``F P F^T + Q``. The
        covariance is symmetric up to rounding: the update that reads it
        factors one triangle and symmetrizes its own result.
    """
    predicted = _apply(transition, mean) + offset
    spread = transition @ covariance @ transition.transpose(-1, -2) + noise
    return predicted, spread


def _tempering(
    noise_factor: torch.Tensor, weight: torch.Tensor, width: int
) -> torch.Tensor:
    """The evidence term ``kappa(w)`` of a tempered observation.

    Parameters
    ----------
    noise_factor : torch.Tensor
        A Cholesky factor of the untempered noise covariance ``R``.
    weight : torch.Tensor
        The positive weight (a zero weight is replaced by one beforehand).
    width : int
        The observation's dimension.

    Returns
    -------
    torch.Tensor
        ``(1/2) log|2 pi R / w| - (w / 2) log|2 pi R|``.
    """
    log_determinant = 2.0 * torch.log(
        torch.diagonal(noise_factor, dim1=-2, dim2=-1)
    ).sum(-1)
    full = log_determinant + width * _LOG_TWO_PI
    return 0.5 * (full - width * torch.log(weight)) - 0.5 * weight * full


def _evidence(factor: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """``log N(residual; 0, L L^T)`` from the Cholesky factor ``L``.

    Parameters
    ----------
    factor : torch.Tensor
        ``(..., k, k)``, lower triangular with a positive diagonal.
    residual : torch.Tensor
        ``(..., k)``.

    Returns
    -------
    torch.Tensor
        The log density, ``(...)``.
    """
    whitened = torch.linalg.solve_triangular(
        factor, residual.unsqueeze(-1), upper=False
    )
    log_determinant = 2.0 * torch.log(torch.diagonal(factor, dim1=-2, dim2=-1)).sum(-1)
    width = int(residual.shape[-1])
    return -0.5 * (
        (whitened * whitened).sum((-2, -1)) + log_determinant + width * _LOG_TWO_PI
    )


def _innovation(
    loaded: torch.Tensor, transposed: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    """Form an innovation covariance using the fresh product as scratch.

    Parameters
    ----------
    loaded, transposed : torch.Tensor
        The product ``H P`` and the transpose of ``H``, respectively.
    noise : torch.Tensor
        The observation covariance.

    Returns
    -------
    torch.Tensor
        ``(H P) H^T + R``, with the product rounded before the addition.
    """
    product = loaded @ transposed
    if (
        not torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled()
        and torch.autograd.forward_ad._current_level < 0
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._len_torch_dispatch_stack()
        and not torch._C._is_torch_function_mode_enabled()
        and not evaluating()
        and type(product) is type(noise) is torch.Tensor
        and product.layout == noise.layout == torch.strided
        and product.dtype == noise.dtype
        and product.shape == noise.shape
    ):
        return product.add_(noise)
    return product + noise


def update(
    mean: torch.Tensor,
    covariance: torch.Tensor,
    observation: torch.Tensor,
    loading: torch.Tensor,
    offset: torch.Tensor,
    noise: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Condition a Gaussian message on a linear-Gaussian observation.

    Parameters
    ----------
    mean : torch.Tensor
        The predicted mean, ``(..., d)``.
    covariance : torch.Tensor
        The predicted covariance, ``(..., d, d)``.
    observation : torch.Tensor
        The observed value ``y``, ``(..., k)``.
    loading : torch.Tensor
        The observation matrix ``H``, ``(..., k, d)``.
    offset : torch.Tensor
        The observation's offset ``d``, ``(..., k)``.
    noise : torch.Tensor
        The observation noise's covariance ``R``, ``(..., k, k)``.
    weight : torch.Tensor or None
        The observation's nonnegative weight, ``(...)``; ``None`` for one.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        The updated mean and covariance (Joseph's form), and the log
        evidence of the observation given the earlier ones, ``(...)``.

    Raises
    ------
    SingularSystem
        If an innovation covariance, or a tempered observation's noise
        covariance, is not positive definite.
    """
    width = int(observation.shape[-1])
    missing = None if weight is None else weight == 0
    safe = (
        None
        if weight is None or missing is None
        else torch.where(missing, torch.ones_like(weight), weight)
    )
    scaled = noise if safe is None else noise / safe[..., None, None]
    loaded = loading @ covariance
    # The factorization reads one triangle, so the innovation is not
    # symmetrized.
    transposed = loading.transpose(-1, -2)
    if (
        not torch.is_grad_enabled()
        and type(loaded) is type(transposed) is type(scaled) is torch.Tensor
        and loaded.ndim == transposed.ndim == scaled.ndim == 2
        and loaded.device.type == transposed.device.type == scaled.device.type == "cpu"
        and loaded.dtype in (torch.float32, torch.float64)
        and loaded.layout == transposed.layout == torch.strided
    ):
        # Record the two operations together so replay retains only their sum.
        innovation = opaque_call(_innovation, loaded, transposed, scaled)
    else:
        innovation = loaded @ transposed + scaled
    unit = _identity(width, innovation.dtype, innovation.device)
    if missing is not None:
        # A missing observation is not conditioned on, so its innovation,
        # which may be singular, is never factored.
        innovation = torch.where(missing[..., None, None], unit, innovation)
    factor = _cholesky(
        innovation, "kalman_update", "the innovation covariance H P H^T + R"
    )
    residual = observation - _apply(loading, mean) - offset
    evidence = _evidence(factor, residual)
    # K^T = S^{-1} H P, so the gain is K = P H^T S^{-1}.
    gain = torch.cholesky_solve(loaded, factor).transpose(-1, -2)
    updated_mean = mean + _apply(gain, residual)
    complement = (
        _identity(int(mean.shape[-1]), covariance.dtype, covariance.device)
        - gain @ loading
    )
    updated = _symmetric(
        complement @ covariance @ complement.transpose(-1, -2)
        + gain @ scaled @ gain.transpose(-1, -2)
    )
    if safe is None or missing is None:
        return updated_mean, updated, evidence
    # kappa(1) = 0, so only a weight other than zero and one reads log|R|,
    # and an exact observation (a singular R) at weight one is admitted.
    tempered = ~missing & (weight != 1)
    noise_factor = _cholesky(
        torch.where(tempered[..., None, None], noise, unit),
        "kalman_update",
        "the observation noise covariance R",
    )
    evidence = torch.where(
        tempered,
        evidence + _tempering(noise_factor, safe, width),
        torch.where(missing, torch.zeros_like(evidence), evidence),
    )
    keep = missing[..., None]
    return (
        torch.where(keep, mean, updated_mean),
        torch.where(keep[..., None], covariance, updated),
        evidence,
    )


def _lower_from_qr(array: torch.Tensor) -> torch.Tensor:
    """A lower-triangular ``L`` with ``L L^T = A A^T`` and a nonnegative diagonal.

    Parameters
    ----------
    array : torch.Tensor
        ``(..., n, m)`` with ``m >= n``.

    Returns
    -------
    torch.Tensor
        ``(..., n, n)``: the transpose of the triangular factor of the QR
        decomposition of ``A^T``, its columns signed so the diagonal is
        nonnegative.
    """
    _, upper = torch.linalg.qr(array.transpose(-1, -2), mode="reduced")
    lower = upper.transpose(-1, -2)
    signs = torch.sign(torch.diagonal(lower, dim1=-2, dim2=-1))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return lower * signs.unsqueeze(-2)


def predict_factor(
    mean: torch.Tensor,
    factor: torch.Tensor,
    transition: torch.Tensor,
    offset: torch.Tensor,
    noise_factor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Square-root prediction: the factor of ``F S S^T F^T + L_Q L_Q^T``.

    Parameters
    ----------
    mean : torch.Tensor
        The message's mean, ``(..., d)``.
    factor : torch.Tensor
        A factor ``S`` of the message's covariance, ``(..., d, d)``.
    transition : torch.Tensor
        ``F``, ``(..., e, d)``.
    offset : torch.Tensor
        ``c``, ``(..., e)``.
    noise_factor : torch.Tensor
        A factor ``L_Q`` of the transition noise's covariance,
        ``(..., e, e)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The predicted mean and a lower-triangular factor of the predicted
        covariance, from the QR decomposition of ``[F S, L_Q]^T``.
    """
    propagated = transition @ factor
    batch = torch.broadcast_shapes(propagated.shape[:-2], noise_factor.shape[:-2])
    stacked = torch.cat(
        (
            propagated.expand(*batch, *propagated.shape[-2:]),
            noise_factor.expand(*batch, *noise_factor.shape[-2:]),
        ),
        dim=-1,
    )
    return _apply(transition, mean) + offset, _lower_from_qr(stacked)


def update_factor(
    mean: torch.Tensor,
    factor: torch.Tensor,
    observation: torch.Tensor,
    loading: torch.Tensor,
    offset: torch.Tensor,
    noise_factor: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Square-root update by the array algorithm.

    The pre-array ``[[L_R, H S], [0, S]]`` is rotated to lower-triangular
    form ``[[L_V, 0], [G, S']]`` by the QR decomposition of its transpose.
    Then ``L_V`` is a factor of the innovation covariance, the gain is
    ``G L_V^{-1}``, and ``S'`` is a factor of the updated covariance.

    Parameters
    ----------
    mean : torch.Tensor
        The predicted mean, ``(..., d)``.
    factor : torch.Tensor
        A factor ``S`` of the predicted covariance, ``(..., d, d)``.
    observation : torch.Tensor
        ``y``, ``(..., k)``.
    loading : torch.Tensor
        ``H``, ``(..., k, d)``.
    offset : torch.Tensor
        ``d``, ``(..., k)``.
    noise_factor : torch.Tensor
        A factor ``L_R`` of the observation noise's covariance,
        ``(..., k, k)``.
    weight : torch.Tensor or None
        The observation's nonnegative weight, ``(...)``; ``None`` for one.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        The updated mean, a lower-triangular factor of the updated
        covariance, and the log evidence.

    Raises
    ------
    SingularSystem
        If the innovation covariance is singular.
    """
    width = int(observation.shape[-1])
    states = int(mean.shape[-1])
    missing = None if weight is None else weight == 0
    safe = (
        None
        if weight is None or missing is None
        else torch.where(missing, torch.ones_like(weight), weight)
    )
    scaled = (
        noise_factor
        if safe is None
        else noise_factor / torch.sqrt(safe)[..., None, None]
    )
    loaded = loading @ factor
    batch = torch.broadcast_shapes(
        scaled.shape[:-2], loaded.shape[:-2], factor.shape[:-2]
    )
    top = torch.cat(
        (
            scaled.expand(*batch, width, width),
            loaded.expand(*batch, width, states),
        ),
        dim=-1,
    )
    bottom = torch.cat(
        (
            torch.zeros(
                *batch, states, width, dtype=factor.dtype, device=factor.device
            ),
            factor.expand(*batch, states, states),
        ),
        dim=-1,
    )
    lower = _lower_from_qr(torch.cat((top, bottom), dim=-2))
    innovation = lower[..., :width, :width]
    if bool((torch.diagonal(innovation, dim1=-2, dim2=-1) == 0).any()):
        raise SingularSystem(
            "kalman_update_factor", "the innovation covariance H P H^T + R is singular"
        )
    cross = lower[..., width:, :width]
    updated_factor = lower[..., width:, width:]
    residual = observation - _apply(loading, mean) - offset
    evidence = _evidence(innovation, residual)
    whitened = torch.linalg.solve_triangular(
        innovation, residual.unsqueeze(-1), upper=False
    ).squeeze(-1)
    updated_mean = mean + _apply(cross, whitened)
    if safe is None or missing is None:
        return updated_mean, updated_factor, evidence
    evidence = torch.where(
        missing,
        torch.zeros_like(evidence),
        evidence + _tempering(noise_factor, safe, width),
    )
    keep = missing[..., None]
    return (
        torch.where(keep, mean, updated_mean),
        torch.where(keep[..., None], factor.expand_as(updated_factor), updated_factor),
        evidence,
    )


def smooth_step(
    filtered_mean: torch.Tensor,
    filtered_covariance: torch.Tensor,
    predicted_mean: torch.Tensor,
    predicted_covariance: torch.Tensor,
    transition: torch.Tensor,
    smoothed_mean: torch.Tensor,
    smoothed_covariance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One backward step of the Rauch-Tung-Striebel smoother.

    With ``P_{t|t}`` and ``m_{t|t}`` the filtered message at ``t``,
    ``P_{t+1|t}`` and ``m_{t+1|t}`` the message predicted for ``t + 1``
    through ``F_{t+1}``, and ``m_{t+1|T}``, ``P_{t+1|T}`` the smoothed
    message at ``t + 1``:

    .. math::

        G_t = P_{t|t} F_{t+1}^T P_{t+1|t}^{-1}, \\quad
        m_{t|T} = m_{t|t} + G_t (m_{t+1|T} - m_{t+1|t}), \\quad
        P_{t|T} = P_{t|t} + G_t (P_{t+1|T} - P_{t+1|t}) G_t^T.

    Parameters
    ----------
    filtered_mean : torch.Tensor
        ``m_{t|t}``, ``(..., d)``.
    filtered_covariance : torch.Tensor
        ``P_{t|t}``, ``(..., d, d)``.
    predicted_mean : torch.Tensor
        ``m_{t+1|t}``, ``(..., e)``.
    predicted_covariance : torch.Tensor
        ``P_{t+1|t}``, ``(..., e, e)``.
    transition : torch.Tensor
        ``F_{t+1}``, ``(..., e, d)``.
    smoothed_mean : torch.Tensor
        ``m_{t+1|T}``, ``(..., e)``.
    smoothed_covariance : torch.Tensor
        ``P_{t+1|T}``, ``(..., e, e)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``m_{t|T}`` and ``P_{t|T}``.

    Raises
    ------
    SingularSystem
        If the predicted covariance is not positive definite.
    """
    factor = _cholesky(
        predicted_covariance, "rts_step", "the predicted covariance P_{t+1|t}"
    )
    cross = transition @ filtered_covariance
    gain = torch.cholesky_solve(cross, factor).transpose(-1, -2)
    mean = filtered_mean + _apply(gain, smoothed_mean - predicted_mean)
    covariance = filtered_covariance + gain @ (
        smoothed_covariance - predicted_covariance
    ) @ gain.transpose(-1, -2)
    return mean, _symmetric(covariance)


def smooth(
    filtered_means: torch.Tensor,
    filtered_covariances: torch.Tensor,
    predicted_means: torch.Tensor,
    predicted_covariances: torch.Tensor,
    transitions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The Rauch-Tung-Striebel smoother over a filtered sequence.

    Position ``t`` of the inputs is the filter at position ``t``: its
    filtered message, and the message predicted for ``t`` from ``t - 1``
    through ``transitions[t]``. Each earlier position is smoothed by
    :func:`smooth_step`.

    Parameters
    ----------
    filtered_means : torch.Tensor
        ``(..., T, d)``.
    filtered_covariances : torch.Tensor
        ``(..., T, d, d)``.
    predicted_means : torch.Tensor
        ``(..., T, d)``.
    predicted_covariances : torch.Tensor
        ``(..., T, d, d)``.
    transitions : torch.Tensor
        ``(..., T, d, d)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The smoothed means ``(..., T, d)`` and covariances
        ``(..., T, d, d)``.

    Raises
    ------
    SingularSystem
        If a predicted covariance is not positive definite.
    """
    length = int(filtered_means.shape[-2])
    means = [filtered_means[..., length - 1, :]]
    covariances = [filtered_covariances[..., length - 1, :, :]]
    for position in range(length - 2, -1, -1):
        mean, covariance = smooth_step(
            filtered_means[..., position, :],
            filtered_covariances[..., position, :, :],
            predicted_means[..., position + 1, :],
            predicted_covariances[..., position + 1, :, :],
            transitions[..., position + 1, :, :],
            means[-1],
            covariances[-1],
        )
        means.append(mean)
        covariances.append(covariance)
    means.reverse()
    covariances.reverse()
    return torch.stack(means, dim=-2), torch.stack(covariances, dim=-3)


def filter_fixed(
    mean: torch.Tensor,
    covariance: torch.Tensor,
    transition: torch.Tensor,
    offset: torch.Tensor,
    noise: torch.Tensor,
    observations: Sequence[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ],
    positions: Sequence[int],
) -> torch.Tensor:
    """The log likelihood of a filter whose coefficients read no position.

    The same recursion as [`predict`][quivers.continuous.kalman.predict]
    then [`update`][quivers.continuous.kalman.update] at every position, with
    every observation scored at weight one, written as one loop whose
    transposes and identities are formed once rather than at every step.
    With homogeneous dense CPU operands, the linear operations fuse their
    matrix products and additions.

    Parameters
    ----------
    mean : torch.Tensor
        The message before the first position, ``(d,)``.
    covariance : torch.Tensor
        Its covariance, ``(d, d)``.
    transition, offset, noise : torch.Tensor
        ``F``, ``c``, and ``Q``.
    observations : Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
        For each observation of a position, in order: its values at every
        position ``(T, k)``, ``H``, ``d``, and ``R``.
    positions : Sequence[int]
        The positions, in the order the filter visits them.

    Returns
    -------
    torch.Tensor
        ``log p(y_0, ..., y_{T-1})``, ``()``.

    Raises
    ------
    SingularSystem
        If an innovation covariance is not positive definite.
    """
    width = int(mean.shape[-1])
    identity = _identity(width, covariance.dtype, covariance.device)
    transposed = transition.transpose(-1, -2)
    terms = [
        (
            values,
            loading,
            loading.transpose(-1, -2),
            level,
            spread,
            0.5 * int(loading.shape[-2]) * _LOG_TWO_PI,
        )
        for values, loading, level, spread in observations
    ]
    operands = (
        mean,
        covariance,
        transition,
        offset,
        noise,
        *(
            value
            for values, loading, _, level, spread, _ in terms
            for value in (values, loading, level, spread)
        ),
    )
    fused = (
        mean.device.type == "cpu"
        and mean.dtype in (torch.float32, torch.float64)
        and not torch.is_autocast_enabled("cpu")
        and mean.ndim == offset.ndim == 1
        and covariance.ndim == transition.ndim == noise.ndim == 2
        and all(
            values.ndim == loading.ndim == spread.ndim == 2 and level.ndim == 1
            for values, loading, _, level, spread, _ in terms
        )
        and all(
            value.device == mean.device
            and value.dtype == mean.dtype
            and value.layout == torch.strided
            for value in operands
        )
    )

    def accumulate(mean: torch.Tensor, covariance: torch.Tensor) -> torch.Tensor:
        """Score the fixed observations from the initial message."""
        total = torch.zeros((), dtype=mean.dtype, device=mean.device)
        for position in positions:
            if fused:
                mean = torch.addmv(offset, transition, mean)
                covariance = torch.addmm(noise, transition @ covariance, transposed)
            else:
                mean = transition @ mean + offset
                covariance = transition @ covariance @ transposed + noise
            for values, loading, loading_t, level, spread, constant in terms:
                loaded = loading @ covariance
                innovation = (
                    torch.addmm(spread, loaded, loading_t)
                    if fused
                    else loaded @ loading_t + spread
                )
                factor = _cholesky(
                    innovation,
                    "kalman_update",
                    "the innovation covariance H P H^T + R",
                )
                reading = values[position]
                residual = (
                    torch.addmv(reading, loading, mean, alpha=-1) - level
                    if fused
                    else reading - loading @ mean - level
                )
                whitened = torch.linalg.solve_triangular(
                    factor, residual.unsqueeze(-1), upper=False
                )
                total = (
                    total
                    - 0.5 * (whitened * whitened).sum()
                    - torch.log(torch.diagonal(factor)).sum()
                    - constant
                )
                gain = torch.cholesky_solve(loaded, factor).transpose(-1, -2)
                if fused:
                    mean = torch.addmv(mean, gain, residual)
                    complement = torch.addmm(identity, gain, loading, alpha=-1)
                    covariance = torch.addmm(
                        gain @ spread @ gain.transpose(-1, -2),
                        complement @ covariance,
                        complement.transpose(-1, -2),
                    )
                else:
                    mean = mean + gain @ residual
                    complement = identity - gain @ loading
                    covariance = complement @ covariance @ complement.transpose(
                        -1, -2
                    ) + gain @ spread @ gain.transpose(-1, -2)
                covariance = 0.5 * (covariance + covariance.transpose(-1, -2))
        return total

    if (
        fused
        and not torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled()
        and torch.autograd.forward_ad._current_level < 0
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._len_torch_dispatch_stack()
        and not torch._C._is_torch_function_mode_enabled()
        and not evaluating()
        and isinstance(positions, range)
        and all(type(value) is torch.Tensor for value in operands)
    ):
        # Only the scalar likelihood escapes the recursion. Its temporary
        # messages need neither version counters nor autograd views.
        with torch.inference_mode():
            result = accumulate(mean, covariance)
        return result.clone()
    return accumulate(mean, covariance)


__all__ = [
    "SpreadForm",
    "covariance_of",
    "filter_fixed",
    "predict",
    "predict_factor",
    "smooth",
    "smooth_step",
    "update",
    "update_factor",
]
