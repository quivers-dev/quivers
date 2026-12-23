"""Batched, differentiable signal processing along one tensor axis.

These are the tensor kernels behind the QVR spectral builtins: the discrete
Fourier transforms, convolution and correlation, linear time-invariant
filtering (finite and infinite impulse response, causal and zero phase),
polyphase rational resampling, the analytic signal, and the classical
data windows. Each acts along one axis of a tensor of any rank, broadcasts
over the others, keeps the autograd graph of every tensor argument
(complex arguments by torch's Wirtinger convention), and runs as a fixed
number of batched torch operations: no Python work is done per sample.

Conventions follow NumPy and SciPy, so that a result can be compared
entry for entry with ``numpy.fft``, ``scipy.signal.convolve``,
``scipy.signal.lfilter``, ``scipy.signal.filtfilt``,
``scipy.signal.resample_poly`` and ``scipy.signal.hilbert``.

Infinite impulse response filtering
-----------------------------------
Torch has no recursive-filter kernel, so `lfilter` runs SciPy's compiled
transposed direct form II recursion (``scipy.signal.lfilter``) inside a
``torch.autograd.Function``. Writing the recursion as the lower-triangular
Toeplitz system :math:`T_a y = T_b x + w`, with :math:`w` the initial
state placed at the first samples, its adjoint is the same recursion run
backward in time on conjugated coefficients,

.. math::

    \\lambda = T_a^{-\\mathsf H} \\bar y, \\qquad
    \\bar x = T_b^{\\mathsf H} \\lambda, \\qquad
    \\bar b_j = \\sum_t \\overline{x_{t-j}} \\lambda_t, \\qquad
    \\bar a_j = -\\sum_t \\overline{y_{t-j}} \\lambda_t, \\qquad
    \\bar w = \\lambda,

so the backward pass is two more calls of the same kernel and two
correlations, and is itself differentiable. Every tensor moves to the CPU
for the recursion and back to its device after it.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Literal, cast

import torch
from torch._C._functorch import is_functorch_wrapped_tensor

from quivers._lazy import lazy_module
from quivers._positions import demand, evaluating, lift
from quivers._traced import opaque_call
from quivers.core.exact import RationalTensor

if TYPE_CHECKING:
    import numpy as np
    import scipy.signal as scipy_signal
    import scipy.signal.windows as scipy_windows

    from quivers.special import _native_library
else:
    _native_library = lazy_module("quivers.special._native_library")
    np = lazy_module("numpy")
    scipy_signal = lazy_module("scipy.signal")
    scipy_windows = lazy_module("scipy.signal.windows")

type Norm = Literal["backward", "ortho", "forward"]
"""Which direction of a transform pair carries the factor ``1/n``."""

type ConvolutionMode = Literal["full", "same", "valid"]
"""Which part of the full linear convolution is kept, as in SciPy."""

type ConvolutionMethod = Literal["auto", "direct", "fft"]
"""How a convolution is computed; the results agree to rounding."""

type PadType = Literal["odd", "even", "constant", "none"]
"""How `filtfilt` extends a signal past its ends before filtering."""

type WindowName = Literal["hann", "hamming", "blackman", "bartlett", "boxcar"]
"""The cosine-sum and triangular windows `window` computes."""

DIRECT_CONVOLUTION_LIMIT = 48
"""The largest shorter operand length for automatic direct convolution.

Direct convolution costs ``O(T K)`` and FFT convolution costs
``O((T + K) log(T + K))``. The fixed threshold makes the selected method
and its rounding depend on the operand shapes.
"""

#: One ``conv1d`` computes a small direct convolution of real rows when its
#: column buffer of ``B * K * (T + K - 1)`` entries is within this limit.
#: Larger CPU float64 windows use bounded conv1d tiles, and other direct
#: convolutions accumulate shifted products.
UNFOLDED_CONVOLUTION_LIMIT = 1 << 20


_TILED_CONVOLUTION_LIMIT = 1 << 25
"""The most column entries a CPU float64 direct convolution tile allocates."""


class SignalError(ValueError):
    """A signal operation was given arguments outside its domain."""


def _axis(value: torch.Tensor, axis: int) -> int:
    """Normalize an axis to a nonnegative position.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.
    axis : int
        A position, negative counting from the end.

    Returns
    -------
    int
        The nonnegative position.

    Raises
    ------
    SignalError
        If the tensor has no such axis.
    """
    rank = value.dim()
    if not -rank <= axis < rank:
        raise SignalError(f"axis {axis} is outside a tensor of rank {rank}")
    return axis % rank


def _dtype_of(*values: torch.Tensor) -> torch.dtype:
    """The floating or complex dtype a computation over operands takes.

    Parameters
    ----------
    *values : torch.Tensor
        The operands.

    Returns
    -------
    torch.dtype
        Their promoted dtype, the default floating dtype for integers.
    """
    dtype = values[0].dtype
    for value in values[1:]:
        dtype = torch.promote_types(dtype, value.dtype)
    if not (dtype.is_floating_point or dtype.is_complex):
        dtype = torch.get_default_dtype()
    return dtype


# ---------------------------------------------------------------------------
# discrete Fourier transforms
# ---------------------------------------------------------------------------


def _length(n: int | None) -> int | None:
    """Validate a requested transform length.

    Parameters
    ----------
    n : int or None
        The length, or ``None`` for the axis extent.

    Returns
    -------
    int or None
        The length.

    Raises
    ------
    SignalError
        If the length is not positive.
    """
    if n is not None and n < 1:
        raise SignalError(f"a transform length must be positive, not {n}")
    return n


def dft(
    value: torch.Tensor, axis: int = -1, n: int | None = None, norm: Norm = "backward"
) -> torch.Tensor:
    """The discrete Fourier transform along one axis.

    .. math::

        X_k = c \\sum_{t=0}^{n-1} x_t \\, e^{-2 \\pi i k t / n}

    with :math:`c = 1` (``backward``), :math:`1/\\sqrt n` (``ortho``) or
    :math:`1/n` (``forward``).

    Parameters
    ----------
    value : torch.Tensor
        Real or complex samples.
    axis : int
        The axis transformed.
    n : int or None
        The transform length: the axis is truncated or zero-padded to it.
    norm : Norm
        The normalization.

    Returns
    -------
    torch.Tensor
        Complex coefficients, ``n`` of them along the axis.
    """
    return torch.fft.fft(value, n=_length(n), dim=_axis(value, axis), norm=norm)


def idft(
    value: torch.Tensor, axis: int = -1, n: int | None = None, norm: Norm = "backward"
) -> torch.Tensor:
    """The inverse discrete Fourier transform along one axis.

    Parameters
    ----------
    value : torch.Tensor
        Complex (or real) coefficients.
    axis : int
        The axis transformed.
    n : int or None
        The output length.
    norm : Norm
        The normalization, the same word as the forward transform's so the
        pair is an inverse.

    Returns
    -------
    torch.Tensor
        Complex samples.
    """
    return torch.fft.ifft(value, n=_length(n), dim=_axis(value, axis), norm=norm)


# An RFFT adjoint pads its upstream derivative to a full complex
# spectrum and takes a complex inverse FFT. Keep each of those two
# temporaries below 128 MiB on wasm32 whenever a batch is splittable.
_RFFT_SCRATCH = 128 << 20 if sys.platform == "emscripten" else None


class _BatchedRFFT(torch.autograd.Function):
    """Keep one real adjoint, releasing each complex FFT workspace promptly.

    Simply concatenating independent RFFTs leaves every inverse transform
    live until SplitBackward joins the real views of those complex tensors.
    The adjoint of selecting the half spectrum zero-fills the omitted bins.
    Thus PyTorch's complex inverse with the reciprocal normalization gives
    the input derivative after projection onto the real component.
    """

    @staticmethod
    def forward(ctx, value, dim, width, norm, limit, band):  # type: ignore[override]
        ctx.settings = (dim, value.size(dim), width, norm, limit, band)
        if band is None:
            return torch.fft.rfft(value, n=width, dim=dim, norm=norm)
        # A contiguous final-axis band can discard the other frequencies
        # before transforming the next group of rows. Never keep an FFT
        # alive through a view of the selected bins.
        start, length = band
        rows = value.flatten(0, -2)
        count = max(1, limit // (width * 2 * value.element_size()))
        bands = []
        for part in rows.split(count):
            spectrum = torch.fft.rfft(part, n=width, dim=-1, norm=norm)
            bands.append(spectrum.narrow(-1, start, length).clone())
            del spectrum
        return torch.cat(bands).view(*value.shape[:-1], length)

    @staticmethod
    def backward(ctx, gradient):  # type: ignore[override]
        dim, samples, width, norm, limit, band = ctx.settings
        inverse = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
        shape = list(gradient.shape)
        shape[dim] = samples
        result = gradient.real.new_empty(shape)

        def write(part: torch.Tensor, dest: torch.Tensor) -> None:
            rows = part.numel() // part.size(dim)
            size = rows * width * part.element_size()
            if size > limit and rows > 1:
                batch = max((d for d in range(part.ndim) if d != dim), key=part.size)
                count = max(1, limit * part.size(batch) // size)
                # Use a new single view for each write. PyTorch forbids
                # in-place updates to sibling split views under create_graph.
                for i, tile in enumerate(part.split(count, batch)):
                    write(tile, dest.narrow(batch, i * count, tile.size(batch)))
                return
            # The adjoint of a band selection inserts zeros on both sides.
            # ifft already pads on the right to its requested length.
            if band is not None and band[0]:
                part = torch.nn.functional.pad(part, (band[0], 0))
            projected = torch.fft.ifft(part, n=width, dim=dim, norm=inverse).real
            length = min(width, samples)
            dest.narrow(dim, 0, length).copy_(projected.narrow(dim, 0, length))

        if samples > width:
            result.narrow(dim, width, samples - width).zero_()
        write(gradient, result)
        return result, None, None, None, None, None


def _rdft_band(
    value: torch.Tensor, width: int, norm: Norm, start: int, length: int
) -> torch.Tensor | None:
    """Fuse a checked slice of a large final-axis transform if it saves space."""
    limit = _RFFT_SCRATCH
    if (
        limit is None
        or type(value) is not torch.Tensor
        or value.ndim < 2
        or value.dtype not in (torch.float32, torch.float64)
        or not value.is_contiguous()
        or value.numel() == 0
        or is_functorch_wrapped_tensor(value)
        or torch.autograd.forward_ad._current_level >= 0
        or length * 2 > width // 2 + 1
    ):
        return None
    rows = value.numel() // value.size(-1)
    if rows <= 1 or rows * width * 2 * value.element_size() <= limit:
        return None
    return cast(
        "torch.Tensor",
        opaque_call(
            _BatchedRFFT.apply,
            value,
            value.ndim - 1,
            width,
            norm,
            limit,
            (start, length),
        ),
    )


def rdft(
    value: torch.Tensor, axis: int = -1, n: int | None = None, norm: Norm = "backward"
) -> torch.Tensor:
    """The discrete Fourier transform of real samples, nonnegative frequencies.

    Parameters
    ----------
    value : torch.Tensor
        Real samples.
    axis : int
        The axis transformed.
    n : int or None
        The transform length.
    norm : Norm
        The normalization.

    Returns
    -------
    torch.Tensor
        The ``n // 2 + 1`` complex coefficients of frequencies ``0`` to
        ``floor(n / 2)``.

    Raises
    ------
    SignalError
        If the samples are complex.
    """
    if value.is_complex():
        raise SignalError("rdft takes real samples; use dft for complex ones")
    length = _length(n)
    dim = _axis(value, axis)
    if (
        _RFFT_SCRATCH is not None
        and value.ndim > 1
        and value.requires_grad
        and torch.is_grad_enabled()
        and value.numel()
    ):
        width = length or value.size(dim)
        rows = value.numel() // value.size(dim)
        scratch = rows * width * 2 * value.element_size()
        if (
            scratch > _RFFT_SCRATCH
            and rows > 1
            and type(value) is torch.Tensor
            and value.dtype in (torch.float32, torch.float64)
            and not is_functorch_wrapped_tensor(value)
            and torch.autograd.forward_ad._current_level < 0
        ):
            return cast(
                "torch.Tensor",
                opaque_call(
                    _BatchedRFFT.apply, value, dim, width, norm, _RFFT_SCRATCH, None
                ),
            )
    return torch.fft.rfft(value, n=length, dim=dim, norm=norm)


def irdft(
    value: torch.Tensor, n: int, axis: int = -1, norm: Norm = "backward"
) -> torch.Tensor:
    """The real samples whose `rdft` is the given half spectrum.

    Parameters
    ----------
    value : torch.Tensor
        ``n // 2 + 1`` complex coefficients along the axis (the
        imaginary parts of the zero and, for even ``n``, Nyquist
        coefficients are ignored, as Hermitian symmetry requires).
    n : int
        The output length; it is required because ``n`` and ``n + 1``
        samples have half spectra of one length when ``n`` is even.
    axis : int
        The axis transformed.
    norm : Norm
        The normalization.

    Returns
    -------
    torch.Tensor
        ``n`` real samples.

    Raises
    ------
    SignalError
        If the axis does not hold ``n // 2 + 1`` coefficients.
    """
    position = _axis(value, axis)
    if n < 1:
        raise SignalError(f"a transform length must be positive, not {n}")
    if value.shape[position] != n // 2 + 1:
        raise SignalError(
            f"irdft of length {n} takes {n // 2 + 1} coefficients, "
            f"not {value.shape[position]}"
        )
    return torch.fft.irfft(value, n=n, dim=position, norm=norm)


def dft_frequencies(
    n: int, spacing: float = 1.0, *, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """The frequencies of the `dft` coefficients, as ``numpy.fft.fftfreq``.

    Parameters
    ----------
    n : int
        The transform length.
    spacing : float
        The sample spacing (the inverse of the sampling rate).
    dtype : torch.dtype or None
        The real dtype, the default floating dtype by default.

    Returns
    -------
    torch.Tensor
        ``[0, 1, ..., ceil(n/2) - 1, -floor(n/2), ..., -1] / (n spacing)``.

    Raises
    ------
    SignalError
        If ``n`` or ``spacing`` is not positive.
    """
    if not spacing > 0:
        raise SignalError("a sample spacing must be positive")
    return torch.fft.fftfreq(_length(n) or 1, d=spacing, dtype=dtype)


def rdft_frequencies(
    n: int, spacing: float = 1.0, *, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """The frequencies of the `rdft` coefficients, as ``numpy.fft.rfftfreq``.

    Parameters
    ----------
    n : int
        The transform length.
    spacing : float
        The sample spacing.
    dtype : torch.dtype or None
        The real dtype.

    Returns
    -------
    torch.Tensor
        ``[0, 1, ..., floor(n/2)] / (n spacing)``.

    Raises
    ------
    SignalError
        If ``n`` or ``spacing`` is not positive.
    """
    if not spacing > 0:
        raise SignalError("a sample spacing must be positive")
    return torch.fft.rfftfreq(_length(n) or 1, d=spacing, dtype=dtype)


def analytic(value: torch.Tensor, axis: int = -1, n: int | None = None) -> torch.Tensor:
    """The analytic signal, as ``scipy.signal.hilbert``.

    The negative frequencies of the DFT are removed and the positive ones
    doubled, so the real part is the signal and the imaginary part its
    Hilbert transform; ``abs`` of the result is the amplitude envelope
    and ``arg`` the instantaneous phase.

    Parameters
    ----------
    value : torch.Tensor
        Real samples.
    axis : int
        The time axis.
    n : int or None
        The transform length; the output has ``n`` samples.

    Returns
    -------
    torch.Tensor
        The complex analytic signal.

    Raises
    ------
    SignalError
        If the samples are complex.
    """
    if value.is_complex():
        raise SignalError("the analytic signal is defined for real samples")
    position = _axis(value, axis)
    length = _length(n) or value.shape[position]
    spectrum = torch.fft.fft(value, n=length, dim=position)
    gain = torch.zeros(length, dtype=_real_dtype(spectrum.dtype), device=value.device)
    gain[0] = 1.0
    if length % 2 == 0:
        gain[length // 2] = 1.0
        gain[1 : length // 2] = 2.0
    else:
        gain[1 : (length + 1) // 2] = 2.0
    shape = [1] * value.dim()
    shape[position] = length
    return torch.fft.ifft(spectrum * gain.reshape(shape), dim=position)


def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    """The real dtype of a complex dtype's parts, or the dtype itself.

    Parameters
    ----------
    dtype : torch.dtype
        A floating or complex dtype.

    Returns
    -------
    torch.dtype
        The part dtype.
    """
    return dtype.to_real() if dtype.is_complex else dtype


# ---------------------------------------------------------------------------
# convolution and correlation
# ---------------------------------------------------------------------------


def convolution_length(signal: int, kernel: int, mode: ConvolutionMode) -> int:
    """The output length of a convolution, as SciPy's.

    Parameters
    ----------
    signal : int
        The first operand's length along the axis.
    kernel : int
        The second operand's length.
    mode : ConvolutionMode
        ``full`` (``T + K - 1``), ``same`` (``T``, centered) or ``valid``
        (``|T - K| + 1``, the positions where one operand covers the
        other).

    Returns
    -------
    int
        The length.

    Raises
    ------
    SignalError
        If an operand is empty or the mode is unknown.
    """
    if signal < 1 or kernel < 1:
        raise SignalError("convolution operands must be nonempty")
    if mode == "full":
        return signal + kernel - 1
    if mode == "same":
        return signal
    if mode == "valid":
        return abs(signal - kernel) + 1
    raise SignalError(
        f"unknown convolution mode {mode!r}; the modes are full, same, valid"
    )


def _aligned_convolution(
    signal: torch.Tensor, kernel: torch.Tensor, position: int
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Move the convolution axis last and find the broadcast batch shape.

    Parameters
    ----------
    signal, kernel : torch.Tensor
        Operands of one rank, or the kernel a vector along the axis.
    position : int
        The normalized axis of the signal.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]
        The operands with the convolution axis last and the shape of
        their broadcast batch.

    Raises
    ------
    SignalError
        If the ranks differ (other than a vector kernel) or the other
        axes do not broadcast.
    """
    if kernel.ndim not in (1, signal.ndim):
        raise SignalError(
            f"a kernel of rank {kernel.dim()} does not align with a signal of "
            f"rank {signal.dim()}"
        )
    moved_signal = (
        signal if position == signal.ndim - 1 else signal.movedim(position, -1)
    )
    moved_kernel = (
        kernel
        if kernel.ndim == 1 or position == kernel.ndim - 1
        else kernel.movedim(position, -1)
    )
    try:
        batch = torch.broadcast_shapes(moved_signal.shape[:-1], moved_kernel.shape[:-1])
    except RuntimeError as error:
        raise SignalError(f"convolution operands do not broadcast: {error}") from error
    return moved_signal, moved_kernel, tuple(batch)


def _full_direct(signal: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Full linear convolution of matching rows as a sum of shifted products.

    The result is $\\sum_j k_j \\, x_{t - j}$ accumulated over the $K$ taps,
    one product of the zero-padded signal's shifted view with a column of
    the kernel per tap. Its memory is that of the output, where
    ``conv1d`` on a CPU unfolds the signal into a ``(B, K, T + K - 1)``
    column buffer for every dtype its fused kernels do not cover; the
    derivative of each product saves a view of the padded signal and one
    kernel column.

    Parameters
    ----------
    signal : torch.Tensor
        ``(B, T)`` real rows.
    kernel : torch.Tensor
        ``(B, K)`` real rows, or ``(1, K)`` shared by every row.

    Returns
    -------
    torch.Tensor
        ``(B, T + K - 1)``.
    """
    taps = kernel.shape[-1]
    total = signal.shape[-1] + taps - 1
    padded = torch.nn.functional.pad(signal, (taps - 1, taps - 1))
    out = kernel[:, :1] * padded[:, taps - 1 : taps - 1 + total]
    for tap in range(1, taps):
        start = taps - 1 - tap
        out = out + kernel[:, tap : tap + 1] * padded[:, start : start + total]
    return out


def _full_unfolded(signal: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Full linear convolution of matching real rows by one ``conv1d`` call.

    ``conv1d`` correlates, so the kernel is reversed along its taps. Rows
    sharing one kernel are a batch of one-channel signals; rows with their
    own kernels are one signal of ``B`` channels convolved group by group.

    Parameters
    ----------
    signal : torch.Tensor
        ``(B, T)`` real rows, ``B >= 1``.
    kernel : torch.Tensor
        ``(B, K)`` real rows, or ``(1, K)`` shared by every row.

    Returns
    -------
    torch.Tensor
        ``(B, T + K - 1)``.
    """
    taps = kernel.shape[-1]
    weight = kernel.flip(-1).unsqueeze(1)
    # A single real CPU signal needs no separate padded copy at
    # evaluation. During differentiation the copy isolates the saved
    # input from subsequent mutations of the original signal.
    if (
        not torch.is_grad_enabled()
        and signal.shape[0] == kernel.shape[0] == 1
        and signal.dtype == torch.float64
        and signal.device.type == "cpu"
        and torch.autograd.forward_ad._current_level < 0
        and all(
            type(value) is torch.Tensor
            and value.is_contiguous()
            and not is_functorch_wrapped_tensor(value)
            for value in (signal, kernel)
        )
    ):
        return torch.nn.functional.conv1d(
            signal.unsqueeze(1), weight, padding=taps - 1
        ).squeeze(1)
    padded = torch.nn.functional.pad(signal, (taps - 1, taps - 1))
    return _unfolded_rows(padded, weight)


def _unfolded_rows(signal: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Convolve one block of real rows over its valid output positions.

    Parameters
    ----------
    signal : torch.Tensor
        Rows of the signal, including any padding needed for the block.
    weight : torch.Tensor
        Reversed taps of shape ``(1, 1, K)`` or ``(B, 1, K)``.

    Returns
    -------
    torch.Tensor
        Convolved rows, dropping the input window's halo.
    """
    if weight.shape[0] == 1:
        return torch.nn.functional.conv1d(signal.unsqueeze(1), weight).squeeze(1)
    return torch.nn.functional.conv1d(
        signal.unsqueeze(0), weight, groups=signal.shape[0]
    ).squeeze(0)


def _tiled_direct_window(
    signal: torch.Tensor, kernel: torch.Tensor, start: int, length: int
) -> torch.Tensor:
    """Compute a window of a direct convolution in bounded column buffers.

    The interval of the fully padded input starting at ``start`` and of
    extent ``length + taps - 1`` contains every sample the requested output
    can read. Each tile includes the final ``taps - 1`` samples of that
    tile's input halo. A valid output needs no padding.

    Parameters
    ----------
    signal : torch.Tensor
        The real signal rows.
    kernel : torch.Tensor
        The real coefficients, one row per signal or one shared row.
    start : int
        The first requested output position in the full convolution.
    length : int
        The number of output positions to keep.

    Returns
    -------
    torch.Tensor
        The requested output window for every row.
    """
    if signal.shape[-1] < kernel.shape[-1]:
        signal, kernel = kernel, signal
    taps = kernel.shape[-1]
    samples = signal.shape[-1]
    rows = max(signal.shape[0], kernel.shape[0])
    signal = signal.expand(rows, samples)
    low = start - taps + 1
    high = start + length
    window = (
        signal
        if low <= 0 and high >= samples
        else signal[:, max(0, low) : min(samples, high)]
    )
    padding = (max(0, -low), max(0, high - samples))
    if any(padding):
        window = torch.nn.functional.pad(window, padding)

    weight = kernel.flip(-1).unsqueeze(1)
    tile_length = min(length, _TILED_CONVOLUTION_LIMIT // taps)
    tile_rows = _TILED_CONVOLUTION_LIMIT // (tile_length * taps)
    row_blocks = window.split(tile_rows, dim=0)
    weight_blocks = (
        (weight,) * len(row_blocks) if weight.shape[0] == 1 else weight.split(tile_rows)
    )
    blocks = []
    for block, block_weight in zip(row_blocks, weight_blocks, strict=True):
        if tile_length == length:
            blocks.append(_unfolded_rows(block, block_weight))
        else:
            chunks = [
                _unfolded_rows(
                    block[:, offset : offset + tile_length + taps - 1], block_weight
                )
                for offset in range(0, length, tile_length)
            ]
            blocks.append(torch.cat(chunks, dim=-1))
    return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=0)


def _zero_pad_fft_tail(value: torch.Tensor, size: int) -> torch.Tensor:
    """Build padded FFT rows, sharing one zero tail across contiguous inputs.

    Parameters
    ----------
    value : torch.Tensor
        Samples along the last axis.
    size : int
        The padded length, at least the input length.

    Returns
    -------
    torch.Tensor
        The samples zero-padded to the requested length.
    """
    width = value.shape[-1]
    if width == size:
        return value
    if value.is_contiguous():
        tail = value.new_zeros((size - width,)).expand(*value.shape[:-1], -1)
        return torch.cat((value, tail), dim=-1)
    padded = value.new_empty((*value.shape[:-1], size))
    padded[..., :width].copy_(value)
    padded[..., width:].zero_()
    return padded


def _real_fft_shared_forward(
    signal: torch.Tensor, kernel: torch.Tensor, size: int, total: int
) -> torch.Tensor:
    """Convolve real rows with one kernel, reusing the fresh spectrum.

    Parameters
    ----------
    signal : torch.Tensor
        The input rows.
    kernel : torch.Tensor
        One shared kernel vector.
    size : int
        Length of the Fourier transforms.
    total : int
        Length of the linear convolution.

    Returns
    -------
    torch.Tensor
        The full convolution.
    """
    if (
        torch.autograd.forward_ad.unpack_dual(signal).tangent is not None
        or torch.autograd.forward_ad.unpack_dual(kernel).tangent is not None
    ):
        product = torch.fft.rfft(signal, n=size) * torch.fft.rfft(kernel, n=size)
    else:
        product = torch.fft.rfft(_zero_pad_fft_tail(signal, size))
        product.mul_(torch.fft.rfft(kernel, n=size))
    return torch.fft.irfft(product, n=size)[..., :total]


def _full_fft(signal: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Full linear convolution along the last axis through the FFT.

    Parameters
    ----------
    signal : torch.Tensor
        ``(..., T)`` samples, real or complex.
    kernel : torch.Tensor
        ``(..., K)`` coefficients, with broadcastable leading axes.

    Returns
    -------
    torch.Tensor
        ``(..., T + K - 1)``.
    """
    total = signal.shape[-1] + kernel.shape[-1] - 1
    size = _fast_length(total)
    if signal.is_complex() or kernel.is_complex():
        product = torch.fft.fft(signal, n=size) * torch.fft.fft(kernel, n=size)
        return torch.fft.ifft(product)[..., :total]
    if (
        not torch.is_grad_enabled()
        and signal.ndim > 1
        and kernel.ndim == 1
        and signal.device.type == "cpu"
        and kernel.device == signal.device
        and signal.dtype == torch.float64
        and signal.numel() >= 1 << 16
        and type(signal) is torch.Tensor
        and type(kernel) is torch.Tensor
        and not is_functorch_wrapped_tensor(signal)
        and not is_functorch_wrapped_tensor(kernel)
    ):
        return opaque_call(_real_fft_shared_forward, signal, kernel, size, total)
    product = torch.fft.rfft(signal, n=size) * torch.fft.rfft(kernel, n=size)
    return torch.fft.irfft(product, n=size)[..., :total]


def _fast_length(n: int) -> int:
    """The smallest 5-smooth integer at least ``n``, a fast FFT length.

    Parameters
    ----------
    n : int
        The minimum length.

    Returns
    -------
    int
        The length.
    """
    best = 1 << max(0, (n - 1).bit_length())
    power5 = 1
    while power5 < best:
        power35 = power5
        while power35 < best:
            candidate = power35
            while candidate < n:
                candidate *= 2
            best = min(best, candidate)
            power35 *= 3
        power5 *= 5
    return best


def _direct_method(method: ConvolutionMethod, shorter: int) -> bool:
    """Choose direct convolution according to the method and operand size.

    Parameters
    ----------
    method : ConvolutionMethod
        The requested algorithm.
    shorter : int
        The shorter operand's extent on the convolution axis.

    Returns
    -------
    bool
        Whether the direct algorithm is selected.

    Raises
    ------
    SignalError
        If the requested method is unknown.
    """
    if method not in ("auto", "direct", "fft"):
        raise SignalError(
            f"unknown convolution method {method!r}; the methods are auto, direct, fft"
        )
    return method == "direct" or (
        method == "auto" and shorter <= DIRECT_CONVOLUTION_LIMIT
    )


def _full_convolution(
    signal: torch.Tensor, kernel: torch.Tensor, method: ConvolutionMethod
) -> torch.Tensor:
    """Full convolution of matching rows by the chosen method.

    Parameters
    ----------
    signal, kernel : torch.Tensor
        ``(B, T)`` and ``(B, K)`` rows of one dtype.
    method : ConvolutionMethod
        ``direct``, ``fft``, or ``auto`` (direct when the shorter operand
        has at most `DIRECT_CONVOLUTION_LIMIT` samples).

    Returns
    -------
    torch.Tensor
        ``(B, T + K - 1)``.

    Raises
    ------
    SignalError
        If the method is unknown.
    """
    if not _direct_method(method, min(signal.shape[-1], kernel.shape[-1])):
        return _full_fft(signal, kernel)
    if signal.shape[-1] < kernel.shape[-1]:
        signal, kernel = kernel, signal
    if signal.is_complex() or kernel.is_complex():
        signal = signal.to(torch.promote_types(signal.dtype, kernel.dtype))
        kernel = kernel.to(signal.dtype)
        real = _full_direct(signal.real, kernel.real) - _full_direct(
            signal.imag, kernel.imag
        )
        imaginary = _full_direct(signal.real, kernel.imag) + _full_direct(
            signal.imag, kernel.real
        )
        return torch.complex(real, imaginary)
    rows, taps = signal.shape[0], kernel.shape[-1]
    if 0 < rows * taps * (signal.shape[-1] + taps - 1) <= UNFOLDED_CONVOLUTION_LIMIT:
        return _full_unfolded(signal, kernel)
    return _full_direct(signal, kernel)


def convolve(
    signal: torch.Tensor,
    kernel: torch.Tensor,
    axis: int = -1,
    mode: ConvolutionMode = "full",
    method: ConvolutionMethod = "auto",
) -> torch.Tensor:
    """Linear convolution along one axis, as ``scipy.signal.convolve``.

    .. math::

        (x * k)_t = \\sum_j x_j \\, k_{t - j}

    Parameters
    ----------
    signal : torch.Tensor
        The first operand.
    kernel : torch.Tensor
        The second operand: the same rank, its other axes broadcasting
        against the signal's, or a vector along the axis.
    axis : int
        The axis convolved.
    mode : ConvolutionMode
        The part of the full convolution kept (`convolution_length`).
    method : ConvolutionMethod
        The algorithm; ``auto`` decides by the shorter operand's length.

    Returns
    -------
    torch.Tensor
        The convolution, of the operands' promoted dtype.
    """
    dtype = _dtype_of(signal, kernel)
    position = _axis(signal, axis)
    moved_signal, moved_kernel, batch = _aligned_convolution(
        signal.to(dtype), kernel.to(dtype), position
    )
    length, width = moved_signal.shape[-1], moved_kernel.shape[-1]
    out_length = convolution_length(length, width, mode)
    start = 0
    if mode == "same":
        start = (width - 1) // 2
    elif mode == "valid":
        start = min(length, width) - 1
    if _direct_method(method, min(length, width)):
        rows = moved_signal.expand(*batch, length).reshape(-1, length)
        taps = (
            moved_kernel.reshape(1, width)
            if all(size == 1 for size in moved_kernel.shape[:-1])
            else moved_kernel.expand(*batch, width).reshape(-1, width)
        )
        shorter = min(length, width)
        if (
            dtype == torch.float64
            and rows.device.type == "cpu"
            and shorter <= _TILED_CONVOLUTION_LIMIT
            and rows.shape[0] * shorter * (length + width - 1)
            > UNFOLDED_CONVOLUTION_LIMIT
        ):
            full = opaque_call(_tiled_direct_window, rows, taps, start, out_length)
        else:
            full = _full_convolution(rows, taps, "direct")
    else:
        full = _full_fft(moved_signal, moved_kernel)
    kept = (
        full if full.shape[-1] == out_length else full[..., start : start + out_length]
    )
    if tuple(kept.shape) != (*batch, out_length):
        kept = kept.reshape(*batch, out_length)
    return kept if position == signal.ndim - 1 else kept.movedim(-1, position)


def correlate(
    signal: torch.Tensor,
    kernel: torch.Tensor,
    axis: int = -1,
    mode: ConvolutionMode = "full",
    method: ConvolutionMethod = "auto",
) -> torch.Tensor:
    """Cross-correlation along one axis, as ``scipy.signal.correlate``.

    .. math::

        (x \\star k)_t = \\sum_j x_{j + t} \\, \\overline{k_j}

    which is the convolution of ``x`` with the reversed conjugate of
    ``k``.

    Parameters
    ----------
    signal, kernel : torch.Tensor
        The operands, aligned as in `convolve`.
    axis : int
        The axis.
    mode : ConvolutionMode
        The part kept.
    method : ConvolutionMethod
        The algorithm.

    Returns
    -------
    torch.Tensor
        The correlation.
    """
    position = _axis(signal, axis)
    kernel_axis = 0 if kernel.dim() == 1 else position
    reversed_kernel = kernel.flip(kernel_axis)
    if reversed_kernel.is_complex():
        reversed_kernel = reversed_kernel.conj()
    return convolve(signal, reversed_kernel, position, mode, method)


_SQUARE_SUM_TILE_ENTRIES = 1 << 16
# The native product can reduce two complete planes in a single PyTorch
# call even when the rows fill the input limit. Keep that limit unchanged.
_PRODUCT_MEAN_TILE_ENTRIES = 2 * _SQUARE_SUM_TILE_ENTRIES


def _square_sum_rows(value: torch.Tensor) -> torch.Tensor:
    """Reduce squared rows through a reused scratch buffer.

    Parameters
    ----------
    value : torch.Tensor
        The two-dimensional real CPU operand with contiguous row entries.

    Returns
    -------
    torch.Tensor
        The sum of squares of each row.
    """
    if torch.autograd.forward_ad.unpack_dual(value).tangent is not None:
        return (value * value).sum(-1)
    rows, width = value.shape
    block = max(2, _SQUARE_SUM_TILE_ENTRIES // width)
    # Keep at least two rows in every call to retain Torch's row reduction.
    scratch = value.new_empty((block + (rows % block == 1), width))
    result = value.new_empty(rows)
    for start in range(0, rows - 1, block):
        stop = min(start + block, rows)
        stop += rows - stop == 1
        chunk = value[start:stop]
        squares = scratch[: stop - start]
        torch.mul(chunk, chunk, out=squares)
        torch.sum(squares, dim=-1, out=result[start:stop])
    return result


def _tiled_squared_row_sum(value: object) -> torch.Tensor | None:
    """Use bounded scratch for the forward sum of a real CPU row squared.

    Parameters
    ----------
    value : object
        The operand before multiplication.

    Returns
    -------
    torch.Tensor or None
        The reduced squares for a supported layout, or None to retain
        ordinary evaluation.
    """
    if (
        torch.is_grad_enabled()
        or type(value) is not torch.Tensor
        or value.layout != torch.strided
        or value.is_nested
        or value.device.type != "cpu"
        or value.dtype != torch.float64
        or value.ndim != 2
        or value.shape[0] < 4
        or value.shape[1] < 1024
        or value.numel() <= _SQUARE_SUM_TILE_ENTRIES
        or value.stride(-1) != 1
        or is_functorch_wrapped_tensor(value)
    ):
        return None
    return opaque_call(_square_sum_rows, value)


type _NativeSquaredProduct = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


@cache
def _native_squared_product_operator() -> _NativeSquaredProduct | None:
    """Locate the native squared-product reduction.

    Returns
    -------
    _NativeSquaredProduct or None
        The stable-ABI CPU operator when the native library provides it.
    """
    try:
        return cast(
            _NativeSquaredProduct,
            _native_library.native_operator("quivers_signal", "squared_product_mean"),
        )
    except AttributeError, ImportError, OSError, RuntimeError:
        return None


def _squared_product_mean_planes(
    rows: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Fill and reduce one plane of a squared broadcast product at a time.

    Parameters
    ----------
    rows, weights : torch.Tensor
        Aligned real tensors of shapes ``(1, C, N)`` and ``(K, 1, N)``.

    Returns
    -------
    torch.Tensor
        The mean of the squared product along its last axis, ``(K, C)``.
    """
    slab = rows.new_empty(rows.shape[1:])
    result = rows.new_empty((weights.shape[0], rows.shape[1]))
    samples = rows[0]
    for weight, output in zip(weights.unbind(0), result.unbind(0), strict=True):
        torch.mul(samples, weight, out=slab)
        slab.square_()
        torch.mean(slab, dim=-1, out=output)
    return result


class _SquaredProductMean(torch.autograd.Function):
    """Mean of the squared broadcast product with a differentiable adjoint."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        rows: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce the product and retain its two operands for the adjoint.

        Parameters
        ----------
        ctx : FunctionCtx
            The autograd context.
        rows, weights : torch.Tensor
            The two broadcast operands.

        Returns
        -------
        torch.Tensor
            The mean of the squared product along its last axis.
        """
        ctx.save_for_backward(rows, weights)
        return _squared_product_mean_planes(rows, weights)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *derivatives: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Divide each row derivative before broadcasting it over samples.

        Parameters
        ----------
        ctx : FunctionCtx
            The autograd context.
        *derivatives : torch.Tensor
            The incoming derivative of the means.

        Returns
        -------
        tuple of (torch.Tensor or None, torch.Tensor or None)
            The operand derivatives, reduced over their broadcast axes.
        """
        (incoming,) = derivatives
        rows, weights = ctx.saved_tensors  # pyright: ignore[reportAttributeAccessIssue]
        needs_rows, needs_weights = ctx.needs_input_grad  # pyright: ignore[reportAttributeAccessIssue]
        product = rows * weights
        one = (incoming / product.shape[-1]).unsqueeze(-1) * product
        slope = one + one if torch.is_grad_enabled() else one.add_(one)
        return (
            (slope * weights).sum_to_size(rows.shape) if needs_rows else None,
            (slope * rows).sum_to_size(weights.shape) if needs_weights else None,
        )


def _mean_squared_product(
    rows: torch.Tensor,
    weights: torch.Tensor,
    multiply: Callable[..., torch.Tensor],
    mean: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """Replay a squared-product mean with bounded CPU scratch where possible.

    Parameters
    ----------
    rows, weights : torch.Tensor
        The arguments of the original product.
    multiply, mean : callable
        The original graph operators, used for other layouts and transforms.

    Returns
    -------
    torch.Tensor
        The mean of the squared product along its last axis.
    """
    if (
        type(rows) is torch.Tensor
        and type(weights) is torch.Tensor
        and rows.device.type == weights.device.type == "cpu"
        and rows.dtype == weights.dtype == torch.float64
        and rows.ndim == weights.ndim == 3
        and rows.shape[0] == weights.shape[1] == 1
        and rows.shape[-1] == weights.shape[-1] > 0
        and rows.shape[1] >= 2
        and weights.shape[0] >= 2
        and rows.numel() <= _SQUARE_SUM_TILE_ENTRIES
        and not is_functorch_wrapped_tensor(rows)
        and not is_functorch_wrapped_tensor(weights)
        and rows.is_contiguous()
        and weights.is_contiguous()
        and getattr(rows, "names", (None, None, None)) == (None, None, None)
        and getattr(weights, "names", (None, None, None)) == (None, None, None)
        and (
            torch.autograd.forward_ad._current_level < 0
            or (
                torch.autograd.forward_ad.unpack_dual(rows).tangent is None
                and torch.autograd.forward_ad.unpack_dual(weights).tangent is None
            )
        )
    ):
        if not torch.is_grad_enabled() or not (
            rows.requires_grad or weights.requires_grad
        ):
            if (
                rows.layout == weights.layout == torch.strided
                and not rows.is_neg()
                and not weights.is_neg()
            ):
                native = _native_squared_product_operator()
                if native is not None:
                    return opaque_call(
                        native, rows, weights, _PRODUCT_MEAN_TILE_ENTRIES
                    )
            return opaque_call(_squared_product_mean_planes, rows, weights)
        if rows.requires_grad and weights.requires_grad:
            return cast(
                "torch.Tensor", opaque_call(_SquaredProductMean.apply, rows, weights)
            )
    product = multiply(rows, weights)
    return mean(multiply(product, product), -1)


# ---------------------------------------------------------------------------
# linear time-invariant filtering
# ---------------------------------------------------------------------------


def _normalized(
    numerator: torch.Tensor, denominator: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad two coefficient tensors to one length and divide by ``a[..., 0]``.

    Parameters
    ----------
    numerator, denominator : torch.Tensor
        ``b`` and ``a``, coefficients along the last axis, any leading
        axes broadcasting.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``b / a[..., :1]`` and ``a / a[..., :1]``, broadcast to one shape
        whose last axis has ``max(len(a), len(b))`` entries.

    Raises
    ------
    SignalError
        If either is empty or scalar, the leading axes do not broadcast,
        or a leading coefficient ``a[0]`` is zero.
    """
    if numerator.dim() == 0 or denominator.dim() == 0:
        raise SignalError("filter coefficients are vectors along their last axis")
    if numerator.shape[-1] == 0 or denominator.shape[-1] == 0:
        raise SignalError("filter coefficients are nonempty")
    demand(
        denominator[..., 0] != 0,
        lambda: SignalError("the leading denominator coefficient a[0] must be nonzero"),
    )
    order = max(numerator.shape[-1], denominator.shape[-1])
    dtype = _dtype_of(numerator, denominator)
    b, a = numerator.to(dtype), denominator.to(dtype)
    if b.shape[-1] < order:
        b = torch.nn.functional.pad(b, (0, order - b.shape[-1]))
    if a.shape[-1] < order:
        a = torch.nn.functional.pad(a, (0, order - a.shape[-1]))
    try:
        shape = torch.broadcast_shapes(b.shape, a.shape)
    except RuntimeError as error:
        raise SignalError(f"filter coefficients do not broadcast: {error}") from error
    b, a = b.expand(shape), a.expand(shape)
    # Share the leading coefficient view in both graphs. Replay can
    # coalesce identical slices, changing where autograd sums their
    # contributions if the eager graph creates two separate views.
    leading = a[..., :1]
    return b / leading, a / leading


def _state_space(b: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The transposed direct form II state matrix and input vector.

    Parameters
    ----------
    b, a : torch.Tensor
        Normalized coefficients, ``n >= 2`` along the last axis.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``A`` (``(..., n-1, n-1)``) and ``B`` (``(..., n-1)``) with
        ``z_t = A z_{t-1} + B x_t`` and ``y_t = z_{t-1}[0] + b[0] x_t``.
    """
    order = b.shape[-1] - 1
    shift = torch.diag(torch.ones(order - 1, dtype=b.dtype, device=b.device), 1)
    first_column = torch.zeros(order, order, dtype=b.dtype, device=b.device)
    first_column[:, 0] = 1.0
    state = shift - a[..., 1:, None] * first_column
    return state, b[..., 1:] - a[..., 1:] * b[..., :1]


def _host(value: torch.Tensor) -> np.ndarray:
    """A tensor's values as a contiguous host array, without its graph.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    numpy.ndarray
        Its values.
    """
    return np.ascontiguousarray(value.detach().resolve_conj().cpu().numpy())


def _host_filter(
    b: np.ndarray, a: np.ndarray, values: np.ndarray, initial: np.ndarray | None
) -> np.ndarray:
    """Filter host samples with an optional initial state.

    Parameters
    ----------
    b, a
        One filter's coefficients.
    values
        Samples along the last axis.
    initial
        Initial states, or ``None`` for rest.

    Returns
    -------
    numpy.ndarray
        Filtered samples.
    """
    if b.size == 1:
        return values * b[0]
    if initial is None:
        return scipy_signal.lfilter(b, a, values, axis=-1)
    return scipy_signal.lfilter(b, a, values, axis=-1, zi=initial)[0]


def _recursion(
    b: torch.Tensor, a: torch.Tensor, rows: torch.Tensor, initial: torch.Tensor | None
) -> torch.Tensor:
    """Run the compiled transposed direct form II recursion on rows.

    Parameters
    ----------
    b, a : torch.Tensor
        Normalized coefficients, one shared row or one per signal.
        For a single vector these are vectors too.
    rows : torch.Tensor
        ``(R, T)`` samples, or one real CPU vector with two fixed
        coefficient vectors and no initial state.
    initial : torch.Tensor or None
        ``(R, n - 1)`` initial states, or ``None`` for rest.

    Returns
    -------
    torch.Tensor
        Outputs with the shape, device and dtype of ``rows``.
    """
    if rows.ndim == 1:
        # One real CPU signal starting at rest. SciPy can read the
        # vectors directly, including a strided signal.
        return torch.from_numpy(
            scipy_signal.lfilter(b.numpy(), a.numpy(), rows.numpy())
        )
    samples = _host(rows)
    states = None if initial is None else _host(initial)
    numerators, denominators = _host(b), _host(a)
    if numerators.shape[0] == 1:
        out = _host_filter(numerators[0], denominators[0], samples, states)
    else:
        out = np.stack(
            [
                _host_filter(
                    numerators[row],
                    denominators[row],
                    samples[row],
                    None if states is None else states[row],
                )
                for row in range(samples.shape[0])
            ]
        )
    return torch.from_numpy(np.ascontiguousarray(out)).to(
        device=rows.device, dtype=rows.dtype
    )


def _lags(left: torch.Tensor, right: torch.Tensor, count: int) -> torch.Tensor:
    """``sum_t left[t] conj(right[t - j])`` for lags ``j = 0, ..., count - 1``.

    Parameters
    ----------
    left, right : torch.Tensor
        ``(R, T)`` rows.
    count : int
        How many lags.

    Returns
    -------
    torch.Tensor
        ``(R, count)``.
    """
    length = left.shape[-1]
    full = correlate(left, right, -1, "full")
    lagged = full[..., length - 1 : length - 1 + count]
    if lagged.shape[-1] < count:
        lagged = torch.nn.functional.pad(lagged, (0, count - lagged.shape[-1]))
    return lagged


class _RecursiveFilter(torch.autograd.Function):
    """``y = T_a^{-1} (T_b x + w)`` on rows, with a differentiable adjoint."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        b: torch.Tensor,
        a: torch.Tensor,
        rows: torch.Tensor,
        initial: torch.Tensor | None,
    ) -> torch.Tensor:
        """Filter the rows.

        Parameters
        ----------
        ctx : FunctionCtx
            The autograd context.
        b, a : torch.Tensor
            Normalized coefficient rows or two fixed real vectors.
        rows : torch.Tensor
            ``(R, T)`` samples, or one real CPU vector at rest when
            both coefficients are fixed vectors.
        initial : torch.Tensor or None
            ``(R, n - 1)`` initial states, or ``None`` for rest.

        Returns
        -------
        torch.Tensor
            Outputs with the shape of ``rows``.
        """
        out = _recursion(b, a, rows, initial)
        ctx.save_for_backward(b, a, rows, out)
        return out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *grad_outputs: torch.Tensor
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """The adjoint recursion and the coefficient correlations.

        Parameters
        ----------
        ctx : FunctionCtx
            The autograd context.
        *grad_outputs : torch.Tensor
            The gradient of the outputs.

        Returns
        -------
        tuple[torch.Tensor | None, ...]
            Gradients of ``b``, ``a``, the rows and the initial states, each
            ``None`` when autograd does not ask for it.
        """
        (grad,) = grad_outputs
        b, a, rows, out = ctx.saved_tensors  # pyright: ignore[reportAttributeAccessIssue]
        needs_b, needs_a, needs_rows, needs_initial = ctx.needs_input_grad  # pyright: ignore[reportAttributeAccessIssue]
        reversed_grad = grad.flip(-1)
        if grad.ndim == 1:
            # The adjoint of a real filter at rest runs the same filter
            # in reverse time. Keep that call differentiable when needed.
            adjoint = _filter_vector(b, a, reversed_grad)
            return None, None, adjoint.flip(-1), None
        order = b.shape[-1]
        grad_b = grad_a = grad_rows = grad_initial = None
        if needs_rows:
            grad_rows = _recursive_filter(b.conj(), a.conj(), reversed_grad, None).flip(
                -1
            )
        if needs_b or needs_a or needs_initial:
            # The response of the all-pole part alone, whose correlations
            # with the input and the output are the coefficient gradients.
            unit = torch.zeros_like(b)
            unit[..., 0] = 1.0
            adjoint = _recursive_filter(unit, a.conj(), reversed_grad, None).flip(-1)
            shared = b.shape[0] == 1 and grad.shape[0] != 1
            if needs_b:
                grad_b = _lags(adjoint, rows, order)
                grad_b = grad_b.sum(0, keepdim=True) if shared else grad_b
            if needs_a:
                grad_a = -_lags(adjoint, out, order)
                grad_a = grad_a.sum(0, keepdim=True) if shared else grad_a
            if needs_initial:
                grad_initial = adjoint[..., : order - 1]
        return grad_b, grad_a, grad_rows, grad_initial


def _filter_vector(
    b: torch.Tensor, a: torch.Tensor, signal: torch.Tensor
) -> torch.Tensor:
    """Filter one real CPU signal at rest, retaining the adjoint if needed.

    Parameters
    ----------
    b, a : torch.Tensor
        Normalized numerator and denominator vectors.
    signal : torch.Tensor
        The sample vector.

    Returns
    -------
    torch.Tensor
        Filtered samples.
    """
    # A replay can run under forward AD. Use the ordinary row path
    # whenever the fixed-coefficient adjoint does not apply.
    if (
        b.requires_grad
        or a.requires_grad
        or torch.autograd.forward_ad._current_level >= 0
        or evaluating()
    ):
        return _recursive_filter(b[None], a[None], signal[None], None)[0]
    if torch.is_grad_enabled() and signal.requires_grad:
        return cast("torch.Tensor", _RecursiveFilter.apply(b, a, signal, None))
    return _recursion(b, a, signal, None)


def _recursive_filter(
    b: torch.Tensor, a: torch.Tensor, rows: torch.Tensor, initial: torch.Tensor | None
) -> torch.Tensor:
    """Apply `_RecursiveFilter`, typed.

    Parameters
    ----------
    b, a : torch.Tensor
        ``(1, n)`` or ``(R, n)`` normalized coefficients.
    rows : torch.Tensor
        ``(R, T)`` samples.
    initial : torch.Tensor or None
        ``(R, n - 1)`` initial states, or ``None`` for rest.

    Returns
    -------
    torch.Tensor
        ``(R, T)`` outputs.
    """
    return cast(
        "torch.Tensor",
        lift(_filter_positions, "lfilter", b, a, rows, initial),
    )


def _filter_positions(
    b: torch.Tensor, a: torch.Tensor, rows: torch.Tensor, initial: torch.Tensor | None
) -> torch.Tensor:
    """Apply `_RecursiveFilter` with an explicit leading position axis.

    Each operand is ``(1 or R, n)``, ``(R, T)`` or ``(R, n - 1)`` at one
    position; under `lift`, an operand that depends on the position has
    a third axis, of ``P`` positions, leading. The positions are folded
    into the rows, ``P R`` of them, filtered as one batch, and unfolded.

    Parameters
    ----------
    b, a : torch.Tensor
        ``(1, n)`` or ``(R, n)`` normalized coefficients, or with ``P``
        leading.
    rows : torch.Tensor
        ``(R, T)`` samples, or ``(P, R, T)``.
    initial : torch.Tensor or None
        ``(R, n - 1)`` or ``(P, R, n - 1)`` states, or ``None`` for rest.

    Returns
    -------
    torch.Tensor
        ``(R, T)`` outputs, or ``(P, R, T)`` when an operand carries the
        positions.
    """
    operands = (b, a, rows, initial)
    positions = next(
        (item.shape[0] for item in operands if item is not None and item.dim() == 3),
        None,
    )
    if positions is None:
        return cast("torch.Tensor", _RecursiveFilter.apply(b, a, rows, initial))
    count, length = rows.shape[-2:]

    def folded(item: torch.Tensor, width: int) -> torch.Tensor:
        """Broadcast an operand over positions and flatten the position and row axes.

        Parameters
        ----------
        item : torch.Tensor
            Rows of shared or position-specific filter operands.
        width : int
            The extent of the final axis of ``item``.

        Returns
        -------
        torch.Tensor
            The operand's rows with shape ``(positions * count, width)``.
        """
        if item.dim() == 2:
            item = item.unsqueeze(0)
        return item.expand(positions, count, width).reshape(positions * count, width)

    order = b.shape[-1]
    out = _RecursiveFilter.apply(
        folded(b, order),
        folded(a, order),
        folded(rows, length),
        None if initial is None else folded(initial, order - 1),
    )
    return cast("torch.Tensor", out).reshape(positions, count, length)


def _coefficient_rows(
    coefficients: torch.Tensor, position: int, rank: int
) -> torch.Tensor:
    """Filter coefficients with the coefficient axis last.

    Parameters
    ----------
    coefficients : torch.Tensor
        A vector shared by every channel, or a tensor of the signal's rank
        whose coefficient axis sits at the time axis and whose other axes
        broadcast against the signal's.
    position : int
        The signal's time axis.
    rank : int
        The signal's rank.

    Returns
    -------
    torch.Tensor
        The coefficients, coefficient axis last.

    Raises
    ------
    SignalError
        If the rank is neither one nor the signal's.
    """
    if coefficients.dim() == 1:
        return coefficients
    if coefficients.dim() != rank:
        raise SignalError(
            f"filter coefficients of rank {coefficients.dim()} do not align with "
            f"a signal of rank {rank}"
        )
    return coefficients if position == rank - 1 else coefficients.movedim(position, -1)


def _filter_last(
    b: torch.Tensor,
    a: torch.Tensor,
    moved: torch.Tensor,
    initial: torch.Tensor | None,
) -> torch.Tensor:
    """Filter along the last axis with normalized, aligned coefficients.

    Parameters
    ----------
    b, a : torch.Tensor
        Normalized coefficients, last axis ``n``, leading axes
        broadcasting against the signal's.
    moved : torch.Tensor
        Samples, time last.
    initial : torch.Tensor or None
        ``(..., n - 1)`` initial states broadcasting against the signal's
        leading axes, or ``None`` for rest.

    Returns
    -------
    torch.Tensor
        The filtered samples.

    Raises
    ------
    SignalError
        If the initial state has the wrong length or nothing broadcasts.
    """
    order = b.shape[-1] - 1
    dtype = _dtype_of(b, moved) if initial is None else _dtype_of(b, moved, initial)
    b, a, moved = b.to(dtype), a.to(dtype), moved.to(dtype)
    if (
        initial is None
        and order > 0
        and moved.ndim == b.ndim == a.ndim == 1
        and dtype in (torch.float32, torch.float64)
        and type(moved) is type(b) is type(a) is torch.Tensor
        and b.device.type == a.device.type == moved.device.type == "cpu"
        and moved.numel() > 0
        and not evaluating()
        and all(
            value.layout == torch.strided
            and not value.is_neg()
            and not is_functorch_wrapped_tensor(value)
            for value in (moved, b, a)
        )
    ):
        return opaque_call(_filter_vector, b, a, moved)
    if initial is not None and initial.shape[-1] != order:
        raise SignalError(
            f"the initial state has {initial.shape[-1]} entries; this filter has "
            f"{order} states"
        )
    try:
        batch = torch.broadcast_shapes(
            moved.shape[:-1],
            b.shape[:-1],
            () if initial is None else initial.shape[:-1],
        )
    except RuntimeError as error:
        raise SignalError(
            f"filter coefficients, initial state and signal do not broadcast: {error}"
        ) from error
    length = moved.shape[-1]
    rows = moved.expand(*batch, length).reshape(-1, length)
    shared = all(size == 1 for size in b.shape[:-1])
    width = order + 1
    b_rows = (
        b.reshape(1, width) if shared else b.expand(*batch, width).reshape(-1, width)
    )
    a_rows = (
        a.reshape(1, width) if shared else a.expand(*batch, width).reshape(-1, width)
    )
    states = (
        None
        if initial is None
        else initial.to(dtype).expand(*batch, order).reshape(-1, order)
    )
    out = _recursive_filter(b_rows, a_rows, rows, states)
    return out.reshape(*batch, length)


type _NativeFIR = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, int, bool], torch.Tensor
]


@cache
def _native_fir_operator() -> _NativeFIR | None:
    """Locate the shipped CPU FIR operator.

    Returns
    -------
    _NativeFIR or None
        The stable-ABI operator when the native library provides it.
    """
    try:
        return cast(
            _NativeFIR,
            _native_library.native_operator("quivers_signal", "segmented_fir"),
        )
    except AttributeError, ImportError, OSError, RuntimeError:
        return None


def _run_native_fir(
    x: torch.Tensor,
    taps: torch.Tensor,
    starts: torch.Tensor,
    count: torch.Tensor | None,
    transpose: bool,
) -> torch.Tensor:
    """Run the opaque CPU filter on contiguous rows and an active tap count.

    Parameters
    ----------
    x : torch.Tensor
        Real CPU samples, time last.
    taps : torch.Tensor
        The shared real coefficients.
    starts : torch.Tensor
        True at segment starts.
    count : torch.Tensor or None
        The number of active coefficients, when given.
    transpose : bool
        Whether to run the filter in reverse time within each segment.

    Returns
    -------
    torch.Tensor
        The filtered samples, shaped as ``x``.
    """
    operation = _native_fir_operator()
    assert operation is not None
    length = taps.numel() if count is None else int(count.item())
    return operation(
        x.contiguous(), taps.contiguous(), starts.contiguous(), length, transpose
    )


def _fir_product(
    values: torch.Tensor, taps: torch.Tensor, active: torch.Tensor
) -> torch.Tensor:
    """Mask both operands before multiplying, so omitted taps cannot add NaNs.

    Parameters
    ----------
    values : torch.Tensor
        The signal samples for the current positions and taps.
    taps : torch.Tensor
        The matching coefficients, broadcast over the samples.
    active : torch.Tensor
        True where a tap stays within the current segment and tap count.

    Returns
    -------
    torch.Tensor
        The within-segment products, zero at omitted taps.
    """
    return torch.where(active, taps, 0.0) * torch.where(active, values, 0.0)


def _segmented_fir_last(
    x: torch.Tensor,
    taps: torch.Tensor,
    first: torch.Tensor,
    count: torch.Tensor | None,
) -> torch.Tensor:
    """Filter the last axis, accumulating in increasing tap order.

    Parameters
    ----------
    x : torch.Tensor
        The samples, with time last.
    taps : torch.Tensor
        The coefficients in tap order.
    first : torch.Tensor
        The segment start mask along time.
    count : torch.Tensor or None
        The number of active coefficients when the tap vector is padded.

    Returns
    -------
    torch.Tensor
        The filtered values in the input layout.
    """
    length = x.shape[-1]
    width = min(length, taps.numel())
    total = torch.zeros_like(x)
    if width == 0:
        return total
    positions = torch.arange(length, device=x.device)
    last = torch.where(first, positions, 0).cummax(dim=0).values
    if x.numel() * width <= UNFOLDED_CONVOLUTION_LIMIT and not isinstance(
        x, RationalTensor
    ):
        lags = torch.arange(width, device=x.device)
        previous = positions[:, None] - lags
        active = previous >= last[:, None]
        if count is not None:
            active = active & (lags < count)
        indices = previous.clamp_min(0).reshape(-1)
        values = x.index_select(-1, indices).reshape(*x.shape, width)
        products = _fir_product(values, taps[:width], active)
        for term, mask in zip(products.unbind(-1), active.unbind(-1), strict=True):
            total = torch.where(mask, total + term, total)
        return total
    # The fallback needs only one signal-sized product at a time. Rational
    # arithmetic uses this path and keeps each original addition explicit.
    for lag, tap in enumerate(taps[:width].unbind()):
        previous = positions - lag
        active = previous >= last
        if count is not None:
            active = active & (lag < count)
        values = x.index_select(-1, previous.clamp_min(0))
        total = torch.where(active, total + _fir_product(values, tap, active), total)
    return total


def segmented_fir(
    signal: torch.Tensor,
    taps: torch.Tensor,
    starts: torch.Tensor,
    count: torch.Tensor | None = None,
    *,
    axis: int = -1,
    transpose: bool = False,
) -> torch.Tensor:
    r"""Apply a causal FIR filter that starts at rest in each segment.

    If :math:`s(t)` is the start of the segment containing :math:`t`, the
    output at :math:`t` is :math:`\sum_{j=0}^{t-s(t)} b_j x_{t-j}`,
    with the sum limited by the number of coefficients. The transpose
    applies the same law in reverse time. Autodiff with respect to the
    signal gives that transpose, and with respect to the coefficients
    gives correlations over the same within-segment pairs.

    Parameters
    ----------
    signal : torch.Tensor
        The real samples.
    taps : torch.Tensor
        The real coefficient vector, shared over all other axes.
    starts : torch.Tensor
        A Boolean vector marking segment starts. The first sample is
        always a start regardless of its marker.
    count : torch.Tensor or None
        An optional integer scalar giving the length of the active prefix
        of ``taps``. The default uses every coefficient.
    axis : int
        The time axis of ``signal``.
    transpose : bool
        Apply the transposed map of the filter within each segment.

    Returns
    -------
    torch.Tensor
        The filtered samples, in the shape of ``signal``.

    Raises
    ------
    SignalError
        If the axis, operands or active coefficient count do not align.
    """
    position = _axis(signal, axis)
    if (
        taps.dim() != 1
        or not taps.is_floating_point()
        or not signal.is_floating_point()
    ):
        raise SignalError(
            "segmented FIR takes real samples and a real coefficient vector"
        )
    if starts.dtype != torch.bool or starts.shape != (signal.shape[position],):
        raise SignalError("segment starts must be a Boolean vector on the time axis")
    if starts.device != signal.device or taps.device != signal.device:
        raise SignalError(
            "the samples, coefficients and segment starts need one device"
        )
    if count is not None:
        if count.dim() or count.dtype != torch.int64 or count.device != signal.device:
            raise SignalError(
                "the active coefficient count must be an integer scalar on the signal device"
            )
        demand(
            (count >= 0) & (count <= taps.numel()),
            lambda: SignalError("the active coefficient count must fit the tap vector"),
        )
    dtype = _dtype_of(signal, taps)
    x = signal.to(dtype)
    time_last = position == x.dim() - 1
    if not time_last:
        x = x.movedim(position, -1)
    coefficients = taps.to(dtype)
    operands = (
        (x, coefficients, starts) if count is None else (x, coefficients, starts, count)
    )
    if (
        x.device.type == "cpu"
        and dtype == torch.float64
        and not (
            torch.is_grad_enabled() and (x.requires_grad or coefficients.requires_grad)
        )
        and all(
            type(value) is torch.Tensor
            and value.layout == torch.strided
            and not value.is_neg()
            and not is_functorch_wrapped_tensor(value)
            for value in operands
        )
        and torch.autograd.forward_ad.unpack_dual(x).tangent is None
        and torch.autograd.forward_ad.unpack_dual(coefficients).tangent is None
        and _native_fir_operator() is not None
    ):
        filtered = opaque_call(
            _run_native_fir, x, coefficients, starts, count, transpose
        )
    elif transpose:
        starts = torch.cat((starts[:1], starts[1:].flip(0)))
        filtered = _segmented_fir_last(x.flip(-1), coefficients, starts, count).flip(-1)
    else:
        filtered = _segmented_fir_last(x, coefficients, starts, count)
    return filtered if time_last else filtered.movedim(-1, position)


def lfilter(
    numerator: torch.Tensor,
    denominator: torch.Tensor,
    signal: torch.Tensor,
    axis: int = -1,
    initial: torch.Tensor | None = None,
) -> torch.Tensor:
    """Filter along an axis by a rational transfer function, as SciPy's.

    .. math::

        a_0 y_t = \\sum_{j=0}^{q} b_j x_{t-j} - \\sum_{j=1}^{p} a_j y_{t-j}

    Parameters
    ----------
    numerator : torch.Tensor
        ``b``: a vector, or one filter per channel as a tensor of the
        signal's rank with the coefficient axis at ``axis``.
    denominator : torch.Tensor
        ``a``, aligned as ``b``, with ``a[0] != 0``; ``[1]`` gives an FIR
        filter.
    signal : torch.Tensor
        The samples, filtered along ``axis`` and broadcast over the rest.
    axis : int
        The time axis.
    initial : torch.Tensor or None
        The initial state of the transposed direct form II (SciPy's
        ``zi``): ``max(len(a), len(b)) - 1`` entries along ``axis``, or a
        vector of them; ``None`` starts at rest.

    Returns
    -------
    torch.Tensor
        The filtered samples.

    Raises
    ------
    SignalError
        If the coefficients are malformed or an argument does not align.
    """
    position = _axis(signal, axis)
    b, a = _normalized(
        _coefficient_rows(numerator, position, signal.dim()),
        _coefficient_rows(denominator, position, signal.dim()),
    )
    state = (
        None if initial is None else _coefficient_rows(initial, position, signal.dim())
    )
    if position == signal.ndim - 1:
        return _filter_last(b, a, signal, state)
    moved = signal.movedim(position, -1)
    return _filter_last(b, a, moved, state).movedim(-1, position)


def lfilter_zi(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """The steady-state initial state for a unit step, as SciPy's ``lfilter_zi``.

    Parameters
    ----------
    numerator, denominator : torch.Tensor
        ``b`` and ``a``.

    Returns
    -------
    torch.Tensor
        ``zi`` with ``lfilter(b, a, ones, zi=zi) == ones * sum(b) / sum(a)``.

    Raises
    ------
    SignalError
        If the coefficients are malformed or the filter has a pole at one,
        where no steady state exists.
    """
    b, a = _normalized(numerator, denominator)
    return _steady_state(b, a)


def _steady_state(b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """The step steady state of normalized coefficients, batched.

    Parameters
    ----------
    b, a : torch.Tensor
        Normalized coefficients, last axis ``n``.

    Returns
    -------
    torch.Tensor
        ``(..., n - 1)`` states solving ``(I - A) z = B``.

    Raises
    ------
    SignalError
        If a filter has a pole at one.
    """
    order = b.shape[-1] - 1
    if order == 0:
        return b[..., :0]
    state, drive = _state_space(b, a)
    system = torch.eye(order, dtype=b.dtype, device=b.device) - state
    solution, info = torch.linalg.solve_ex(system, drive)
    demand(
        info == 0,
        lambda: SignalError("the filter has a pole at z = 1 and no step steady state"),
    )
    return solution


def _odd_extension(value: torch.Tensor, count: int) -> torch.Tensor:
    """Extend the last axis by point reflection about each end.

    Parameters
    ----------
    value : torch.Tensor
        Samples, time last.
    count : int
        Samples added at each end.

    Returns
    -------
    torch.Tensor
        The extended samples.
    """
    left = 2 * value[..., :1] - value[..., 1 : count + 1].flip(-1)
    right = 2 * value[..., -1:] - value[..., -count - 1 : -1].flip(-1)
    return torch.cat((left, value, right), dim=-1)


def _even_extension(value: torch.Tensor, count: int) -> torch.Tensor:
    """Extend the last axis by mirror reflection about each end.

    Parameters
    ----------
    value : torch.Tensor
        Samples, time last.
    count : int
        Samples added at each end.

    Returns
    -------
    torch.Tensor
        The extended samples.
    """
    left = value[..., 1 : count + 1].flip(-1)
    right = value[..., -count - 1 : -1].flip(-1)
    return torch.cat((left, value, right), dim=-1)


def _constant_extension(value: torch.Tensor, count: int) -> torch.Tensor:
    """Extend the last axis by repeating each end sample.

    Parameters
    ----------
    value : torch.Tensor
        Samples, time last.
    count : int
        Samples added at each end.

    Returns
    -------
    torch.Tensor
        The extended samples.
    """
    left = value[..., :1].expand(*value.shape[:-1], count)
    right = value[..., -1:].expand(*value.shape[:-1], count)
    return torch.cat((left, value, right), dim=-1)


def filtfilt(
    numerator: torch.Tensor,
    denominator: torch.Tensor,
    signal: torch.Tensor,
    axis: int = -1,
    padtype: PadType = "odd",
    padlen: int | None = None,
) -> torch.Tensor:
    """Zero-phase filtering forward and backward, as ``scipy.signal.filtfilt``.

    The signal is extended at both ends (``padtype``), filtered forward from
    the step steady state scaled by its first sample, filtered backward
    from the steady state scaled by the last forward output, and trimmed.
    The gain is :math:`|H(e^{i\\omega})|^2` and the phase zero.

    Parameters
    ----------
    numerator, denominator : torch.Tensor
        ``b`` and ``a``.
    signal : torch.Tensor
        The samples.
    axis : int
        The time axis.
    padtype : PadType
        ``odd`` (SciPy's default), ``even``, ``constant`` or ``none``.
    padlen : int or None
        Samples added at each end; ``3 * max(len(a), len(b))`` by
        default, as SciPy's.

    Returns
    -------
    torch.Tensor
        The filtered samples.

    Raises
    ------
    SignalError
        If the padding is longer than the signal allows, negative, or of
        an unknown type.
    """
    position = _axis(signal, axis)
    b, a = _normalized(
        _coefficient_rows(numerator, position, signal.dim()),
        _coefficient_rows(denominator, position, signal.dim()),
    )
    moved = signal.movedim(position, -1)
    length = moved.shape[-1]
    count = 3 * b.shape[-1] if padlen is None else padlen
    if padtype == "none":
        count = 0
    if count < 0:
        raise SignalError("the padding length must be nonnegative")
    if count >= length:
        raise SignalError(
            f"the padding length {count} must be less than the signal length {length}"
        )
    extensions = {
        "odd": _odd_extension,
        "even": _even_extension,
        "constant": _constant_extension,
    }
    if padtype not in (*extensions, "none"):
        raise SignalError(
            f"unknown padding {padtype!r}; the paddings are odd, even, constant, none"
        )
    extended = moved if count == 0 else extensions[padtype](moved, count)
    steady = _steady_state(b, a)
    forward = _filter_last(b, a, extended, steady * extended[..., :1])
    backward = _filter_last(b, a, forward.flip(-1), steady * forward[..., -1:])
    result = backward.flip(-1)
    if count:
        result = result[..., count:-count]
    return result.movedim(-1, position)


def sosfilt(
    sections: torch.Tensor, signal: torch.Tensor, axis: int = -1
) -> torch.Tensor:
    """Filter by a cascade of second-order sections, as ``scipy.signal.sosfilt``.

    Parameters
    ----------
    sections : torch.Tensor
        ``(S, 6)`` rows ``[b0, b1, b2, a0, a1, a2]``.
    signal : torch.Tensor
        The samples.
    axis : int
        The time axis.

    Returns
    -------
    torch.Tensor
        The filtered samples.

    Raises
    ------
    SignalError
        If the sections are not an ``(S, 6)`` matrix.
    """
    if sections.dim() != 2 or sections.shape[-1] != 6:
        raise SignalError("second-order sections are an (S, 6) matrix")
    out = signal
    for row in range(sections.shape[0]):
        out = lfilter(sections[row, :3], sections[row, 3:], out, axis)
    return out


def sosfiltfilt(
    sections: torch.Tensor,
    signal: torch.Tensor,
    axis: int = -1,
    padtype: PadType = "odd",
    padlen: int | None = None,
) -> torch.Tensor:
    """Zero-phase filtering by second-order sections, as ``scipy.signal.sosfiltfilt``.

    Parameters
    ----------
    sections : torch.Tensor
        ``(S, 6)`` second-order sections.
    signal : torch.Tensor
        The samples.
    axis : int
        The time axis.
    padtype : PadType
        The end extension.
    padlen : int or None
        Samples added at each end; SciPy's default
        ``3 * (2 S + 1 - min(#zero b2, #zero a2))``.

    Returns
    -------
    torch.Tensor
        The filtered samples.

    Raises
    ------
    SignalError
        If the sections are malformed or the padding too long.
    """
    if sections.dim() != 2 or sections.shape[-1] != 6:
        raise SignalError("second-order sections are an (S, 6) matrix")
    position = _axis(signal, axis)
    moved = signal.movedim(position, -1)
    length = moved.shape[-1]
    if padlen is None:
        trailing = min(
            int((sections[:, 2] == 0).sum()), int((sections[:, 5] == 0).sum())
        )
        padlen = 3 * (2 * sections.shape[0] + 1 - trailing)
    count = 0 if padtype == "none" else padlen
    if count >= length:
        raise SignalError(
            f"the padding length {count} must be less than the signal length {length}"
        )
    extensions = {
        "odd": _odd_extension,
        "even": _even_extension,
        "constant": _constant_extension,
    }
    if padtype not in (*extensions, "none"):
        raise SignalError(
            f"unknown padding {padtype!r}; the paddings are odd, even, constant, none"
        )
    extended = moved if count == 0 else extensions[padtype](moved, count)
    steady = torch.stack(
        [
            lfilter_zi(sections[row, :3], sections[row, 3:])
            for row in range(sections.shape[0])
        ]
    )
    out = extended
    first = out[..., :1]
    for row in range(sections.shape[0]):
        out = lfilter(
            sections[row, :3], sections[row, 3:], out, -1, steady[row] * first
        )
        first = first * sections[row, :3].sum() / sections[row, 3:].sum()
    out = out.flip(-1)
    last = out[..., :1]
    for row in range(sections.shape[0]):
        out = lfilter(sections[row, :3], sections[row, 3:], out, -1, steady[row] * last)
        last = last * sections[row, :3].sum() / sections[row, 3:].sum()
    result = out.flip(-1)
    if count:
        result = result[..., count:-count]
    return result.movedim(-1, position)


# ---------------------------------------------------------------------------
# rational resampling
# ---------------------------------------------------------------------------


def resample_length(length: int, up: int, down: int) -> int:
    """The output length of `resample_poly`, ``ceil(length * up / down)``.

    Parameters
    ----------
    length : int
        Input samples.
    up, down : int
        The rate ratio, before reduction to lowest terms.

    Returns
    -------
    int
        Output samples.

    Raises
    ------
    SignalError
        If a factor is not positive.
    """
    if up < 1 or down < 1:
        raise SignalError("resampling factors must be positive")
    divisor = math.gcd(up, down)
    up, down = up // divisor, down // divisor
    return -(-length * up // down)


def resample_poly(
    signal: torch.Tensor,
    up: int,
    down: int,
    taps: torch.Tensor,
    axis: int = -1,
) -> torch.Tensor:
    """Polyphase rational resampling, as ``scipy.signal.resample_poly``.

    The signal is upsampled by ``up`` (zeros inserted), filtered by
    ``up * taps`` and decimated by ``down``, the factors reduced to lowest
    terms, with the output aligned to the center of the filter as SciPy
    aligns it (``padtype="constant"``, zero extension).

    Parameters
    ----------
    signal : torch.Tensor
        The samples.
    up, down : int
        The rate ratio.
    taps : torch.Tensor
        The anti-aliasing FIR filter, designed at the upsampled rate.
    axis : int
        The time axis.

    Returns
    -------
    torch.Tensor
        ``ceil(len * up / down)`` samples along the axis.

    Raises
    ------
    SignalError
        If a factor is not positive or the taps are not a nonempty vector.
    """
    out_length = resample_length(signal.shape[_axis(signal, axis)], up, down)
    divisor = math.gcd(up, down)
    up, down = up // divisor, down // divisor
    if taps.dim() != 1 or taps.numel() == 0:
        raise SignalError("resampling taps are a nonempty vector")
    position = _axis(signal, axis)
    if up == down == 1:
        return signal
    dtype = _dtype_of(signal, taps)
    moved = signal.to(dtype).movedim(position, -1)
    length = moved.shape[-1]
    filter_ = taps.to(dtype) * up
    half = (filter_.numel() - 1) // 2
    pre_pad = down - half % down
    pre_remove = (half + pre_pad) // down
    post_pad = 0
    while (
        _upfirdn_length(filter_.numel() + pre_pad + post_pad, length, up, down)
        < out_length + pre_remove
    ):
        post_pad += 1
    filter_ = torch.nn.functional.pad(filter_, (pre_pad, post_pad))
    stuffed = torch.zeros(
        *moved.shape[:-1], (length - 1) * up + 1, dtype=dtype, device=moved.device
    )
    stuffed[..., ::up] = moved
    rows = stuffed.reshape(-1, stuffed.shape[-1])
    full = _full_convolution(rows, filter_[None], "auto")
    decimated = full[..., ::down]
    kept = decimated[..., pre_remove : pre_remove + out_length]
    return kept.reshape(*moved.shape[:-1], out_length).movedim(-1, position)


def _upfirdn_length(taps: int, length: int, up: int, down: int) -> int:
    """The output length of SciPy's ``upfirdn``.

    Parameters
    ----------
    taps : int
        Filter length.
    length : int
        Input length.
    up, down : int
        The factors.

    Returns
    -------
    int
        ``((length - 1) * up + taps - 1) // down + 1``.
    """
    return ((length - 1) * up + taps - 1) // down + 1


# ---------------------------------------------------------------------------
# windows
# ---------------------------------------------------------------------------


def window(
    name: WindowName,
    length: int,
    *,
    symmetric: bool = True,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """A classical data window, as ``scipy.signal.windows``.

    Parameters
    ----------
    name : WindowName
        ``hann``, ``hamming``, ``blackman``, ``bartlett`` or ``boxcar``.
    length : int
        The number of samples.
    symmetric : bool
        A symmetric window (filter design) or, when false, a periodic one
        (spectral analysis, SciPy's ``sym=False`` and ``get_window``).
    dtype : torch.dtype or None
        The real dtype.

    Returns
    -------
    torch.Tensor
        ``length`` samples.

    Raises
    ------
    SignalError
        If the name is unknown or the length not positive.
    """
    if name not in ("hann", "hamming", "blackman", "bartlett", "boxcar"):
        raise SignalError(
            f"unknown window {name!r}; the windows are hann, hamming, blackman, "
            "bartlett, boxcar"
        )
    if length < 1:
        raise SignalError("a window length must be positive")
    values = getattr(scipy_windows, name)(length, sym=symmetric)
    return torch.as_tensor(np.array(values), dtype=dtype or torch.get_default_dtype())


def kaiser(
    length: int,
    beta: float,
    *,
    symmetric: bool = True,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """The Kaiser window, as ``scipy.signal.windows.kaiser``.

    Parameters
    ----------
    length : int
        The number of samples.
    beta : float
        The shape parameter, nonnegative.
    symmetric : bool
        Symmetric or periodic.
    dtype : torch.dtype or None
        The real dtype.

    Returns
    -------
    torch.Tensor
        ``length`` samples.

    Raises
    ------
    SignalError
        If the length is not positive or ``beta`` negative.
    """
    if length < 1:
        raise SignalError("a window length must be positive")
    if not beta >= 0:
        raise SignalError("the Kaiser shape parameter must be nonnegative")
    values = scipy_windows.kaiser(length, beta, sym=symmetric)
    return torch.as_tensor(np.array(values), dtype=dtype or torch.get_default_dtype())


def dpss(
    length: int,
    half_bandwidth: float,
    count: int,
    *,
    symmetric: bool = True,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Discrete prolate spheroidal (Slepian) sequences, as SciPy's ``dpss``.

    The tapers of Thomson's multitaper estimator: the ``count``
    sequences of ``length`` samples most concentrated in the band
    ``|f| < half_bandwidth / length``, unit-energy, ordered by
    concentration.

    Parameters
    ----------
    length : int
        Samples per taper.
    half_bandwidth : float
        The time-half-bandwidth product ``NW``, positive and below
        ``length / 2``.
    count : int
        How many tapers, between one and ``length``.
    symmetric : bool
        Symmetric or periodic tapers.
    dtype : torch.dtype or None
        The real dtype.

    Returns
    -------
    torch.Tensor
        ``(count, length)``.

    Raises
    ------
    SignalError
        If an argument is outside its range.
    """
    if length < 1:
        raise SignalError("a taper length must be positive")
    if not 0 < half_bandwidth < length / 2:
        raise SignalError("the time-half-bandwidth product must be in (0, length / 2)")
    if not 1 <= count <= length:
        raise SignalError("the taper count must be between one and the length")
    values = scipy_windows.dpss(length, half_bandwidth, count, sym=symmetric)
    return torch.as_tensor(np.array(values), dtype=dtype or torch.get_default_dtype())


__all__ = [
    "DIRECT_CONVOLUTION_LIMIT",
    "ConvolutionMethod",
    "ConvolutionMode",
    "Norm",
    "PadType",
    "SignalError",
    "WindowName",
    "analytic",
    "convolution_length",
    "convolve",
    "correlate",
    "dft",
    "dft_frequencies",
    "dpss",
    "filtfilt",
    "idft",
    "irdft",
    "kaiser",
    "lfilter",
    "segmented_fir",
    "lfilter_zi",
    "rdft",
    "rdft_frequencies",
    "resample_length",
    "resample_poly",
    "sosfilt",
    "sosfiltfilt",
    "window",
]
