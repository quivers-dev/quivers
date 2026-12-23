"""Signal kernels against NumPy and SciPy, with gradients and rejections.

Every comparison pins its tolerance; the reference is the SciPy or NumPy
function of the same name evaluated in float64.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
import scipy.signal as ss
import torch

from quivers._traced import TracedGraph, trace
from quivers.core import signal as S

_RNG = np.random.default_rng(20261215)
_X = _RNG.standard_normal((3, 4, 300))
_XC = _X + 1j * _RNG.standard_normal(_X.shape)
_K = _RNG.standard_normal(37)
_KC = _K + 1j * _RNG.standard_normal(_K.shape)

#: A well-conditioned low-order filter (Butterworth low-pass, order 3) and
#: an eighth-order band-pass whose transfer-function form is ill-conditioned.
_Pair = tuple[np.ndarray, np.ndarray]
_LOW_B, _LOW_A = cast("_Pair", ss.butter(3, 0.2))
_BAND_B, _BAND_A = cast("_Pair", ss.butter(4, [0.1, 0.2], btype="band"))
_SOS = cast("np.ndarray", ss.butter(6, [0.05, 0.3], btype="band", output="sos"))


def _t(value: np.ndarray, grad: bool = False) -> torch.Tensor:
    return torch.tensor(
        value,
        dtype=torch.complex128 if np.iscomplexobj(value) else torch.float64,
        requires_grad=grad,
    )


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("method", ["direct", "fft", "auto"])
@pytest.mark.parametrize("complex_", [False, True])
def test_convolve_and_correlate_match_scipy(mode, method, complex_):
    x, k = (_XC, _KC) if complex_ else (_X, _K)
    got = S.convolve(_t(x), _t(k), -1, mode, method).numpy()
    np.testing.assert_allclose(
        got, ss.convolve(x, k[None, None], mode=mode), rtol=0, atol=1e-12
    )
    got = S.correlate(_t(x), _t(k), -1, mode, method).numpy()
    np.testing.assert_allclose(
        got, ss.correlate(x, k[None, None], mode=mode), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("width", [1, 4, 9])
def test_single_row_padding_matches_explicit_padding(monkeypatch, mode, width):
    signal = _t(_X[0, 0, :32], True)
    kernel = _t(_K[:width], True)
    expected = S.convolve(signal, kernel, mode=mode, method="direct")
    padding = []
    conv1d = torch.nn.functional.conv1d

    def record(*args, **kwargs):
        padding.append(kwargs.get("padding", 0))
        return conv1d(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "conv1d", record)
    with torch.no_grad():
        actual = S.convolve(signal, kernel, mode=mode, method="direct")
    assert padding == [width - 1]
    assert actual.stride() == expected.stride()
    assert torch.equal(actual, expected)
    gradients = torch.autograd.grad(expected.sum(), (signal, kernel), retain_graph=True)
    with torch.no_grad():
        signal.add_(1)
    torch.testing.assert_close(
        torch.autograd.grad(expected.sum(), (signal, kernel)), gradients, rtol=0, atol=0
    )


def test_shared_real_fft_preserves_values_and_forward_derivatives(monkeypatch):
    signal = _t(_RNG.standard_normal((9, 8000)))[:, 2:]
    kernel = _t(_RNG.standard_normal(1027))
    reference = S.convolve(signal, kernel, method="fft")
    calls = []
    fft = S._real_fft_shared_forward

    def recording(*operands):
        calls.append(operands[0].stride())
        return fft(*operands)

    monkeypatch.setattr(S, "_real_fft_shared_forward", recording)
    with torch.no_grad():
        actual = S.convolve(signal, kernel, method="fft")
        with torch.autograd.forward_ad.dual_level():
            signal_dual = torch.autograd.forward_ad.make_dual(
                signal, torch.ones_like(signal)
            )
            result = S.convolve(signal_dual, kernel, method="fft")
            primal, tangent = torch.autograd.forward_ad.unpack_dual(result)
    expected_tangent = S.convolve(torch.ones_like(signal), kernel, method="fft")
    torch.testing.assert_close(actual, reference, rtol=0.0, atol=0.0)
    torch.testing.assert_close(primal, reference, rtol=0.0, atol=0.0)
    torch.testing.assert_close(tangent, expected_tangent, rtol=0.0, atol=0.0)
    assert calls == [signal.stride(), signal.stride()]


def test_contiguous_shared_fft_replays_live_operands_exactly() -> None:
    generator = torch.Generator().manual_seed(549)
    signal = torch.randn(24, 3073, generator=generator, dtype=torch.float64)
    kernel = torch.randn(1001, generator=generator, dtype=torch.float64)
    total = signal.shape[-1] + kernel.shape[-1] - 1
    size = S._fast_length(total)

    def reference(rows, taps):
        product = torch.fft.rfft(rows, n=size) * torch.fft.rfft(taps, n=size)
        return torch.fft.irfft(product, n=size)[..., :total]

    def convolve(rows, taps):
        return S.convolve(rows, taps, method="fft")

    with torch.no_grad():
        first, graph = trace(convolve, (signal, kernel))
        assert isinstance(graph, TracedGraph)
        assert S._real_fft_shared_forward in graph.graph.__globals__.values()
        assert torch.equal(
            first.view(torch.int64), reference(signal, kernel).view(torch.int64)
        )

        signal[0, 0] *= 0.5
        kernel[0] += 1.0
        versions = signal._version, kernel._version
        actual = graph.call((signal, kernel))
        expected = reference(signal, kernel)
        assert isinstance(actual, torch.Tensor)
        assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))
        assert actual.stride() == expected.stride()
        assert actual._version == expected._version
        assert (signal._version, kernel._version) == versions

    signal.requires_grad_()
    kernel.requires_grad_()
    actual_gradient = torch.autograd.grad(
        convolve(signal, kernel).square().sum(), (signal, kernel)
    )
    expected_gradient = torch.autograd.grad(
        reference(signal, kernel).square().sum(), (signal, kernel)
    )
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("longer_kernel", [False, True])
def test_tiled_direct_convolution_preserves_windows_and_gradients(
    monkeypatch, mode, longer_kernel
):
    width, taps = (4, 13) if longer_kernel else (13, 4)
    x = _t(_RNG.standard_normal((2, 3, width)), True)
    h = _t(_RNG.standard_normal((1, 3, taps)), True)
    expected = S.convolve(x, h, -1, mode, "direct")
    expected_scipy = np.stack(
        [
            np.stack(
                [
                    ss.convolve(
                        x.detach().numpy()[row, col],
                        h.detach().numpy()[0, col],
                        mode=mode,
                    )
                    for col in range(3)
                ]
            )
            for row in range(2)
        ]
    )
    limit = 19
    monkeypatch.setattr(S, "UNFOLDED_CONVOLUTION_LIMIT", 1)
    monkeypatch.setattr(S, "_TILED_CONVOLUTION_LIMIT", limit)
    native = torch.nn.functional.conv1d
    workspaces = []

    def observed(signal, weight, *args, **kwargs):
        rows = signal.shape[0] * kwargs.get("groups", 1)
        taps_ = weight.shape[-1]
        workspaces.append(rows * taps_ * (signal.shape[-1] - taps_ + 1))
        return native(signal, weight, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "conv1d", observed)
    actual = S.convolve(x, h, -1, mode, "direct")
    assert len(workspaces) > 1
    assert max(workspaces) <= limit
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        actual.detach().numpy(), expected_scipy, rtol=0, atol=1e-12
    )
    cotangent = _t(_RNG.standard_normal(tuple(actual.shape)))
    actual_gradients = torch.autograd.grad(actual, (x, h), cotangent)
    expected_gradients = torch.autograd.grad(expected, (x, h), cotangent)
    torch.testing.assert_close(
        actual_gradients, expected_gradients, rtol=1e-12, atol=1e-12
    )


def test_valid_convolution_with_a_longer_kernel_commutes():
    got = S.convolve(_t(_K), _t(_X[0, 0]), -1, "valid").numpy()
    np.testing.assert_allclose(got, ss.convolve(_K, _X[0, 0], mode="valid"), atol=1e-12)


@pytest.mark.parametrize("method", ["direct", "fft"])
def test_convolution_along_an_inner_axis_with_broadcast_kernel(method):
    kernel = _RNG.standard_normal((1, 3, 1))
    got = S.convolve(_t(_X), _t(kernel), 1, "same", method).numpy()
    np.testing.assert_allclose(got, ss.convolve(_X, kernel, mode="same"), atol=1e-12)


def test_per_channel_kernels_equal_looped_convolutions():
    kernels = _RNG.standard_normal((3, 4, 9))
    got = S.convolve(_t(_X), _t(kernels), -1, "full").numpy()
    for i in range(3):
        for j in range(4):
            np.testing.assert_allclose(
                got[i, j], np.convolve(_X[i, j], kernels[i, j]), atol=1e-12
            )


@pytest.mark.parametrize(
    "b,a",
    [(_LOW_B, _LOW_A), (_BAND_B, _BAND_A), ([0.5, 0.5], [1.0]), ([1.0], [1.0, -0.9])],
)
@pytest.mark.parametrize("complex_", [False, True])
def test_lfilter_matches_scipy_with_and_without_initial_state(b, a, complex_):
    x = _XC if complex_ else _X
    np.testing.assert_allclose(
        S.lfilter(_t(np.asarray(b, float)), _t(np.asarray(a, float)), _t(x)).numpy(),
        ss.lfilter(b, a, x),
        rtol=0,
        atol=1e-12,
    )
    zi = _RNG.standard_normal((3, 4, max(len(a), len(b)) - 1))
    np.testing.assert_allclose(
        S.lfilter(
            _t(np.asarray(b, float)), _t(np.asarray(a, float)), _t(x), -1, _t(zi)
        ).numpy(),
        ss.lfilter(b, a, x, zi=zi)[0],
        rtol=0,
        atol=1e-12,
    )


def test_lfilter_normalizes_by_the_leading_denominator():
    got = S.lfilter(_t(2 * _LOW_B), _t(2 * _LOW_A), _t(_X)).numpy()
    np.testing.assert_allclose(got, ss.lfilter(_LOW_B, _LOW_A, _X), atol=1e-12)


def test_lfilter_along_an_inner_axis_and_per_channel_filters():
    np.testing.assert_allclose(
        S.lfilter(_t(_LOW_B), _t(_LOW_A), _t(_X), 1).numpy(),
        ss.lfilter(_LOW_B, _LOW_A, _X, axis=1),
        atol=1e-12,
    )
    poles = _RNG.uniform(-0.9, 0.9, size=(3, 1, 1))
    a = np.concatenate([np.ones((3, 1, 1)), -poles], axis=-1)
    b = np.ones((3, 1, 1))
    got = S.lfilter(_t(b), _t(a), _t(_X)).numpy()
    for i in range(3):
        np.testing.assert_allclose(
            got[i], ss.lfilter([1.0], a[i, 0], _X[i]), atol=1e-12
        )


def test_lfilter_zi_matches_scipy_and_is_a_step_steady_state():
    zi = S.lfilter_zi(_t(_LOW_B), _t(_LOW_A))
    np.testing.assert_allclose(zi.numpy(), ss.lfilter_zi(_LOW_B, _LOW_A), atol=1e-14)
    step = S.lfilter(
        _t(_LOW_B), _t(_LOW_A), torch.ones(50, dtype=torch.float64), -1, zi
    )
    np.testing.assert_allclose(
        step.numpy(), np.full(50, _LOW_B.sum() / _LOW_A.sum()), atol=1e-13
    )


@pytest.mark.parametrize("padtype", ["odd", "even", "constant", "none"])
def test_filtfilt_matches_scipy(padtype: S.PadType):
    scipy_pad = cast("str", None if padtype == "none" else padtype)
    np.testing.assert_allclose(
        S.filtfilt(_t(_LOW_B), _t(_LOW_A), _t(_X), -1, padtype).numpy(),
        ss.filtfilt(_LOW_B, _LOW_A, _X, padtype=scipy_pad),
        rtol=0,
        atol=1e-12,
    )
    # the band-pass transfer function amplifies the rounding of its
    # steady state; the pinned bound reflects its condition, not a drift
    np.testing.assert_allclose(
        S.filtfilt(_t(_BAND_B), _t(_BAND_A), _t(_X), -1, padtype).numpy(),
        ss.filtfilt(_BAND_B, _BAND_A, _X, padtype=scipy_pad),
        rtol=0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        S.filtfilt(_t(_LOW_B), _t(_LOW_A), _t(_X), -1, "odd", 17).numpy(),
        ss.filtfilt(_LOW_B, _LOW_A, _X, padlen=17),
        atol=1e-12,
    )


def test_second_order_sections_match_scipy():
    np.testing.assert_allclose(
        S.sosfilt(_t(_SOS), _t(_X)).numpy(), ss.sosfilt(_SOS, _X), atol=1e-12
    )
    np.testing.assert_allclose(
        S.sosfiltfilt(_t(_SOS), _t(_X)).numpy(), ss.sosfiltfilt(_SOS, _X), atol=1e-12
    )


@pytest.mark.parametrize("up,down", [(3, 2), (2, 3), (1, 4), (5, 1), (4, 6)])
def test_resample_poly_matches_scipy(up, down):
    taps = ss.firwin(61, 0.3)
    got = S.resample_poly(_t(_X), up, down, _t(taps)).numpy()
    expected = ss.resample_poly(_X, up, down, axis=-1, window=taps)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, atol=1e-12)
    assert S.resample_length(300, up, down) == expected.shape[-1]


@pytest.mark.parametrize("n", [None, 301, 512])
def test_analytic_signal_matches_hilbert(n):
    np.testing.assert_allclose(
        S.analytic(_t(_X), -1, n).numpy(),
        np.asarray(ss.hilbert(_X, N=n)),
        atol=1e-12,
    )


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
@pytest.mark.parametrize("n", [None, 128, 301])
def test_transforms_match_numpy(norm: S.Norm, n: int | None):
    np.testing.assert_allclose(
        S.dft(_t(_XC), -1, n, norm).numpy(), np.fft.fft(_XC, n, norm=norm), atol=1e-11
    )
    np.testing.assert_allclose(
        S.idft(_t(_XC), 1, n, norm).numpy(),
        np.fft.ifft(_XC, n, axis=1, norm=norm),
        atol=1e-11,
    )
    half = np.fft.rfft(_X, n, norm=norm)
    np.testing.assert_allclose(S.rdft(_t(_X), -1, n, norm).numpy(), half, atol=1e-11)
    length = n or 300
    np.testing.assert_allclose(
        S.irdft(_t(half), length, -1, norm).numpy(),
        np.fft.irfft(half, length, norm=norm),
        atol=1e-11,
    )


def test_frequencies_and_windows_match_numpy_and_scipy():
    for n in (1, 8, 9):
        np.testing.assert_allclose(
            S.dft_frequencies(n, 0.25).numpy(), np.fft.fftfreq(n, 0.25)
        )
        np.testing.assert_allclose(
            S.rdft_frequencies(n, 0.25).numpy(), np.fft.rfftfreq(n, 0.25)
        )
    for name in ("hann", "hamming", "blackman", "bartlett", "boxcar"):
        for sym in (True, False):
            np.testing.assert_allclose(
                S.window(name, 33, symmetric=sym).numpy(),
                ss.windows.get_window(name, 33, fftbins=not sym),
                atol=1e-15,
            )
    np.testing.assert_allclose(
        S.kaiser(40, 5.0).numpy(), ss.windows.kaiser(40, 5.0), atol=1e-15
    )
    np.testing.assert_allclose(
        S.dpss(128, 3.5, 6).numpy(), ss.windows.dpss(128, 3.5, 6), atol=1e-14
    )


# --------------------------------------------------------------------- gradients


def _short(complex_: bool = False, grad: bool = True) -> torch.Tensor:
    value = _XC[:2, :1, :40] if complex_ else _X[:2, :1, :40]
    return _t(value.copy(), grad)


@pytest.mark.parametrize("method", ["direct", "fft"])
@pytest.mark.parametrize("complex_", [False, True])
def test_convolution_gradients(method, complex_):
    kernel = _t((_KC if complex_ else _K)[:7].copy(), True)
    assert torch.autograd.gradcheck(
        lambda x, k: S.convolve(x, k, -1, "same", method), (_short(complex_), kernel)
    )
    assert torch.autograd.gradcheck(
        lambda x, k: S.correlate(x, k, -1, "valid", method), (_short(complex_), kernel)
    )


def test_fft_gradients_with_distinct_shared_batch_axes():
    """Each operand broadcasts along an axis the other owns."""
    samples = _t(_RNG.standard_normal((2, 5, 1)), True)
    kernel = _t(_RNG.standard_normal((1, 3, 4)), True)
    actual = S.convolve(samples, kernel, 1, "full", "fft")
    expected = S.convolve(samples, kernel, 1, "full", "direct")
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
    assert torch.autograd.gradcheck(
        lambda x, k: S.convolve(x, k, 1, "full", "fft"), (samples, kernel)
    )


@pytest.mark.parametrize("complex_", [False, True])
def test_lfilter_gradients_in_signal_coefficients_and_state(complex_):
    b = _t(_LOW_B.copy(), True)
    a = _t(_LOW_A.copy(), True)
    zi = _t(_RNG.standard_normal(3), True)
    assert torch.autograd.gradcheck(
        lambda b, a, x, zi: S.lfilter(b, a, x, -1, zi), (b, a, _short(complex_), zi)
    )
    assert torch.autograd.gradgradcheck(
        lambda b, a, x, zi: S.lfilter(b, a, x, -1, zi), (b, a, _short(complex_), zi)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fixed_vector_filter_matches_rows_and_their_adjoint(dtype):
    b, a = _t(_LOW_B).to(dtype), _t(_LOW_A).to(dtype)
    x = _t(_X[0, 0]).to(dtype)[::3].requires_grad_()
    assert not x.is_contiguous()
    actual = S.lfilter(b, a, x)
    expected = S.lfilter(b, a, x[None])[0]
    assert torch.equal(actual, expected)
    with torch.no_grad():
        assert torch.equal(S.lfilter(b, a, x), expected)
    gradients = []
    for output in (actual, expected):
        (first,) = torch.autograd.grad(output.square().sum(), x, create_graph=True)
        (second,) = torch.autograd.grad(first.sum(), x)
        gradients.append((first, second))
    torch.testing.assert_close(*gradients, rtol=0, atol=0)


def test_vector_filter_replay_can_differentiate_the_coefficients():
    b, a, x = _t(_LOW_B), _t(_LOW_A), _t(_X[0, 0], True)
    _, graph = trace(S.lfilter, (b, a, x))
    assert isinstance(graph, TracedGraph)
    b = (b * 1.25).requires_grad_()
    a = (a * 1.5).requires_grad_()
    actual = graph.replay((b, a, x))
    assert isinstance(actual, torch.Tensor)
    expected = S.lfilter(b, a, x[None])[0]
    assert torch.equal(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), (b, a, x)),
        torch.autograd.grad(expected.square().sum(), (b, a, x)),
        rtol=0,
        atol=0,
    )


def test_lfilter_gradient_of_per_channel_coefficients():
    a = _t(np.array([[[1.0, -0.5]], [[1.0, 0.3]]]), True)
    b = _t(np.array([[[1.0, 0.2]], [[0.5, 0.1]]]), True)
    assert torch.autograd.gradcheck(
        lambda b, a, x: S.lfilter(b, a, x), (b, a, _short())
    )


def test_zero_phase_and_resampling_gradients():
    b = _t(_LOW_B.copy(), True)
    a = _t(_LOW_A.copy(), True)
    assert torch.autograd.gradcheck(
        lambda b, a, x: S.filtfilt(b, a, x), (b, a, _short())
    )
    sos = _t(cast("np.ndarray", ss.butter(2, 0.3, output="sos")), True)
    assert torch.autograd.gradcheck(lambda s, x: S.sosfiltfilt(s, x), (sos, _short()))
    taps = _t(ss.firwin(9, 0.4), True)
    assert torch.autograd.gradcheck(
        lambda x, h: S.resample_poly(x, 3, 2, h), (_short(), taps)
    )


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_transform_and_analytic_gradients(norm: S.Norm):
    real, complex_ = _short(), _short(True)
    assert torch.autograd.gradcheck(lambda x: S.dft(x, -1, 48, norm), (complex_,))
    assert torch.autograd.gradcheck(lambda x: S.idft(x, -1, None, norm), (complex_,))
    assert torch.autograd.gradcheck(lambda x: S.rdft(x, -1, None, norm), (real,))
    half = _t(np.fft.rfft(_X[:2, :1, :40]), True)
    assert torch.autograd.gradcheck(lambda h: S.irdft(h, 40), (half,))
    assert torch.autograd.gradcheck(lambda x: S.analytic(x).abs(), (real,))


# --------------------------------------------------------------------- rejections


@pytest.mark.parametrize(
    "call",
    [
        lambda: S.convolve(_t(_X), _t(_K), -1, "middle"),  # pyright: ignore[reportArgumentType]
        lambda: S.convolve(_t(_X), _t(_K), -1, "full", "winograd"),  # pyright: ignore[reportArgumentType]
        lambda: S.convolve(_t(_X), _t(_K), 3),
        lambda: S.convolve(_t(_X), _t(_K[:0])),
        lambda: S.convolve(_t(_X), _t(_RNG.standard_normal((2, 4, 3)))),
        lambda: S.lfilter(_t(_LOW_B), _t(np.r_[0.0, _LOW_A[1:]]), _t(_X)),
        lambda: S.lfilter(_t(_LOW_B), _t(_LOW_A), _t(_X), -1, _t(np.zeros(2))),
        lambda: S.lfilter(_t(_LOW_B[None]), _t(_LOW_A), _t(_X)),
        lambda: S.filtfilt(_t(_LOW_B), _t(_LOW_A), _t(_X[..., :10])),
        lambda: S.filtfilt(_t(_LOW_B), _t(_LOW_A), _t(_X), -1, "wrap"),  # pyright: ignore[reportArgumentType]
        lambda: S.lfilter_zi(_t(np.array([1.0])), _t(np.array([1.0, -1.0]))),
        lambda: S.rdft(_t(_XC)),
        lambda: S.irdft(_t(np.fft.rfft(_X)), 302),
        lambda: S.dft(_t(_X), -1, 0),
        lambda: S.resample_poly(_t(_X), 0, 2, _t(_K)),
        lambda: S.resample_poly(_t(_X), 2, 3, _t(_K[:0])),
        lambda: S.analytic(_t(_XC)),
        lambda: S.dpss(64, 40.0, 3),
        lambda: S.dpss(64, 3.0, 0),
        lambda: S.window("triangle-ish", 8),  # pyright: ignore[reportArgumentType]
        lambda: S.kaiser(8, -1.0),
        lambda: S.dft_frequencies(8, 0.0),
    ],
)
def test_signal_kernels_refuse_arguments_outside_their_domain(call):
    with pytest.raises(S.SignalError):
        call()


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("workspace_limit", [0, 1 << 20])
def test_segmented_fir_values_and_gradients_on_strided_channels(
    monkeypatch, transpose, workspace_limit
):
    monkeypatch.setattr(S, "UNFOLDED_CONVOLUTION_LIMIT", workspace_limit)
    x = torch.arange(12, dtype=torch.float64).view(3, 4).T.requires_grad_()
    b = torch.tensor([0.5, 0.25, -0.75], dtype=x.dtype, requires_grad=True)
    starts = torch.tensor([False, False, True, False])
    zero = b.new_zeros(())
    matrix = torch.stack(
        [
            torch.stack(row)
            for row in (
                (b[0], zero, zero, zero),
                (b[1], b[0], zero, zero),
                (zero, zero, b[0], zero),
                (zero, zero, b[1], b[0]),
            )
        ]
    )
    expected = (matrix.T if transpose else matrix) @ x
    observed = S.segmented_fir(x, b, starts, axis=0, transpose=transpose)
    explicit = S.segmented_fir(
        x,
        b,
        starts | torch.tensor([True, False, False, False]),
        axis=0,
        transpose=transpose,
    )
    torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(explicit, observed, rtol=0.0, atol=0.0)
    seed = torch.arange(observed.numel(), dtype=x.dtype).view(observed.shape)
    actual_gradient = torch.autograd.grad(observed, (x, b), seed)
    expected_gradient = torch.autograd.grad(expected, (x, b), seed)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("native", [True, False])
def test_segmented_fir_preserves_tap_order_and_ignores_padded_nonfinite_taps(
    monkeypatch, native
):
    if not native:
        monkeypatch.setattr(S, "_native_fir_operator", lambda: None)
    x = torch.tensor([1e308, 1e308, -1e308, -1e308], dtype=torch.float64)
    b = torch.ones(4, dtype=x.dtype)
    starts = torch.tensor([True, False, False, False])
    expected = torch.tensor([1e308, float("inf"), 1e308, float("-inf")], dtype=x.dtype)
    torch.testing.assert_close(
        S.segmented_fir(x, b, starts), expected, rtol=0.0, atol=0.0
    )

    x = torch.tensor([float("inf"), 1.0, 3.0, 7.0], dtype=torch.float64)
    b = torch.tensor([1.0, 2.0, float("nan")], dtype=x.dtype)
    starts = torch.tensor([False, False, True, False])
    result = S.segmented_fir(x, b, starts, torch.tensor(2))
    expected = torch.tensor([float("inf"), float("inf"), 3.0, 13.0], dtype=x.dtype)
    torch.testing.assert_close(result, expected, rtol=0.0, atol=0.0)


def test_segmented_fir_keeps_forward_ad_with_the_native_backend_available():
    x = torch.tensor([1.0, 2.0, 5.0, 8.0], dtype=torch.float64)
    b = torch.tensor([1.0, 0.5], dtype=x.dtype)
    first = torch.tensor([False, False, True, False])
    with torch.no_grad(), torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
        result = S.segmented_fir(dual, b, first)
        primal, tangent = torch.autograd.forward_ad.unpack_dual(result)
    assert tangent is not None
    torch.testing.assert_close(
        primal, torch.tensor([1.0, 2.5, 5.0, 10.5], dtype=x.dtype), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        tangent, torch.tensor([1.0, 1.5, 1.0, 1.5], dtype=x.dtype), rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize("axis, length", [(1, 11), (-1, None), (0, 6)])
@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
def test_tiled_rdft_preserves_sample_axis_and_adjoint(monkeypatch, axis, length, norm):
    x = torch.arange(7 * 8 * 9, dtype=torch.float64).reshape(7, 8, 9).requires_grad_()
    monkeypatch.setattr(S, "_RFFT_SCRATCH", 128)

    def derivatives(y):
        (first,) = torch.autograd.grad(
            torch.view_as_real(y).square().sum(), x, create_graph=True
        )
        (second,) = torch.autograd.grad(first.sum(), x)
        return y, first, second

    actual = S.rdft(x, axis, length, norm)
    expected = torch.fft.rfft(x, n=length, dim=axis, norm=norm)
    cotangent = torch.randn_like(expected)
    for y in (actual, expected):
        assert y.requires_grad
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, cotangent, retain_graph=True),
        torch.autograd.grad(expected, x, cotangent, retain_graph=True),
    )
    torch.testing.assert_close(derivatives(actual), derivatives(expected))
