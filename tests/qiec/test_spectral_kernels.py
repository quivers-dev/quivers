"""Spectral kernels as QVR builtins: both runtimes, rules and refusals.

Each builtin is run on the reference machine and checked against NumPy or
SciPy at float64; a compiled program is checked against the reference
machine and differentiated; every rule refusal and every run-time domain
abort is checked by its code.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
import scipy.signal as ss
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.core import signal
from quivers.dsl import loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.effects.forward_plan import ForwardPlan, compiled_forward
from quivers.inference.trace import trace
from quivers.qiec import run_program
from quivers.qiec.kernel_application import run_kernel
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.tensor_kernels import KernelAbort

_RNG = np.random.default_rng(7)
_X = _RNG.standard_normal((3, 64))
_B, _A = (
    np.asarray(item)
    for item in cast("tuple[np.ndarray, np.ndarray]", ss.butter(3, 0.25))
)
_BL, _AL = ([float(v) for v in _B], [float(v) for v in _A])
_SOS = np.asarray(ss.butter(2, [0.1, 0.3], btype="band", output="sos"))

_SOURCE = f"""
define transform(x : Real[Fin 3, Fin 64]) : Complex[Fin 3, Fin 64] !{{}} =
    return dft(x, axis=1, norm="ortho")

define padded(x : Real[Fin 3, Fin 64]) : Complex[Fin 100, Fin 64] !{{}} =
    return idft(dft(x, axis=0, n=100), axis=0)

define round_trip(x : Real[Fin 3, Fin 64]) : Real[Fin 3, Fin 64] !{{}} =
    return irdft(rdft(x), n=64)

define half(x : Real[Fin 3, Fin 64]) : Complex[Fin 3, Fin 33] !{{}} =
    return rdft(x, norm="forward")

define grid() : Real[Fin 64] !{{}} =
    return dft_frequencies(n=64, spacing=0.004)

define half_grid() : Real[Fin 33] !{{}} =
    return rdft_frequencies(n=64, spacing=0.004)

define envelope(x : Real[Fin 3, Fin 64]) : Real[Fin 3, Fin 64] !{{}} =
    return abs(analytic(x))

define full(x : Real[Fin 3, Fin 64], k : Real[Fin 9]) : Real[Fin 3, Fin 72] !{{}} =
    return convolve(x, k, method="fft")

define same(x : Real[Fin 3, Fin 64], k : Real[Fin 9]) : Real[Fin 3, Fin 64] !{{}} =
    return correlate(x, k, mode="same", method="direct")

define valid(x : Real[Fin 3, Fin 64], k : Real[Fin 9]) : Real[Fin 3, Fin 56] !{{}} =
    return convolve(x, k, mode="valid")

define causal(x : Real[Fin 3, Fin 64]) : Real[Fin 3, Fin 64] !{{}} =
    return lfilter({_BL}, {_AL}, x)

define primed(x : Real[Fin 3, Fin 64], zi : Real[Fin 3]) : Real[Fin 3, Fin 64] !{{}} =
    return lfilter({_BL}, {_AL}, x, zi)

define steady() : Real[Fin 3] !{{}} =
    return lfilter_zi({_BL}, {_AL})

define zero_phase(x : Real[Fin 3, Fin 64]) : Real[Fin 3, Fin 64] !{{}} =
    return filtfilt({_BL}, {_AL}, x, padtype="even", padlen=20)

define sections(s : Real[Fin 2, Fin 6], x : Real[Fin 3, Fin 64]) : Real[Fin 3, Fin 64] !{{}} =
    return sosfiltfilt(s, x)

define cascade(s : Real[Fin 2, Fin 6], x : Real[Fin 3, Fin 64]) : Real[Fin 3, Fin 64] !{{}} =
    return sosfilt(s, x)

define resampled(x : Real[Fin 3, Fin 64], h : Real[Fin 31]) : Real[Fin 3, Fin 96] !{{}} =
    return resample_poly(x, h, up=3, down=2)

define windows() : Real[Fin 16] !{{}} =
    return taper(kind="hamming", length=16, symmetric=false) * kaiser_taper(length=16, beta=4.0)

define slepian() : Real[Fin 4, Fin 64] !{{}} =
    return dpss(length=64, half_bandwidth=2.5, count=4)
"""

_K = _RNG.standard_normal(9)
_TAPS = np.asarray(ss.firwin(31, 0.3))


@pytest.fixture(scope="module")
def compiled():
    return loads(_SOURCE)


def _value(compiled, name: str, *arguments) -> np.ndarray:
    return compiled.run(name, *arguments).value.detach().numpy()


def test_compiled_product_uses_the_worker_adjoint_before_a_frequency_slice(monkeypatch):
    from quivers.qiec import axis_kernels, loops, primitives

    calls = []
    product = axis_kernels._bounded_product
    limit = 3 * 2 * 1024 * 8

    def bounded(left, right):
        result = product(left, right, limit=limit)
        calls.append(type(result.grad_fn).__name__)
        return result

    monkeypatch.setattr(loops, "_BROADCAST_MUL", primitives._worker_product)
    monkeypatch.setattr(axis_kernels, "_PRODUCT_TILE_BYTES", limit)
    monkeypatch.setattr(axis_kernels, "_bounded_product", bounded)
    monkeypatch.setattr(signal, "_RFFT_SCRATCH", limit)
    model = _program("""
object Row : FinSet 8
object Samples : FinSet 1024
object K : FinSet 3
object One : FinSet 1
program density(x : Real[Fin Row, Fin Samples], h : Real[Fin K, Fin Samples]) : One -> One
    let s <- sample HalfNormal(scale=1.0)
    let t = for k : Fin K, i : Fin Row, j : Fin Samples. x[i, j] * h[k, j]
    let y = slice(rdft(t), 2, 4)
    let p = matmul(y, adjoint(y))
    let m = sum(abs(p[0] + p[1] + p[2]))
    observe w : Row <- Normal(loc=m, scale=s)
    return w
export density
""")
    x = torch.randn(8, 1024, dtype=torch.float64, requires_grad=True)
    h = torch.randn(3, 1024, dtype=x.dtype)
    s, w = x.new_tensor(40.0), x.new_zeros(8)
    y = torch.fft.rfft(x * h[:, None, :])[..., 2:6]
    m = (y @ y.mH).sum(0).abs().sum(-1)
    expected = torch.distributions.Normal(m, s).log_prob(w).sum()
    expected += torch.distributions.HalfNormal(x.new_tensor(1.0)).log_prob(s)
    (gradient,) = torch.autograd.grad(expected, x)
    for _ in range(2):
        calls.clear()
        score = model.log_joint(x.new_zeros(1, 1), {"x": x, "h": h, "s": s, "w": w})
        assert "_BroadcastProductBackward" in calls
        torch.testing.assert_close(score.sum(), expected)
        (actual,) = torch.autograd.grad(score.sum(), x)
        torch.testing.assert_close(actual, gradient)


def test_program_rdft_slice_bounds_the_cold_and_replayed_transforms(monkeypatch):
    monkeypatch.setattr(signal, "_RFFT_SCRATCH", 2 * 64 * 16)
    program = loads("""
object Sensor : FinSet 8
object One : FinSet 1
program density(x : Real[Fin Sensor, Fin 64]) : One -> One
    let scale <- sample HalfNormal(scale=1.0)
    let band = slice(rdft(x), 2, 4)
    let m = sum(abs(band))
    observe y : Sensor <- Normal(loc=m, scale=scale)
    return y
export density
""").morphism
    assert isinstance(program, MonadicProgram)
    x = torch.randn(8, 64, dtype=torch.float64, requires_grad=True)
    scale = x.new_tensor(4.0)
    y = x.new_zeros(8)
    native = torch.fft.rfft
    mean = native(x)[..., 2:6].abs().sum(-1)
    expected = torch.distributions.Normal(mean, scale).log_prob(y).sum()
    expected += torch.distributions.HalfNormal(scale.new_ones(())).log_prob(scale)
    (gradient,) = torch.autograd.grad(expected, x)
    rows = []

    def bounded(value, *args, **kwargs):
        rows.append(value.numel() // value.size(-1))
        return native(value, *args, **kwargs)

    monkeypatch.setattr(torch.fft, "rfft", bounded)
    for _ in range(2):
        rows.clear()
        score = program.log_joint(x.new_zeros(1, 1), {"x": x, "scale": scale, "y": y})
        assert sum(rows) == 8 and max(rows) <= 2
        torch.testing.assert_close(score.sum(), expected)
        (actual,) = torch.autograd.grad(score.sum(), x)
        torch.testing.assert_close(actual, gradient)


@pytest.mark.parametrize("width, start", [(16, 0), (17, 3), (12, 4)])
def test_checked_rdft_band_uses_bounded_transforms(monkeypatch, width, start):
    compiled = loads(f"""
define select_band(x : Real[Fin 3, Fin 4, Fin 16]) : Complex[Fin 3, Fin 4, Fin 3] !{{}} =
    return slice(rdft(x, n={width}, norm="ortho"), {start}, 3)
""")
    x = torch.arange(192, dtype=torch.float64).view(3, 4, 16).requires_grad_()
    limit = 3 * width * 16
    native = torch.fft.rfft
    expected = native(x, n=width, norm="ortho")[..., start : start + 3]
    rows = []

    def bounded(value, *args, **kwargs):
        rows.append(value.numel() // value.size(-1))
        return native(value, *args, **kwargs)

    monkeypatch.setattr(signal, "_RFFT_SCRATCH", limit)
    monkeypatch.setattr(torch.fft, "rfft", bounded)
    actual = compiled.run("select_band", x).value
    assert sum(rows) == 12 and max(rows) <= 3
    torch.testing.assert_close(actual, expected)
    cotangent = torch.randn_like(expected)
    for y in (actual, expected):
        assert y.requires_grad

    def derivatives(y):
        (first,) = torch.autograd.grad(
            torch.view_as_real(y).square().sum(), x, create_graph=True
        )
        (second,) = torch.autograd.grad(first.sum(), x)
        return first, second

    torch.testing.assert_close(
        torch.autograd.grad(actual, x, cotangent, retain_graph=True),
        torch.autograd.grad(expected, x, cotangent, retain_graph=True),
    )
    torch.testing.assert_close(derivatives(actual), derivatives(expected))


def test_transforms_match_numpy(compiled):
    x = _X.tolist()
    np.testing.assert_allclose(
        _value(compiled, "transform", x),
        np.fft.fft(_X, axis=1, norm="ortho"),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _value(compiled, "padded", x),
        np.fft.ifft(np.fft.fft(_X, 100, axis=0), axis=0),
        atol=1e-12,
    )
    np.testing.assert_allclose(_value(compiled, "round_trip", x), _X, atol=1e-12)
    np.testing.assert_allclose(
        _value(compiled, "half", x), np.fft.rfft(_X, norm="forward"), atol=1e-12
    )
    np.testing.assert_allclose(_value(compiled, "grid"), np.fft.fftfreq(64, 0.004))
    np.testing.assert_allclose(
        _value(compiled, "half_grid"), np.fft.rfftfreq(64, 0.004)
    )
    np.testing.assert_allclose(
        _value(compiled, "envelope", x), np.abs(np.asarray(ss.hilbert(_X))), atol=1e-12
    )


def test_convolution_and_filters_match_scipy(compiled):
    x, k = _X.tolist(), _K.tolist()
    np.testing.assert_allclose(
        _value(compiled, "full", x, k), ss.convolve(_X, _K[None]), atol=1e-12
    )
    np.testing.assert_allclose(
        _value(compiled, "same", x, k),
        ss.correlate(_X, _K[None], mode="same"),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _value(compiled, "valid", x, k),
        ss.convolve(_X, _K[None], mode="valid"),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _value(compiled, "causal", x), ss.lfilter(_B, _A, _X), atol=1e-12
    )
    zi = [0.3, -0.2, 0.1]
    np.testing.assert_allclose(
        _value(compiled, "primed", x, zi),
        ss.lfilter(_B, _A, _X, zi=np.broadcast_to(zi, (3, 3)))[0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _value(compiled, "steady"), ss.lfilter_zi(_B, _A), atol=1e-14
    )
    np.testing.assert_allclose(
        _value(compiled, "zero_phase", x),
        ss.filtfilt(_B, _A, _X, padtype="even", padlen=20),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _value(compiled, "sections", _SOS.tolist(), x),
        ss.sosfiltfilt(_SOS, _X),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _value(compiled, "cascade", _SOS.tolist(), x), ss.sosfilt(_SOS, _X), atol=1e-12
    )
    np.testing.assert_allclose(
        _value(compiled, "resampled", x, _TAPS.tolist()),
        ss.resample_poly(_X, 3, 2, axis=-1, window=_TAPS),
        atol=1e-12,
    )


def test_tapers_match_scipy(compiled):
    expected = ss.windows.hamming(16, sym=False) * ss.windows.kaiser(16, 4.0)
    np.testing.assert_allclose(_value(compiled, "windows"), expected, atol=1e-15)
    np.testing.assert_allclose(
        _value(compiled, "slepian"), ss.windows.dpss(64, 2.5, 4), atol=1e-14
    )


def test_moving_average_with_a_restart_mask():
    source = """
define smooth(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return lfilter([0.5, 0.5], [1.0], x)

define restarted(x : Real[Fin 3], first : Bool[Fin 3]) : Real[Fin 3] !{} =
    let previous = [0.0, x[0], x[1]]
    return for t : Fin 3. 0.5 * x[t] + 0.5 * select(first[t], 0.0, previous[t])
"""
    compiled = loads(source)
    assert _value(compiled, "smooth", (2.0, 4.0, 6.0)).tolist() == [1.0, 3.0, 5.0]
    # A restart clears the filter's memory: the moving average at a
    # segment's first sample sees a zero before it, as lfilter does at 0.
    value = _value(compiled, "restarted", (2.0, 4.0, 6.0), (True, False, True))
    assert value.tolist() == [1.0, 3.0, 3.0]
    unbroken = _value(compiled, "restarted", (2.0, 4.0, 6.0), (True, False, False))
    assert unbroken.tolist() == [1.0, 3.0, 5.0]


def test_compiled_squared_rows_preserve_rounding_and_gradients(monkeypatch):
    program = _program("""
object One : FinSet 1
object Row : FinSet 9
object Values : Real 1

program energy(x : Real[Fin Row, Fin 14001]) : One -> Values
    let m = sum(x * x)
    observe y : Row <- Normal(loc=m, scale=1.0)
    return y
export energy
""")
    rows = torch.linspace(-2.0, 3.0, 9 * 14008, dtype=torch.float64).reshape(9, -1)[
        :, :14001
    ]
    extremes = rows.clone()
    extremes[0] = -0.0
    extremes[1] *= torch.finfo(rows.dtype).tiny ** 0.5
    extremes[2] *= (torch.finfo(rows.dtype).max / 14001) ** 0.5
    extremes[3, 0] = float("nan")
    extremes[4, 0] = float("inf")
    with torch.no_grad():
        reduced = signal._tiled_squared_row_sum(extremes)
    torch.testing.assert_close(
        reduced, (extremes * extremes).sum(-1), rtol=0.0, atol=0.0, equal_nan=True
    )

    observed = []
    square_sum_rows = signal._square_sum_rows

    def recording(value):
        observed.append(value.stride())
        return square_sum_rows(value)

    monkeypatch.setattr(signal, "_square_sum_rows", recording)
    run = torch.zeros(1, 1, dtype=torch.long)
    y = torch.zeros(9, dtype=torch.float64)

    def score(value):
        return program.log_joint(run, {"x": value, "y": y})

    def reference(value):
        mean = (value * value).sum(-1)
        return torch.distributions.Normal(mean, 1.0).log_prob(y).sum().reshape(1)

    with torch.no_grad():
        for _ in range(3):
            torch.autograd.graph.increment_version(rows)
            torch.testing.assert_close(score(rows), reference(rows), rtol=1e-14, atol=0)
    assert observed == [rows.stride()] * 3

    finite = rows.requires_grad_()
    (gradient,) = torch.autograd.grad(score(finite).sum(), finite, create_graph=True)
    (curvature,) = torch.autograd.grad(gradient.sum(), finite)
    (expected_gradient,) = torch.autograd.grad(
        reference(finite).sum(), finite, create_graph=True
    )
    (expected_curvature,) = torch.autograd.grad(expected_gradient.sum(), finite)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-14, atol=0.0)
    torch.testing.assert_close(curvature, expected_curvature, rtol=1e-14, atol=0.0)
    assert len(observed) == 3


def test_compiled_program_agrees_and_differentiates():
    source = f"""object One : FinSet 1
define power(x : Real[Fin 32]) : Real !{{}} =
    let spectrum = rdft(filtfilt({_BL}, {_AL}, x))
    return log(sum(abs(spectrum) * abs(spectrum)))

object Values : Real 1

program p(x : Real[Fin 32]) : One -> Values
    let m <- power(x)
    observe y <- Normal(loc=m, scale=1.0)
    return y
export p
"""
    x = torch.tensor(_X[0, :32], dtype=torch.float64)
    y = torch.tensor(2.0, dtype=torch.float64)

    def direct(values: torch.Tensor) -> torch.Tensor:
        filtered = signal.filtfilt(torch.tensor(_B), torch.tensor(_A), values)
        spectrum = torch.fft.rfft(filtered)
        return torch.distributions.Normal(
            torch.log((spectrum.abs() ** 2).sum()), 1.0
        ).log_prob(y)

    reference = run_program(
        lower_qvr_to_qiec(parse(source)),
        "p",
        data={"x": tuple(x.tolist()), "y": 2.0},
        sites={},
    )
    assert float(reference.log_joint) == pytest.approx(float(direct(x)), abs=1e-12)
    leaf = x.clone().requires_grad_()
    native = trace(
        _program(source), torch.zeros(1, 1, dtype=torch.long), {"x": leaf, "y": y}
    )
    assert native.log_joint is not None
    torch.testing.assert_close(
        native.log_joint.squeeze(), direct(x), rtol=1e-12, atol=0
    )
    native.log_joint.sum().backward()
    expected = x.clone().requires_grad_()
    direct(expected).backward()
    assert leaf.grad is not None and expected.grad is not None
    torch.testing.assert_close(leaf.grad, expected.grad, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "body,code",
    [
        (
            "define f(x : Complex[Fin 8]) : Complex[Fin 5] !{} =\n    return rdft(x)\n",
            "kernel:rdft:element",
        ),
        (
            "define f(x : Real[Fin 8]) : Complex[Fin 8] !{} =\n    return dft(x, axis=1)\n",
            "kernel:dft:axis",
        ),
        (
            "define f(x : Bool[Fin 8]) : Complex[Fin 8] !{} =\n    return dft(x)\n",
            "kernel:dft:element",
        ),
        (
            "define f(x : Complex[Fin 6]) : Real[Fin 8] !{} =\n    return irdft(x, n=8)\n",
            "kernel:irdft:extent",
        ),
        (
            "define f(x : Real[Fin 8]) : Complex[Fin 8] !{} =\n    return analytic(x, n=-2)\n",
            "kernel:analytic:n",
        ),
        (
            "define f(s : Real[Fin 2, Fin 5], x : Real[Fin 8]) : Real[Fin 8] !{} =\n    return sosfilt(s, x)\n",
            "kernel:sosfilt:sections",
        ),
        (
            "define f(x : Real[Fin 8]) : Real[Fin 12] !{} =\n    return resample_poly(x, [1.0], up=0, down=2)\n",
            "kernel:resample_poly:up",
        ),
        (
            "define f(x : Real[Fin 4, Fin 8], k : Real[Fin 3, Fin 2]) : Real[Fin 4, Fin 9] !{} =\n    return convolve(x, k)\n",
            "kernel:convolve:axis",
        ),
        (
            "define f(x : Real[Fin 8]) : Real[Fin 8] !{} =\n    return filtfilt([1.0], [1.0], x, padlen=-3)\n",
            "kernel:filtfilt:padlen",
        ),
        (
            'define f() : Real[Fin 4] !{} =\n    return taper(kind="triangle", length=4)\n',
            "triangle",
        ),
        (
            'define f(x : Real[Fin 8]) : Real[Fin 8] !{} =\n    return convolve(x, [1.0], mode="middle")\n',
            "middle",
        ),
    ],
)
def test_rules_refuse_ill_formed_calls(body, code):
    with pytest.raises(QiecDiagnosticError, match=code):
        lower_qvr_to_qiec(parse(body))


def test_abstract_extents_are_refused_where_the_result_length_needs_them():
    body = (
        "define f[N : Nat](x : Real[Fin N], k : Real[Fin 3]) : Real[Fin N] !{} =\n"
        '    return convolve(x, k, mode="full")\n'
    )
    with pytest.raises(QiecDiagnosticError, match="kernel:convolve:extent"):
        lower_qvr_to_qiec(parse(body))
    same = body.replace('mode="full"', 'mode="same"')
    lower_qvr_to_qiec(parse(same))


@pytest.mark.parametrize(
    "name,operands,options",
    [
        (
            "filtfilt",
            (torch.ones(1), torch.ones(1), torch.ones(4, dtype=torch.float64)),
            {"axis": -1, "padtype": "odd", "padlen": 10},
        ),
        (
            "lfilter",
            (torch.ones(2), torch.tensor([0.0, 1.0]), torch.ones(4)),
            {"axis": -1},
        ),
        ("lfilter_zi", (torch.ones(1), torch.tensor([1.0, -1.0])), {}),
    ],
)
def test_domain_failures_abort_with_the_kernel_code(name, operands, options):
    with pytest.raises(KernelAbort) as raised:
        run_kernel(name, operands, options)
    assert raised.value.code == f"signal:{name}"


def test_every_spectral_kernel_belongs_to_the_spectral_catalogue():
    names = {
        "dft",
        "idft",
        "rdft",
        "irdft",
        "dft_frequencies",
        "rdft_frequencies",
        "analytic",
        "convolve",
        "correlate",
        "segmented_fir",
        "lfilter",
        "lfilter_zi",
        "filtfilt",
        "sosfilt",
        "sosfiltfilt",
        "resample_poly",
        "taper",
        "kaiser_taper",
        "dpss",
    }
    assert {
        name for name, spec in TENSOR_KERNELS.items() if spec.family == "spectral"
    } == names


def _program(source: str) -> MonadicProgram:
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


def test_segmented_fir_builtin_runs_in_a_compiled_consumer():
    code = """
object Input : FinSet 1
object Samples : Real 4

program monitored(x : Real[Fin 4], b : Real[Fin 2], starts : Bool[Fin 4]) : Input -> Samples
    let forward = segmented_fir(x, b, starts)
    let result = segmented_fir(forward, b, starts, transpose=true)
    return result

export monitored
"""
    model = loads(code).morphism
    assert isinstance(model, MonadicProgram)
    run = torch.zeros((1, 1), dtype=torch.float64)
    data = {
        "x": torch.tensor([1.0, 2.0, 5.0, 8.0], dtype=run.dtype),
        "b": torch.tensor([1.0, 0.5], dtype=run.dtype),
        "starts": torch.tensor([False, False, True, False]),
    }
    assert isinstance(compiled_forward(model, run, data), ForwardPlan)
    actual = model.rsample(run, observations=data)
    assert isinstance(actual, torch.Tensor)
    expected = torch.tensor([2.25, 2.5, 10.25, 10.5], dtype=run.dtype)
    torch.testing.assert_close(
        actual.reshape_as(expected), expected, rtol=0.0, atol=0.0
    )
    for _ in range(3):
        model.rsample(run, observations=data)
    data["starts"][2] = False
    updated = model.rsample(run, observations=data)
    assert isinstance(updated, torch.Tensor)
    expected = torch.tensor([2.25, 5.5, 11.25, 10.5], dtype=run.dtype)
    torch.testing.assert_close(
        updated.reshape_as(expected), expected, rtol=0.0, atol=0.0
    )
