"""Parity of the spectral and filtering builtins at recording sizes.

Each case is a program scored by ``log_joint`` against the same computation
written with ``torch.fft``, ``torch.nn.functional.conv1d`` or SciPy:

- ``multitaper_csd``: the cross-spectral density of 306 channels of 10^5
  samples in one frequency band, from three tapers, through ``rdft``,
  ``slice``, complex ``matmul`` and ``adjoint``;
- ``iir_band_pass``: 64 channels of 10^5 samples through an eighth-order
  Butterworth band-pass with ``lfilter``;
- ``fft_convolution``: 64 densities on a 5792-point grid convolved with a
  5792-point kernel by ``convolve(..., method="fft")``;
- ``fir_conv1d``: 64 channels of 10^5 samples through a 101-tap FIR filter
  by ``convolve(..., method="direct")``, against ``conv1d`` over the channels as a batch.

The band-pass case is timed forward only: no library offers a
differentiable IIR filter at this size, and SciPy's compiled ``lfilter`` is
the expert's forward reference. Tolerances follow from conditioning: every
case is a linear map with condition well below 1e4 applied in float64, so
values agree to 1e-10 relative and gradients to 1e-8.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
import scipy.fft
import scipy.signal
import torch
import torch.nn.functional as F
from torch.distributions import HalfNormal, Normal

from tests.benchmarks.parity.harness import (
    Computation,
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
)

pytestmark = pytest.mark.perf

SENSORS = 306
CHANNELS = 64
SAMPLES = 100_000
TAPERS = 3
BAND_START = 800
BAND_WIDTH = 500
GRID = 5792
TAPS = 101
_FIR_ROWS = 4
SEED = 306

_VALUES = Tolerance(rtol=1e-10, atol=1e-8)
_GRADIENTS = Tolerance(rtol=1e-8, atol=1e-8)


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def _density(body: str, parameters: str, observed: str, objects: str) -> Computation:
    program = compiled_program(
        f"""
{objects}
object One : FinSet 1

program density({parameters}) : One -> One
    let s <- sample HalfNormal(scale=1.0)
{body}
    observe w : {observed} <- Normal(loc=m, scale=s)
    return w

export density
"""
    )
    run = torch.zeros(1, 1)
    return lambda values: program.log_joint(run, dict(values))


def _likelihood(inputs: Inputs, mean: torch.Tensor) -> torch.Tensor:
    prior = HalfNormal(torch.tensor(1.0, dtype=torch.float64)).log_prob(inputs["s"])
    return (prior + Normal(mean, inputs["s"]).log_prob(inputs["w"]).sum()).reshape(1)


def test_multitaper_csd(parity: ParityRecorder) -> None:
    # The tapered channels are one tabulation over (taper, sensor, sample),
    # whose lowering broadcasts the taper over the sensors without building
    # a (sensor, sample) taper matrix per taper.
    products = " + ".join(f"p[{k}]" for k in range(TAPERS))
    qvr = _density(
        "    let tapered = for k : Fin Taper, c : Fin Sensor, n : Fin Sample. "
        "x[c, n] * tapers[k, n]\n"
        f"    let y = slice(rdft(tapered), {BAND_START}, {BAND_WIDTH})\n"
        "    let p = matmul(y, adjoint(y))\n"
        f"    let csd = {products}\n"
        "    let m = sum(abs(csd))",
        "x : Real[Fin Sensor, Fin Sample], tapers : Real[Fin Taper, Fin Sample]",
        "Sensor",
        f"object Sensor : FinSet {SENSORS}\nobject Sample : FinSet {SAMPLES}\n"
        f"object Taper : FinSet {TAPERS}",
    )
    generator = _generator()
    tapers = torch.from_numpy(
        np.array(scipy.signal.windows.dpss(SAMPLES, 2.0, TAPERS))
    ).to(torch.float64)
    inputs = {
        "x": torch.randn(SENSORS, SAMPLES, generator=generator, dtype=torch.float64),
        "tapers": tapers,
        "s": torch.tensor(40.0, dtype=torch.float64),
        "w": torch.randn(SENSORS, generator=generator, dtype=torch.float64),
    }

    def reference(values: Inputs) -> torch.Tensor:
        frequencies = slice(BAND_START, BAND_START + BAND_WIDTH)
        if sys.platform == "emscripten":
            # The full transform and its real input each take 700 MiB.
            # Tile both directions before broadcasting, retaining only the
            # requested band. SplitBackward joins sensor derivatives only.
            bands = []
            for chunk in values["x"].split(24):
                tapered = chunk * values["tapers"][:, None, :]
                bands.append(torch.fft.rfft(tapered, dim=-1)[..., frequencies].clone())
            band = torch.cat(bands, dim=1)
        else:
            tapered = values["x"] * values["tapers"][:, None, :]
            band = torch.fft.rfft(tapered, dim=-1)[..., frequencies]
        csd = torch.einsum("kcf,kdf->cd", band, band.conj())
        return _likelihood(values, csd.abs().sum(-1))

    parity.check(
        "multitaper_csd",
        qvr=qvr,
        reference=reference,
        inputs=inputs,
        sizes=f"{SENSORS} channels, {SAMPLES} samples, {TAPERS} tapers, float64",
        tolerance=_VALUES,
        differentiate=("x",),
        gradient_tolerance=_GRADIENTS,
        min_pairs=5,
    )


def test_iir_band_pass(parity: ParityRecorder) -> None:
    numerator, denominator = scipy.signal.sos2tf(
        scipy.signal.butter(4, (0.02, 0.08), btype="bandpass", output="sos")
    )
    coefficients = len(numerator)
    qvr = _density(
        "    let y = lfilter(b, a, x)\n    let m = sum(y * y)",
        "x : Real[Fin Channel, Fin Sample], b : Real[Fin Coefficient], "
        "a : Real[Fin Coefficient]",
        "Channel",
        f"object Channel : FinSet {CHANNELS}\nobject Sample : FinSet {SAMPLES}\n"
        f"object Coefficient : FinSet {coefficients}",
    )
    generator = _generator()
    inputs = {
        "x": torch.randn(CHANNELS, SAMPLES, generator=generator, dtype=torch.float64),
        "b": torch.from_numpy(numerator),
        "a": torch.from_numpy(denominator),
        "s": torch.tensor(30.0, dtype=torch.float64),
        "w": torch.randn(CHANNELS, generator=generator, dtype=torch.float64),
    }

    def reference(values: Inputs) -> torch.Tensor:
        filtered = scipy.signal.lfilter(
            values["b"].numpy(), values["a"].numpy(), values["x"].numpy(), axis=-1
        )
        mean = torch.from_numpy(np.square(filtered).sum(-1))
        return _likelihood(values, mean)

    parity.check(
        "iir_band_pass",
        qvr=qvr,
        reference=reference,
        inputs=inputs,
        sizes=f"{CHANNELS} channels, {SAMPLES} samples, order 8, float64",
        tolerance=_VALUES,
        varying=("x",),
    )


def test_fft_convolution(parity: ParityRecorder) -> None:
    qvr = _density(
        '    let y = convolve(x, h, mode="full", method="fft")\n    let m = sum(y * y)',
        "x : Real[Fin Channel, Fin Grid], h : Real[Fin Grid]",
        "Channel",
        f"object Channel : FinSet {CHANNELS}\nobject Grid : FinSet {GRID}",
    )
    generator = _generator()
    inputs = {
        "x": torch.randn(CHANNELS, GRID, generator=generator, dtype=torch.float64),
        "h": torch.randn(GRID, generator=generator, dtype=torch.float64) / GRID,
        "s": torch.tensor(5.0, dtype=torch.float64),
        "w": torch.randn(CHANNELS, generator=generator, dtype=torch.float64),
    }
    length = 2 * GRID - 1

    def reference(values: Inputs) -> torch.Tensor:
        size = scipy.fft.next_fast_len(length, real=True)
        product = torch.fft.rfft(values["x"], n=size) * torch.fft.rfft(
            values["h"], n=size
        )
        full = torch.fft.irfft(product, n=size)[..., :length]
        return _likelihood(values, (full * full).sum(-1))

    parity.check(
        "fft_convolution",
        qvr=qvr,
        reference=reference,
        inputs=inputs,
        sizes=f"{CHANNELS} rows, {GRID}-point grid and kernel, float64",
        tolerance=_VALUES,
        differentiate=("x", "h"),
        gradient_tolerance=_GRADIENTS,
    )


def test_fir_conv1d(parity: ParityRecorder) -> None:
    qvr = _density(
        '    let y = convolve(x, h, mode="valid", method="direct")\n'
        "    let m = sum(y * y)",
        "x : Real[Fin Channel, Fin Sample], h : Real[Fin Tap]",
        "Channel",
        f"object Channel : FinSet {CHANNELS}\nobject Sample : FinSet {SAMPLES}\n"
        f"object Tap : FinSet {TAPS}",
    )
    generator = _generator()
    inputs = {
        "x": torch.randn(CHANNELS, SAMPLES, generator=generator, dtype=torch.float64),
        "h": torch.randn(TAPS, generator=generator, dtype=torch.float64) / TAPS,
        "s": torch.tensor(30.0, dtype=torch.float64),
        "w": torch.randn(CHANNELS, generator=generator, dtype=torch.float64),
    }

    def reference(values: Inputs) -> torch.Tensor:
        # One shared filter: the channels are the batch of a one-channel
        # conv1d, which correlates, so the taps are flipped. A float64 conv1d
        # on the CPU unfolds its whole batch into a (rows, taps, samples)
        # column buffer, 5.2 GB for all 64 channels at once, so the channels
        # go through in batches of four (323 MB of columns each).
        weight = values["h"].flip(0).reshape(1, 1, TAPS)
        filtered = torch.cat(
            [
                F.conv1d(rows.unsqueeze(1), weight).squeeze(1)
                for rows in values["x"].split(_FIR_ROWS)
            ]
        )
        return _likelihood(values, (filtered * filtered).sum(-1))

    parity.check(
        "fir_conv1d",
        qvr=qvr,
        reference=reference,
        inputs=inputs,
        sizes=f"{CHANNELS} channels, {SAMPLES} samples, {TAPS} taps, float64",
        tolerance=_VALUES,
        differentiate=("x", "h"),
        gradient_tolerance=_GRADIENTS,
    )
