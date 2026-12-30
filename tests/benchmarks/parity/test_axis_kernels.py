"""Parity of axis, order-statistic, indexing, and compaction kernels at realistic sizes.

Each case is a program whose ``let`` applies one kernel family to data of
the size a design reads, a scale drawn from a half-normal, and an
observation of the result under a normal, scored by ``log_joint`` against
the same computation written as direct PyTorch calls:

- ``channel_order_statistics``: the median, the maximum of the running sum,
  and the 0.9 quantile over 2000 samples of 306 channels, along the sample
  axis;
- ``segment_sum_clusters``: 10^5 values summed into 306 clusters by
  ``segment_sum``, against ``Tensor.index_add``;
- ``bilinear_interpolation``: 10^4 points read off a 128 x 128 grid by
  ``interpolate``, against ``grid_sample`` with aligned corners and border
  padding;
- ``sliding_windows``: the sums of 1000 windows of 101 samples cut at
  run-time starts from a 10^5-sample signal by ``slice``, against advanced
  indexing;
- ``positive_compaction``: the positive entries of 10^5 values moved to the
  front by ``compact``, against boolean indexing padded with zeros.

Values agree to 1e-10 relative and gradients to 1e-8: every computation is
a sum, a selection, or a convex combination of float64 inputs.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.distributions import HalfNormal, Normal

from quivers.continuous.programs import MonadicProgram
from tests.benchmarks.parity.harness import (
    Computation,
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
)

pytestmark = pytest.mark.perf

CHANNELS = 306
SAMPLES = 2000
VALUES = 100_000
GRID = 128
POINTS = 10_000
SIGNAL = 100_000
WINDOWS = 1000
WIDTH = 101
SEED = 306

_VALUES = Tolerance(rtol=1e-10, atol=1e-10)
_GRADIENTS = Tolerance(rtol=1e-8, atol=1e-8)


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def _normal(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


def _likelihood(values: Inputs, mean: torch.Tensor) -> torch.Tensor:
    prior = HalfNormal(
        torch.tensor(1.0, dtype=torch.float64), validate_args=False
    ).log_prob(values["s"])
    observed = Normal(mean, values["s"], validate_args=False).log_prob(values["w"])
    return (prior + observed.sum()).reshape(1)


def _program(parameters: str, body: str, observed: str) -> MonadicProgram:
    return compiled_program(
        f"""
object Channel : FinSet {CHANNELS}
object Sample : FinSet {SAMPLES}
object Value : FinSet {VALUES}
object Grid : FinSet {GRID}
object Point : FinSet {POINTS}
object Signal : FinSet {SIGNAL}
object Window : FinSet {WINDOWS}
object Width : FinSet {WIDTH}
object One : FinSet 1

program density({parameters}) : One -> Real 1
    let s <- sample HalfNormal(scale=1.0)
{body}
    observe w : {observed} <- Normal(loc=m, scale=s)
    return w

export density
"""
    )


def _check(
    parity: ParityRecorder,
    program: MonadicProgram,
    case: str,
    reference: Computation,
    inputs: dict[str, torch.Tensor],
    sizes: str,
    differentiate: tuple[str, ...],
) -> None:
    run = torch.zeros(1, 1)
    parity.check(
        case,
        qvr=lambda values: program.log_joint(run, dict(values)),
        reference=reference,
        inputs=inputs,
        sizes=sizes,
        tolerance=_VALUES,
        differentiate=differentiate,
        gradient_tolerance=_GRADIENTS,
    )


def _observed(generator: torch.Generator, *shape: int) -> dict[str, torch.Tensor]:
    return {
        "s": torch.tensor(0.8, dtype=torch.float64),
        "w": _normal(generator, *shape),
    }


def test_channel_order_statistics(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Sample, Fin Channel]",
        "    let middle = median(x, axis=0)\n"
        "    let peak = amax(cumsum(x, axis=0), axis=0)\n"
        "    let upper = quantile(x, 0.9, axis=0)\n"
        "    let m = middle + 0.01 * peak + upper",
        "Channel",
    )
    generator = _generator()
    inputs = {
        "x": _normal(generator, SAMPLES, CHANNELS),
        **_observed(generator, CHANNELS),
    }

    def reference(values: Inputs) -> torch.Tensor:
        x = values["x"]
        middle = torch.quantile(x, 0.5, dim=0)
        peak = torch.amax(torch.cumsum(x, dim=0), dim=0)
        upper = torch.quantile(x, 0.9, dim=0)
        return _likelihood(values, middle + 0.01 * peak + upper)

    _check(
        parity,
        program,
        "channel_order_statistics",
        reference,
        inputs,
        f"{SAMPLES} samples x {CHANNELS} channels, float64",
        ("x", "s"),
    )


def test_segment_sum_clusters(parity: ParityRecorder) -> None:
    program = _program(
        "v : Real[Fin Value], ids : Int[Fin Value]",
        "    let m = segment_sum(v, ids, count=306)",
        "Channel",
    )
    generator = _generator()
    ids = torch.randint(0, CHANNELS, (VALUES,), generator=generator)
    inputs = {
        "v": _normal(generator, VALUES),
        "ids": ids,
        **_observed(generator, CHANNELS),
    }

    def reference(values: Inputs) -> torch.Tensor:
        sums = values["v"].new_zeros(CHANNELS).index_add(0, values["ids"], values["v"])
        return _likelihood(values, sums)

    _check(
        parity,
        program,
        "segment_sum_clusters",
        reference,
        inputs,
        f"{VALUES} values into {CHANNELS} segments, float64",
        ("v", "s"),
    )


def test_bilinear_interpolation(parity: ParityRecorder) -> None:
    program = _program(
        "grid : Real[Fin Grid, Fin Grid], points : Real[Fin Point, Fin 2]",
        '    let m = interpolate(grid, points, padding="border")',
        "Point",
    )
    generator = _generator()
    points = torch.rand(POINTS, 2, generator=generator, dtype=torch.float64) * (
        GRID - 1
    )
    inputs = {
        "grid": _normal(generator, GRID, GRID),
        "points": points,
        **_observed(generator, POINTS),
    }

    def reference(values: Inputs) -> torch.Tensor:
        # grid_sample reads (x, y) as (width, height), each scaled to [-1, 1].
        scaled = values["points"].flip(-1) * (2.0 / (GRID - 1)) - 1.0
        sampled = F.grid_sample(
            values["grid"][None, None],
            scaled[None, None],
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return _likelihood(values, sampled[0, 0, 0])

    _check(
        parity,
        program,
        "bilinear_interpolation",
        reference,
        inputs,
        f"{POINTS} points on a {GRID} x {GRID} grid, float64",
        ("grid", "points", "s"),
    )


def test_sliding_windows(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Signal], starts : Int[Fin Window]",
        f"    let windows = slice(x, starts, {WIDTH})\n"
        "    let m = sum(windows, axis=-1)",
        "Window",
    )
    generator = _generator()
    starts = torch.randint(0, SIGNAL - WIDTH + 1, (WINDOWS,), generator=generator)
    inputs = {
        "x": _normal(generator, SIGNAL),
        "starts": starts,
        **_observed(generator, WINDOWS),
    }

    def reference(values: Inputs) -> torch.Tensor:
        offsets = torch.arange(WIDTH, device=values["starts"].device)
        windows = values["x"][values["starts"][:, None] + offsets]
        return _likelihood(values, windows.sum(dim=-1))

    _check(
        parity,
        program,
        "sliding_windows",
        reference,
        inputs,
        f"{WINDOWS} windows of {WIDTH} from {SIGNAL} samples, float64",
        ("x", "s"),
    )


def test_positive_compaction(parity: ParityRecorder) -> None:
    program = _program(
        "x : Real[Fin Value]",
        f"    let kept = compact(x > 0.0, x, capacity={VALUES})\n"
        "    let m = kept.values",
        "Value",
    )
    generator = _generator()
    inputs = {"x": _normal(generator, VALUES), **_observed(generator, VALUES)}

    def reference(values: Inputs) -> torch.Tensor:
        x = values["x"]
        kept = x[x > 0.0]
        return _likelihood(values, F.pad(kept, (0, VALUES - kept.shape[0])))

    _check(
        parity,
        program,
        "positive_compaction",
        reference,
        inputs,
        f"{VALUES} values, float64",
        ("x", "s"),
    )
