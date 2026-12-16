"""The parity statistic fails real slowdowns and never fails noise.

Two kinds of proof:

- **Simulated timings** (unmarked, run with the ordinary suite). The decision
  rule of :func:`collect_pairs` is driven by timings drawn from a model of a
  loaded machine: each repeat's time is its true time scaled by a slow
  machine-wide drift that both members of a pair share, by independent
  per-repeat noise, and by occasional stalls several times the noise. Over
  many seeded runs, two equally fast computations are never failed, and a
  computation ten percent slower is failed every time. Because the draws are
  seeded, these tests are exact statements about fixed inputs.
- **Real timings** (``perf``, run in the timing job). Two computations doing
  the same tensor work pass in every one of many runs, and a computation
  doing ten percent more of that work fails.
"""

from __future__ import annotations

import math

import pytest
import torch

from tests.benchmarks.parity.harness import (
    MAX_PAIRS,
    PARITY,
    Inputs,
    ParityFailure,
    ParityRecorder,
    RatioEstimate,
    Tolerance,
    collect_pairs,
)

NOISE = 0.08
"""The standard deviation of the log of one repeat's independent noise."""

DRIFT = 0.30
"""The standard deviation of the log of the machine-wide drift a pair shares."""

STALL_PROBABILITY = 0.05
"""The chance a repeat is stalled by another process."""

STALL_SCALE = 1.0
"""The mean extra fraction of its time a stalled repeat takes."""

RUNS = 200
"""Simulated runs of the two scenarios the gate exists for: equal speed, ten percent slower."""

FEW_RUNS = 50
"""Simulated runs of the other scenarios."""


def _simulated_run(true_ratio: float, seed: int) -> RatioEstimate:
    """The verdict of one simulated run of a case.

    Parameters
    ----------
    true_ratio : float
        How much slower the QVR computation truly is.
    seed : int
        The seed of the run's noise.

    Returns
    -------
    RatioEstimate
        The estimate the decision rule reaches.
    """
    generator = torch.Generator().manual_seed(seed)

    def noisy(base: float, drift: float) -> float:
        draws = torch.rand(2, generator=generator)
        log_noise = NOISE * float(torch.randn((), generator=generator))
        stall = 0.0
        if float(draws[0]) < STALL_PROBABILITY:
            stall = -STALL_SCALE * math.log(float(draws[1]))
        return base * drift * math.exp(log_noise) * (1.0 + stall)

    def pair(index: int) -> tuple[float, float]:
        drift = math.exp(DRIFT * float(torch.randn((), generator=generator)))
        return noisy(true_ratio, drift), noisy(1.0, drift)

    _, _, estimate = collect_pairs(pair, clock=lambda: 0.0)
    return estimate


def test_equally_fast_computations_are_never_failed() -> None:
    estimates = [_simulated_run(1.0, seed) for seed in range(RUNS)]
    assert all(estimate.verdict != "fail" for estimate in estimates)
    assert sum(estimate.verdict == "pass" for estimate in estimates) >= 0.95 * RUNS


@pytest.mark.parametrize("true_ratio", [0.9, 1.0, 1.02])
def test_noise_never_fails_a_computation_at_or_within_parity(true_ratio: float) -> None:
    for seed in range(FEW_RUNS):
        assert _simulated_run(true_ratio, 10_000 + seed).verdict != "fail"


@pytest.mark.parametrize(
    ("true_ratio", "runs"), [(1.10, RUNS), (1.25, FEW_RUNS), (10.0, FEW_RUNS)]
)
def test_a_computation_ten_percent_slower_or_more_is_failed_every_time(
    true_ratio: float, runs: int
) -> None:
    estimates = [_simulated_run(true_ratio, 20_000 + seed) for seed in range(runs)]
    assert all(estimate.verdict == "fail" for estimate in estimates)
    assert all(estimate.lower > PARITY for estimate in estimates)
    assert all(estimate.pairs <= MAX_PAIRS for estimate in estimates)


def test_the_interval_covers_the_true_ratio() -> None:
    estimates = [_simulated_run(1.3, 30_000 + seed) for seed in range(RUNS)]
    covered = sum(estimate.lower <= 1.3 <= estimate.upper for estimate in estimates)
    assert covered >= 0.98 * RUNS


# -- real timings -------------------------------------------------------------

WORK_SIZE = 96
"""The side of the matrices each unit of work multiplies."""

UNITS = 20
"""Units of work of the reference computation."""


def _work(units: int):
    """A computation of a fixed number of matrix products.

    Parameters
    ----------
    units : int
        The matrix products per call.

    Returns
    -------
    Callable[[Inputs], torch.Tensor]
        The computation, whose value is the same for every unit count.
    """

    def compute(inputs: Inputs) -> torch.Tensor:
        matrix = inputs["matrix"]
        total = torch.zeros((), dtype=matrix.dtype)
        for _ in range(units):
            total = total + (matrix @ matrix).trace()
        return total / units

    return compute


def _matrix_inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(96)
    return {
        "matrix": torch.randn(
            WORK_SIZE, WORK_SIZE, generator=generator, dtype=torch.float64
        )
        / WORK_SIZE
    }


AGREE = Tolerance(rtol=1e-12, atol=1e-12)


@pytest.mark.perf
@pytest.mark.parametrize("run", range(10))
def test_identical_real_computations_pass(run: int) -> None:
    result = ParityRecorder().check(
        f"statistic_identical_{run}",
        qvr=_work(UNITS),
        reference=_work(UNITS),
        inputs=_matrix_inputs(),
        sizes=f"{UNITS} products of {WORK_SIZE} x {WORK_SIZE}",
        tolerance=AGREE,
        differentiate=("matrix",),
        gradient_tolerance=AGREE,
    )
    assert result.passed


@pytest.mark.perf
@pytest.mark.parametrize("run", range(3))
def test_a_real_computation_ten_percent_slower_fails(run: int) -> None:
    recorder = ParityRecorder()
    with pytest.raises(ParityFailure):
        recorder.check(
            f"statistic_slower_{run}",
            qvr=_work(UNITS + UNITS // 10),
            reference=_work(UNITS),
            inputs=_matrix_inputs(),
            sizes=f"{UNITS + UNITS // 10} against {UNITS} products",
            tolerance=AGREE,
            differentiate=("matrix",),
            gradient_tolerance=AGREE,
        )
    (result,) = recorder.results
    assert all(timing.estimate.verdict == "fail" for timing in result.timings)
