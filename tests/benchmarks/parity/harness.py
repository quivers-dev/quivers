"""Time a QVR program against a direct implementation of the same computation.

A parity case hands :meth:`ParityRecorder.check` two computations of one
value: ``qvr``, which runs a program compiled once through the public API
(:func:`quivers.dsl.loads`), and ``reference``, which computes the same value
as a competent PyTorch or SciPy user writes it directly. Both receive the same
named input tensors. The check

1. compares the two values, and the gradients with respect to the inputs the
   case names, at the case's pinned tolerances;
2. times the computation alone (``forward``, under :func:`torch.no_grad`) and,
   when the case names inputs to differentiate, the computation followed by
   its gradient (``backward``);
3. estimates, in each mode, the ratio of the QVR time to the reference time
   with a confidence interval; and
4. reports a parity failure when the lower bound of that interval exceeds
   :data:`PARITY`.

Every case and mode uses the same parity target. CI warns about measured
misses whose lower bound is at most :data:`CI_LIMIT` and fails those above it.

The statistic
-------------
The repeats of the two computations are taken in pairs, the two members of a
pair back to back in alternating order, so that whatever the machine is doing
during a pair weighs on both members. The estimate of the ratio is the
exponential of the trimmed mean (:data:`TRIM` cut from each end) of the log
paired ratios ``log(qvr_time / reference_time)``: trimming keeps a stalled
repeat from moving it, and the mean of what remains uses the data better than
a median. Its confidence interval is the percentile bootstrap of that
statistic over resampled pairs, at level :data:`CONFIDENCE`, from a fixed
seed, so the same timings always give the same verdict. A mode is decided when
the interval lies wholly above :data:`PARITY` (``fail``) or wholly at or below
it (``pass``). An undecided mode grows its pairs by :data:`PAIR_GROWTH` and
estimates again, up to :data:`MAX_PAIRS` or :data:`MAX_SECONDS`; a mode still
undecided then is ``inconclusive``, which does not fail, since noise alone must
never fail a case. A real slowdown of ten percent narrows to a decided
``fail`` within that budget (``test_statistic.py`` proves both properties).

The timings are made to be stable on a shared runner: the intra-op thread
count is pinned, both computations are warmed up, the calls per repeat are
calibrated so that a repeat lasts at least :data:`MIN_REPEAT_SECONDS`, and the
garbage collector runs before and is paused during each repeat.

The inputs a case names as ``varying`` (its latents, parameters and
positions) are new at every timed call, as they are in an inference loop: the
calls cycle through :data:`INPUT_SETS` copies or, for large wasm32 inputs,
use fresh copies per call. Untimed preparation advances the version
counter of each varying tensor. The other inputs
(data) are the same tensors at every call. A compiled path may thus cache
what depends on data alone, as it may in use, but no result memoized on a
varying tensor's identity or version can stand in for the computation.
"""

from __future__ import annotations

import gc
import math
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Literal

import didactic.api as dx
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads

type Inputs = Mapping[str, torch.Tensor]
"""The named input tensors of a case."""

type Computation = Callable[[Inputs], torch.Tensor]
"""One way to compute a case's value from its inputs."""

type Call = Callable[[], torch.Tensor | tuple[torch.Tensor, ...]]
"""One timed call of a computation, its inputs bound."""

type Verdict = Literal["pass", "fail", "inconclusive"]
"""The outcome of one mode: decided within parity, decided above it, or neither."""

type CIVerdict = Literal["pass", "inconclusive", "warning", "fail"]
"""The CI outcome of one mode, including a warning for a modest parity miss."""

type PairSource = Callable[[int], tuple[float, float]]
"""Takes pair ``index`` and returns its QVR and reference seconds per call."""

PARITY = 1.05
"""The uniform target ratio of QVR time to reference time."""

CI_LIMIT = 1.10
"""CI fails a timing when the lower bound of its interval exceeds this ratio."""

CONFIDENCE = 0.999
"""The level of the two-sided bootstrap interval of the ratio."""

BOOTSTRAP_RESAMPLES = 10_000
"""Bootstrap resamples of the pairs."""

BOOTSTRAP_SEED = 20261215
"""The seed of the bootstrap, so that a verdict is a function of the timings."""

THREADS = int(os.environ.get("QUIVERS_PARITY_THREADS", "1"))
"""The intra-op thread count every timing runs at."""

WARMUP = 5
"""Calls of each computation before any is timed."""

MIN_PAIRS = 31
"""The pairs of repeats a mode takes before it may be decided."""

PAIR_GROWTH = 1.5
"""How much an undecided mode grows its pairs by before the next estimate."""

MAX_PAIRS = 481
"""The most pairs a mode takes."""

TRIM = 0.2
"""The fraction of the log ratios trimmed from each end before they are averaged."""

MAX_SECONDS = 600.0
"""The longest a mode keeps adding pairs once it has :data:`MIN_PAIRS`."""

MIN_REPEAT_SECONDS = 0.05
"""The shortest a repeat of the reference may last; short calls run many times."""

MAX_CALLS = 200_000
"""The most calls one repeat makes."""

INPUT_SETS = 16
"""Copies of the varying inputs the timed calls cycle through. With the
version bump before every call, no call sees a tensor of the same identity and
version as any earlier call, so a cache keyed on them cannot stand in for the
computation."""


def compiled_program(source: str) -> MonadicProgram:
    """Compile a module's exported program through the public API.

    Parameters
    ----------
    source : str
        The QVR source of a module that exports one program.

    Returns
    -------
    MonadicProgram
        The compiled program.

    Raises
    ------
    TypeError
        If the module's export is not a program.
    """
    exported = loads(source).morphism
    if not isinstance(exported, MonadicProgram):
        raise TypeError(
            f"a parity case times a program, and the module exports {type(exported).__name__}"
        )
    return exported


def real(value: float) -> torch.Tensor:
    """A float64 scalar, for a constant parameter of a reference's distribution.

    A ``torch.distributions`` family given a Python float holds it as a
    tensor of the default dtype (float32), and computes its log density with
    float32 constants; a reference that must agree with float64 programs to
    float64 precision passes its constants through this function.

    Parameters
    ----------
    value : float
        The constant.

    Returns
    -------
    torch.Tensor
        The constant as a zero-dimensional float64 tensor.
    """
    return torch.tensor(value, dtype=torch.float64)


class Tolerance(dx.Model):
    """How closely two values must agree, as in :func:`torch.testing.assert_close`.

    Attributes
    ----------
    rtol : float
        The relative tolerance.
    atol : float
        The absolute tolerance.
    """

    rtol: float
    atol: float


class RatioEstimate(dx.Model):
    """The ratio of QVR time to reference time, with its interval and verdict.

    Attributes
    ----------
    ratio : float
        The exponential of the trimmed mean of the log paired ratios
        ``log(qvr_time / reference_time)``.
    lower : float
        The lower bound of the bootstrap interval of that ratio.
    upper : float
        The upper bound of the bootstrap interval of that ratio.
    verdict : str
        ``fail`` when ``lower > PARITY``, ``pass`` when ``upper <= PARITY``,
        ``inconclusive`` otherwise.
    pairs : int
        The pairs the estimate is computed from.
    """

    ratio: float
    lower: float
    upper: float
    verdict: str
    pairs: int

    @property
    def ci_verdict(self) -> CIVerdict:
        """Classify the interval against the parity target and CI limit."""
        if self.upper <= PARITY:
            return "pass"
        if self.lower <= PARITY:
            return "inconclusive"
        return "warning" if self.lower <= CI_LIMIT else "fail"


class Timing(dx.Model):
    """The timings of one mode of a case.

    Attributes
    ----------
    mode : str
        ``forward`` or ``backward``.
    qvr_median : float
        The median seconds of one call of the QVR program.
    reference_median : float
        The median seconds of one call of the reference.
    estimate : RatioEstimate
        The paired ratio, its interval and the verdict.
    qvr_spread : float
        The interquartile range of the QVR repeats over their median.
    reference_spread : float
        The interquartile range of the reference repeats over their median.
    calls : int
        The calls of each computation in one repeat.
    """

    mode: str
    qvr_median: float
    reference_median: float
    estimate: RatioEstimate
    qvr_spread: float
    reference_spread: float
    calls: int

    @property
    def ratio(self) -> float:
        """The estimated ratio.

        Returns
        -------
        float
            The exponential of the trimmed mean of the log paired ratios.
        """
        return self.estimate.ratio

    @property
    def passed(self) -> bool:
        """Whether the mode did not fail.

        Returns
        -------
        bool
            Whether the lower bound of the interval is at most :data:`PARITY`.
        """
        return self.estimate.verdict != "fail"

    def describe(self, case: str) -> str:
        """One line naming both medians, the ratio, its interval and the verdict.

        Parameters
        ----------
        case : str
            The case's name.

        Returns
        -------
        str
            The line.
        """
        estimate = self.estimate
        return (
            f"{case} [{self.mode}]: qvr median {self.qvr_median * 1e3:.4f} ms, "
            f"reference median {self.reference_median * 1e3:.4f} ms, "
            f"ratio {estimate.ratio:.3f} "
            f"({CONFIDENCE:.1%} interval {estimate.lower:.3f} to {estimate.upper:.3f}) "
            f"{estimate.verdict} against parity {PARITY:.2f}, "
            f"CI {estimate.ci_verdict} "
            f"({estimate.pairs} pairs of repeats of {self.calls} calls, spread "
            f"{self.qvr_spread:.2f} / {self.reference_spread:.2f})"
        )


class ParityResult(dx.Model):
    """The measured result of one case.

    Attributes
    ----------
    case : str
        The case's name.
    sizes : str
        The sizes the case runs at, as the case states them.
    threads : int
        The intra-op thread count of the timings.
    timings : tuple[Timing, ...]
        One timing per mode.
    """

    case: str
    sizes: str
    threads: int
    timings: tuple[Timing, ...]

    @property
    def passed(self) -> bool:
        """Whether no mode failed.

        Returns
        -------
        bool
            Whether every timing passed.
        """
        return all(timing.passed for timing in self.timings)

    def as_json(self) -> dict[str, str | int | list[dict[str, str | int | float]]]:
        """The result as JSON values.

        Returns
        -------
        dict[str, str | int | list[dict[str, str | int | float]]]
            The case, its sizes and threads, and each timing with its verdict.
        """
        return {
            "case": self.case,
            "sizes": self.sizes,
            "threads": self.threads,
            "timings": [
                {
                    "mode": timing.mode,
                    "qvr_median_seconds": timing.qvr_median,
                    "reference_median_seconds": timing.reference_median,
                    "ratio": timing.estimate.ratio,
                    "lower": timing.estimate.lower,
                    "upper": timing.estimate.upper,
                    "parity": PARITY,
                    "verdict": timing.estimate.verdict,
                    "ci_verdict": timing.estimate.ci_verdict,
                    "pairs": timing.estimate.pairs,
                    "qvr_spread": timing.qvr_spread,
                    "reference_spread": timing.reference_spread,
                    "calls": timing.calls,
                    "passed": int(timing.passed),
                }
                for timing in self.timings
            ],
        }


class ParityFailure(AssertionError):
    """A QVR program is slower than its reference beyond measurement noise."""


@contextmanager
def pinned_threads(threads: int) -> Iterator[None]:
    """Run a block at a fixed intra-op thread count.

    Parameters
    ----------
    threads : int
        The thread count.

    Yields
    ------
    None
        While the block runs.
    """
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _spread(times: Sequence[float]) -> float:
    """The interquartile range of some times over their median.

    Parameters
    ----------
    times : Sequence[float]
        The times.

    Returns
    -------
    float
        The relative spread.
    """
    first, _, third = statistics.quantiles(times, n=4)
    return (third - first) / statistics.median(times)


def _check_repeats(
    qvr_times: Sequence[float], reference_times: Sequence[float]
) -> None:
    """Check that the two series contain complete, positive, finite pairs."""
    if len(qvr_times) != len(reference_times):
        raise ValueError(
            f"paired repeats differ in number: {len(qvr_times)} against "
            f"{len(reference_times)}"
        )
    if len(qvr_times) < 5:
        raise ValueError(
            f"a parity estimate needs at least 5 pairs, not {len(qvr_times)}"
        )
    for series in (qvr_times, reference_times):
        if any(not math.isfinite(elapsed) or elapsed <= 0 for elapsed in series):
            raise ValueError("repeat times must be positive and finite")


def _check_estimate(ratio: float, lower: float, upper: float) -> None:
    """Refuse undefined ratios or bounds before assigning a timing verdict."""
    if not all(math.isfinite(value) and value > 0 for value in (ratio, lower, upper)):
        raise ValueError(
            "the timing ratio and its interval must be positive and finite"
        )
    if lower > upper:
        raise ValueError("the timing interval has reversed bounds")


def estimate_ratio(
    qvr_times: Sequence[float], reference_times: Sequence[float]
) -> RatioEstimate:
    """The paired ratio of two series of repeats, its interval and the verdict.

    Parameters
    ----------
    qvr_times : Sequence[float]
        The seconds per call of each QVR repeat.
    reference_times : Sequence[float]
        The seconds per call of each reference repeat, pair by pair with
        ``qvr_times``.

    Returns
    -------
    RatioEstimate
        The trimmed paired ratio, the percentile bootstrap interval of that
        ratio at level :data:`CONFIDENCE`, and the verdict against
        :data:`PARITY`.

    Raises
    ------
    ValueError
        If the series differ in length, hold fewer than five pairs, or hold a
        time that is nonpositive or nonfinite, or if the ratio is undefined.
    """
    _check_repeats(qvr_times, reference_times)
    logs = torch.log(torch.tensor(qvr_times, dtype=torch.float64)) - torch.log(
        torch.tensor(reference_times, dtype=torch.float64)
    )
    count = len(logs)
    cut = int(TRIM * count)
    generator = torch.Generator().manual_seed(BOOTSTRAP_SEED)
    resampled = torch.randint(count, (BOOTSTRAP_RESAMPLES, count), generator=generator)
    kept = slice(cut, count - cut)
    resampled_ratios = logs[resampled].sort(dim=1).values[:, kept].mean(dim=1).exp()
    tail = (1.0 - CONFIDENCE) / 2.0
    lower = float(torch.quantile(resampled_ratios, tail))
    upper = float(torch.quantile(resampled_ratios, 1.0 - tail))
    ratio = float(logs.sort().values[kept].mean().exp())
    _check_estimate(ratio, lower, upper)
    verdict: Verdict = (
        "fail" if lower > PARITY else "pass" if upper <= PARITY else "inconclusive"
    )
    return RatioEstimate(
        ratio=ratio,
        lower=lower,
        upper=upper,
        verdict=verdict,
        pairs=count,
    )


def collect_pairs(
    pair: PairSource,
    *,
    min_pairs: int = MIN_PAIRS,
    max_pairs: int = MAX_PAIRS,
    max_seconds: float = MAX_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[list[float], list[float], RatioEstimate]:
    """Take pairs of repeats until the verdict is decided or the budget is spent.

    Parameters
    ----------
    pair : PairSource
        Takes one pair.
    min_pairs : int
        The pairs taken before the first estimate.
    max_pairs : int
        The most pairs taken.
    max_seconds : float
        The longest pairs are added after the first estimate.
    clock : Callable[[], float]
        The clock the budget is measured on.

    Returns
    -------
    tuple[list[float], list[float], RatioEstimate]
        The QVR and reference seconds per call of each pair, and the estimate
        over all of them.

    Raises
    ------
    ValueError
        If fewer than five pairs are asked for, or a maximum below the minimum.
    """
    if min_pairs < 5:
        raise ValueError(f"a parity timing needs at least 5 pairs, not {min_pairs}")
    if max_pairs < min_pairs:
        raise ValueError(
            f"the most pairs ({max_pairs}) is fewer than the least ({min_pairs})"
        )
    qvr_times: list[float] = []
    reference_times: list[float] = []

    def take(count: int) -> None:
        for _ in range(count):
            qvr_time, reference_time = pair(len(qvr_times))
            qvr_times.append(qvr_time)
            reference_times.append(reference_time)

    take(min_pairs)
    started = clock()
    estimate = estimate_ratio(qvr_times, reference_times)
    while (
        estimate.verdict == "inconclusive"
        and len(qvr_times) < max_pairs
        and clock() - started < max_seconds
    ):
        grown = min(max_pairs, math.ceil(len(qvr_times) * PAIR_GROWTH))
        take(grown - len(qvr_times))
        estimate = estimate_ratio(qvr_times, reference_times)
    return qvr_times, reference_times, estimate


def _nothing() -> None:
    """Prepare nothing before a call."""


def _repeat(run: Call, calls: int, prepare: Callable[[], None] = _nothing) -> float:
    """Time one repeat, call by call, leaving out each call's preparation.

    Parameters
    ----------
    run : Call
        One call.
    calls : int
        The calls of the repeat.
    prepare : Callable[[], None]
        What runs before each call, untimed: the turn to the next set of
        inputs.

    Returns
    -------
    float
        The seconds per call.
    """
    gc.collect()
    gc.disable()
    clock = time.perf_counter
    try:
        if sys.platform == "emscripten" and prepare is _nothing:
            # A cache hit can fit entirely inside one browser clock tick.
            # Only fixed inputs allow timing the loop as one interval.
            start = clock()
            for _ in range(calls):
                run()
            return (clock() - start) / calls
        elapsed = 0.0
        for _ in range(calls):
            prepare()
            start = clock()
            run()
            elapsed += clock() - start
        return elapsed / calls
    finally:
        gc.enable()


def calibrate(run: Call, prepare: Callable[[], None] = _nothing) -> int:
    """The calls a repeat makes so that it lasts :data:`MIN_REPEAT_SECONDS`.

    The count doubles until a run of that many calls lasts a tenth of the
    target, then scales to the target, so that a call of microseconds is
    timed over many calls rather than read off one.

    Parameters
    ----------
    run : Call
        One call of the reference.
    prepare : Callable[[], None]
        What runs, untimed, before each call.

    Returns
    -------
    int
        The calls, at least one and at most :data:`MAX_CALLS`.
    """
    calls = 1
    while True:
        elapsed = _repeat(run, calls, prepare) * calls
        if elapsed >= MIN_REPEAT_SECONDS / 10.0 or calls >= MAX_CALLS:
            break
        calls *= 2
    per_call = max(elapsed / calls, 1e-9)
    return max(1, min(MAX_CALLS, math.ceil(MIN_REPEAT_SECONDS / per_call)))


def time_pair(
    qvr: Call,
    reference: Call,
    *,
    min_pairs: int = MIN_PAIRS,
    prepare_qvr: Callable[[], None] = _nothing,
    prepare_reference: Callable[[], None] = _nothing,
) -> tuple[list[float], list[float], int, RatioEstimate]:
    """Time two calls against each other.

    Parameters
    ----------
    qvr : Call
        One call of the QVR program.
    reference : Call
        One call of the reference.
    min_pairs : int
        The pairs of repeats taken before the first estimate.
    prepare_qvr : Callable[[], None]
        What runs, untimed, before each call of the QVR program.
    prepare_reference : Callable[[], None]
        What runs, untimed, before each call of the reference.

    Returns
    -------
    tuple[list[float], list[float], int, RatioEstimate]
        The seconds per call of each QVR repeat and of each reference repeat,
        the calls per repeat, and the paired estimate.

    Raises
    ------
    ValueError
        If fewer than five pairs are asked for.
    """
    if min_pairs < 5:
        raise ValueError(f"a parity timing needs at least 5 pairs, not {min_pairs}")
    for _ in range(WARMUP):
        prepare_qvr()
        qvr()
        prepare_reference()
        reference()
    calls = calibrate(reference, prepare_reference)
    if sys.platform == "emscripten" and prepare_qvr is prepare_reference is _nothing:
        # The reference may take milliseconds while a cached answer takes
        # microseconds. Resolve the faster repeat too, with equal call counts.
        while calls < MAX_CALLS and _repeat(qvr, calls) * calls < 0.001:
            calls = min(2 * calls, MAX_CALLS)
    # One untimed repeat of each at the calibrated count, so that caches and
    # allocator pools are in their steady state before the first pair.
    _repeat(qvr, calls, prepare_qvr)
    _repeat(reference, calls, prepare_reference)

    def pair(index: int) -> tuple[float, float]:
        if index % 2 == 0:
            qvr_time = _repeat(qvr, calls, prepare_qvr)
            return qvr_time, _repeat(reference, calls, prepare_reference)
        reference_time = _repeat(reference, calls, prepare_reference)
        return _repeat(qvr, calls, prepare_qvr), reference_time

    qvr_times, reference_times, estimate = collect_pairs(pair, min_pairs=min_pairs)
    return qvr_times, reference_times, calls, estimate


def _input_sets(
    inputs: Inputs,
    varying: Sequence[str],
    differentiate: Sequence[str],
    *,
    count: int = INPUT_SETS,
) -> list[dict[str, torch.Tensor]]:
    """Copies of the inputs for the timed calls to cycle through.

    The inputs that do not vary are copied once and shared by every set, as
    data stay the same tensors across the calls of an inference loop. Each
    varying input gets a fresh copy in every set, as a latent or a parameter
    is a new tensor at every call of an inference loop. The differentiated
    inputs are leaves that need gradients.

    Parameters
    ----------
    inputs : Inputs
        The inputs.
    varying : Sequence[str]
        The inputs that change between calls in real use.
    differentiate : Sequence[str]
        The inputs to differentiate with respect to, all of them varying.
    count : int
        The number of sets. The gradient agreement check uses one, and
        each timed phase uses :data:`INPUT_SETS` per implementation.

    Returns
    -------
    list[dict[str, torch.Tensor]]
        Independent sets of varying inputs with shared tensors for constant data.
    """
    shared = {
        name: value.detach().clone().requires_grad_(name in differentiate)
        for name, value in inputs.items()
        if name not in varying
    }
    return [
        {
            **shared,
            **{
                name: inputs[name]
                .detach()
                .clone()
                .requires_grad_(name in differentiate)
                for name in varying
            },
        }
        for _ in range(count)
    ]


_INPUT_BANK_BYTES = 128 << 20 if sys.platform == "emscripten" else None


class _Cycle:
    """Calls of a computation that each see inputs no earlier call saw.

    Before every call (untimed) the cycle turns to the next of its sets and
    bumps the version counter of that set's varying tensors, so neither a
    tensor's identity nor its version repeats between consecutive calls, and a
    result memoized on them is never reused: in an inference loop the latents
    are new values at every call.

    Parameters
    ----------
    compute : Callable[[Mapping[str, torch.Tensor]], torch.Tensor | tuple[torch.Tensor, ...]]
        The computation.
    inputs : Inputs
        The tensors to copy into independent input sets.
    differentiate : Sequence[str]
        Which inputs require gradients.
    varying : Sequence[str]
        The names of the inputs that vary.
    """

    def __init__(
        self,
        compute: Callable[
            [Mapping[str, torch.Tensor]], torch.Tensor | tuple[torch.Tensor, ...]
        ],
        inputs: Inputs,
        varying: Sequence[str],
        differentiate: Sequence[str] = (),
    ) -> None:
        self._compute = compute
        # Two banks of large recordings alone can exceed wasm32's entire
        # address space. Make fresh copies during untimed preparation on
        # both sides instead. No timed call may reuse the previous leaves.
        self._fresh = (
            _INPUT_BANK_BYTES is not None
            and INPUT_SETS * sum(inputs[name].nbytes for name in varying)
            > _INPUT_BANK_BYTES
        )
        self._sets = _input_sets(
            inputs, varying, differentiate, count=1 if self._fresh else INPUT_SETS
        )
        self._originals = (
            {name: inputs[name] for name in varying} if self._fresh else {}
        )
        self._differentiate = differentiate
        self._varying = [[inputs[name] for name in varying] for inputs in self._sets]
        self._index = 0

    def prepare(self) -> None:
        """Turn to the next set and give its varying tensors a new version."""
        self._index = (self._index + 1) % len(self._sets)
        with torch.no_grad():
            if self._fresh:
                current = self._sets[self._index]
                for name, value in self._originals.items():
                    current[name] = (
                        value.detach()
                        .clone()
                        .requires_grad_(name in self._differentiate)
                    )
                self._varying[self._index] = [current[name] for name in self._originals]
            for tensor in self._varying[self._index]:
                # An in-place no-op that advances the tensor's version counter.
                tensor.mul_(1)

    def __call__(self) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Compute at the current set.

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, ...]
            The computation's value.
        """
        return self._compute(self._sets[self._index])


def _gradient(
    compute: Computation,
    leaves: Mapping[str, torch.Tensor],
    differentiate: Sequence[str],
) -> tuple[torch.Tensor, ...]:
    """The gradient of the summed value with respect to some inputs.

    Parameters
    ----------
    compute : Computation
        The computation.
    leaves : Mapping[str, torch.Tensor]
        Its inputs.
    differentiate : Sequence[str]
        The inputs to differentiate with respect to.

    Returns
    -------
    tuple[torch.Tensor, ...]
        One gradient per name, in order.
    """
    value = compute(leaves).sum()
    return torch.autograd.grad(value, [leaves[name] for name in differentiate])


def _timing(
    mode: str, measured: tuple[list[float], list[float], int, RatioEstimate]
) -> Timing:
    """Summarize the repeats of one mode.

    Parameters
    ----------
    mode : str
        The mode.
    measured : tuple[list[float], list[float], int, RatioEstimate]
        What :func:`time_pair` returned.

    Returns
    -------
    Timing
        The summary.
    """
    qvr_times, reference_times, calls, estimate = measured
    _check_repeats(qvr_times, reference_times)
    _check_estimate(estimate.ratio, estimate.lower, estimate.upper)
    if calls < 1 or estimate.pairs != len(qvr_times):
        raise ValueError(f"{mode} timing has an invalid call or pair count")
    return Timing(
        mode=mode,
        qvr_median=statistics.median(qvr_times),
        reference_median=statistics.median(reference_times),
        estimate=estimate,
        qvr_spread=_spread(qvr_times),
        reference_spread=_spread(reference_times),
        calls=calls,
    )


@contextmanager
def _seeded(seed: int | None) -> Iterator[None]:
    """Seed the global generator for a block, when a seed is given.

    Parameters
    ----------
    seed : int | None
        The seed, or ``None`` to leave the generator alone.

    Yields
    ------
    None
        While the block runs.
    """
    if seed is not None:
        torch.manual_seed(seed)
    yield


def _profile_forward(
    case: str,
    qvr: Computation,
    reference: Computation,
    inputs: Inputs,
    varying: Sequence[str],
) -> None:
    """Record warm CPU operators outside the timed repeats of a failed case.

    Parameters
    ----------
    case : str
        The case's name. ``QUIVERS_PARITY_PROFILE`` accepts
        space-separated globs selecting cases to profile.
    qvr, reference : Computation
        The same computations as in the failed forward timing.
    inputs : Inputs
        The inputs for the two computations.
    varying : Sequence[str]
        Which inputs are fresh at each call.
    """
    patterns = os.environ.get("QUIVERS_PARITY_PROFILE", "").split()
    directory = os.environ.get("QUIVERS_PARITY_REPORT")
    if not directory or not any(fnmatchcase(case, pattern) for pattern in patterns):
        return

    lines = []
    try:
        with pinned_threads(THREADS), torch.no_grad():
            for label, computation in (("QVR", qvr), ("Reference", reference)):
                cycle = _Cycle(computation, inputs, varying)
                for _ in range(WARMUP):
                    cycle.prepare()
                    cycle()
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU],
                    record_shapes=True,
                ) as profiler:
                    for _ in range(3):
                        cycle.prepare()
                        cycle()
                lines.append(label)
                lines.append(
                    profiler.key_averages(group_by_input_shape=True).table(
                        sort_by="self_cpu_time_total", row_limit=20
                    )
                )
    except Exception as error:
        lines.append(f"Profiling failed: {error}")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{case}-forward-profile.txt").write_text("\n".join(lines) + "\n")


class ParityRecorder:
    """Check parity cases and keep their results for the session's report.

    Parameters
    ----------
    ci : bool
        Apply the CI limit and warn about timings that miss parity within it.

    Attributes
    ----------
    results : list[ParityResult]
        Every case checked so far with its verdict at the parity target.
    """

    def __init__(self, *, ci: bool = False) -> None:
        self.results: list[ParityResult] = []
        self._ci = ci

    def check(
        self,
        case: str,
        *,
        qvr: Computation,
        reference: Computation,
        inputs: Inputs,
        sizes: str,
        tolerance: Tolerance,
        differentiate: Sequence[str] = (),
        gradient_tolerance: Tolerance | None = None,
        seed: int | None = None,
        varying: Sequence[str] | None = None,
        min_pairs: int = MIN_PAIRS,
    ) -> ParityResult:
        """Check that a QVR program agrees with its reference and keeps pace with it.

        Parameters
        ----------
        case : str
            The case's name, unique across the suite.
        qvr : Computation
            The value computed by the compiled QVR program.
        reference : Computation
            The same value computed by direct PyTorch or SciPy calls.
        inputs : Inputs
            The inputs both computations read.
        sizes : str
            The sizes the case runs at, for the report.
        tolerance : Tolerance
            How closely the two values must agree.
        differentiate : Sequence[str]
            The inputs whose gradients are compared and timed. With none, the
            case has no ``backward`` mode.
        gradient_tolerance : Tolerance | None
            How closely the gradients must agree; required when
            ``differentiate`` names an input.
        seed : int | None
            For a random computation: the seed of the global generator before
            each call of the agreement checks, so that both computations draw
            the same numbers. The timed calls are never reseeded.
        varying : Sequence[str] | None
            The inputs that change between calls in real use (latents,
            parameters, positions), which every timed call receives as fresh
            tensors; the others (data) are the same tensors at every call.
            ``None`` means the differentiated inputs. A case with no
            differentiated input names them, or passes ``()`` when nothing
            the computation reads changes between calls (a training step,
            whose state changes inside it).
        min_pairs : int
            The pairs of repeats taken before the first estimate.

        Returns
        -------
        ParityResult
            The result, also kept in :attr:`results`.

        Raises
        ------
        ValueError
            If ``differentiate`` or ``varying`` names an input that does not
            exist, ``differentiate`` names inputs without a
            ``gradient_tolerance``, or a case with no differentiated input
            leaves ``varying`` unstated.
        AssertionError
            If the values or the gradients disagree.
        ParityFailure
            If the QVR program is slower than its reference beyond the noise
            of the measurement in either mode: the lower bound of the
            interval of the ratio exceeds :data:`PARITY` in a local run
            or :data:`CI_LIMIT` in CI.
        """
        if varying is None:
            if not differentiate:
                raise ValueError(
                    f"{case}: name the inputs that change between calls in real use "
                    "(varying=...), or pass varying=() when none do"
                )
            varying = tuple(differentiate)
        varying = tuple(dict.fromkeys((*varying, *differentiate)))
        missing = [name for name in varying if name not in inputs]
        if missing:
            raise ValueError(
                f"{case}: no inputs named {missing} to vary or differentiate"
            )
        if differentiate and gradient_tolerance is None:
            raise ValueError(
                f"{case}: a differentiated case needs a gradient tolerance"
            )
        progress = os.environ.get("QUIVERS_PARITY_PROGRESS") == "1"

        def phase(label: str) -> None:
            # Keep the last untimed phase visible even if the process dies
            # before pytest can flush captured output.
            if progress:
                print(f"{case}: {label}", file=sys.__stdout__, flush=True)

        with pinned_threads(THREADS):
            with torch.no_grad():
                phase("QVR value")
                with _seeded(seed):
                    actual = qvr(inputs)
                phase("reference value")
                with _seeded(seed):
                    expected = reference(inputs)
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=tolerance.rtol,
                    atol=tolerance.atol,
                    msg=lambda message: f"{case}: values disagree\n{message}",
                )
            if differentiate and gradient_tolerance is not None:
                phase("QVR gradients")
                with _seeded(seed):
                    actual_gradients = _gradient(
                        qvr,
                        _input_sets(inputs, varying, differentiate, count=1)[0],
                        differentiate,
                    )
                phase("reference gradients")
                with _seeded(seed):
                    expected_gradients = _gradient(
                        reference,
                        _input_sets(inputs, varying, differentiate, count=1)[0],
                        differentiate,
                    )
                for position, name in enumerate(differentiate):
                    torch.testing.assert_close(
                        actual_gradients[position],
                        expected_gradients[position],
                        rtol=gradient_tolerance.rtol,
                        atol=gradient_tolerance.atol,
                        msg=lambda message, name=name: (
                            f"{case}: gradients with respect to {name} disagree\n{message}"
                        ),
                    )
                del actual_gradients, expected_gradients
            with torch.no_grad():
                phase("forward timings")
                qvr_forward = _Cycle(qvr, inputs, varying)
                reference_forward = _Cycle(reference, inputs, varying)
                timings = [
                    _timing(
                        "forward",
                        time_pair(
                            qvr_forward,
                            reference_forward,
                            min_pairs=min_pairs,
                            prepare_qvr=qvr_forward.prepare,
                            prepare_reference=reference_forward.prepare,
                        ),
                    )
                ]
                if progress:
                    print(timings[0].describe(case), flush=True)
                # Large fixtures need independent inputs for both sides of a
                # pair. Their forward and backward cycles can live separately.
                del qvr_forward, reference_forward
            if differentiate:
                phase("backward timings")
                qvr_backward = _Cycle(
                    lambda leaves: _gradient(qvr, leaves, differentiate),
                    inputs,
                    varying,
                    differentiate,
                )
                reference_backward = _Cycle(
                    lambda leaves: _gradient(reference, leaves, differentiate),
                    inputs,
                    varying,
                    differentiate,
                )
                timings.append(
                    _timing(
                        "backward",
                        time_pair(
                            qvr_backward,
                            reference_backward,
                            min_pairs=min_pairs,
                            prepare_qvr=qvr_backward.prepare,
                            prepare_reference=reference_backward.prepare,
                        ),
                    )
                )
                if progress:
                    print(timings[-1].describe(case), flush=True)
        result = ParityResult(
            case=case, sizes=sizes, threads=THREADS, timings=tuple(timings)
        )
        self.results.append(result)
        failures = [
            timing.describe(case)
            for timing in result.timings
            if (timing.estimate.ci_verdict if self._ci else timing.estimate.verdict)
            == "fail"
        ]
        if result.timings[0].estimate.verdict != "pass":
            _profile_forward(case, qvr, reference, inputs, varying)
        if failures:
            message = (
                f"The lower timing bound exceeds the CI limit of {CI_LIMIT:.2f}:"
                if self._ci
                else "QVR is slower than its reference beyond measurement noise:"
            )
            raise ParityFailure(message + "\n" + "\n".join(failures))
        return result


def machine() -> dict[str, str | int | float]:
    """The facts about the machine and the protocol a report needs.

    Returns
    -------
    dict[str, str | int | float]
        The torch and Python versions, the platform and CPU, the CPU
        capability selected by torch, the processor and pinned thread
        counts, the parity target, the CI limit, and the confidence level.
    """
    processor = platform.processor()
    if platform.system() == "Linux":
        try:
            model = next(
                line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            )
        except OSError, StopIteration:
            pass
        else:
            processor = model
    return {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": processor,
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "processors": os.cpu_count() or 0,
        "threads": THREADS,
        "parity": PARITY,
        "ci_limit": CI_LIMIT,
        "confidence": CONFIDENCE,
    }


def summary(results: Sequence[ParityResult]) -> str:
    """A Markdown table of some results.

    Parameters
    ----------
    results : Sequence[ParityResult]
        The results.

    Returns
    -------
    str
        One row per case and mode.
    """
    lines = [
        "| Case | Mode | Sizes | QVR median (ms) | Reference median (ms) | Ratio | "
        f"{CONFIDENCE:.1%} interval | Pairs | Parity verdict | CI verdict |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |",
    ]
    lines += [
        f"| {result.case} | {timing.mode} | {result.sizes} | "
        f"{timing.qvr_median * 1e3:.4f} | {timing.reference_median * 1e3:.4f} | "
        f"{timing.estimate.ratio:.3f} | "
        f"{timing.estimate.lower:.3f} to {timing.estimate.upper:.3f} | "
        f"{timing.estimate.pairs} | "
        f"{timing.estimate.verdict} | {timing.estimate.ci_verdict} |"
        for result in results
        for timing in result.timings
    ]
    return "\n".join(lines)
