"""Time a QVR program against a direct implementation of the same computation.

A parity case hands :meth:`ParityRecorder.check` two computations of one
value: ``qvr``, which runs a program compiled once through the public API
(:func:`quivers.dsl.loads`), and ``reference``, which computes the same value
with direct PyTorch or SciPy calls. Both receive the same named input tensors.
The check

1. compares the two values, and the gradients with respect to the inputs the
   case names, at the case's pinned tolerances;
2. times the computation alone (``forward``, under :func:`torch.no_grad`) and,
   when the case names inputs to differentiate, the computation followed by
   its gradient (``backward``);
3. records both medians, their ratio, and the factor the case may show; and
4. fails when ``median(qvr) > factor * median(reference)`` in either mode.

The timings are made to be stable on a shared runner: the thread count is
pinned, both computations are warmed up, each repeat runs enough calls to
last at least :data:`MIN_REPEAT_SECONDS`, the repeats of the two computations
are interleaved (in alternating order) so that a slow stretch of the machine
falls on both, the garbage collector is paused while a repeat runs, and the
medians of the repeats are compared.
"""

from __future__ import annotations

import gc
import math
import os
import platform
import statistics
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager

import didactic.api as dx
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from tests.benchmarks.parity.factors import factor_of

type Inputs = Mapping[str, torch.Tensor]
"""The named input tensors of a case."""

type Computation = Callable[[Inputs], torch.Tensor]
"""One way to compute a case's value from its inputs."""

THREADS = int(os.environ.get("QUIVERS_PARITY_THREADS", "1"))
"""The intra-op thread count every timing runs at."""

WARMUP = 3
"""Calls of each computation before any is timed."""

REPEATS = 15
"""Timed repeats of each computation, whose median is compared."""

MIN_REPEAT_SECONDS = 0.05
"""The shortest a repeat of the reference may last; short calls run several times."""

MAX_CALLS = 1000
"""The most calls one repeat makes."""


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
    ratio : float
        ``qvr_median / reference_median``.
    factor : float
        The largest ratio that passes.
    qvr_spread : float
        The interquartile range of the QVR repeats over their median.
    reference_spread : float
        The interquartile range of the reference repeats over their median.
    calls : int
        The calls of each computation in one repeat.
    repeats : int
        The timed repeats of each computation.
    """

    mode: str
    qvr_median: float
    reference_median: float
    ratio: float
    factor: float
    qvr_spread: float
    reference_spread: float
    calls: int
    repeats: int

    @property
    def passed(self) -> bool:
        """Whether the QVR program is within the factor of the reference.

        Returns
        -------
        bool
            ``qvr_median <= factor * reference_median``.
        """
        return self.qvr_median <= self.factor * self.reference_median

    def describe(self, case: str) -> str:
        """One line naming both medians, the ratio and the factor.

        Parameters
        ----------
        case : str
            The case's name.

        Returns
        -------
        str
            The line.
        """
        verdict = "within" if self.passed else "exceeds"
        return (
            f"{case} [{self.mode}]: qvr median {self.qvr_median * 1e3:.3f} ms, "
            f"reference median {self.reference_median * 1e3:.3f} ms, "
            f"ratio {self.ratio:.3f} {verdict} factor {self.factor:.2f} "
            f"({self.repeats} repeats of {self.calls} calls, spread "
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
        """Whether every mode is within its factor.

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
                    "ratio": timing.ratio,
                    "factor": timing.factor,
                    "qvr_spread": timing.qvr_spread,
                    "reference_spread": timing.reference_spread,
                    "calls": timing.calls,
                    "repeats": timing.repeats,
                    "passed": int(timing.passed),
                }
                for timing in self.timings
            ],
        }


class ParityFailure(AssertionError):
    """A QVR program is slower than its reference by more than its factor."""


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


def _repeat(
    run: Callable[[], torch.Tensor | tuple[torch.Tensor, ...]], calls: int
) -> float:
    """Time one repeat.

    Parameters
    ----------
    run : Callable[[], torch.Tensor | tuple[torch.Tensor, ...]]
        One call.
    calls : int
        The calls of the repeat.

    Returns
    -------
    float
        The seconds per call.
    """
    gc.collect()
    gc.disable()
    try:
        start = time.perf_counter()
        for _ in range(calls):
            run()
        return (time.perf_counter() - start) / calls
    finally:
        gc.enable()


def time_pair(
    qvr: Callable[[], torch.Tensor | tuple[torch.Tensor, ...]],
    reference: Callable[[], torch.Tensor | tuple[torch.Tensor, ...]],
    *,
    repeats: int = REPEATS,
) -> tuple[list[float], list[float], int]:
    """Time two calls against each other.

    Parameters
    ----------
    qvr : Callable[[], torch.Tensor | tuple[torch.Tensor, ...]]
        One call of the QVR program.
    reference : Callable[[], torch.Tensor | tuple[torch.Tensor, ...]]
        One call of the reference.
    repeats : int
        The timed repeats of each.

    Returns
    -------
    tuple[list[float], list[float], int]
        The seconds per call of each QVR repeat and of each reference repeat,
        and the calls per repeat.

    Raises
    ------
    ValueError
        If fewer than five repeats are asked for, too few for a median and
        quartiles to mean anything.
    """
    if repeats < 5:
        raise ValueError(f"a parity timing needs at least 5 repeats, not {repeats}")
    for _ in range(WARMUP):
        qvr()
        reference()
    single = _repeat(reference, 1)
    calls = max(1, min(MAX_CALLS, math.ceil(MIN_REPEAT_SECONDS / max(single, 1e-9))))
    qvr_times: list[float] = []
    reference_times: list[float] = []
    for index in range(repeats):
        if index % 2 == 0:
            qvr_times.append(_repeat(qvr, calls))
            reference_times.append(_repeat(reference, calls))
        else:
            reference_times.append(_repeat(reference, calls))
            qvr_times.append(_repeat(qvr, calls))
    return qvr_times, reference_times, calls


def _leaves(inputs: Inputs, differentiate: Sequence[str]) -> dict[str, torch.Tensor]:
    """Copies of the inputs, the differentiated ones as leaves that need gradients.

    Parameters
    ----------
    inputs : Inputs
        The inputs.
    differentiate : Sequence[str]
        The names to differentiate with respect to.

    Returns
    -------
    dict[str, torch.Tensor]
        The copies.
    """
    return {
        name: value.detach().clone().requires_grad_(name in differentiate)
        for name, value in inputs.items()
    }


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
    mode: str,
    case: str,
    measured: tuple[list[float], list[float], int],
) -> Timing:
    """Summarize the repeats of one mode.

    Parameters
    ----------
    mode : str
        The mode.
    case : str
        The case.
    measured : tuple[list[float], list[float], int]
        What :func:`time_pair` returned.

    Returns
    -------
    Timing
        The summary.
    """
    qvr_times, reference_times, calls = measured
    qvr_median = statistics.median(qvr_times)
    reference_median = statistics.median(reference_times)
    return Timing(
        mode=mode,
        qvr_median=qvr_median,
        reference_median=reference_median,
        ratio=qvr_median / reference_median,
        factor=factor_of(case, mode),
        qvr_spread=_spread(qvr_times),
        reference_spread=_spread(reference_times),
        calls=calls,
        repeats=len(qvr_times),
    )


class ParityRecorder:
    """Check parity cases and keep their results for the session's report.

    Attributes
    ----------
    results : list[ParityResult]
        The result of every case checked so far, passed or not.
    """

    def __init__(self) -> None:
        self.results: list[ParityResult] = []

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
        repeats: int = REPEATS,
    ) -> ParityResult:
        """Check that a QVR program agrees with its reference and keeps pace with it.

        Parameters
        ----------
        case : str
            The case's name, the key of its factors in
            :data:`tests.benchmarks.parity.factors.ABOVE_PARITY`.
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
        repeats : int
            The timed repeats of each computation.

        Returns
        -------
        ParityResult
            The result, also kept in :attr:`results`.

        Raises
        ------
        ValueError
            If ``differentiate`` names an input that does not exist, or names
            inputs without a ``gradient_tolerance``.
        AssertionError
            If the values or the gradients disagree.
        ParityFailure
            If the QVR program is slower than its reference by more than the
            case's factor in either mode.
        """
        missing = [name for name in differentiate if name not in inputs]
        if missing:
            raise ValueError(f"{case}: no inputs named {missing} to differentiate")
        if differentiate and gradient_tolerance is None:
            raise ValueError(
                f"{case}: a differentiated case needs a gradient tolerance"
            )
        with pinned_threads(THREADS):
            with torch.no_grad():
                torch.testing.assert_close(
                    qvr(inputs),
                    reference(inputs),
                    rtol=tolerance.rtol,
                    atol=tolerance.atol,
                    msg=lambda message: f"{case}: values disagree\n{message}",
                )
                timings = [
                    _timing(
                        "forward",
                        case,
                        time_pair(
                            lambda: qvr(inputs),
                            lambda: reference(inputs),
                            repeats=repeats,
                        ),
                    )
                ]
            if differentiate and gradient_tolerance is not None:
                qvr_leaves = _leaves(inputs, differentiate)
                reference_leaves = _leaves(inputs, differentiate)
                for name, actual, expected in zip(
                    differentiate,
                    _gradient(qvr, qvr_leaves, differentiate),
                    _gradient(reference, reference_leaves, differentiate),
                    strict=True,
                ):
                    torch.testing.assert_close(
                        actual,
                        expected,
                        rtol=gradient_tolerance.rtol,
                        atol=gradient_tolerance.atol,
                        msg=lambda message, name=name: (
                            f"{case}: gradients with respect to {name} disagree\n{message}"
                        ),
                    )
                timings.append(
                    _timing(
                        "backward",
                        case,
                        time_pair(
                            lambda: _gradient(qvr, qvr_leaves, differentiate),
                            lambda: _gradient(
                                reference, reference_leaves, differentiate
                            ),
                            repeats=repeats,
                        ),
                    )
                )
        result = ParityResult(
            case=case, sizes=sizes, threads=THREADS, timings=tuple(timings)
        )
        self.results.append(result)
        failures = [
            timing.describe(case) for timing in result.timings if not timing.passed
        ]
        if failures:
            raise ParityFailure(
                "QVR is slower than its reference by more than the pinned factor:\n"
                + "\n".join(failures)
            )
        return result


def machine() -> dict[str, str | int]:
    """The facts about the machine a report needs.

    Returns
    -------
    dict[str, str | int]
        The torch version, the Python version, the platform, the processor
        count, and the pinned thread count.
    """
    return {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processors": os.cpu_count() or 0,
        "threads": THREADS,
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
        "| Case | Mode | Sizes | QVR median (ms) | Reference median (ms) | Ratio | Factor | Result |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    lines += [
        f"| {result.case} | {timing.mode} | {result.sizes} | "
        f"{timing.qvr_median * 1e3:.3f} | {timing.reference_median * 1e3:.3f} | "
        f"{timing.ratio:.3f} | {timing.factor:.2f} | "
        f"{'pass' if timing.passed else 'FAIL'} |"
        for result in results
        for timing in result.timings
    ]
    return "\n".join(lines)
