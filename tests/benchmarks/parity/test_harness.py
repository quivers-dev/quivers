"""The parity harness refuses what it must and reports what it measured.

These tests carry no ``perf`` marker: they run with the ordinary suite, on
computations whose speeds differ by construction (sleeps several times
apart), so that a broken comparison or a lost failure shows up on every
change. The properties of the statistic itself are proved in
``test_statistic.py``.
"""

from __future__ import annotations

import ast
import itertools
import json
import re
import time
import weakref
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from tests.benchmarks.parity import harness
from tests.benchmarks.parity.harness import (
    PARITY,
    THREADS,
    Inputs,
    ParityFailure,
    ParityRecorder,
    Tolerance,
    calibrate,
    collect_pairs,
    estimate_ratio,
    summary,
    time_pair,
)

HERE = Path(__file__).resolve().parent

EXACT = Tolerance(rtol=0.0, atol=0.0)


def _sleeping(seconds: float, scale: float = 1.0) -> Callable[[Inputs], torch.Tensor]:
    """A computation that sleeps and then doubles its input.

    Parameters
    ----------
    seconds : float
        How long each call sleeps.
    scale : float
        A factor applied to the result, to make two computations disagree.

    Returns
    -------
    Callable[[Inputs], torch.Tensor]
        The computation.
    """

    def compute(inputs: Inputs) -> torch.Tensor:
        time.sleep(seconds)
        return 2.0 * scale * inputs["x"]

    return compute


def _inputs() -> dict[str, torch.Tensor]:
    return {"x": torch.arange(3.0, dtype=torch.float64)}


def test_the_parity_factor_is_one_point_zero_five_with_no_exceptions() -> None:
    assert PARITY == 1.05
    assert not (HERE / "factors.py").exists()
    for path in HERE.glob("*.py"):
        tree = ast.parse(path.read_text())
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        assert not names & {"ABOVE_PARITY", "Allowance", "factor_of"}, (
            f"{path.name} names a per-case allowance; parity has no exceptions"
        )


def test_a_case_faster_than_its_reference_passes_and_is_recorded() -> None:
    recorder = ParityRecorder()
    result = recorder.check(
        "harness_fast",
        qvr=_sleeping(0.001),
        reference=_sleeping(0.004),
        inputs=_inputs(),
        sizes="three entries",
        tolerance=EXACT,
        differentiate=("x",),
        gradient_tolerance=EXACT,
        min_pairs=5,
    )
    assert recorder.results == [result]
    assert [timing.mode for timing in result.timings] == ["forward", "backward"]
    for timing in result.timings:
        assert timing.passed and timing.estimate.verdict == "pass"
        assert timing.ratio < 1.0
        assert timing.estimate.lower <= timing.ratio <= timing.estimate.upper
        # A loaded machine may need more pairs than the least to decide.
        assert timing.estimate.pairs >= 5


def test_a_slow_case_fails_naming_both_medians_the_ratio_and_its_interval() -> None:
    recorder = ParityRecorder()
    with pytest.raises(ParityFailure) as raised:
        recorder.check(
            "harness_slow",
            qvr=_sleeping(0.012),
            reference=_sleeping(0.002),
            inputs=_inputs(),
            varying=("x",),
            sizes="three entries",
            tolerance=EXACT,
            min_pairs=5,
        )
    message = str(raised.value)
    assert re.search(
        r"harness_slow \[forward\]: qvr median [\d.]+ ms, reference median [\d.]+ ms, "
        r"ratio [\d.]+ \(99\.9% interval [\d.]+ to [\d.]+\) fail against parity 1\.05",
        message,
    )
    (result,) = recorder.results
    (timing,) = result.timings
    assert not timing.passed and not result.passed
    assert timing.estimate.lower > PARITY and timing.ratio > 3.0


@pytest.mark.parametrize("release_090", [False, True])
def test_disagreeing_values_fail_before_any_timing(release_090: bool) -> None:
    recorder = ParityRecorder(release_090=release_090)
    with pytest.raises(AssertionError, match="harness_values: values disagree"):
        recorder.check(
            "harness_values",
            qvr=_sleeping(0.0, scale=1.0 + 1e-9),
            reference=_sleeping(0.0),
            inputs=_inputs(),
            varying=("x",),
            sizes="three entries",
            tolerance=Tolerance(rtol=1e-12, atol=0.0),
        )
    assert recorder.results == []


@pytest.mark.parametrize("release_090", [False, True])
def test_disagreeing_gradients_fail(release_090: bool) -> None:
    def squared(inputs: Inputs) -> torch.Tensor:
        return 2.0 * inputs["x"] + (inputs["x"] - inputs["x"].detach()) ** 2

    def shifted(inputs: Inputs) -> torch.Tensor:
        return 2.0 * inputs["x"] + 1e-6 * (inputs["x"] - inputs["x"].detach())

    with pytest.raises(AssertionError, match="gradients with respect to x disagree"):
        ParityRecorder(release_090=release_090).check(
            "harness_gradients",
            qvr=shifted,
            reference=squared,
            inputs=_inputs(),
            sizes="three entries",
            tolerance=EXACT,
            differentiate=("x",),
            gradient_tolerance=Tolerance(rtol=0.0, atol=1e-9),
            min_pairs=5,
        )


@pytest.mark.parametrize(
    "release_090,upper,defer",
    [(False, 1.18, False), (True, 1.18, True), (True, 1.25, True), (True, 1.26, False)],
)
def test_release_ceiling_keeps_the_reported_timing_verdict(
    monkeypatch: pytest.MonkeyPatch, release_090: bool, upper: float, defer: bool
) -> None:
    estimate = harness.RatioEstimate(
        ratio=1.15, lower=1.12, upper=upper, verdict="fail", pairs=5
    )

    measured = ([1.15] * 5, [1.0] * 5, 1, estimate)
    monkeypatch.setattr(harness, "time_pair", Mock(return_value=measured))
    recorder = ParityRecorder(release_090=release_090)
    compute = _sleeping(0)

    with nullcontext() if defer else pytest.raises(ParityFailure):
        recorder.check(
            "harness_release",
            qvr=compute,
            reference=compute,
            inputs=_inputs(),
            varying=(),
            sizes="three entries",
            tolerance=EXACT,
            min_pairs=5,
        )
    (result,) = recorder.results
    (timing,) = result.timings
    assert timing.estimate == estimate
    assert not timing.passed
    assert recorder.followups == ([("harness_release", timing)] if defer else [])


def test_a_seed_makes_random_computations_agree_without_reseeding_the_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeded: list[int] = []
    manual_seed = torch.manual_seed

    def recording(seed: int) -> torch.Generator:
        seeded.append(seed)
        return manual_seed(seed)

    def draw(inputs: Inputs) -> torch.Tensor:
        return inputs["x"] + torch.randn(3, dtype=torch.float64)

    calls = [0]

    def counted(inputs: Inputs) -> torch.Tensor:
        calls[0] += 1
        return draw(inputs)

    monkeypatch.setattr(torch, "manual_seed", recording)
    ParityRecorder().check(
        "harness_seeded",
        qvr=counted,
        reference=draw,
        inputs=_inputs(),
        sizes="three entries",
        tolerance=EXACT,
        differentiate=("x",),
        gradient_tolerance=EXACT,
        seed=11,
        min_pairs=5,
    )
    # Two agreement calls of the value and two of the gradient, and none of
    # the many timed calls.
    assert seeded == [11, 11, 11, 11]
    assert calls[0] > 10
    monkeypatch.undo()
    with pytest.raises(AssertionError, match="harness_unseeded: values disagree"):
        ParityRecorder().check(
            "harness_unseeded",
            qvr=draw,
            reference=draw,
            inputs=_inputs(),
            varying=("x",),
            sizes="three entries",
            tolerance=EXACT,
        )


@pytest.mark.parametrize(
    ("differentiate", "gradient_tolerance", "message"),
    [
        (("missing",), EXACT, "no inputs named"),
        (("x",), None, "needs a gradient tolerance"),
    ],
)
def test_a_malformed_case_is_refused(
    differentiate: tuple[str, ...], gradient_tolerance: Tolerance | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ParityRecorder().check(
            "harness_malformed",
            qvr=_sleeping(0.0),
            reference=_sleeping(0.0),
            inputs=_inputs(),
            sizes="three entries",
            tolerance=EXACT,
            differentiate=differentiate,
            gradient_tolerance=gradient_tolerance,
        )


def test_too_few_or_unpaired_repeats_are_refused() -> None:
    with pytest.raises(ValueError, match="at least 5 pairs"):
        time_pair(lambda: torch.zeros(()), lambda: torch.zeros(()), min_pairs=4)
    with pytest.raises(ValueError, match="at least 5 pairs"):
        estimate_ratio([1.0] * 4, [1.0] * 4)
    with pytest.raises(ValueError, match="differ in number"):
        estimate_ratio([1.0] * 6, [1.0] * 5)
    with pytest.raises(ValueError, match="lasted no time"):
        estimate_ratio([1.0] * 4 + [0.0], [1.0] * 5)
    with pytest.raises(ValueError, match="fewer than the least"):
        collect_pairs(lambda index: (1.0, 1.0), min_pairs=9, max_pairs=8)


def test_an_undecided_mode_takes_more_pairs_until_the_budget_is_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ratios alternating 0.95 and 1.15 never narrow to a decision.
    taken: list[int] = []

    def pair(index: int) -> tuple[float, float]:
        taken.append(index)
        return (0.95 if index % 2 else 1.15), 1.0

    estimates: list[int] = []
    estimate_ratio_ = harness.estimate_ratio

    def counting(qvr: list[float], reference: list[float]) -> harness.RatioEstimate:
        estimates.append(len(qvr))
        return estimate_ratio_(qvr, reference)

    monkeypatch.setattr(harness, "estimate_ratio", counting)
    qvr_times, _, estimate = collect_pairs(pair, min_pairs=21, max_pairs=61)
    assert estimate.verdict == "inconclusive" and estimate.pairs == 61
    assert taken == list(range(61)) and len(qvr_times) == 61
    # The pairs grow by half again before each estimate.
    assert estimates == [21, 32, 48, 61]
    ticks = iter(range(100))
    _, _, timed_out = collect_pairs(
        pair, min_pairs=21, max_pairs=121, max_seconds=1.5, clock=lambda: next(ticks)
    )
    assert timed_out.verdict == "inconclusive" and timed_out.pairs == 32


def test_a_decided_mode_stops_at_the_least_pairs() -> None:
    _, _, failed = collect_pairs(lambda index: (2.0, 1.0))
    _, _, passed = collect_pairs(lambda index: (1.0, 1.0))
    assert (failed.verdict, failed.pairs) == ("fail", harness.MIN_PAIRS)
    assert (passed.verdict, passed.pairs) == ("pass", harness.MIN_PAIRS)


def test_short_calls_are_timed_over_many_calls() -> None:
    assert calibrate(lambda: torch.zeros(())) > 1000
    assert calibrate(lambda: torch.tensor(time.sleep(0.06) or 0.0)) == 1


def test_the_verdict_is_a_function_of_the_timings() -> None:
    generator = torch.Generator().manual_seed(3)
    qvr = (1.0 + 0.1 * torch.rand(31, generator=generator)).tolist()
    reference = (1.0 + 0.1 * torch.rand(31, generator=generator)).tolist()
    assert estimate_ratio(qvr, reference) == estimate_ratio(qvr, reference)


def test_timings_run_at_the_pinned_thread_count() -> None:
    seen: list[int] = []

    def counting(inputs: Inputs) -> torch.Tensor:
        seen.append(torch.get_num_threads())
        return _sleeping(0.001)(inputs)

    before = torch.get_num_threads()
    ParityRecorder().check(
        "harness_threads",
        qvr=counting,
        reference=_sleeping(0.004),
        inputs=_inputs(),
        varying=("x",),
        sizes="three entries",
        tolerance=EXACT,
        min_pairs=5,
    )
    assert seen and set(seen) == {THREADS}
    assert torch.get_num_threads() == before


def test_the_report_names_every_mode_with_its_verdict() -> None:
    result = ParityRecorder().check(
        "harness_report",
        qvr=_sleeping(0.001),
        reference=_sleeping(0.004),
        inputs=_inputs(),
        sizes="three entries",
        tolerance=EXACT,
        differentiate=("x",),
        gradient_tolerance=EXACT,
        min_pairs=5,
    )
    table = summary([result]).splitlines()
    assert len(table) == 4
    assert table[2].startswith("| harness_report | forward | three entries |")
    assert table[3].startswith("| harness_report | backward | three entries |")
    assert all(row.endswith("| pass |") for row in table[2:])
    encoded = json.loads(json.dumps(result.as_json()))
    assert [timing["mode"] for timing in encoded["timings"]] == ["forward", "backward"]
    assert all(timing["passed"] == 1 for timing in encoded["timings"])
    assert all(timing["parity"] == PARITY for timing in encoded["timings"])


def test_timed_calls_see_fresh_varying_inputs_and_the_same_data() -> None:
    seen: list[tuple[int, int]] = []

    def recording(inputs: Inputs) -> torch.Tensor:
        seen.append((id(inputs["x"]), id(inputs["data"])))
        return 2.0 * inputs["x"] + 0.0 * inputs["data"].sum()

    ParityRecorder().check(
        "harness_fresh",
        qvr=recording,
        reference=_sleeping(0.002),
        inputs={**_inputs(), "data": torch.ones(2, dtype=torch.float64)},
        sizes="three entries",
        tolerance=EXACT,
        varying=("x",),
        min_pairs=5,
    )
    timed = seen[1:]
    assert all(a[0] != b[0] for a, b in itertools.pairwise(timed))
    assert len({x for x, _ in timed}) == harness.INPUT_SETS
    assert len({data for _, data in timed}) == 1


def test_timing_phases_keep_independent_inputs_and_release_previous_storage(
    monkeypatch,
):
    inputs = {**_inputs(), "data": torch.ones(2, dtype=torch.float64)}
    phase = "agreement"
    live = {"qvr": [], "reference": []}

    def compute(side, values):
        live[side].append(
            (
                weakref.ref(values["x"]),
                values["x"].data_ptr(),
                values["x"]._version,
                values["data"].data_ptr(),
                torch.is_grad_enabled(),
            )
        )
        return values["x"].square() + values["data"].sum()

    def measured(qvr, reference, *, min_pairs, prepare_qvr, prepare_reference):
        nonlocal phase
        assert min_pairs == 7
        if phase == "agreement":
            for seen in live.values():
                value, gradient = seen
                assert value[0]() is inputs["x"] and not value[-1]
                assert (
                    gradient[0]() is None and gradient[1] != value[1] and gradient[-1]
                )
        else:
            assert phase == "forward"
            assert all(ref() is None for seen in live.values() for ref, *_ in seen)

        phase = "forward" if phase == "agreement" else "backward"
        for seen in live.values():
            seen.clear()
        for _ in range(2 * harness.INPUT_SETS):
            prepare_qvr()
            qvr()
            prepare_reference()
            reference()
        qvr_storage, reference_storage = (
            {storage for _, storage, *_ in seen} for seen in live.values()
        )
        assert len(qvr_storage) == len(reference_storage) == harness.INPUT_SETS
        assert qvr_storage.isdisjoint(reference_storage)
        assert inputs["x"].data_ptr() not in qvr_storage | reference_storage
        for seen in live.values():
            assert len({(storage, version) for _, storage, version, *_ in seen}) == len(
                seen
            )
            assert len({data for _, _, _, data, _ in seen}) == 1
            assert all(grad == (phase == "backward") for *_, grad in seen)
        assert live["qvr"][0][3] != live["reference"][0][3]
        repeats = [1.0] * min_pairs
        return repeats, repeats, 1, estimate_ratio(repeats, repeats)

    monkeypatch.setattr(harness, "time_pair", measured)
    recorded = ParityRecorder().check(
        "harness_phases",
        qvr=lambda values: compute("qvr", values),
        reference=lambda values: compute("reference", values),
        inputs=inputs,
        sizes="three entries",
        tolerance=EXACT,
        differentiate=("x",),
        gradient_tolerance=EXACT,
        min_pairs=7,
    )
    assert [timing.mode for timing in recorded.timings] == ["forward", "backward"]


def test_a_case_that_does_not_say_what_varies_is_refused() -> None:
    with pytest.raises(ValueError, match="change between calls"):
        ParityRecorder().check(
            "harness_unstated",
            qvr=_sleeping(0.0),
            reference=_sleeping(0.0),
            inputs=_inputs(),
            sizes="three entries",
            tolerance=EXACT,
        )
    with pytest.raises(ValueError, match="to vary or differentiate"):
        ParityRecorder().check(
            "harness_unknown",
            qvr=_sleeping(0.0),
            reference=_sleeping(0.0),
            inputs=_inputs(),
            sizes="three entries",
            tolerance=EXACT,
            varying=("missing",),
        )


def test_a_result_memoized_on_its_inputs_cannot_pass_for_the_computation() -> None:
    # A slow computation behind a cache keyed on each input's identity and
    # version, the key a compiled path could use to skip recomputing.
    cache: dict[tuple[int, int], torch.Tensor] = {}

    def memoized(inputs: Inputs) -> torch.Tensor:
        key = (id(inputs["x"]), inputs["x"]._version)
        if key not in cache:
            time.sleep(0.008)
            cache[key] = 2.0 * inputs["x"]
        return cache[key]

    # With the same tensors at every call, the cache answers and the slow
    # computation looks fast.
    fixed = _inputs()
    _, _, _, flattered = time_pair(
        lambda: memoized(fixed), lambda: _sleeping(0.002)(fixed), min_pairs=5
    )
    assert flattered.verdict == "pass"
    cache.clear()
    with pytest.raises(ParityFailure):
        ParityRecorder().check(
            "harness_memoized",
            qvr=memoized,
            reference=_sleeping(0.002),
            inputs=_inputs(),
            sizes="three entries",
            tolerance=EXACT,
            varying=("x",),
            min_pairs=5,
        )
