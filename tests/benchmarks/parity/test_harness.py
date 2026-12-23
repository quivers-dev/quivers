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
import math
import re
import time
import weakref
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from tests.benchmarks.parity import conftest, harness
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


@pytest.mark.parametrize("ci", [False, True])
def test_disagreeing_values_fail_before_any_timing(ci: bool) -> None:
    recorder = ParityRecorder(ci=ci)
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


@pytest.mark.parametrize("ci", [False, True])
def test_disagreeing_gradients_fail(ci: bool) -> None:
    def squared(inputs: Inputs) -> torch.Tensor:
        return 2.0 * inputs["x"] + (inputs["x"] - inputs["x"].detach()) ** 2

    def shifted(inputs: Inputs) -> torch.Tensor:
        return 2.0 * inputs["x"] + 1e-6 * (inputs["x"] - inputs["x"].detach())

    with pytest.raises(AssertionError, match="gradients with respect to x disagree"):
        ParityRecorder(ci=ci).check(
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


def _measurement(
    lower: float, upper: float
) -> tuple[list[float], list[float], int, harness.RatioEstimate]:
    ratio = (lower + upper) / 2
    verdict = (
        "fail" if lower > PARITY else "pass" if upper <= PARITY else "inconclusive"
    )
    estimate = harness.RatioEstimate(
        ratio=ratio, lower=lower, upper=upper, verdict=verdict, pairs=5
    )
    return [ratio] * 5, [1.0] * 5, 1, estimate


@pytest.mark.parametrize(
    ("lower", "upper", "verdict", "ci_verdict"),
    [
        (1.02, 1.05, "pass", "pass"),
        (1.05, 1.15, "inconclusive", "inconclusive"),
        (1.051, 1.064, "fail", "warning"),
        (1.10, 1.16, "fail", "warning"),
        (math.nextafter(1.10, math.inf), 1.16, "fail", "fail"),
    ],
)
@pytest.mark.parametrize("ci", [False, True])
def test_ci_verdict_keeps_the_reported_parity_verdict(
    monkeypatch: pytest.MonkeyPatch,
    lower: float,
    upper: float,
    verdict: str,
    ci_verdict: str,
    ci: bool,
) -> None:
    measured = _measurement(lower, upper)
    monkeypatch.setattr(harness, "time_pair", Mock(return_value=measured))
    recorder = ParityRecorder(ci=ci)
    compute = _sleeping(0)

    enforcement = ci_verdict if ci else verdict
    with pytest.raises(ParityFailure) if enforcement == "fail" else nullcontext():
        recorder.check(
            "harness_ci",
            qvr=compute,
            reference=compute,
            inputs=_inputs(),
            sizes="three entries",
            tolerance=EXACT,
            differentiate=("x",),
            gradient_tolerance=EXACT,
            min_pairs=5,
        )
    (result,) = recorder.results
    assert [timing.mode for timing in result.timings] == ["forward", "backward"]
    for timing in result.timings:
        assert timing.estimate == measured[-1]
        assert timing.passed == (verdict != "fail")
        assert timing.estimate.verdict == verdict
        assert timing.estimate.ci_verdict == ci_verdict
        assert f"{verdict} against parity 1.05, CI {ci_verdict}" in timing.describe(
            result.case
        )


def test_ci_fails_on_a_backward_timing_above_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        harness,
        "time_pair",
        Mock(side_effect=[_measurement(1.05, 1.06), _measurement(1.11, 1.15)]),
    )
    recorder = ParityRecorder(ci=True)
    compute = _sleeping(0)
    with pytest.raises(
        ParityFailure, match=r"harness_ci \[backward\].*CI fail"
    ) as error:
        recorder.check(
            "harness_ci",
            qvr=compute,
            reference=compute,
            inputs=_inputs(),
            sizes="three entries",
            tolerance=EXACT,
            differentiate=("x",),
            gradient_tolerance=EXACT,
            min_pairs=5,
        )
    assert "[forward]" not in str(error.value)


def test_ci_warning_in_terminal_and_written_reports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("QUIVERS_PARITY_CI", "1")
    monkeypatch.setenv("QUIVERS_PARITY_REPORT", str(tmp_path))
    monkeypatch.setattr(
        harness, "time_pair", Mock(return_value=_measurement(1.051, 1.064))
    )
    config = cast(pytest.Config, Mock(spec=pytest.Config, stash=pytest.Stash()))
    recorder = conftest._recorder(config)
    compute = _sleeping(0)
    recorder.check(
        "harness_ci_warning",
        qvr=compute,
        reference=compute,
        inputs=_inputs(),
        varying=(),
        sizes="three entries",
        tolerance=EXACT,
        min_pairs=5,
    )
    terminal = Mock()
    conftest.pytest_terminal_summary(terminal, config)
    session = cast(pytest.Session, Mock(spec=pytest.Session, config=config))
    conftest.pytest_sessionfinish(session)
    markdown = (tmp_path / "parity.md").read_text()
    assert "| Parity verdict | CI verdict |" in markdown
    assert "| fail | warning |" in markdown
    (written_table,), _ = terminal.write_line.call_args
    assert written_table in markdown
    report = json.loads((tmp_path / "parity.json").read_text())
    (timing,) = report["cases"][0]["timings"]
    assert timing["verdict"] == "fail"
    assert timing["ci_verdict"] == "warning"
    assert (timing["lower"], timing["upper"]) == (1.051, 1.064)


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
    with pytest.raises(ValueError, match="positive and finite"):
        estimate_ratio([1.0] * 4 + [0.0], [1.0] * 5)
    with pytest.raises(ValueError, match="fewer than the least"):
        collect_pairs(lambda index: (1.0, 1.0), min_pairs=9, max_pairs=8)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1.0])
def test_nonfinite_and_negative_repeats_are_refused(bad: float) -> None:
    good = [1.0] * 5
    invalid = [1.0] * 4 + [bad]
    for qvr, reference in ((invalid, good), (good, invalid)):
        with pytest.raises(ValueError, match="positive and finite"):
            estimate_ratio(qvr, reference)


@pytest.mark.parametrize(
    ("missing", "bad_estimate", "message"),
    [
        (True, False, "at least 5 pairs"),
        (False, True, "positive and finite"),
    ],
)
def test_ci_refuses_missing_or_invalid_timings(
    monkeypatch: pytest.MonkeyPatch, missing: bool, bad_estimate: bool, message: str
) -> None:
    qvr, reference, calls, estimate = _measurement(1.051, 1.064)
    if missing:
        qvr = reference = []
    if bad_estimate:
        estimate = harness.RatioEstimate(
            ratio=estimate.ratio,
            lower=math.nan,
            upper=estimate.upper,
            verdict=estimate.verdict,
            pairs=estimate.pairs,
        )
    monkeypatch.setattr(
        harness, "time_pair", Mock(return_value=(qvr, reference, calls, estimate))
    )
    recorder = ParityRecorder(ci=True)
    compute = _sleeping(0)
    with pytest.raises(ValueError, match=message):
        recorder.check(
            "harness_ci_invalid",
            qvr=compute,
            reference=compute,
            inputs=_inputs(),
            varying=(),
            sizes="three entries",
            tolerance=EXACT,
            min_pairs=5,
        )
    assert not recorder.results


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
    assert all(row.endswith("| pass | pass |") for row in table[2:])
    encoded = json.loads(json.dumps(result.as_json()))
    assert [timing["mode"] for timing in encoded["timings"]] == ["forward", "backward"]
    assert all(timing["passed"] == 1 for timing in encoded["timings"])
    assert all(timing["parity"] == PARITY for timing in encoded["timings"])
    assert all(timing["ci_verdict"] == "pass" for timing in encoded["timings"])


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


def test_large_worker_input_cycles_refresh_every_leaf(monkeypatch):
    from tests.benchmarks.parity import harness

    monkeypatch.setattr(harness, "_INPUT_BANK_BYTES", 1)
    inputs = _inputs()
    cycle = harness._Cycle(lambda values: values["x"], inputs, ("x",), ("x",))
    cycle.prepare()
    first = cycle()
    cycle.prepare()
    second = cycle()
    assert isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor)
    assert first.requires_grad and second.requires_grad
    assert first.data_ptr() != second.data_ptr() != inputs["x"].data_ptr()
    torch.testing.assert_close(first, second)


def test_browser_clock_groups_only_calls_with_no_untimed_setup(monkeypatch):
    from types import SimpleNamespace
    from tests.benchmarks.parity import harness

    ticks = 0

    def advance():
        nonlocal ticks
        ticks += 1
        return result

    result = torch.zeros(())
    monkeypatch.setattr(harness, "sys", SimpleNamespace(platform="emscripten"))
    clock = SimpleNamespace(perf_counter=lambda: ticks // 10)
    monkeypatch.setattr(harness, "time", clock)
    assert harness._repeat(advance, 20) == 0.1

    def prepare():
        nonlocal ticks
        ticks += 100

    def measured():
        nonlocal ticks
        ticks += 10
        return result

    assert harness._repeat(measured, 20, prepare) == 1.0
