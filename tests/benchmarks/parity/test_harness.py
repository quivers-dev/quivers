"""The parity harness refuses what it must and reports what it measured.

These tests carry no ``perf`` marker: they run with the ordinary suite, on
computations whose speeds differ by construction (sleeps several times
apart), so that a broken comparison, a lost failure or a silently widened
factor shows up on every change.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest
import torch

from tests.benchmarks.parity import factors
from tests.benchmarks.parity.factors import ABOVE_PARITY, KEY, PARITY, factor_of
from tests.benchmarks.parity.harness import (
    THREADS,
    Inputs,
    ParityFailure,
    ParityRecorder,
    Tolerance,
    summary,
    time_pair,
)

HERE = Path(__file__).resolve().parent

EXACT = Tolerance(rtol=0.0, atol=0.0)


def _sleeping(seconds: float, scale: float = 1.0):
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
        repeats=5,
    )
    assert recorder.results == [result]
    assert [timing.mode for timing in result.timings] == ["forward", "backward"]
    for timing in result.timings:
        assert timing.passed
        assert timing.factor == PARITY
        assert timing.ratio == pytest.approx(
            timing.qvr_median / timing.reference_median
        )
        assert timing.ratio < 1.0
        assert timing.repeats == 5


def test_a_slow_case_fails_naming_both_medians_the_ratio_and_the_factor() -> None:
    recorder = ParityRecorder()
    with pytest.raises(ParityFailure) as raised:
        recorder.check(
            "harness_slow",
            qvr=_sleeping(0.012),
            reference=_sleeping(0.002),
            inputs=_inputs(),
            sizes="three entries",
            tolerance=EXACT,
            repeats=5,
        )
    message = str(raised.value)
    assert re.search(
        r"harness_slow \[forward\]: qvr median [\d.]+ ms, reference median [\d.]+ ms, "
        r"ratio [\d.]+ exceeds factor 1\.20",
        message,
    )
    (result,) = recorder.results
    (timing,) = result.timings
    assert not timing.passed and not result.passed
    assert timing.ratio > 3.0


def test_the_factor_of_a_named_case_comes_from_the_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        factors,
        "ABOVE_PARITY",
        {
            "harness_slow:forward": factors.Allowance(
                factor=50.0, measured=40.0, reason="a test of the lookup"
            )
        },
    )
    result = ParityRecorder().check(
        "harness_slow",
        qvr=_sleeping(0.012),
        reference=_sleeping(0.002),
        inputs=_inputs(),
        sizes="three entries",
        tolerance=EXACT,
        repeats=5,
    )
    assert result.timings[0].factor == 50.0 and result.passed


def test_disagreeing_values_fail_before_any_timing() -> None:
    recorder = ParityRecorder()
    with pytest.raises(AssertionError, match="harness_values: values disagree"):
        recorder.check(
            "harness_values",
            qvr=_sleeping(0.0, scale=1.0 + 1e-9),
            reference=_sleeping(0.0),
            inputs=_inputs(),
            sizes="three entries",
            tolerance=Tolerance(rtol=1e-12, atol=0.0),
        )
    assert recorder.results == []


def test_disagreeing_gradients_fail() -> None:
    def squared(inputs: Inputs) -> torch.Tensor:
        return 2.0 * inputs["x"] + (inputs["x"] - inputs["x"].detach()) ** 2

    def shifted(inputs: Inputs) -> torch.Tensor:
        return 2.0 * inputs["x"] + 1e-6 * (inputs["x"] - inputs["x"].detach())

    with pytest.raises(AssertionError, match="gradients with respect to x disagree"):
        ParityRecorder().check(
            "harness_gradients",
            qvr=shifted,
            reference=squared,
            inputs=_inputs(),
            sizes="three entries",
            tolerance=EXACT,
            differentiate=("x",),
            gradient_tolerance=Tolerance(rtol=0.0, atol=1e-9),
            repeats=5,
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


def test_fewer_than_five_repeats_are_refused() -> None:
    with pytest.raises(ValueError, match="at least 5 repeats"):
        time_pair(lambda: torch.zeros(()), lambda: torch.zeros(()), repeats=4)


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
        sizes="three entries",
        tolerance=EXACT,
        repeats=5,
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
        repeats=5,
    )
    table = summary([result]).splitlines()
    assert len(table) == 4
    assert table[2].startswith("| harness_report | forward | three entries |")
    assert table[3].startswith("| harness_report | backward | three entries |")
    assert all(row.endswith("| pass |") for row in table[2:])
    encoded = json.loads(json.dumps(result.as_json()))
    assert [timing["mode"] for timing in encoded["timings"]] == ["forward", "backward"]
    assert all(timing["passed"] == 1 for timing in encoded["timings"])


def test_the_default_factor_is_parity_and_a_mode_is_checked() -> None:
    assert factor_of("harness_unlisted", "forward") == PARITY == 1.2
    with pytest.raises(ValueError, match="parity mode"):
        factor_of("harness_unlisted", "sideways")


@pytest.mark.parametrize("key", sorted(ABOVE_PARITY))
def test_every_allowance_names_a_case_and_justifies_its_factor(key: str) -> None:
    match = KEY.match(key)
    assert match is not None, f"{key} is not `case:forward` or `case:backward`"
    cases = "".join(path.read_text() for path in HERE.glob("test_*.py"))
    assert f'"{match["case"]}"' in cases, f"{key} names no parity case"
    allowance = ABOVE_PARITY[key]
    assert allowance.factor > PARITY, f"{key} is within parity and needs no entry"
    assert allowance.measured <= allowance.factor <= 1.5 * allowance.measured, (
        f"{key}: factor {allowance.factor} is not the measured ratio "
        f"{allowance.measured} with at most half of it again as room"
    )
    assert len(allowance.reason.split()) >= 20, f"{key} does not say why"
