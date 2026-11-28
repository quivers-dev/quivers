"""Measure the actual finite EP tape on two support and schedule sizes."""

from math import exp

import pytest

from quivers.core.relations import FiniteStringBeliefPlan
from tools.benchmark_finite_ep_trajectory import _measure


def test_finite_ep_counts_native_construction_and_tape_growth() -> None:
    short = _measure(1, 1, 1)
    more_words = _measure(3, 1, 1)
    more_sweeps = _measure(1, 4, 1)
    assert short.construction.factor_cells == 2
    assert more_words.construction.factor_cells == 8
    assert more_words.construction.visited_states == 32
    assert more_words.construction.candidate_arcs == 36
    assert more_sweeps.construction == short.construction
    for row in (short, more_words, more_sweeps):
        fits = row.sweeps + 1
        assert row.fit_attempts == row.accepted_steps == row.line_search_trials == fits
        assert row.forward.dispatched_ops > 0 and row.backward.dispatched_ops > 0
        assert row.forward.allocated_bytes > 0 and row.backward.allocated_bytes > 0
        assert row.saved_elements > 0 and row.retained_saved_storage_bytes > 0
        assert row.zero_word_derivative != pytest.approx(0.4 * row.length)
    for larger in (more_words, more_sweeps):
        assert larger.forward.scalar_ops > short.forward.scalar_ops
        assert larger.backward.scalar_ops > short.backward.scalar_ops
        assert larger.saved_elements > short.saved_elements
        assert larger.retained_saved_storage_bytes > short.retained_saved_storage_bytes
    odds = (1 - 0.5**4) * 0.4
    assert exp(more_sweeps.zero_word_log_probability) == pytest.approx(
        1 / (1 + exp(-odds)), abs=1e-13
    )


def test_finite_ep_measurement_rejects_detached_factor_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = FiniteStringBeliefPlan._start

    def detach(plan, *args, **kwargs):
        tables, messages = start(plan, *args, **kwargs)
        return tuple(table.detach() for table in tables), messages

    monkeypatch.setattr(FiniteStringBeliefPlan, "_start", detach)
    with pytest.raises(AssertionError, match="lost its live owner derivative"):
        _measure(1, 2, 1)
