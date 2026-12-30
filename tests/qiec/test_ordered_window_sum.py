"""An ordered window invokes its basis only at active points and endpoints."""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec.evaluator import EvaluationError
from quivers.special._native_library import native_operator
from tests.dsl._checked_runtime import checked_program

_CAPTURED = """object Run : FinSet 1
object Out : Real 2

define reduce(starts : Real[Fin 3], weights : Real[Fin 3], queries : Real[Fin 2], scale : Real, chosen : Bool, initial : Real[Fin 1]) : Real[Fin 2] !{} =
    let config : {use : Bool, rate : Real} = {use = chosen, rate = scale}
    let basis = lag -> [select(config.use, config.rate, 1.0) * sqrt(lag)]
    let result = ordered_window_sum(starts, starts, weights, queries, 1.0, 0.0, 1.0, false, initial, basis)
    return for q : Fin 2. result[q, 0]

program run(starts : Real[Fin 3], weights : Real[Fin 3], queries : Real[Fin 2], scale : Real, chosen : Bool, initial : Real[Fin 1]) : Run -> Out
    let value <- reduce(starts, weights, queries, scale, chosen, initial)
    let rows = for i : Fin 2. value[i]
    return rows
export run
"""


def test_window_rejects_initial_rows_on_another_axis() -> None:
    source = _CAPTURED.replace("initial : Real[Fin 1]", "initial : Real[Fin 3, Fin 1]")
    with pytest.raises(ValueError, match="one Real row per query"):
        checked_program(source)


def test_window_carries_each_query_in_source_order() -> None:
    source = _CAPTURED.replace("initial : Real[Fin 1]", "initial : Real[Fin 2, Fin 1]")
    model = checked_program(source)
    domain = torch.zeros((1, 1), dtype=torch.float64)
    initial = domain.new_tensor([[1e20], [4.0]], requires_grad=True)
    observations = dict(
        starts=domain.new_tensor([0.0, 0.0, 0.0]),
        weights=domain.new_tensor([-1e20, 3.0, 0.0]),
        queries=domain.new_tensor([1.0, 2.0]),
        scale=domain.new_tensor(1.0),
        chosen=torch.tensor(False),
        initial=initial,
    )
    for expected in ([3.0, 4.0], [1e20, 4.0]):
        rows = model.rsample(domain, observations=observations)
        torch.testing.assert_close(rows, domain.new_tensor([expected]))
        (gradient,) = torch.autograd.grad(rows.sum(), initial)
        torch.testing.assert_close(gradient, torch.ones_like(initial))
        observations["queries"] = domain.new_tensor([2.0, 3.0])


def test_window_visits_active_lags_and_rebinds_captured_records() -> None:
    model = checked_program(_CAPTURED)
    domain = torch.zeros((1, 1), dtype=torch.float64)
    starts = torch.tensor([1.0, 3.0, 5.0], dtype=torch.float64)
    weights = torch.tensor([1.0, -2.0, 4.0], dtype=starts.dtype)
    queries = torch.tensor([1.25, 5.25], dtype=starts.dtype)
    scale = torch.tensor(2.0, dtype=starts.dtype)
    chosen = torch.tensor(True)
    initial = torch.tensor([-0.0], dtype=starts.dtype)
    arguments = dict(
        starts=starts,
        weights=weights,
        queries=queries,
        scale=scale,
        chosen=chosen,
        initial=initial,
    )
    with torch.no_grad():
        first = model.rsample(domain, observations=arguments)
        torch.testing.assert_close(
            first, torch.tensor([[1.0, 4.0]], dtype=starts.dtype)
        )
        chosen.fill_(False)
        scale.mul_(3.0)
        second = model.rsample(domain, observations=arguments)
        torch.testing.assert_close(second, first * 0.5)
        queries[0] = 3.25
        third = model.rsample(domain, observations=arguments)
        torch.testing.assert_close(
            third, torch.tensor([[-1.0, 2.0]], dtype=starts.dtype)
        )
        queries.fill_(-1.0)
        empty = model.rsample(domain, observations=arguments)
        assert torch.count_nonzero(empty) == 0
        assert torch.signbit(empty).all()


def test_held_endpoint_difference_and_original_accumulation_order() -> None:
    source = """define value(initial : Real[Fin 2]) : Real[Fin 2, Fin 2] !{} =
    let starts = [0.0, 0.0, 0.0]
    let stops = [1.0, 1.0, 1.0]
    let weights = [10000000000000000.0, -10000000000000000.0, 1.0]
    let queries = [1.0, 2.0]
    let primitive = lag -> [lag, 2.0 * lag]
    return ordered_window_sum(starts, stops, weights, queries, 1.0, 0.0, 1.0, true, initial, primitive)
export value
"""
    initial = torch.tensor([0.0, -0.0], dtype=torch.float64)
    rows = torch.as_tensor(loads(source).run("value", initial).value)
    torch.testing.assert_close(
        rows,
        torch.tensor([[1.0, 2.0], [0.0, -0.0]], dtype=rows.dtype),
        rtol=0.0,
        atol=0.0,
    )
    assert torch.signbit(rows[1, 1])


def test_window_propagates_failure_from_an_active_lag() -> None:
    source = _CAPTURED.replace("sqrt(lag)", "sqrt(lag - 1.0)")
    domain = torch.zeros((1, 1), dtype=torch.float64)
    given = {
        "starts": torch.tensor([1.0, 3.0, 5.0], dtype=domain.dtype),
        "weights": torch.ones(3, dtype=domain.dtype),
        "queries": torch.tensor([1.25, 5.25], dtype=domain.dtype),
        "scale": torch.tensor(1.0, dtype=domain.dtype),
        "chosen": torch.tensor(False),
        "initial": torch.zeros(1, dtype=domain.dtype),
    }
    model = checked_program(source)
    with pytest.raises(EvaluationError, match="sqrt is applied outside its domain"):
        model.rsample(domain, observations=given)


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize(
    "geometry", ["ordered", "unsorted-events", "unsorted-queries", "nonfinite"]
)
def test_native_window_support_matches_stock_torch(held: bool, geometry: str) -> None:
    starts = torch.arange(64, dtype=torch.float64) * 0.125
    stops = starts + 0.25
    stops[::5] = starts[::5] - 0.125
    queries = starts.clone()
    queries[1::3] = torch.nextafter(
        queries[1::3], torch.full_like(queries[1::3], torch.inf)
    )
    queries[2::3] = torch.nextafter(
        queries[2::3], torch.full_like(queries[2::3], -torch.inf)
    )
    queries[0] = -0.0
    if geometry == "unsorted-events":
        starts[::3] = starts[::3].flip(0)
    elif geometry == "unsorted-queries":
        queries = queries.flip(0)
    elif geometry == "nonfinite":
        starts[-1] = torch.inf
        queries[-1] = torch.nan
    scale, low, high = 0.75, 0.0, 0.1875
    upper = (queries[:, None] - starts[None, :]) * scale
    lower = (queries[:, None] - stops[None, :]) * scale
    active = (
        ((upper > low) & (lower < high)) if held else ((upper >= low) & (upper <= high))
    )
    native = native_operator("quivers_axis", "window_indices")
    bounds = tuple(starts.new_tensor(value) for value in (scale, low, high))
    for actual, expect in zip(
        native(starts, stops, queries, *bounds, held),
        active.nonzero(as_tuple=True),
        strict=True,
    ):
        torch.testing.assert_close(actual, expect, rtol=0.0, atol=0.0)
    assert torch.Tag.dynamic_output_shape in native.tags
