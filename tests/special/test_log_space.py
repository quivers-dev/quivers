"""Sums and differences of numbers held as logarithms, at their extremes."""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import torch

from quivers.special import (
    finite,
    log1mexp,
    log1pexp,
    log_add,
    log_diff,
    log_sum,
    xlog1py,
    xlogy,
)

_INF = math.inf


def test_log_add_of_two_zeros_is_zero() -> None:
    assert log_add(-_INF, -_INF).item() == -_INF
    assert log_add(-_INF, 2.0).item() == 2.0
    assert log_add(_INF, 2.0).item() == _INF


def test_log_add_does_not_overflow_near_the_largest_number() -> None:
    value = log_add(1e308, 1e308)
    assert math.isfinite(value.item())
    assert value.item() == 1e308
    assert log_add(-1e308, -1e308).item() == -1e308


def test_log_sum_of_nothing_is_zero() -> None:
    assert log_sum(torch.empty(0, dtype=torch.float64)).item() == -_INF
    assert log_sum(torch.full((3,), -_INF, dtype=torch.float64)).item() == -_INF
    big = torch.full((4,), 1e308, dtype=torch.float64)
    assert log_sum(big).item() == 1e308


def test_log_helpers_match_mpmath() -> None:
    points = np.concatenate(
        [-np.geomspace(1e-300, 700.0, 50), np.geomspace(1e-300, 700.0, 50)]
    )
    x = torch.tensor(points)
    plus = log1pexp(x).numpy()
    with mp.workdps(40):
        for k, point in enumerate(points):
            assert abs(plus[k] - float(mp.log1p(mp.exp(point)))) <= 2e-16 * abs(
                float(mp.log1p(mp.exp(point)))
            )
    negative = -np.geomspace(1e-300, 700.0, 60)
    minus = log1mexp(torch.tensor(negative)).numpy()
    with mp.workdps(40):
        for k, point in enumerate(negative):
            reference = float(mp.log(-mp.expm1(point)))
            assert abs(minus[k] - reference) <= 4e-16 * max(1.0, abs(reference))
    a = torch.tensor([0.0, -1.0, 5.0])
    b = torch.tensor([-1e-12, -3.0, 5.0])
    difference = log_diff(a, b).numpy()
    with mp.workdps(40):
        for k in range(2):
            reference = float(mp.log(mp.exp(a[k].item()) - mp.exp(b[k].item())))
            assert abs(difference[k] - reference) <= 4e-16 * abs(reference)
    assert difference[2] == -_INF


def test_xlogy_and_finite_at_zero_and_infinity() -> None:
    assert xlogy(0.0, 0.0).item() == 0.0
    assert xlog1py(0.0, -1.0).item() == 0.0
    assert xlogy(2.0, math.e).item() == 2.0
    flags = finite(torch.tensor([1e308, _INF, -_INF, math.nan, 0.0]))
    assert flags.tolist() == [True, False, False, False, True]


def test_log_add_is_differentiable_where_both_are_finite() -> None:
    a = torch.tensor([0.3, -2.0, 10.0], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([0.3, 1.0, -40.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(log_add, (a, b))
