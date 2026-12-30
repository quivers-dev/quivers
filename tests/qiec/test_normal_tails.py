"""The reference machine scores and draws a truncated normal law in any tail.

Expected masses, densities, and distribution functions come from 60-digit
arithmetic, which still represents probabilities far below the smallest
double.
"""

from __future__ import annotations

import math
import random

import pytest
from mpmath import mp

from quivers.qiec._normal_tails import (
    log_normal_interval_mass,
    normal_interval_quantile,
)
from quivers.qiec.reference_families import DENSITIES, SAMPLERS
from quivers.qiec.reference_support import DistributionError

_INTERVALS = [
    (-math.inf, math.inf),
    (-1.0, 2.0),
    (0.5, 0.5 + 1e-9),
    (6.0, 7.0),
    (-7.0, -6.0),
    (9.0, math.inf),
    (50.0, math.inf),
    (-math.inf, -50.0),
    (50.0, 50.001),
    (1e8, 1e9),
]


def _log_mass(low: float, high: float) -> float:
    """The log probability of an interval under the standard normal law."""
    with mp.workdps(60):
        if low > 0:
            low, high = -high, -low
        return float(mp.log(mp.ncdf(mp.mpf(high)) - mp.ncdf(mp.mpf(low))))


@pytest.mark.parametrize(("low", "high"), _INTERVALS)
def test_an_interval_mass_is_exact(low: float, high: float) -> None:
    assert log_normal_interval_mass(0.0, 1.0, low, high) == pytest.approx(
        _log_mass(low, high), rel=1e-12, abs=1e-14
    )


@pytest.mark.parametrize(("low", "high"), _INTERVALS)
@pytest.mark.parametrize("fraction", [1e-6, 0.25, 0.5, 0.75, 1 - 1e-6])
def test_a_quantile_leaves_its_fraction_of_the_mass(
    low: float, high: float, fraction: float
) -> None:
    """The fraction counts from the end farther from the mean, below it or above."""
    drawn = normal_interval_quantile(0.0, 1.0, low, high, fraction)
    assert low <= drawn <= high
    # Moving the drawn double by one unit in its last place moves the fraction
    # by that unit times the law's greatest density.
    nearest = min(max(0.0, low), high)
    peak = -nearest * nearest / 2 - math.log(2 * math.pi) / 2
    spacing = 4.0 * math.ulp(drawn) * math.exp(peak - _log_mass(low, high))
    passed = (drawn, high) if low > 0 else (low, drawn)
    if passed[0] == passed[1]:
        assert fraction <= spacing
        return
    left = math.exp(_log_mass(*passed) - _log_mass(low, high))
    assert left == pytest.approx(fraction, rel=1e-9, abs=spacing)


@pytest.mark.parametrize(
    ("low", "high", "point"),
    [(-1.0, 2.0, 0.3), (6.0, 7.0, 6.5), (50.0, 60.0, 50.01), (-60.0, -50.0, -50.01)],
)
def test_the_density_and_the_draws_of_a_tail(
    low: float, high: float, point: float
) -> None:
    held = {"loc": 1.0, "scale": 2.0, "low": 1 + 2 * low, "high": 1 + 2 * high}
    expected = (
        -point * point / 2 - math.log(2 * math.pi) / 2 - math.log(2.0)
    ) - _log_mass(low, high)
    density = DENSITIES["TruncatedNormal"]
    assert density(held, 1 + 2 * point) == pytest.approx(expected, rel=1e-9)
    generator = random.Random(5)
    draws = [SAMPLERS["TruncatedNormal"](held, generator) for _ in range(4000)]
    assert all(math.isfinite(density(held, drawn)) for drawn in draws)
    with mp.workdps(60):
        ends = mp.npdf(mp.mpf(low)) - mp.npdf(mp.mpf(high))
        mean = ends / mp.exp(mp.mpf(_log_mass(low, high)))
        if low > 0 or high < 0:
            inner = min(abs(low), abs(high))
            error = 1 / inner
        else:
            error = high - low
    average = sum(float(str(drawn)) for drawn in draws) / len(draws)
    assert (average - 1) / 2 == pytest.approx(
        float(mean), abs=5 * float(error) / math.sqrt(len(draws))
    )


def test_a_tail_whose_log_mass_overflows_is_refused() -> None:
    held = {"loc": 0.0, "scale": 1.0, "low": 1e200, "high": math.inf}
    refusal = "Normalize requires a finite positive measure mass"
    with pytest.raises(DistributionError, match=refusal):
        DENSITIES["TruncatedNormal"](held, 1e200)
    with pytest.raises(DistributionError, match=refusal):
        SAMPLERS["TruncatedNormal"](held, random.Random(5))
