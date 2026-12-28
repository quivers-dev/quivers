"""Interval masses and quantiles of the normal law, accurate far in a tail.

A probability below the smallest float is zero, though its logarithm is an
ordinary number. The reference machine thus keeps the mass of an interval,
and the probability that a draw inverts, as logarithms.
"""

from __future__ import annotations

import math

from quivers._quadrature_constants import _NODES_8, _WEIGHTS_8
from quivers.qiec.primitives import _log1mexp, _log_ndtr

_LOG_ROOT_TWO_PI = 0.5 * math.log(2.0 * math.pi)


def log_normal_interval_mass(
    loc: float, scale: float, lower: float, upper: float
) -> float:
    """The log probability a normal law places on an interval.

    Parameters
    ----------
    loc : float
        The law's mean.
    scale : float
        The law's positive standard deviation.
    lower : float
        The lower endpoint, possibly minus infinity.
    upper : float
        The upper endpoint above `lower`, possibly infinity.

    Returns
    -------
    float
        The log mass, minus infinity where the logarithm itself exceeds the
        largest float.
    """
    a, b = (lower - loc) / scale, (upper - loc) / scale
    ratio = (upper - lower) / scale
    reach = max(abs(a), abs(b))
    if math.isfinite(reach) and 0 < ratio < 0.01 / (1 + reach):
        # The density varies little here, and the endpoints' probabilities
        # agree in too many digits to subtract.
        middle, half = a + ratio / 2, ratio / 2
        peak = -0.5 * middle * middle
        total = sum(
            weight * math.exp(-0.5 * (middle + half * node) ** 2 - peak)
            for node, weight in zip(_NODES_8, _WEIGHTS_8, strict=True)
        )
        return math.log(half) + peak - _LOG_ROOT_TWO_PI + math.log(total)
    if a > 0:
        a, b = -b, -a
    larger, smaller = _log_ndtr(b), _log_ndtr(a)
    return larger + _log1mexp(smaller - larger) if smaller < larger else -math.inf


def _tail_quantile(log_probability: float) -> float:
    """The standard normal quantile of a probability given by its logarithm.

    Parameters
    ----------
    log_probability : float
        The log of a probability strictly between zero and one.

    Returns
    -------
    float
        The point whose log distribution function is the given number, by
        Newton's method on that concave function.
    """
    point = -math.sqrt(-2.0 * log_probability) if log_probability < -1.0 else 0.0
    for _ in range(64):
        log_mass = _log_ndtr(point)
        slope = math.exp(-0.5 * point * point - _LOG_ROOT_TWO_PI - log_mass)
        step = (log_mass - log_probability) / slope
        point -= step
        if abs(step) <= 1e-15 * max(1.0, abs(point)):
            break
    return point


def normal_interval_quantile(
    loc: float, scale: float, lower: float, upper: float, fraction: float
) -> float:
    """The point that leaves a fraction of an interval's mass on one side.

    Parameters
    ----------
    loc : float
        The normal law's mean.
    scale : float
        The law's positive standard deviation.
    lower : float
        The lower endpoint, possibly minus infinity.
    upper : float
        The upper endpoint above `lower`, possibly infinity.
    fraction : float
        A number strictly between zero and one. A uniform one gives a draw
        of the law restricted to the interval.

    Returns
    -------
    float
        A point of the closed interval. The fraction is measured from
        `lower`, or from `upper` for an interval above the mean, whose
        smaller probabilities are those of the upper tail.
    """
    a, b = (lower - loc) / scale, (upper - loc) / scale
    sign = 1.0
    if a > 0:
        a, b, sign = -b, -a, -1.0
    largest = _log_ndtr(b)
    share = math.exp(_log_ndtr(a) - largest)
    log_probability = largest + math.log(fraction + (1.0 - fraction) * share)
    if log_probability >= 0.0:
        return upper
    drawn = loc + scale * sign * _tail_quantile(log_probability)
    return min(max(drawn, lower), upper)
