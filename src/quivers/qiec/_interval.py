"""Reference interval masses preserve raw measure weights and endpoint atoms."""

from __future__ import annotations

import math

from quivers.qiec._beta_tails import log_beta_interval_mass
from quivers.qiec._gamma_tails import _gamma_interval_log_mass
from quivers._quadrature_constants import _NODES_8, _WEIGHTS_8
from quivers.qiec.hosted_laws import HostedLaw, TailedLaw
from quivers.qiec.primitives import _log1mexp, _log_ndtr
from quivers.qiec.reference_support import DistributionError


def _closed(arguments, name):
    """Read optional endpoint metadata without coercing numeric values.

    Parameters
    ----------
    arguments : Mapping
        Retained family arguments.
    name : str
        Endpoint policy name.

    Returns
    -------
    bool
        Closed by default.

    Raises
    ------
    DistributionError
        If the supplied endpoint policy is not Boolean.
    """
    value = arguments.get(name, True)
    if type(value) is not bool:
        raise DistributionError(f"{name} must be Boolean")
    return value


def _intersect(a, b, ac, bc, *, lower):
    """Intersect two optional bounds, retaining the stricter endpoint policy.

    Parameters
    ----------
    a, b : float or None
        Bounds to intersect.
    ac, bc : bool
        Their endpoint membership.
    lower : bool
        Whether these are lower bounds.

    Returns
    -------
    tuple
        Intersection bound and membership.
    """
    if a is None:
        return b, bc
    if b is None:
        return a, ac
    if a == b:
        return a, ac and bc
    return (a, ac) if (a > b if lower else a < b) else (b, bc)


def _difference(larger, smaller):
    """Subtract nonnegative masses in log space, retaining exact zero.

    Parameters
    ----------
    larger, smaller : float
        Log masses.

    Returns
    -------
    float
        Log of their positive difference or negative infinity.
    """
    return larger + _log1mexp(smaller - larger) if smaller < larger else -math.inf


def _local_interval(base, lower, upper, variation, *, maximum=1e-4):
    """Integrate a smooth, slowly varying density with the shared positive rule.

    Parameters
    ----------
    base : object
        Scalar reference distribution exposing log_prob.
    lower, upper : float
        Finite ordered interval endpoints inside smooth support.
    variation : float
        Nonnegative bound on the log-density variation across the interval.
    maximum : float
        Strict upper bound on the permitted variation.

    Returns
    -------
    float or None
        Log interval mass when the local variation guard holds.
    """
    if not (
        math.isfinite(lower)
        and math.isfinite(upper)
        and upper > lower
        and 0 <= variation < maximum
    ):
        return None
    from quivers.qiec import reference_families as rf

    width = upper - lower
    midpoint, half = lower + width / 2, width / 2
    return (
        math.log(width)
        - math.log(2)
        + rf._logsumexp(
            [
                math.log(weight) + float(base.log_prob(midpoint + half * node))
                for node, weight in zip(_NODES_8, _WEIGHTS_8, strict=True)
            ]
        )
    )


def _tailed_interval_mass(
    base: TailedLaw,
    lower: float,
    upper: float,
    lower_closed: bool,
    upper_closed: bool,
) -> float:
    """The log mass of an interval, read off a law's own tails.

    Each endpoint gives the log probability below it and above it, and the
    mass is the difference of whichever pair is the larger, so a far tail
    keeps its precision. A discrete law's endpoint is first moved to the
    integer cutoff its closedness names.

    Parameters
    ----------
    base : TailedLaw
        The law.
    lower, upper : float
        The interval's extended-real endpoints.
    lower_closed, upper_closed : bool
        Whether each endpoint belongs to the interval.

    Returns
    -------
    float
        The log mass.
    """

    def tails(value: float, closed: bool) -> tuple[float, float]:
        """Log probabilities at or below a cutoff, and above it.

        Parameters
        ----------
        value : float
            The endpoint.
        closed : bool
            Whether the lower half-line includes the endpoint.

        Returns
        -------
        tuple[float, float]
            ``log P(X <= c)`` and ``log P(X > c)`` at the cutoff ``c``.
        """
        if value == -math.inf:
            return -math.inf, 0.0
        if value == math.inf:
            return 0.0, -math.inf
        cutoff = value
        if base.discrete:
            cutoff = float(math.floor(value) if closed else math.ceil(value) - 1)
        return base.log_cdf(cutoff), base.log_ccdf(cutoff)

    low_cdf, low_sf = tails(lower, not lower_closed)
    high_cdf, high_sf = tails(upper, upper_closed)
    if high_cdf == -math.inf or low_sf == -math.inf:
        return -math.inf
    return (
        _difference(high_cdf, low_cdf)
        if high_cdf < low_sf
        else _difference(low_sf, high_sf)
    )


def log_interval_mass(base, low, high, *, lower_closed=True, upper_closed=True):
    """Integrate a raw measure over an interval or independent rectangle.

    Parameters
    ----------
    base : object
        Reference sampleable value.
    low, high : float or None
        Optional interval endpoints.
    lower_closed, upper_closed : bool
        Whether an endpoint belongs to the event.

    Returns
    -------
    float
        Raw log mass, before any explicit normalization.

    Raises
    ------
    DistributionError
        If endpoints are invalid or a finite summation budget is exhausted.
    """
    from itertools import product

    from quivers.qiec import reference_families as rf
    from quivers.qiec.distributions import HostLaw, unfolded

    if type(lower_closed) is not bool or type(upper_closed) is not bool:
        raise DistributionError("interval endpoint membership must be Boolean")
    if any(x is not None and math.isnan(x) for x in (low, high)):
        raise DistributionError("interval endpoints must not be NaN")
    lower = -math.inf if low is None else low
    upper = math.inf if high is None else high
    if lower > upper or lower == upper and not (lower_closed and upper_closed):
        if isinstance(base, HostLaw) and base.family == "Normalize":
            base.log_mass()
        return -math.inf

    if isinstance(base, HostLaw | HostedLaw) and base.plated:
        return sum(
            log_interval_mass(
                base.at(position),
                low,
                high,
                lower_closed=lower_closed,
                upper_closed=upper_closed,
            )
            for position in product(
                *(range(extent) for extent in (*base.batch, *base.event))
            )
        )
    if isinstance(base, TailedLaw):
        return _tailed_interval_mass(base, lower, upper, lower_closed, upper_closed)
    if lower == upper and math.isfinite(lower):
        from quivers.qiec._atoms import log_atom_mass

        return log_atom_mass(base, lower)
    family = getattr(base, "family", None)
    arguments = getattr(base, "arguments", {})
    if isinstance(base, HostLaw):
        # A family defined as another's application has that law's mass.
        family, arguments = unfolded(base.family, base.arguments)
    if family == "PointMass":
        atom = arguments["value"]
        inside = rf._within(
            atom, low, high, lower_closed=lower_closed, upper_closed=upper_closed
        )
        return 0.0 if inside else -math.inf
    if family in {"Restrict", "Truncated"}:
        low, lower_closed = _intersect(
            low,
            arguments.get("low"),
            lower_closed,
            _closed(arguments, "lower_closed"),
            lower=True,
        )
        high, upper_closed = _intersect(
            high,
            arguments.get("high"),
            upper_closed,
            _closed(arguments, "upper_closed"),
            lower=False,
        )
        mass = log_interval_mass(
            arguments["base"],
            low,
            high,
            lower_closed=lower_closed,
            upper_closed=upper_closed,
        )
        if family == "Truncated":
            mass -= log_interval_mass(
                arguments["base"],
                arguments.get("low"),
                arguments.get("high"),
                lower_closed=_closed(arguments, "lower_closed"),
                upper_closed=_closed(arguments, "upper_closed"),
            )
        return mass
    if family == "Normalize":
        underlying, log_mass = rf._normalizable_base(arguments)
        event_log_mass = log_interval_mass(
            underlying,
            low,
            high,
            lower_closed=lower_closed,
            upper_closed=upper_closed,
        )
        return event_log_mass - log_mass
    if family == "Mixture":
        weights, components = (
            rf._mixture_weights(arguments, "Mixture"),
            rf._components(arguments, "Mixture"),
        )
        if len(weights) != len(components):
            raise DistributionError("Mixture weights and components differ in number")
        return rf._logsumexp(
            [
                math.log(w)
                + log_interval_mass(
                    c, low, high, lower_closed=lower_closed, upper_closed=upper_closed
                )
                for w, c in zip(weights, components, strict=True)
                if w > 0
            ]
        )
    if family == "Beta":
        return log_beta_interval_mass(
            rf._positive_parameter(arguments, "concentration1", family),
            rf._positive_parameter(arguments, "concentration0", family),
            lower,
            upper,
        )
    if family == "Gamma":
        return _gamma_interval_log_mass(
            rf._positive_parameter(arguments, "concentration", family),
            rf._positive_parameter(arguments, "rate", family),
            lower,
            upper,
        )
    if family == "Normal":
        scale = rf._positive_parameter(arguments, "scale", family)
        loc = rf.real_parameter(arguments, "loc", family)
        a, b = (lower - loc) / scale, (upper - loc) / scale
        width = upper - lower
        if (
            math.isfinite(a)
            and math.isfinite(b)
            and 0 < width / scale < 0.01 / (1 + max(abs(a), abs(b)))
        ):
            local = _local_interval(
                base,
                lower,
                upper,
                width / scale * max(abs(a), abs(b)),
                maximum=0.01,
            )
            assert local is not None
            return local
        return (
            _difference(_log_ndtr(-a), _log_ndtr(-b))
            if a > 0
            else _difference(_log_ndtr(b), _log_ndtr(a))
        )
    if family in {"ExGaussian", "InverseGaussian"}:
        from quivers.qiec._response_time import (
            log_response_time_tails,
            log_density_variation,
        )

        local = _local_interval(
            base,
            lower,
            upper,
            log_density_variation(family, arguments, lower, upper),
        )
        if local is not None:
            return local
        low_cdf, low_sf = log_response_time_tails(family, arguments, lower)
        high_cdf, high_sf = log_response_time_tails(family, arguments, upper)
        return (
            _difference(high_cdf, low_cdf)
            if high_cdf < low_sf
            else _difference(low_sf, high_sf)
        )
    if family == "DiscreteWeibull":
        from quivers.qiec._count_tails import (
            _discrete_weibull_parameters,
            _discrete_weibull_log_interval,
        )

        q, power = _discrete_weibull_parameters(arguments)
        if lower == math.inf or upper < 0:
            return -math.inf
        first = (
            max(0, math.ceil(lower) if lower_closed else math.floor(lower) + 1)
            if math.isfinite(lower)
            else 0
        )
        last = (
            (math.floor(upper) if upper_closed else math.ceil(upper) - 1)
            if math.isfinite(upper)
            else math.inf
        )
        if last < first:
            return -math.inf
        return _discrete_weibull_log_interval(q, power, first, last)
    from quivers.qiec._count_tails import COUNT_TAIL_FAMILIES, log_count_tails

    if family in COUNT_TAIL_FAMILIES:

        def tails(value, closed):
            """Select an inclusive integer tail at the requested endpoint limit.

            Parameters
            ----------
            value : float
                Extended-real event endpoint.
            closed : bool
                Whether the lower half-line includes its endpoint.

            Returns
            -------
            tuple[float, float]
                Log inclusive cumulative and strict upper-tail masses.
            """
            cutoff = (
                math.ceil(value) - 1 if math.isfinite(value) and not closed else value
            )
            return log_count_tails(family, arguments, cutoff)

        low_cdf, low_sf = tails(lower, not lower_closed)
        high_cdf, high_sf = tails(upper, upper_closed)
        return (
            _difference(high_cdf, low_cdf)
            if high_cdf < low_sf
            else _difference(low_sf, high_sf)
        )
    if family == "ExtendedBeta":
        from quivers.qiec._extended_beta import distribution

        kernel = distribution(arguments)
        low_cdf = (kernel.log_cdf_left if lower_closed else kernel.log_cdf)(lower)
        low_sf = (
            kernel.log_survival_function_left
            if lower_closed
            else kernel.log_survival_function
        )(lower)
        high_cdf = (kernel.log_cdf if upper_closed else kernel.log_cdf_left)(upper)
        high_sf = (
            kernel.log_survival_function
            if upper_closed
            else kernel.log_survival_function_left
        )(upper)
        return (
            _difference(high_cdf, low_cdf)
            if high_cdf < low_sf
            else _difference(low_sf, high_sf)
        )
    if family == "BernsteinHazard":
        from quivers.qiec._bernstein_hazard import distribution

        kernel = distribution(arguments)
        low_cdf, low_sf = kernel.log_cdf(lower), kernel.log_survival_function(lower)
        high_cdf, high_sf = kernel.log_cdf(upper), kernel.log_survival_function(upper)
        return (
            _difference(high_cdf, low_cdf)
            if high_cdf < low_sf
            else _difference(low_sf, high_sf)
        )
    if rf._base_is_discrete(base):
        if lower == math.inf or upper == -math.inf:
            return -math.inf
        start = 0 if lower == -math.inf else math.ceil(lower)
        if not lower_closed and start == lower:
            start += 1
        stop = (
            upper
            if upper_closed
            else math.ceil(upper) - 1
            if math.isfinite(upper)
            else upper
        )
        total = -math.inf
        small = 0
        for count in range(start, start + 100000):
            if count > stop:
                break
            term = float(base.log_prob(count))
            total = rf._logsumexp((total, term))
            small = small + 1 if term < total - 40 else 0
            if upper == math.inf and small > 50 and count > 50:
                break
        else:
            raise DistributionError(
                "reference interval mass exhausted its discrete summation budget"
            )
        return total
    if lower == upper:
        return -math.inf
    mass = rf._truncated_mass(base, lower, upper)
    return math.log(mass) if mass > 0 else -math.inf
