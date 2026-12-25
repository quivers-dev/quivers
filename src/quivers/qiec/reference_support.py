"""Shared helpers of the reference distribution backend.

The argument readers, scalar special functions, and the sampler and
density signatures live here so the family tables can be split across
modules without any of them importing the backend that installs them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
import random

from quivers._count_capacity import _check_scalar_count_capacity


class DistributionError(ValueError):
    """A distribution could not be constructed, sampled, or scored."""


def real_parameter(arguments: Mapping[str, object], name: str, family: str) -> float:
    """Read one real-valued parameter.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The named parameters.
    name : str
        The parameter wanted.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    float
        The parameter as a float.

    Raises
    ------
    DistributionError
        If the parameter is absent or not a number.
    """
    try:
        value = arguments[name]
    except KeyError as error:
        raise DistributionError(
            f"reference backend needs parameter {name!r} of {family}"
        ) from error
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise DistributionError(f"parameter {name!r} of {family} is not a number")
    return float(value)


def vector_parameter(
    arguments: Mapping[str, object], name: str, family: str
) -> tuple[float, ...]:
    """Read one vector-valued parameter.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The named parameters.
    name : str
        The parameter wanted.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    tuple[float, ...]
        The parameter's components.

    Raises
    ------
    DistributionError
        If the parameter is absent or not a sequence of numbers.
    """
    try:
        value = arguments[name]
    except KeyError as error:
        raise DistributionError(
            f"reference backend needs parameter {name!r} of {family}"
        ) from error
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise DistributionError(f"parameter {name!r} of {family} is not a vector")
    return tuple(float(item) for item in value)


def probability(arguments: Mapping[str, object], family: str) -> float:
    """The success probability of a Bernoulli-like family.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The named parameters, holding ``probs`` or ``logits``.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    float
        The probability, from ``probs`` directly or ``logits`` through the
        logistic function.

    Raises
    ------
    DistributionError
        If neither parameterization is supplied.
    """
    if "probs" in arguments:
        return real_parameter(arguments, "probs", family)
    if "logits" in arguments:
        return 1.0 / (1.0 + math.exp(-real_parameter(arguments, "logits", family)))
    raise DistributionError(f"{family} needs probs or logits")


def log_probabilities(
    arguments: Mapping[str, object], family: str
) -> tuple[float, float]:
    """The log success and log failure probability of a Bernoulli-like family.

    From ``logits`` both come through the softplus, ``log p = -softplus(-l)``
    and ``log (1 - p) = -softplus(l)``, which stay finite and accurate where
    the probability itself rounds to zero or one.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The named parameters, holding ``probs`` or ``logits``.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    tuple[float, float]
        ``log p`` and ``log (1 - p)``, ``-inf`` where the probability is
        zero or one.

    Raises
    ------
    DistributionError
        If neither parameterization is supplied.
    """
    if "logits" in arguments:
        logit = real_parameter(arguments, "logits", family)
        return -_softplus(-logit), -_softplus(logit)
    success = probability(arguments, family)
    return (
        math.log(success) if success > 0.0 else -math.inf,
        math.log1p(-success) if success < 1.0 else -math.inf,
    )


def _softplus(value: float) -> float:
    """``log(1 + exp(value))`` without overflow or loss of precision.

    Parameters
    ----------
    value : float
        The argument.

    Returns
    -------
    float
        The softplus.
    """
    if value > 0.0:
        return value + math.log1p(math.exp(-value))
    return math.log1p(math.exp(value))


def simplex(arguments: Mapping[str, object], family: str) -> tuple[float, ...]:
    """The category probabilities of a categorical-like family.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The named parameters, holding ``probs`` or ``logits``.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    tuple[float, ...]
        The ``probs`` as given, a point of the simplex the run checked
        when it built the distribution (`quivers._simplex`), or the
        softmax of the ``logits``.

    Raises
    ------
    DistributionError
        If neither parameterization is supplied, a probability is not a
        finite nonnegative number, or every probability is zero.
    """
    if "probs" in arguments:
        probs = vector_parameter(arguments, "probs", family)
        if not probs or any(not math.isfinite(item) or item < 0 for item in probs):
            raise DistributionError(
                f"{family} probs must be finite nonnegative probabilities"
            )
        if not any(probs):
            raise DistributionError(f"{family} probs must have a positive total")
        return probs
    if "logits" in arguments:
        logits, peak = _category_logits(arguments, family)
        weights = [math.exp(item - peak) for item in logits]
        total = sum(weights)
        return tuple(item / total for item in weights)
    raise DistributionError(f"{family} needs probs or logits")


def _category_logits(
    arguments: Mapping[str, object], family: str
) -> tuple[tuple[float, ...], float]:
    """The log weights and their finite maximum.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The named distribution arguments.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    tuple[tuple[float, ...], float]
        The log weights and the greatest of them.

    Raises
    ------
    DistributionError
        If a row has no finite maximum.
    """
    logits = vector_parameter(arguments, "logits", family)
    if not logits or any(math.isnan(item) or item == math.inf for item in logits):
        raise DistributionError(f"{family} logits must be finite or negative infinity")
    peak = max(logits)
    if peak == -math.inf:
        raise DistributionError(f"{family} logits must include a finite category")
    return logits, peak


def category_log_probabilities(
    arguments: Mapping[str, object], family: str
) -> tuple[float, ...]:
    """The log mass of each category, keeping finite penalties in log space.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The named parameters, including either probabilities or log weights.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    tuple[float, ...]
        Log probabilities, with negative infinity for a zero probability.

    Raises
    ------
    DistributionError
        If the weights do not define a distribution.
    """
    if "probs" in arguments:
        return tuple(
            math.log(p) if p > 0 else -math.inf for p in simplex(arguments, family)
        )
    logits, peak = _category_logits(arguments, family)
    shifted = tuple(value - peak for value in logits)
    normalizer = math.log(sum(math.exp(value) for value in shifted))
    return tuple(value - normalizer for value in shifted)


def log_choose(n: float, k: float) -> float:
    """``log C(n, k)`` through the log-gamma function.

    Parameters
    ----------
    n : float
        The number of trials.
    k : float
        The number of successes.

    Returns
    -------
    float
        The log binomial coefficient.
    """
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def normal_log_prob(value: float, loc: float, scale: float) -> float:
    """The log density of a normal distribution.

    Parameters
    ----------
    value : float
        The point.
    loc : float
        The mean.
    scale : float
        The standard deviation.

    Returns
    -------
    float
        The log density.
    """
    # z * z overflows to inf, whose density limit -inf is the value.
    standardized = (value - loc) / scale
    return (
        -0.5 * standardized * standardized
        - math.log(scale)
        - 0.5 * math.log(2 * math.pi)
    )


def log1p_square(value: float) -> float:
    """``log(1 + value**2)`` for every finite value, without overflow.

    Parameters
    ----------
    value : float
        A finite real number.

    Returns
    -------
    float
        ``log1p(value**2)``; beyond ``2**500`` in magnitude, where
        ``value**-2`` is below Float64 rounding of the result,
        ``2 log|value|``.
    """
    magnitude = abs(value)
    if magnitude < 2.0**500:
        return math.log1p(magnitude * magnitude)
    return 2.0 * math.log(magnitude)


type Sampler = Callable[[Mapping[str, object], random.Random], object]
type Density = Callable[[Mapping[str, object], object], float]


def finite_value(value: object, family: str) -> float:
    """Read the point a scalar family is scored at.

    Parameters
    ----------
    value : object
        The point.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    float
        The point as a float.

    Raises
    ------
    DistributionError
        If the point is not a number.
    """
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, int | float):
        raise DistributionError(f"{family} is scored at a non-numeric value {value!r}")
    return float(value)


def _integer_observation(
    value: object, family: str, *, float64: bool = False
) -> int | None:
    """Read an integral observation without truncating or rounding integers.

    Parameters
    ----------
    value : object
        Scalar response candidate, including Boolean zero/one values.
    family : str
        Native family name for nonnumeric-value diagnostics.
    float64 : bool
        Require exact Float64 count capacity before an arithmetic count kernel.

    Returns
    -------
    int or None
        The exact integer, or None for fractional or nonfinite observations.
        The caller applies its support bounds and scores None at minus infinity.

    Raises
    ------
    DistributionError
        If the observation is not numeric or exceeds the requested count capacity.
    """
    if float64 and isinstance(value, int | float):
        try:
            _check_scalar_count_capacity(value, label="count observations", signed=True)
        except ValueError as error:
            raise DistributionError(str(error)) from error
    if isinstance(value, int):
        return int(value)
    point = finite_value(value, family)
    return int(point) if math.isfinite(point) and point.is_integer() else None


__all__ = [
    "DistributionError",
]
