"""Closed-form log densities that read each parameter at its own shape.

Each ``*_log_density`` is a family's `FamilySpec.log_density`: the operations
of its ``torch.distributions`` class's ``log_prob``, in the same order,
applied to the parameters as given rather than as the distribution
broadcasts them (`formula_log_density`), or the class's own ``log_prob`` on
a distribution built from them (`distribution_log_density`).
A term of the parameters alone, such as ``log(scale)`` or a normalizer, is
then computed once per distinct parameter entry, and only the terms that
meet the value broadcast to the value's shape. Every entry is the same
floating-point value ``log_prob`` gives, since each is produced by the same
operations on the same operands. The points are validated as the scored
distribution's ``log_prob`` validates them; its parameters were checked
when it was built.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

import torch
from torch.distributions import Distribution

_LOG_SQRT_TWO_PI = math.log(math.sqrt(2 * math.pi))
_LOG_PI = math.log(math.pi)


def _normal(
    value: torch.Tensor, loc: torch.Tensor | None, scale: torch.Tensor
) -> torch.Tensor:
    """The Normal log density, as ``torch.distributions.Normal.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    loc, scale : torch.Tensor
        The location and scale, broadcasting against the points.

    Returns
    -------
    torch.Tensor
        ``-(value - loc)^2 / (2 scale^2) - log(scale) - log(sqrt(2 pi))``.

    Notes
    -----
    The density is finite only where ``scale`` is positive and finite and
    ``loc`` is finite. The term ``log(scale)`` is NaN at a negative scale,
    ``-inf`` at zero, ``inf`` at ``inf`` and NaN at NaN. At a scale in its
    set, an infinite ``loc`` makes ``(value - loc)^2`` infinite, or NaN at an
    infinite point of its sign, and the quotient by ``2 scale^2`` stays
    infinite or is NaN; a NaN ``loc`` makes it NaN.
    """
    var = scale**2
    log_scale = scale.log()
    residual = value if loc is None else value - loc
    # Put the sign on the scale-only term. For a real floating scale
    # division rounds symmetrically under negation. A replay can thus
    # fold a fixed denominator without negating each new squared residual.
    if scale.is_floating_point() and residual.is_floating_point():
        return residual**2 / (-2 * var) - log_scale - _LOG_SQRT_TWO_PI
    return -(residual**2) / (2 * var) - log_scale - _LOG_SQRT_TWO_PI


def _laplace(
    value: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """The Laplace log density, as ``torch.distributions.Laplace.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    loc, scale : torch.Tensor
        The location and scale, broadcasting against the points.

    Returns
    -------
    torch.Tensor
        ``-log(2 scale) - |value - loc| / scale``.

    Notes
    -----
    The density is finite only where ``scale`` is positive and finite and
    ``loc`` is finite. The term ``log(2 scale)`` is NaN at a negative scale,
    ``-inf`` at zero, ``inf`` at ``inf`` and NaN at NaN. At a scale in its
    set, an infinite ``loc`` makes ``|value - loc|`` infinite, or NaN at an
    infinite point of its sign, and so its quotient by ``scale``; a NaN
    ``loc`` makes it NaN.
    """
    return -torch.log(2 * scale) - torch.abs(value - loc) / scale


def _cauchy(
    value: torch.Tensor, loc: torch.Tensor | None, scale: torch.Tensor
) -> torch.Tensor:
    """The Cauchy log density, as ``torch.distributions.Cauchy.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    loc, scale : torch.Tensor
        The location and scale, broadcasting against the points.

    Returns
    -------
    torch.Tensor
        ``-log(pi) - log(scale) - log1p(((value - loc) / scale)^2)``.

    Notes
    -----
    The density is finite only where ``scale`` is positive and finite and
    ``loc`` is finite. The term ``log(scale)`` is NaN at a negative scale,
    ``-inf`` at zero, ``inf`` at ``inf`` and NaN at NaN. At a scale in its
    set, an infinite ``loc`` makes the standardized residual infinite, or NaN
    at an infinite point of its sign, and so its square's ``log1p``; a NaN
    ``loc`` makes it NaN.
    """
    residual = value if loc is None else value - loc
    return -_LOG_PI - scale.log() - ((residual / scale) ** 2).log1p()


def _exponential(value: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    """The Exponential log density, as ``torch.distributions.Exponential.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    rate : torch.Tensor
        The rate, broadcasting against the points.

    Returns
    -------
    torch.Tensor
        ``log(rate) - rate value``.

    Notes
    -----
    The density is finite only where ``rate`` is positive and finite. The
    term ``log(rate)`` is NaN at a negative rate, ``-inf`` at zero, ``inf`` at
    ``inf`` and NaN at NaN.
    """
    return rate.log() - rate * value


def _gamma(
    value: torch.Tensor, concentration: torch.Tensor, rate: torch.Tensor
) -> torch.Tensor:
    """The Gamma log density, as ``torch.distributions.Gamma.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    concentration, rate : torch.Tensor
        The shape and rate, broadcasting against the points.

    Returns
    -------
    torch.Tensor
        ``xlogy(concentration, rate) + xlogy(concentration - 1, value)
        - rate value - lgamma(concentration)``.
    """
    value = torch.as_tensor(value, dtype=rate.dtype, device=rate.device)
    return (
        torch.xlogy(concentration, rate)
        + torch.xlogy(concentration - 1, value)
        - rate * value
        - torch.lgamma(concentration)
    )


def _chi2(value: torch.Tensor, df: torch.Tensor) -> torch.Tensor:
    """The Chi2 log density, as ``torch.distributions.Chi2.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    df : torch.Tensor
        The degrees of freedom, broadcasting against the points.

    Returns
    -------
    torch.Tensor
        The Gamma log density with concentration ``df / 2`` and rate ``1/2``.
    """
    return _gamma(value, 0.5 * df, torch.full_like(df, 0.5))


def _half_normal(
    value: torch.Tensor, scale: torch.Tensor, *, mask: bool = True
) -> torch.Tensor:
    """The HalfNormal log density, as ``torch.distributions.HalfNormal.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    scale : torch.Tensor
        The scale, broadcasting against the points.

    Returns
    -------
    torch.Tensor
        The Normal log density at location zero plus ``log 2`` where
        ``value >= 0``, and ``-inf`` elsewhere.

    Notes
    -----
    The density is finite only where ``scale`` is positive and finite: it is
    `_normal`'s, with the same term ``log(scale)``, or ``-inf``.
    """
    same_layout = value.dtype == scale.dtype and value.device == scale.device
    loc = None if same_layout else torch.zeros_like(scale)
    density = _normal(value, loc, scale) + math.log(2)
    return torch.where(value >= 0, density, -math.inf) if mask else density


def _half_cauchy(
    value: torch.Tensor, scale: torch.Tensor, *, mask: bool = True
) -> torch.Tensor:
    """The HalfCauchy log density, as ``torch.distributions.HalfCauchy.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    scale : torch.Tensor
        The scale, broadcasting against the points.

    Returns
    -------
    torch.Tensor
        The Cauchy log density at location zero plus ``log 2`` where
        ``value >= 0``, and ``-inf`` elsewhere.

    Notes
    -----
    The density is finite only where ``scale`` is positive and finite: it is
    `_cauchy`'s, with the same term ``log(scale)``, or ``-inf``.
    """
    value = torch.as_tensor(value, dtype=scale.dtype, device=scale.device)
    density = _cauchy(value, None, scale) + math.log(2)
    return torch.where(value >= 0, density, -math.inf) if mask else density


def _gumbel(
    value: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """The Gumbel log density, as ``torch.distributions.Gumbel.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    loc, scale : torch.Tensor
        The location and scale, broadcasting against the points.

    Returns
    -------
    torch.Tensor
        ``y - exp(y) - log(scale)`` with ``y = (loc - value) / scale``.
    """
    y = (loc - value) / scale
    return (y - y.exp()) - scale.log()


def _student_t(
    value: torch.Tensor, df: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """The StudentT log density, as ``torch.distributions.StudentT.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    df, loc, scale : torch.Tensor
        The degrees of freedom, location and scale, broadcasting against
        the points.

    Returns
    -------
    torch.Tensor
        ``-(df + 1) / 2 log1p(y^2 / df) - Z`` with ``y = (value - loc) / scale``
        and the normalizer ``Z`` computed at the parameters' shapes.
    """
    y = (value - loc) / scale
    normalizer = (
        scale.log()
        + 0.5 * df.log()
        + 0.5 * _LOG_PI
        + torch.lgamma(0.5 * df)
        - torch.lgamma(0.5 * (df + 1.0))
    )
    return -0.5 * (df + 1.0) * torch.log1p(y**2.0 / df) - normalizer


def _uniform(
    value: torch.Tensor, low: torch.Tensor, high: torch.Tensor
) -> torch.Tensor:
    """The Uniform log density, as ``torch.distributions.Uniform.log_prob``.

    Parameters
    ----------
    value : torch.Tensor
        The points.
    low, high : torch.Tensor
        The bounds, broadcasting against the points.

    Returns
    -------
    torch.Tensor
        ``log(1[low <= value < high]) - log(high - low)``.
    """
    lb = low.le(value).type_as(low)
    ub = high.gt(value).type_as(low)
    return torch.log(lb.mul(ub)) - torch.log(high - low)


def formula_log_density(
    formula: Callable[..., torch.Tensor],
    *,
    supported: Callable[..., torch.Tensor] | None = None,
) -> Callable[..., torch.Tensor]:
    """A log density written out, validating its points as torch does.

    Parameters
    ----------
    formula : Callable[..., torch.Tensor]
        ``(value, *params) -> log density``, the operations of the
        distribution class's ``log_prob`` after its validation.

    supported : Callable[..., torch.Tensor] or None
        The same formula for values that have already passed the support
        check, when that check lets the caller omit an output mask.

    Returns
    -------
    Callable[..., torch.Tensor]
        ``(dist, value, *params) -> log density``: the distribution's
        ``_validate_sample`` when it validates, as its ``log_prob`` begins,
        then the formula.
    """

    def log_density(
        dist: Distribution, value: torch.Tensor, *params: torch.Tensor
    ) -> torch.Tensor:
        """The log density at the points.

        Parameters
        ----------
        dist : Distribution
            The distribution scored, whose validation applies.
        value : torch.Tensor
            The points.
        *params : torch.Tensor
            The parameters, in the family's order, at their own shapes.

        Returns
        -------
        torch.Tensor
            The log density.

        Raises
        ------
        ValueError
            If the distribution validates its values and a point is
            outside its support.
        """
        if dist._validate_args:  # pyright: ignore[reportPrivateUsage]
            dist._validate_sample(value)  # pyright: ignore[reportPrivateUsage]
            if supported is not None:
                return supported(value, *params)
        return formula(value, *params)

    return log_density


def distribution_log_density(
    distribution: Callable[..., Distribution],
    names: tuple[str, ...],
    *,
    options: tuple[str, ...] = (),
) -> Callable[..., torch.Tensor]:
    """A family's own ``log_prob``, as a log density of its parameters.

    The distribution is built from the parameters at their own shapes,
    without checking them again, and scores the points with the
    validation of the distribution scored, so every operation of its
    ``log_prob``, its checks of the points included, runs in its order
    on operands holding each parameter entry once; only the terms that
    meet the points broadcast to them.

    Parameters
    ----------
    distribution : Callable[..., Distribution]
        The distribution class, called with the parameters by name.
    names : tuple[str, ...]
        The constructor's names of the parameters, in the family's order.
    options : tuple[str, ...]
        Constructor options read from the distribution scored.

    Returns
    -------
    Callable[..., torch.Tensor]
        ``(dist, value, *params) -> log density``.
    """

    def log_density(
        dist: Distribution, value: torch.Tensor, *params: torch.Tensor
    ) -> torch.Tensor:
        """The log density at the points.

        Parameters
        ----------
        dist : Distribution
            The distribution scored, whose validation applies.
        value : torch.Tensor
            The points.
        *params : torch.Tensor
            The parameters, in the family's order, at their own shapes.

        Returns
        -------
        torch.Tensor
            ``log_prob`` of the points.

        Raises
        ------
        ValueError
            As the distribution's ``log_prob`` raises when it validates.
        """
        # The parameters were checked when ``dist`` was built; a
        # distribution the constructor builds inside takes the default.
        default = Distribution._validate_args  # pyright: ignore[reportPrivateUsage]
        Distribution.set_default_validate_args(False)
        try:
            arguments = dict(zip(names, params, strict=True))
            if options:
                arguments.update({name: getattr(dist, name) for name in options})
            built = distribution(**arguments, validate_args=False)
        finally:
            Distribution.set_default_validate_args(default)
        built._validate_args = dist._validate_args  # pyright: ignore[reportPrivateUsage]
        return built.log_prob(value)

    return log_density


normal_log_density = formula_log_density(_normal)
"""The normal log density, validating as torch does."""

log_normal_log_density = distribution_log_density(
    torch.distributions.LogNormal, ("loc", "scale")
)
"""The log normal log density, the class's own.

It is ``0 - log(value)`` plus the normal log density of ``log(value)``, which
``torch.distributions.Normal`` computes as `_normal` does. The density is
finite only where ``scale`` is positive and finite and ``loc`` is finite,
since that term is infinite or NaN elsewhere at every point."""

laplace_log_density = formula_log_density(_laplace)
"""The laplace log density, validating as torch does."""

cauchy_log_density = formula_log_density(_cauchy)
"""The cauchy log density, validating as torch does."""

exponential_log_density = formula_log_density(_exponential)
"""The exponential log density, validating as torch does."""

gamma_log_density = formula_log_density(_gamma)
"""The gamma log density, validating as torch does."""

chi2_log_density = formula_log_density(_chi2)
"""The chi2 log density, validating as torch does."""

half_normal_log_density = formula_log_density(
    _half_normal, supported=partial(_half_normal, mask=False)
)
"""The half normal log density, validating as torch does."""

half_cauchy_log_density = formula_log_density(
    _half_cauchy, supported=partial(_half_cauchy, mask=False)
)
"""The half cauchy log density, validating as torch does."""

gumbel_log_density = formula_log_density(_gumbel)
"""The gumbel log density, validating as torch does."""

student_t_log_density = formula_log_density(_student_t)
"""The student t log density, validating as torch does."""

uniform_log_density = formula_log_density(_uniform)
"""The uniform log density, validating as torch does."""
