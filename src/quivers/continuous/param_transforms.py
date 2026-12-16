"""Parameter bijectors and domain maps for inline distribution arguments.

Raw network outputs use bijectors. Inline arguments are already parameters:
valid values are preserved, and values outside the declared domain raise.
These validators are callables and have no inverse or Jacobian API.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
from torch.distributions import constraints

from quivers._positions import reject_unless
from quivers.continuous.bijectors import (
    AffineBijector,
    Bijector,
    ComposeBijector,
    ExpBijector,
    IdentityBijector,
    SigmoidBijector,
    SoftplusBijector,
)
from quivers.core._util import EPS


def _identity(value: Tensor) -> Tensor:
    """Preserve an inline parameter.

    Parameters
    ----------
    value : Tensor
        The parameter.

    Returns
    -------
    Tensor
        The same tensor.
    """
    return value


def _distinct_entries(value: Tensor) -> Tensor:
    """The entries of a value, each held once.

    An axis a value is broadcast along (stride zero) repeats one entry,
    so a check of the value reads that entry once rather than once per
    repetition.

    Parameters
    ----------
    value : Tensor
        The value.

    Returns
    -------
    Tensor
        A view keeping one index of every broadcast axis.
    """
    if 0 not in value.stride():
        return value
    return value[
        tuple(
            slice(0, 1) if stride == 0 and size > 1 else slice(None)
            for size, stride in zip(value.shape, value.stride(), strict=True)
        )
    ]


def positive_parameter(value: Tensor) -> Tensor:
    """Preserve a positive parameter, refusing a value outside its domain.

    Parameters
    ----------
    value : Tensor
        The positive parameter.

    Returns
    -------
    Tensor
        The same tensor, retaining its derivative.

    Raises
    ------
    ValueError
        If any entry is nonpositive or NaN.
    """
    reject_unless(
        _distinct_entries(value) > 0,
        lambda: ValueError("an inline positive parameter must be greater than zero"),
    )
    return value


def _validate_parameter(
    value: Tensor, constraint: constraints.Constraint, *, description: str | None = None
) -> Tensor:
    """Preserve a parameter that satisfies its distribution constraint.

    Parameters
    ----------
    value : Tensor
        The parameter.
    constraint : constraints.Constraint
        Its admissible values.
    description : str or None
        Located caller context for a failed constraint; the validator remains
        the raising boundary used to reject invalid inference proposals.

    Returns
    -------
    Tensor
        The unchanged tensor, retaining its derivative.

    Raises
    ------
    ValueError
        If any entry violates the constraint.
    """
    reject_unless(
        constraint.check(_distinct_entries(value)),
        lambda: ValueError(
            description or f"inline parameter must satisfy {constraint}"
        ),
    )
    return value


def closed_interval_clamp(low: float, high: float) -> Callable[[Tensor], Tensor]:
    """Return a validator for a closed parameter interval.

    Parameters
    ----------
    low : float
        The lower endpoint, or negative infinity.
    high : float
        The upper endpoint, or positive infinity.

    Returns
    -------
    Callable[[Tensor], Tensor]
        A callable preserving valid values and refusing values outside the interval.

    Raises
    ------
    ValueError
        If the lower endpoint exceeds the upper endpoint.
    """
    if low > high:
        raise ValueError(
            f"closed_interval_clamp: the lower bound {low} exceeds the upper "
            f"bound {high}"
        )

    def validate(value: Tensor) -> Tensor:
        """Validate a parameter against the interval.

        Parameters
        ----------
        value : Tensor
            The parameter.

        Returns
        -------
        Tensor
            The unchanged values.

        Raises
        ------
        ValueError
            If any entry is outside the interval or NaN.
        """
        return _validate_parameter(value, constraints.interval(low, high))

    return validate


def _softplus_shifted(shift: float) -> Bijector:
    """Compose softplus with an additive shift.

    Parameters
    ----------
    shift : float
        The lower endpoint of the image.

    Returns
    -------
    Bijector
        Softplus followed by the shift.
    """
    return ComposeBijector(
        AffineBijector(scale=1.0, loc=torch.tensor(shift, dtype=torch.float64)),
        SoftplusBijector(),
    )


TRANSFORM_TO_BIJECTOR: dict[str, Bijector] = {
    "id": IdentityBijector(),
    "sigmoid": SigmoidBijector(),
    "softplus": _softplus_shifted(EPS),
    "softplus_shifted": _softplus_shifted(0.1),
    "exp": ExpBijector(),
}
"""Bijectors from raw network outputs to family parameters."""


INLINE_CLAMPS: dict[str, Callable[[Tensor], Tensor]] = {
    "id": _identity,
    "softplus": positive_parameter,
    "softplus_shifted": positive_parameter,
    "exp": positive_parameter,
    "sigmoid": closed_interval_clamp(0.0, 1.0),
}
"""Domain maps for parameters provided directly by an inline call.

A positive parameter has no nearest positive replacement for zero, so a
nonpositive value raises. Every positive value is preserved. Probability
parameters use the closed unit interval; the distribution validates any
endpoint excluded by its particular family. ParamSpec.inline_bounds overrides
these maps for family-specific closed domains.
"""


def resolve_transform(transform: str | Bijector) -> Bijector:
    """Resolve a raw parameter transform.

    Parameters
    ----------
    transform : str | Bijector
        A registered string key or a bijector.

    Returns
    -------
    Bijector
        The resolved transform.

    Raises
    ------
    KeyError
        If a string key is unregistered.
    TypeError
        If the argument is neither a string nor a bijector.
    """
    if isinstance(transform, Bijector):
        return transform
    if isinstance(transform, str):
        if transform not in TRANSFORM_TO_BIJECTOR:
            raise KeyError(
                f"unknown transform {transform!r}; "
                f"valid string keys: {sorted(TRANSFORM_TO_BIJECTOR)}"
            )
        return TRANSFORM_TO_BIJECTOR[transform]
    raise TypeError(
        "resolve_transform: expected a string key or a Bijector instance; "
        f"got {type(transform).__name__}"
    )


def resolve_inline_clamp(transform: str | Bijector) -> Callable[[Tensor], Tensor]:
    """Resolve the domain map for an inline parameter.

    Parameters
    ----------
    transform : str | Bijector
        The raw transform identifying the parameter domain. A custom
        bijector has no registered domain map and uses the identity.

    Returns
    -------
    Callable[[Tensor], Tensor]
        The inline domain map.

    Raises
    ------
    KeyError
        If a string key is unregistered.
    TypeError
        If the argument is neither a string nor a bijector.
    """
    if isinstance(transform, Bijector):
        return _identity
    if isinstance(transform, str):
        if transform not in INLINE_CLAMPS:
            raise KeyError(
                f"unknown transform {transform!r}; "
                f"valid string keys: {sorted(INLINE_CLAMPS)}"
            )
        return INLINE_CLAMPS[transform]
    raise TypeError(
        "resolve_inline_clamp: expected a string key or a Bijector instance; "
        f"got {type(transform).__name__}"
    )


__all__: list[str] = []
