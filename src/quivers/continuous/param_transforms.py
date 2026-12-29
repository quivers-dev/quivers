"""Parameter bijectors and domain maps for inline distribution arguments.

Raw network outputs use bijectors. Inline arguments are already parameters:
valid values are preserved, and values outside the declared domain raise.
These validators are callables and have no inverse or Jacobian API.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import Tensor
from torch._C._functorch import is_functorch_wrapped_tensor
from torch.distributions import constraints

from quivers._aten_graph import recording_aten
from quivers._positions import mapped_positive, reject_unless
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


def distinct_entries(value: Tensor, event_dim: int) -> Tensor:
    """The points a constraint decides, each repeated one held once.

    A constraint decides one point at a time: a number, a vector or a
    matrix, held on a value's last ``event_dim`` axes. A leading axis the
    value is broadcast along (stride zero) repeats one point, so a check
    reads that point once rather than once per repetition. A point keeps
    every entry of its own, since the constraint may combine them: four
    equal probabilities sum to one, and one of them does not.

    Parameters
    ----------
    value : Tensor
        The value.
    event_dim : int
        The number of trailing axes that hold a point, the ``event_dim`` of
        the constraint.

    Returns
    -------
    Tensor
        A view keeping one index of every broadcast leading axis.
    """
    leading = max(value.dim() - event_dim, 0)
    strides = value.stride()[:leading]
    if 0 not in strides:
        return value
    return value[
        tuple(
            slice(0, 1) if stride == 0 and size > 1 else slice(None)
            for size, stride in zip(value.shape[:leading], strides, strict=True)
        )
    ]


class _CategoryLogits(constraints.Constraint):
    """Unnormalized log weights of which the greatest is finite.

    A category may be impossible, with a weight of negative infinity. A row
    with a NaN, a positive infinity or no finite weight names no law.
    """

    event_dim = 1

    def check(self, value: Tensor) -> Tensor:
        """Decide whether each row of weights names a law.

        Parameters
        ----------
        value : Tensor
            The weights, the categories on the last axis.

        Returns
        -------
        Tensor
            One truth per row.
        """
        return torch.isfinite(value.amax(-1))


category_logits = _CategoryLogits()
"""The rows of log weights that normalize to a probability vector."""


_CHECKED: ContextVar[list[tuple[Tensor, constraints.Constraint]] | None] = ContextVar(
    "checked_parameters", default=None
)
"""The parameters checked while `recorded_checks` is open, with their
constraints."""


@contextmanager
def recorded_checks() -> Iterator[list[tuple[Tensor, constraints.Constraint]]]:
    """Record the parameters `positive_parameter` and `_validate_parameter`
    check while the context is open.

    Yields
    ------
    list[tuple[Tensor, constraints.Constraint]]
        Each checked tensor with the constraint it was checked against,
        filled as the checks run.
    """
    checked: list[tuple[Tensor, constraints.Constraint]] = []
    token = _CHECKED.set(checked)
    try:
        yield checked
    finally:
        _CHECKED.reset(token)


def record_check(value: Tensor, constraint: constraints.Constraint) -> None:
    """Note a checked parameter when `recorded_checks` is open.

    Parameters
    ----------
    value : Tensor
        The parameter.
    constraint : constraints.Constraint
        The constraint it was checked against.
    """
    checked = _CHECKED.get()
    if checked is not None:
        checked.append((value, constraint))


def broadcast_shape(*shapes: tuple[int, ...]) -> tuple[int, ...] | None:
    """The shape several shapes broadcast to, computed in Python.

    ``torch.broadcast_shapes`` goes through torch's symbolic shape
    machinery, 40 to 200 microseconds a call; this is the same rule on
    plain integers.

    Parameters
    ----------
    *shapes : tuple[int, ...]
        The shapes.

    Returns
    -------
    tuple[int, ...] | None
        The broadcast shape, or ``None`` when they do not broadcast.
    """
    rank = max((len(shape) for shape in shapes), default=0)
    result = [1] * rank
    for shape in shapes:
        offset = rank - len(shape)
        for axis, size in enumerate(shape):
            current = result[offset + axis]
            if size == current or size == 1:
                continue
            if current != 1:
                return None
            result[offset + axis] = size
    return tuple(result)


def _broadcast_of(value: Tensor, checked: Tensor) -> bool:
    """Whether a value is a checked tensor or a broadcast view of it.

    Parameters
    ----------
    value, checked : Tensor
        The value and the checked tensor.

    Returns
    -------
    bool
        True when the value reads the checked tensor's entries and no
        others: the same storage, offset and dtype, its shape a broadcast
        of the checked shape, and its strides those of the checked tensor
        expanded to it. Under a functorch transform or when recording
        physical ATen calls, only the tensor itself qualifies.
    """
    if value is checked:
        return True
    # Physical graphs cannot replay a data-pointer comparison. In that
    # mode validate the distribution's actual parameter on the tape.
    if (
        is_functorch_wrapped_tensor(value)
        or is_functorch_wrapped_tensor(checked)
        or recording_aten()
    ):
        return False
    if value.dtype != checked.dtype or value.device != checked.device:
        return False
    if value.data_ptr() != checked.data_ptr():
        return False
    if broadcast_shape(tuple(checked.shape), tuple(value.shape)) != tuple(value.shape):
        return False
    return value.stride() == checked.expand(value.shape).stride()


def covered(
    value: Tensor,
    constraint: constraints.Constraint,
    checked: list[tuple[Tensor, constraints.Constraint]],
) -> bool:
    """Whether a recorded check already holds a value to a constraint.

    Parameters
    ----------
    value : Tensor
        The value.
    constraint : constraints.Constraint
        The constraint it must satisfy.
    checked : list[tuple[Tensor, constraints.Constraint]]
        The checks `recorded_checks` recorded.

    Returns
    -------
    bool
        True when a check against the same constraint object read the
        value's entries (`_broadcast_of`) as the same points: a point
        repeated along an axis of its own is another point.
    """
    leading = max(value.dim() - constraint.event_dim, 0)
    return any(
        recorded is constraint
        and _broadcast_of(value, tensor)
        and value.shape[leading:]
        == tensor.shape[max(tensor.dim() - constraint.event_dim, 0) :]
        for tensor, recorded in checked
    )


def already_checked(value: Tensor, constraint: constraints.Constraint) -> bool:
    """Whether the open record of checks holds one of a parameter already.

    Parameters
    ----------
    value : Tensor
        The parameter.
    constraint : constraints.Constraint
        The constraint it must satisfy.

    Returns
    -------
    bool
        Whether `recorded_checks` is open and its record covers the check
        (`covered`).
    """
    checked = _CHECKED.get()
    return checked is not None and covered(value, constraint, checked)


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
    if already_checked(value, constraints.positive):
        return value
    entries = distinct_entries(value, constraints.positive.event_dim)
    if not mapped_positive(entries):
        reject_unless(
            entries > 0,
            lambda: ValueError(
                "an inline positive parameter must be greater than zero"
            ),
        )
    record_check(value, constraints.positive)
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
    if already_checked(value, constraint):
        return value
    reject_unless(
        constraint.check(distinct_entries(value, constraint.event_dim)),
        lambda: ValueError(
            description or f"inline parameter must satisfy {constraint}"
        ),
    )
    record_check(value, constraint)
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
