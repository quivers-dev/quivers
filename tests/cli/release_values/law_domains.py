"""Whether the arguments of a distribution are inside its law's domain.

A family states a constraint on each of its parameters: a scale is positive, a
row of probabilities is a point of the simplex. Outside the constraints the
family has no density, so what a release answers there says nothing about what
a program means. The constraints asked are the working release's.

As a script it writes them, for the release it is run under, to the file that
its first argument names. The module uses only names that every release it is
run under defines.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch
from torch.distributions import constraints

from quivers._values import HeldValue
from quivers.qiec.families import FAMILIES, DistributionFamily

type Laws = Mapping[str, Mapping[str, str]]
"""The constraint on each parameter, by family and parameter, with that on a
value of the family."""


def _is_symmetric(value: torch.Tensor) -> torch.Tensor:
    """Whether each matrix equals its transpose."""
    return torch.isclose(value, value.mT, atol=1e-6).all(-1).all(-1)


def _is_factor(value: torch.Tensor) -> torch.Tensor:
    """Whether each complex matrix is a Cholesky factor."""
    value = value.to(torch.complex128)
    diagonal = value.diagonal(dim1=-2, dim2=-1)
    lower = (value == value.tril()).all(-1).all(-1)
    return lower & (diagonal.imag == 0).all(-1) & (diagonal.real > 0).all(-1)


def _is_hermitian(value: torch.Tensor) -> torch.Tensor:
    """Whether each complex matrix is Hermitian and positive definite."""
    same = torch.isclose(value, value.mH, atol=1e-6).all(-1).all(-1)
    return same & (torch.linalg.eigvalsh(value) > 0).all(-1)


def _is_category_logits(value: torch.Tensor) -> torch.Tensor:
    """Each row permits zero masses and has a nonzero normalizer."""
    finite = torch.isfinite(value)
    return (finite | torch.isneginf(value)).all(-1) & finite.any(-1)


SUPPORT = "support"
"""What a value of a family is held to, among the names of its parameters."""

PREDICATES: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "boolean": constraints.boolean.check,
    "corr_cholesky": constraints.corr_cholesky.check,
    "category_logits": _is_category_logits,
    "complex_lower_cholesky": _is_factor,
    "complex_symmetric": _is_symmetric,
    "hermitian_positive_definite": _is_hermitian,
    "integer": lambda value: value == value.round(),
    "lower_cholesky": constraints.lower_cholesky.check,
    "one_hot": constraints.one_hot.check,
    "nonnegative": constraints.nonnegative.check,
    "nonnegative_integer": constraints.nonnegative_integer.check,
    "positive": constraints.positive.check,
    "positive_definite": constraints.positive_definite.check,
    "real": torch.isfinite,
    "extended_real": constraints.real.check,
    "simplex": constraints.simplex.check,
    "simplex_open": lambda value: (
        constraints.simplex.check(value) & (value > 0).all(-1)
    ),
    "unit_interval": constraints.unit_interval.check,
    "unit_interval_half_open": constraints.half_open_interval(0.0, 1.0).check,
    "unit_interval_open": lambda value: (value > 0) & (value < 1),
    "unit_interval_open_left": lambda value: (value > 0) & (value <= 1),
}
"""What each constraint on numbers asks of a value, entry by entry or event by
event."""

UNASKED = frozenset({"bijection", "complex", "dependent", "numeric", "sampleable"})
"""The constraints that every value of the parameter's type satisfies, and the
one whose values depend on other parameters, which the family checks."""

RANKS = {
    "category_logits": 1,
    "complex_lower_cholesky": 2,
    "complex_symmetric": 2,
    "hermitian_positive_definite": 2,
    "corr_cholesky": 2,
    "lower_cholesky": 2,
    "one_hot": 1,
    "positive_definite": 2,
    "simplex": 1,
    "simplex_open": 1,
}
"""The axes of one event, for a constraint on more than single entries."""


def satisfies(constraint: str, value: torch.Tensor) -> bool:
    """Whether a value satisfies a parameter's constraint.

    Parameters
    ----------
    constraint : str
        The constraint, as a family names it.
    value : torch.Tensor
        The value, with any axes before the event's.

    Returns
    -------
    bool
        Whether every event does. A sum that rounding alone could leave is
        on the simplex.

    Raises
    ------
    ValueError
        If the constraint is one this module does not know, so that a new
        one is never taken as satisfied.
    """
    if constraint in UNASKED:
        return True
    if constraint not in PREDICATES:
        raise ValueError(f"the constraint {constraint!r} has no predicate")
    if value.ndim < RANKS.get(constraint, 0):
        return False
    if constraint in RANKS and not (value.is_floating_point() or value.is_complex()):
        value = value.double()
    return bool(PREDICATES[constraint](value.detach()).all())


def numbers[T](value: T) -> torch.Tensor | None:
    """An argument as a tensor of numbers.

    Parameters
    ----------
    value : T
        The argument.

    Returns
    -------
    torch.Tensor or None
        The tensor, or ``None`` for a law, a bijection or another value that
        holds no numbers.
    """
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, float | complex):
        # At the precision it was given, whatever the process's default is.
        real = isinstance(value, float)
        return torch.tensor(value, dtype=torch.float64 if real else torch.complex128)
    if isinstance(value, bool | int):
        return torch.tensor(value)
    if isinstance(value, tuple) and value:
        items = [item for item in map(numbers, value) if item is not None]
        if len(items) == len(value) and len({item.shape for item in items}) == 1:
            return torch.stack(items)
    return None


def outside_domain(
    family: str, arguments: Mapping[str, HeldValue], laws: Laws
) -> tuple[str, str] | None:
    """The first argument of a distribution that its law does not admit.

    Parameters
    ----------
    family : str
        The distribution's family.
    arguments : Mapping[str, HeldValue]
        Its arguments by parameter.
    laws : Laws
        The constraints.

    Returns
    -------
    tuple[str, str] or None
        The parameter and the constraint it is outside of, or ``None`` where
        every argument is inside. An argument that is no number has no
        constraint to ask.

    Raises
    ------
    ValueError
        If a constraint is unknown.
    """
    for parameter, constraint in laws.get(family, {}).items():
        value = numbers(arguments.get(parameter))
        if value is not None and not satisfies(constraint, value):
            return parameter, constraint
    return None


def family_laws(
    families: Mapping[str, DistributionFamily],
) -> dict[str, dict[str, str]]:
    """The constraints that families state, and where their values are.

    Parameters
    ----------
    families : Mapping[str, DistributionFamily]
        The families by name.

    Returns
    -------
    dict[str, dict[str, str]]
        The constraint on each parameter, by family and parameter, and that
        on a value of the family under `SUPPORT`.
    """
    return {
        name: {
            **{item.name: item.constraint for item in family.parameters},
            SUPPORT: family.support,
        }
        for name, family in families.items()
    }


def main(arguments: Sequence[str]) -> int:
    """Write the installed release's constraints.

    Parameters
    ----------
    arguments : Sequence[str]
        The path of the file to write.

    Returns
    -------
    int
        Zero.
    """
    Path(arguments[0]).write_text(json.dumps(family_laws(FAMILIES)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
