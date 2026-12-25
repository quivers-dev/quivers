"""The torch constraint of each builtin family's declared support.

A family's support is stated once, on its record in
[`FAMILIES`][quivers.qiec.families.FAMILIES]. The native registry, the inline
builders, the checked runtime and the transpiler all read it here.
"""

from __future__ import annotations

from collections.abc import Mapping

from torch.distributions import constraints

from quivers.continuous._complex import complex_vector, hermitian_positive_definite
from quivers.qiec.families import FAMILIES

_CONSTRAINTS: Mapping[str, constraints.Constraint] = {
    "real": constraints.real,
    "positive": constraints.positive,
    "nonnegative": constraints.nonnegative,
    "unit_interval": constraints.unit_interval,
    "boolean": constraints.boolean,
    "nonnegative_integer": constraints.nonnegative_integer,
    "one_hot": constraints.one_hot,
    "simplex": constraints.simplex,
    "corr_cholesky": constraints.corr_cholesky,
    "positive_definite": constraints.positive_definite,
    "complex": complex_vector,
    "hermitian_positive_definite": hermitian_positive_definite,
}
"""The torch constraint of each support a builtin family declares."""


def stated_support(family: str) -> constraints.Constraint:
    """The support a builtin family declares, at any value of its parameters.

    Parameters
    ----------
    family : str
        The family's source name, a key of `FAMILIES`.

    Returns
    -------
    torch.distributions.constraints.Constraint
        The family's support when no parameter moves it, and otherwise its
        enclosing support, over the axes of one sample.

    Raises
    ------
    KeyError
        If no builtin family has the name.
    ValueError
        If the family's support is its base law's or a part of it.
    """
    record = FAMILIES[family]
    symbol = (
        record.enclosing_support if record.support == "dependent" else record.support
    )
    if symbol is None:
        raise ValueError(
            f"the support of {family} is decided by the law it is built on"
        )
    entry = _CONSTRAINTS[symbol]
    axes = record.event_rank - entry.event_dim
    return constraints.independent(entry, axes) if axes > 0 else entry


__all__ = ["stated_support"]
