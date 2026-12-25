"""``reindex_axis[U](x)`` on the exact machine.

Moving an axis to a type of the same size keeps every entry in order, so
the exact machine, which holds each entry as a rational, returns the
entries it was given at the result axis, as the reference machine does.
The conversions run between a flat sum and a nested one, from a join of
positional axes to the positional axis its size sum counts, and from a
positional axis to a named sum.
"""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from quivers.core.exact import RationalTensor, rational
from quivers.dsl import Compiler, parse
from quivers.qiec import run_named
from quivers.qiec.numbers import NumberDomain

REINDEX = """\
object Sigma : {a, b}
object Tau : {c}

define flattened(v : Real[(Sigma + Tau) + Bool]) : Real[Sigma + Tau + Bool] !{} =
    return reindex_axis[Sigma + Tau + Bool](v)

define nesting(v : Real[Sigma + Tau + Bool]) : Real[(Sigma + Tau) + Bool] !{} =
    return reindex_axis[(Sigma + Tau) + Bool](v)

define named(v : Real[Fin 3]) : Real[Sigma + Tau] !{} =
    return reindex_axis[Sigma + Tau](v)

define released(a : Real[Fin 2], b : Real[Fin 3]) : Real[Fin 5] !{} =
    return reindex_axis[Fin 5](concat(a, b))
"""

ENTRIES = {
    "flattened": ([[1, 2, 3, 4, 5]], [1, 2, 3, 4, 5]),
    "nesting": ([[1, 2, 3, 4, 5]], [1, 2, 3, 4, 5]),
    "named": ([[7, -2, 5]], [7, -2, 5]),
    "released": ([[1, 2], [3, 4, 5]], [1, 2, 3, 4, 5]),
}


def _entries(value: RationalTensor | torch.Tensor) -> list[Fraction]:
    """The entries of a run's value, flattened in axis order, as rationals.

    Parameters
    ----------
    value : RationalTensor | torch.Tensor
        The rational or floating tensor the run returned.

    Returns
    -------
    list[Fraction]
        Its entries in order, read exactly.
    """
    if isinstance(value, RationalTensor):
        return [Fraction(entry) for entry in value.entries.flatten().tolist()]
    return [Fraction(entry) for entry in value.flatten().tolist()]


@pytest.mark.parametrize("entry", sorted(ENTRIES))
def test_the_exact_machine_keeps_every_entry_in_order(entry: str) -> None:
    module = Compiler(parse(REINDEX)).qiec_module
    arguments, expected = ENTRIES[entry]
    exact = run_named(
        module,
        entry,
        tuple(rational(argument) for argument in arguments),
        numbers=NumberDomain.exact(),
    ).value
    assert isinstance(exact, RationalTensor)
    floating = run_named(
        module,
        entry,
        tuple(torch.tensor([float(x) for x in argument]) for argument in arguments),
    ).value
    assert isinstance(floating, torch.Tensor)
    assert _entries(exact) == [Fraction(x) for x in expected]
    assert _entries(floating) == [Fraction(x) for x in expected]
