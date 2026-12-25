"""A literal is an element of ``Fin e`` exactly when it lies below every value of ``e``.

The extent may be a size polynomial in static variables, so a literal is
admitted only below the least value the extent takes, the constant term of
its normal form: ``0`` is an element of ``Fin nat_add(n, 1)`` and ``1`` is
not, since ``n`` may be zero. Negative literals are elements of no ``Fin``.

Literals at ``Fin e`` have no surface spelling yet (a value of ``Fin n`` is
written only through ``from_int``, which another change adds), so these
tests check kernel literals; each should gain a QVR twin, such as
``0 : Fin nat_add(d, 1)`` accepted and ``1 : Fin nat_add(d, 1)`` refused,
once that surface lands.
"""

from __future__ import annotations

import pytest

from quivers.qiec import (
    IndexLiteral,
    IndexVariable,
    KernelError,
    KernelRegistry,
    LiteralValue,
    infer_value,
)
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexTerm, add_indices, fin_type, multiply_indices

N = IndexVariable(name="n", sort=NAT)


def _literal(value: int) -> IndexLiteral:
    """The ``Nat`` literal of a number.

    Parameters
    ----------
    value : int
        The number.

    Returns
    -------
    IndexLiteral
        The literal.
    """
    return IndexLiteral(value=value, sort=NAT)


def _refusal(value: int, extent: IndexTerm) -> str:
    """The message refusing a literal at ``Fin extent``.

    Parameters
    ----------
    value : int
        The literal.
    extent : IndexTerm
        The extent.

    Returns
    -------
    str
        The kernel's refusal, raised with code ``qiec-value``.

    Raises
    ------
    AssertionError
        If the literal is admitted, or refused with another code.
    """
    with pytest.raises(KernelError) as refused:
        infer_value(LiteralValue(value=value, type=fin_type(extent)), KernelRegistry())
    assert refused.value.code == "qiec-value"
    return str(refused.value)


@pytest.mark.parametrize("value", [-1, -3])
def test_a_negative_literal_is_an_element_of_no_fin(value: int) -> None:
    assert _refusal(value, _literal(3)) == (
        f"{value} is not an element of Fin 3 under every value of its static "
        "variables; an element of Fin n is below n"
    )


@pytest.mark.parametrize(
    ("extent", "least", "rendered"),
    [
        (add_indices(N, _literal(1)), 1, "Fin nat_add(n, 1)"),
        (
            multiply_indices(_literal(2), add_indices(N, _literal(2))),
            4,
            "Fin nat_add(nat_add(n, n), 4)",
        ),
        (N, 0, "Fin n"),
    ],
    ids=["successor", "product", "variable"],
)
def test_a_symbolic_extent_admits_only_literals_below_its_least_value(
    extent: IndexTerm, least: int, rendered: str
) -> None:
    fin = fin_type(extent)
    for value in range(least):
        assert infer_value(LiteralValue(value=value, type=fin), KernelRegistry()) == fin
    assert _refusal(least, extent) == (
        f"{least} is not an element of {rendered} under every value of its static "
        "variables; an element of Fin n is below n"
    )
