"""A named extent must be its axis's size, and ``Fin e`` names no axis.

The kernel checks every named dimension of a type it is given: a closed
extent must be its axis's number of elements, and an abstract extent must
carry exactly the axis's size polynomial, which is never a number (a type
whose size is a number has a closed extent). The axis over ``Fin e`` is
the positional extent ``e`` itself, so an extent naming ``Fin e`` is
refused. The surface never forms these wrong extents; they reach the
kernel only from a stored or hand-built module, which is what the
registry's type check guards.
"""

from __future__ import annotations

import pytest

from quivers.qiec import (
    BOOL,
    REAL,
    AbstractAxisExtent,
    AxisExtent,
    IndexLiteral,
    IndexVariable,
    KernelError,
    KernelRegistry,
    RecordType,
    RowField,
    TypeRow,
    product_type,
)
from quivers.qiec.axes import named_extent
from quivers.qiec.canonical import tensor_type
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexTerm, fin_type, multiply_indices

N = IndexVariable(name="n", sort=NAT)
WORLD = RecordType(
    row=TypeRow(
        fields=(
            RowField(label="knows", type=BOOL),
            RowField(label="linguist", type=BOOL),
        )
    )
)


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


def _refusal(dimension: IndexTerm) -> str:
    """The registry's refusal of a tensor type over one dimension.

    Parameters
    ----------
    dimension : IndexTerm
        The dimension.

    Returns
    -------
    str
        The refusal's message.

    Raises
    ------
    AssertionError
        If the type is accepted.
    """
    with pytest.raises(KernelError) as refused:
        KernelRegistry().validate_type(tensor_type(REAL, (dimension,)))
    return str(refused.value)


def test_the_right_extents_are_accepted() -> None:
    registry = KernelRegistry()
    registry.validate_type(
        tensor_type(REAL, (AxisExtent(value=4, sort=NAT, axis=WORLD),))
    )
    pair = product_type(fin_type(N), BOOL)
    registry.validate_type(
        tensor_type(
            REAL,
            (AbstractAxisExtent(axis=pair, size=multiply_indices(_literal(2), N)),),
        )
    )


def test_an_abstract_extent_claiming_another_polynomial_is_refused() -> None:
    pair = product_type(fin_type(N), BOOL)
    claimed = AbstractAxisExtent(axis=pair, size=multiply_indices(_literal(3), N))
    assert _refusal(claimed) == (
        "axis (Fin n * Bool) has size nat_add(n, n), not the claimed size "
        "nat_add(nat_add(n, n), n)"
    )


def test_an_abstract_extent_over_a_closed_type_is_refused_even_at_its_size() -> None:
    claimed = AbstractAxisExtent(axis=WORLD, size=_literal(4))
    assert _refusal(claimed) == (
        "axis {knows : Bool, linguist : Bool} has size 4, not the claimed size 4"
    )


@pytest.mark.parametrize(
    "dimension",
    [
        AxisExtent(value=3, sort=NAT, axis=fin_type(_literal(3))),
        AbstractAxisExtent(axis=fin_type(N), size=N),
    ],
    ids=["closed", "symbolic"],
)
def test_an_extent_naming_fin_is_refused(dimension: IndexTerm) -> None:
    extent = "3" if isinstance(dimension, AxisExtent) else "n"
    assert _refusal(dimension) == (
        f"axis Fin {extent} is positional: its dimension is its extent, not a named extent"
    )


@pytest.mark.parametrize("extent", [_literal(3), N], ids=["closed", "symbolic"])
def test_fin_names_no_axis_at_any_size(extent: IndexTerm) -> None:
    with pytest.raises(TypeError) as refused:
        named_extent(fin_type(extent), extent)
    assert str(refused.value) == (
        f"Fin {'3' if extent == _literal(3) else 'n'} is a positional axis; its "
        "dimension is its extent"
    )
