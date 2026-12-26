"""A binder that meets an axis over a type is solved jointly with the others."""

from __future__ import annotations

import pytest

from quivers.qiec.family_shapes import FamilyShapeSignature, match_family_shapes
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.types import (
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    add_indices,
    multiply_indices,
)
from tests.qiec.test_reindex_axis_laws import PAIRS


def _size(value: int) -> IndexLiteral:
    return IndexLiteral(value=value, sort=NAT)


@pytest.mark.parametrize(
    "axis", [PAIRS, _size(int(PAIRS.value))], ids=["typed", "plain"]
)
def test_an_axis_enters_the_joint_solve_and_keeps_its_type(axis: IndexTerm) -> None:
    """``m + k = 5`` and ``n * m + k = 2n + 3`` fix ``m`` and ``k`` only once
    ``n`` is known, and neither equation fixes either alone.
    """
    n, m, k = (IndexVariable(name=name, sort=NAT) for name in "nmk")
    signature = FamilyShapeSignature(
        telescope=tuple(IndexBinder(name=name, sort=NAT) for name in "nmk"),
        parameter_shapes=(
            ("a", (n,)),
            ("b", (add_indices(m, k),)),
            ("c", (add_indices(multiply_indices(n, m), k),)),
        ),
        event_shape=(n, m, k),
    )
    count = int(PAIRS.value)
    shapes = {"a": (axis,), "b": (_size(5),), "c": (_size(2 * count + 3),)}
    assert match_family_shapes(signature, shapes) == (axis, _size(2), _size(3))
