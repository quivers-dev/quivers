"""The reference machine on elements of ``Fin n``: positions and their check."""

from __future__ import annotations

import pytest

from quivers.qiec import INT, Evaluator, FromOrdinal, LiteralValue, Ordinal, Return
from quivers.qiec.evaluator import EvaluationError
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexLiteral, fin_type

THREE = fin_type(IndexLiteral(value=3, sort=NAT))


def test_an_element_of_fin_is_its_position() -> None:
    element = FromOrdinal(value=LiteralValue(value=2, type=INT), result_type=THREE)
    position = Ordinal(value=element, axis=THREE, result_type=INT)
    assert int(Evaluator().evaluate(Return(value=position))) == 2  # type: ignore[arg-type]


@pytest.mark.parametrize("outside", [3, -1])
def test_a_position_outside_fin_fails_the_evaluation(outside: int) -> None:
    projected = FromOrdinal(
        value=LiteralValue(value=outside, type=INT), result_type=THREE
    )
    with pytest.raises(EvaluationError, match="outside Fin 3"):
        Evaluator().evaluate(Return(value=projected))
