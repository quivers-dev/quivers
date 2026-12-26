"""Integer indices, data compared by equality, beside natural numbers."""

from __future__ import annotations

import didactic.api as dx
import pytest

from quivers.dsl.qiec_lowering import _DidacticGadtProjection
from quivers.packages.interface import index_constructor_shape
from quivers.qiec.content_hash import alpha_hash
from quivers.qiec.execution import _parse_static
from quivers.qiec.index_maps import IndexMap, IndexMapClause
from quivers.qiec.kinds import INT_SORT, NAT, TEXT, IndexBinder, UserIndexSort
from quivers.qiec.module import QiecModule
from quivers.qiec.rules import _static, evaluate_index, match_index
from quivers.qiec.serialization import dumps, loads
from quivers.qiec.types import (
    INT,
    STRING,
    IndexConstructor,
    IndexLiteral,
    IndexSum,
    IndexVariable,
    scalar_sort_type,
)
from quivers.transpile.qiec_ir import (
    IRQiecIntSort,
    IRQiecUserIndexSort,
    _convert,
)

STORE = UserIndexSort(
    name="Store",
    constructors=("nil", "hold"),
    arities=(0, 3),
    nat_fields=((1, 0),),
    int_fields=((1, 1),),
)


def test_an_integer_literal_may_be_negative_and_a_natural_number_may_not() -> None:
    assert IndexLiteral(value=-3, sort=INT_SORT).value == -3
    with pytest.raises(dx.ValidationError, match="nonnegative"):
        IndexLiteral(value=-3, sort=NAT)


@pytest.mark.parametrize("value", [True, "3"])
def test_an_integer_literal_is_an_integer(value: bool | str) -> None:
    with pytest.raises(dx.ValidationError, match="Int literals must be integers"):
        IndexLiteral(value=value, sort=INT_SORT)


def test_an_integer_index_has_no_offset() -> None:
    with pytest.raises(dx.ValidationError):
        IndexSum(base=IndexVariable(name="n", sort=INT_SORT), offset=1)


def test_scalar_sorts_hold_values_of_the_scalar_types() -> None:
    assert scalar_sort_type(NAT) == INT
    assert scalar_sort_type(INT_SORT) == INT
    assert scalar_sort_type(TEXT) == STRING
    assert scalar_sort_type(STORE) is None


def test_a_constructor_field_is_of_the_integer_sort() -> None:
    assert STORE.argument_sorts("hold", 3) == (NAT, INT_SORT, STORE)
    tree = _static(("hold", 2, -7, "nil"), STORE)
    assert isinstance(tree, IndexConstructor)
    assert evaluate_index(tree, {}) == ("hold", 2, -7, "nil")
    with pytest.raises(dx.ValidationError, match="nonnegative"):
        _static(("hold", -2, 7, "nil"), STORE)
    with pytest.raises(dx.ValidationError, match="wrong sort"):
        tree.with_(
            arguments=(
                tree.arguments[0],
                IndexLiteral(value=7, sort=NAT),
                tree.arguments[2],
            )
        )


def test_an_integer_variable_matches_by_equality() -> None:
    n = IndexVariable(name="n", sort=INT_SORT)
    pattern = IndexConstructor(
        name="hold",
        arguments=(
            IndexLiteral(value=0, sort=NAT),
            n,
            IndexVariable(name="rest", sort=STORE),
        ),
        sort=STORE,
    )
    held = ("hold", 0, -1, "nil")
    assert match_index(pattern, held, bound := {}, premise=True)
    assert bound == {"n": -1, "rest": "nil"}
    assert not match_index(pattern, held, {"n": 1}, premise=True)


@pytest.mark.parametrize("field", ["nat_fields", "text_fields"])
def test_a_field_is_of_one_scalar_sort(field: str) -> None:
    with pytest.raises(dx.ValidationError, match="two of the sorts"):
        UserIndexSort(
            name="Store",
            constructors=("hold",),
            arities=(1,),
            int_fields=((0, 0),),
            **{field: ((0, 0),)},
        )


@pytest.mark.parametrize("layout", [((0, 0),), ((1, 3),), ((1, 2), (1, 1))])
def test_integer_fields_lie_in_order_within_a_constructor(
    layout: tuple[tuple[int, int], ...],
) -> None:
    with pytest.raises(dx.ValidationError, match="Int field"):
        STORE.with_(nat_fields=(), int_fields=layout)


def test_the_layout_survives_serialization_hashing_and_the_transpiler() -> None:
    tree = _static(("hold", 2, -7, "nil"), STORE)
    assert loads(dumps(STORE)) == STORE
    assert loads(dumps(tree)) == tree
    plain = STORE.with_(int_fields=())
    assert "int_fields" not in dumps(plain)
    natural = STORE.with_(int_fields=(), nat_fields=((1, 0), (1, 1)))
    layouts = (STORE, plain, natural)
    assert len({alpha_hash(sort) for sort in layouts}) == 3
    shapes = {index_constructor_shape(sort, "sort", "hold") for sort in layouts}
    assert len(shapes) == 3
    converted = _convert(STORE)
    assert isinstance(converted, IRQiecUserIndexSort)
    assert converted.int_fields == STORE.int_fields
    assert isinstance(_convert(INT_SORT), IRQiecIntSort)


def test_a_closed_integer_index_is_read_from_text() -> None:
    module = QiecModule(module="Store", source_protocol="test", index_sorts=(STORE,))
    binder = IndexBinder(name="store", sort=STORE)
    assert _parse_static(module, binder, "hold(2, -7, nil)") == _static(
        ("hold", 2, -7, "nil"), STORE
    )
    with pytest.raises(ValueError, match="cannot parse"):
        _parse_static(module, binder, "hold(-2, 7, nil)")


def test_a_map_carries_scalar_fields_unchanged() -> None:
    target = STORE.with_(name="Other")
    parameters = (
        IndexVariable(name="i", sort=NAT),
        IndexVariable(name="n", sort=INT_SORT),
        IndexVariable(name="x", sort=target),
    )
    mapping = IndexMap(
        source=STORE,
        target=target,
        clauses=(
            IndexMapClause(
                constructor="nil",
                parameters=(),
                body=IndexLiteral(value="nil", sort=target),
            ),
            IndexMapClause(
                constructor="hold",
                parameters=("i", "n", "x"),
                body=IndexConstructor(name="hold", arguments=parameters, sort=target),
            ),
        ),
    )
    held = ("hold", 1, -2, ("hold", 0, 3, "nil"))
    assert mapping.image(_static(held, STORE)) == _static(held, target)


def test_the_projected_language_separates_integers_from_naturals() -> None:
    projection = _DidacticGadtProjection("Store", (STORE,), (), ())
    natural = projection._sort_for(NAT)().name
    integer = projection._sort_for(INT_SORT)().name
    store = projection._sort_for(STORE)().name
    hold = projection._index_constructors[(STORE, "hold")]
    assert natural != integer
    assert tuple(field.sort.name for field in hold.inputs) == (natural, integer, store)
    projection._static_term(_static(("hold", 1, -2, "nil"), STORE), {})
    projection.compile()
