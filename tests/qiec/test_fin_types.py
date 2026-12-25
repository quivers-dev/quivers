"""``Fin n`` and positional sums as finite types: sizes, orders, dimensions."""

from __future__ import annotations

import pytest

from quivers.qiec import (
    BOOL,
    Evaluator,
    FromOrdinal,
    Gather,
    KernelError,
    KernelRegistry,
    LiteralValue,
    Ordinal,
    Return,
    dumps,
    infer_value,
    loads,
    INT,
    REAL,
    AbstractAxisExtent,
    AxisExtent,
    FiniteAxisError,
    IndexLiteral,
    IndexVariable,
    RecordType,
    RowField,
    TypeRow,
    alpha_hash,
    axis_cardinality,
    axis_elements,
    axis_extent,
    check_axis_extent,
    element_ordinal,
    erase_axes,
    product_type,
    render_static,
)
from quivers.qiec.axes import axis_dimension, axis_size
from quivers.qiec.canonical import tensor_type
from quivers.qiec.kinds import NAT
from quivers.qiec.substitution import StaticSubstitution, substitute_type
from quivers.qiec.evaluator import EvaluationError
from quivers.qiec.terms import Local, Var
from quivers.qiec.types import (
    add_indices,
    fin_type,
    guaranteed_size,
    multiply_indices,
    sum_type,
)


class _NoDeclarations:
    """Declarations with no families: enough for builtin and structural types."""

    families: dict = {}
    constructors: dict = {}


TABLES = _NoDeclarations()
N = IndexVariable(name="n", sort=NAT)


def _literal(value: int) -> IndexLiteral:
    return IndexLiteral(value=value, sort=NAT)


def test_the_elements_of_fin_are_its_positions_in_order() -> None:
    labels = [element.label for element in axis_elements(fin_type(_literal(3)), TABLES)]
    assert labels == ["0", "1", "2"]
    assert axis_cardinality(fin_type(_literal(0)), TABLES) == 0


def test_a_product_with_a_fin_factor_varies_its_first_factor_slowest() -> None:
    pair = product_type(fin_type(_literal(3)), BOOL)
    elements = axis_elements(pair, TABLES)
    assert [element.label for element in elements] == [
        "(0, false)",
        "(0, true)",
        "(1, false)",
        "(1, true)",
        "(2, false)",
        "(2, true)",
    ]
    assert [
        element_ordinal(pair, element.tree, TABLES) for element in elements
    ] == list(range(6))


def test_a_sum_lays_its_summands_out_in_written_order() -> None:
    joined = sum_type(fin_type(_literal(2)), BOOL)
    elements = axis_elements(joined, TABLES)
    assert [element.label for element in elements] == [
        "inj[0](0)",
        "inj[0](1)",
        "inj[1](false)",
        "inj[1](true)",
    ]
    assert [element_ordinal(joined, element.tree, TABLES) for element in elements] == [
        0,
        1,
        2,
        3,
    ]
    flipped = sum_type(BOOL, fin_type(_literal(2)))
    assert [element.label for element in axis_elements(flipped, TABLES)][0] == (
        "inj[0](false)"
    )
    assert render_static(joined) == "(Fin 2 + Bool)"


def test_a_record_with_a_fin_field_counts_its_positions() -> None:
    record = RecordType(
        row=TypeRow(
            fields=(
                RowField(label="a", type=fin_type(_literal(2))),
                RowField(label="b", type=BOOL),
            )
        )
    )
    assert axis_cardinality(record, TABLES) == 4
    assert axis_size(record, TABLES) == _literal(4)


def test_a_symbolic_extent_gives_a_size_polynomial() -> None:
    pair = product_type(fin_type(N), BOOL)
    assert axis_size(pair, TABLES) == multiply_indices(_literal(2), N)
    with pytest.raises(FiniteAxisError, match="is not a number"):
        axis_cardinality(pair, TABLES)
    dimension = axis_extent(pair, TABLES)
    assert isinstance(dimension, AbstractAxisExtent)
    assert dimension.size == multiply_indices(_literal(2), N)
    check_axis_extent(dimension, TABLES)


def test_instantiating_a_symbolic_extent_gives_the_closed_axis_and_its_hash() -> None:
    generic = tensor_type(REAL, (axis_extent(product_type(fin_type(N), BOOL), TABLES),))
    instance = substitute_type(
        generic, StaticSubstitution(indices=(("n", _literal(3)),))
    )
    closed = tensor_type(
        REAL, (axis_extent(product_type(fin_type(_literal(3)), BOOL), TABLES),)
    )
    assert instance == closed
    assert alpha_hash(instance) == alpha_hash(closed)
    (dimension,) = closed.arguments[1].dimensions  # type: ignore[union-attr]
    assert isinstance(dimension, AxisExtent) and dimension.value == 6


def test_the_axis_over_fin_is_the_positional_axis() -> None:
    assert axis_dimension(fin_type(_literal(3)), TABLES) == _literal(3)
    assert axis_dimension(fin_type(N), TABLES) == N
    with pytest.raises(TypeError, match="positional axis"):
        axis_extent(fin_type(_literal(3)), TABLES)


def test_a_positional_tensor_type_is_the_one_it_was() -> None:
    positional = tensor_type(REAL, (_literal(3), _literal(2)))
    assert alpha_hash(positional) == alpha_hash(
        tensor_type(REAL, (_literal(3), _literal(2)))
    )
    assert render_static(positional) == "Real[Fin 3, Fin 2]"


def test_the_first_order_boundary_reads_fin_as_int() -> None:
    pair = product_type(fin_type(_literal(3)), BOOL)
    tensor = tensor_type(fin_type(_literal(4)), (axis_extent(pair, TABLES),))
    assert erase_axes(tensor) == tensor_type(INT, (_literal(6),))
    symbolic = tensor_type(
        REAL, (axis_extent(product_type(fin_type(N), BOOL), TABLES),)
    )
    assert erase_axes(symbolic) == tensor_type(
        REAL, (multiply_indices(_literal(2), N),)
    )


def test_a_literal_is_an_element_of_fin_only_below_its_least_extent() -> None:
    assert infer_value(
        LiteralValue(value=2, type=fin_type(_literal(3))), KernelRegistry()
    )
    with pytest.raises(KernelError, match="not an element of Fin 3"):
        infer_value(LiteralValue(value=3, type=fin_type(_literal(3))), KernelRegistry())
    with pytest.raises(KernelError, match="non-integer"):
        infer_value(
            LiteralValue(value=True, type=fin_type(_literal(3))), KernelRegistry()
        )
    assert guaranteed_size(add_indices(N, _literal(1))) == 1
    assert guaranteed_size(N) == 0
    assert (
        guaranteed_size(multiply_indices(_literal(2), add_indices(N, _literal(2)))) == 4
    )


def test_a_position_projected_onto_fin_and_back_is_typed_and_serialized() -> None:
    three = fin_type(_literal(3))
    element = FromOrdinal(value=LiteralValue(value=2, type=INT), result_type=three)
    position = Ordinal(value=element, axis=three, result_type=INT)
    assert infer_value(element, KernelRegistry()) == three
    assert infer_value(position, KernelRegistry()) == INT
    assert loads(dumps(Return(value=position))) == Return(value=position)


def test_an_element_of_every_finite_type_has_an_ordinal() -> None:
    truth = Ordinal(
        value=LiteralValue(value=True, type=BOOL), axis=BOOL, result_type=INT
    )
    assert infer_value(truth, KernelRegistry()) == INT
    assert int(Evaluator().evaluate_checked(Return(value=truth), KernelRegistry())) == 1  # type: ignore[arg-type]
    falsity = FromOrdinal(value=LiteralValue(value=0, type=INT), result_type=BOOL)
    assert infer_value(falsity, KernelRegistry()) == BOOL
    assert not Evaluator().evaluate_checked(Return(value=falsity), KernelRegistry())


def test_the_first_order_boundary_selects_a_projected_position_from_the_positions() -> (
    None
):
    three = fin_type(_literal(3))
    element = FromOrdinal(value=LiteralValue(value=2, type=INT), result_type=three)
    erased = erase_axes(Ordinal(value=element, axis=three, result_type=INT))
    assert erased == LiteralValue(value=2, type=INT)
    place = Local(name="k", type=INT)
    projected = FromOrdinal(value=Var(local=place), result_type=three)
    gathered = erase_axes(Ordinal(value=projected, axis=three, result_type=INT))
    assert isinstance(gathered, Gather)
    assert gathered.result_type == INT
    assert int(Evaluator().evaluate(Return(value=erased))) == 2  # type: ignore[arg-type]
    outside = erase_axes(
        FromOrdinal(value=LiteralValue(value=3, type=INT), result_type=three)
    )
    with pytest.raises(EvaluationError, match="outside"):
        Evaluator().evaluate(Return(value=outside))
