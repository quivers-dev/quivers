"""The ordinal of an element and the element at an ordinal, in the kernel.

``Ordinal(v, T)`` is the position of ``v : T`` in the order of ``T``: an
``Int``, or a tensor of ``Int`` shaped like a tensor of elements, taken
only of an element of ``T`` itself, for every finite type ``T``.
``FromOrdinal(k, T)`` is the element at position ``k``, an ``Int`` checked
at run time against ``|T|``, or an element of ``Fin |T|``, in range by its
type (or a tensor of either of the result's shape). The reference machine
runs both at every finite type whose elements are values; an abstract
family's positions exist only once a module realizes it, so it runs
neither there. The first-order boundary removes both at ``Fin e``, whose
elements are their positions, and keeps both at every other type, where a
compiled runtime refuses them by name. Substituting static arguments
reaches the types both terms carry.
"""

from __future__ import annotations


import pytest

from quivers.qiec import (
    BOOL,
    INT,
    REAL,
    UNIT,
    Evaluator,
    FromOrdinal,
    IndexLiteral,
    IndexVariable,
    KernelError,
    KernelRegistry,
    LiteralValue,
    Ordinal,
    Return,
    TensorValue,
    TypeApplication,
    erase_axes,
    infer_value,
)
from quivers.qiec.canonical import tensor_type
from quivers.qiec.checking import CheckContext
from quivers.qiec.declarations import FamilyDecl
from quivers.qiec.evaluator import EvaluationError
from quivers.qiec.identifiers import FamilyId
from quivers.qiec.kinds import NAT
from quivers.qiec.substitution import StaticSubstitution, substitute_value
from quivers.qiec.terms import Local, Var
from quivers.qiec.types import (
    RecordType,
    RowField,
    TypeExpr,
    TypeRow,
    fin_type,
    product_type,
)

THREE = fin_type(IndexLiteral(value=3, sort=NAT))
TWO = IndexLiteral(value=2, sort=NAT)
N = IndexVariable(name="n", sort=NAT)
WORDS_DECL = FamilyDecl(
    id=FamilyId.derive("tests", "main.F#S:Words"),
    name="main.F#S:Words",
    parameters=(),
    indices=(),
    constructors=(),
    closed=False,
)
WORDS = TypeApplication(constructor=WORDS_DECL.type_constructor)


def _words_registry() -> KernelRegistry:
    """A kernel registry declaring the abstract family ``Words``.

    Returns
    -------
    KernelRegistry
        The registry.
    """
    registry = KernelRegistry()
    registry.register_family(WORDS_DECL)
    return registry


def _bound(name: str, type_: TypeExpr) -> tuple[Var, CheckContext]:
    """A variable of a type and the context binding it.

    Parameters
    ----------
    name : str
        The variable's name.
    type_ : TypeExpr
        Its type.

    Returns
    -------
    tuple[Var, CheckContext]
        The variable and a context in which it is bound.
    """
    local = Local(name=name, type=type_)
    return Var(local=local), CheckContext().extend(local)


def _refused(value: Ordinal | FromOrdinal, context: CheckContext) -> KernelError:
    """The kernel's refusal of an ordinal term.

    Parameters
    ----------
    value : Ordinal | FromOrdinal
        The term.
    context : CheckContext
        The bindings in scope.

    Returns
    -------
    KernelError
        The refusal.

    Raises
    ------
    AssertionError
        If the term checks.
    """
    with pytest.raises(KernelError) as refused:
        infer_value(value, _words_registry(), context)
    return refused.value


def test_the_ordinal_of_a_value_of_another_type_is_refused() -> None:
    error = _refused(
        Ordinal(value=LiteralValue(value=2, type=INT), axis=THREE, result_type=INT),
        CheckContext(),
    )
    assert str(error) == "the ordinal of a Fin 3 is taken of a Int"
    assert error.expected == THREE and error.actual == INT


def test_the_ordinal_of_an_element_of_an_abstract_family_is_an_int() -> None:
    word, context = _bound("word", WORDS)
    position = Ordinal(value=word, axis=WORDS, result_type=INT)
    assert infer_value(position, _words_registry(), context) == INT


def test_the_ordinal_of_a_tensor_of_elements_is_a_tensor_of_ints() -> None:
    elements, context = _bound("elements", tensor_type(THREE, (TWO,)))
    position = Ordinal(value=elements, axis=THREE, result_type=tensor_type(INT, (TWO,)))
    assert infer_value(position, _words_registry(), context) == tensor_type(INT, (TWO,))


def test_an_ordinal_states_the_shape_of_its_positions() -> None:
    elements, context = _bound("elements", tensor_type(THREE, (TWO,)))
    error = _refused(Ordinal(value=elements, axis=THREE, result_type=INT), context)
    assert str(error) == (
        "the ordinal of a Fin 3 states the type Int, and its positions are a Int[Fin 2]"
    )


def test_the_ordinal_of_an_element_of_a_type_that_is_not_finite_is_refused() -> None:
    real, context = _bound("real", REAL)
    error = _refused(Ordinal(value=real, axis=REAL, result_type=INT), context)
    assert str(error).startswith(
        "the ordinal takes an element of a finite type, and Real is not one"
    )
    assert error.code == "qiec-kind"


def test_a_position_that_is_not_an_int_is_refused() -> None:
    error = _refused(
        FromOrdinal(value=LiteralValue(value=1.5, type=REAL), result_type=THREE),
        CheckContext(),
    )
    assert str(error) == (
        "the position projected onto Fin 3 is a Real, not a Int or the element "
        "of Fin 3 of that shape"
    )
    assert error.expected == INT and error.actual == REAL


def test_a_tensor_of_positions_projects_onto_a_tensor_of_elements() -> None:
    positions, context = _bound("positions", tensor_type(INT, (TWO,)))
    result = tensor_type(THREE, (TWO,))
    projected = FromOrdinal(value=positions, result_type=result)
    assert infer_value(projected, _words_registry(), context) == result


def test_one_position_does_not_project_onto_a_tensor_of_elements() -> None:
    error = _refused(
        FromOrdinal(
            value=LiteralValue(value=1, type=INT),
            result_type=tensor_type(THREE, (TWO,)),
        ),
        CheckContext(),
    )
    assert str(error) == (
        "the position projected onto Fin 3 is a Int, not a Int[Fin 2] or the "
        "element of Fin 3 of that shape"
    )


def test_a_position_of_another_size_is_an_int_checked_at_run_time() -> None:
    position, context = _bound("position", fin_type(IndexLiteral(value=4, sort=NAT)))
    error = _refused(FromOrdinal(value=position, result_type=THREE), context)
    assert str(error) == (
        "the position projected onto Fin 3 is a Fin 4, not a Int or the element "
        "of Fin 3 of that shape"
    )


def test_a_position_of_the_size_of_a_type_projects_onto_it() -> None:
    position, context = _bound("position", fin_type(IndexLiteral(value=4, sort=NAT)))
    pairs = product_type(BOOL, BOOL)
    assert (
        infer_value(
            FromOrdinal(value=position, result_type=pairs), _words_registry(), context
        )
        == pairs
    )


def test_a_node_erased_without_its_declarations_keeps_a_named_types_ordinal() -> None:
    word, _ = _bound("word", WORDS)
    position = Ordinal(value=word, axis=WORDS, result_type=INT)
    assert erase_axes(position) == position
    projected = FromOrdinal(value=LiteralValue(value=1, type=INT), result_type=BOOL)
    assert erase_axes(projected) == LiteralValue(value=True, type=BOOL)
    outside = FromOrdinal(value=LiteralValue(value=2, type=INT), result_type=BOOL)
    with pytest.raises(EvaluationError, match="outside"):
        Evaluator().evaluate(Return(value=erase_axes(outside)))


def test_the_reference_machine_does_not_run_the_ordinal_of_an_abstract_family() -> None:
    position = Ordinal(
        value=LiteralValue(value=0, type=INT), axis=WORDS, result_type=INT
    )
    with pytest.raises(EvaluationError) as refused:
        Evaluator().evaluate_validated(Return(value=position), _words_registry())
    assert str(refused.value) == (
        "the position of an element of main.F#S:Words is fixed only where its "
        "type is realized"
    )


def test_a_named_type_is_ordered_by_the_declarations_of_a_running_program() -> None:
    position = Ordinal(
        value=LiteralValue(value=True, type=BOOL), axis=BOOL, result_type=INT
    )
    with pytest.raises(EvaluationError) as refused:
        Evaluator().evaluate(Return(value=position))
    assert str(refused.value) == (
        "the positions of Bool are read from the declarations of a running program"
    )


PAIRS = product_type(BOOL, THREE)
SETTING = RecordType(
    row=TypeRow(
        fields=(RowField(label="on", type=BOOL), RowField(label="unit", type=UNIT))
    )
)


@pytest.mark.parametrize(
    ("type_", "count"),
    [(BOOL, 2), (UNIT, 1), (PAIRS, 6), (SETTING, 2)],
    ids=["bool", "unit", "product", "record"],
)
def test_every_position_of_a_finite_type_projects_and_returns(
    type_: TypeExpr, count: int
) -> None:
    for position in range(count):
        element = FromOrdinal(
            value=LiteralValue(value=position, type=INT), result_type=type_
        )
        back = Ordinal(value=element, axis=type_, result_type=INT)
        result = Evaluator().evaluate_checked(Return(value=back), KernelRegistry())
        assert int(result) == position  # type: ignore[arg-type]


def test_a_projection_decodes_a_position_by_mixed_radix() -> None:
    element = FromOrdinal(value=LiteralValue(value=4, type=INT), result_type=PAIRS)
    held = Evaluator().evaluate_checked(Return(value=element), KernelRegistry())
    assert isinstance(held, tuple)
    assert [bool(held[0]), int(held[1])] == [True, 1]  # type: ignore[arg-type]


def test_a_tensor_of_positions_projects_entrywise() -> None:
    positions = TensorValue(
        items=(LiteralValue(value=1, type=INT), LiteralValue(value=0, type=INT)),
        result_type=tensor_type(INT, (TWO,)),
    )
    elements = FromOrdinal(value=positions, result_type=tensor_type(BOOL, (TWO,)))
    back = Ordinal(value=elements, axis=BOOL, result_type=tensor_type(INT, (TWO,)))
    result = Evaluator().evaluate_checked(Return(value=back), KernelRegistry())
    assert [int(item) for item in result] == [1, 0]  # type: ignore[union-attr]


def test_a_position_outside_a_named_type_fails_the_evaluation() -> None:
    element = FromOrdinal(value=LiteralValue(value=6, type=INT), result_type=PAIRS)
    with pytest.raises(EvaluationError) as refused:
        Evaluator().evaluate_checked(Return(value=element), KernelRegistry())
    assert str(refused.value) == (
        "a position is outside (Bool * Fin 3), whose positions are 0 to 5"
    )


@pytest.mark.parametrize(
    "position",
    [LiteralValue(value=1.0, type=REAL), LiteralValue(value=True, type=BOOL)],
    ids=["real", "bool"],
)
def test_the_reference_machine_projects_only_an_int(position: LiteralValue) -> None:
    projected = FromOrdinal(value=position, result_type=THREE)
    with pytest.raises(EvaluationError) as refused:
        Evaluator().evaluate(Return(value=projected))
    assert str(refused.value) == "a position projected onto Fin 3 is not an Int"


def test_substitution_reaches_the_type_of_an_ordinal() -> None:
    element, _ = _bound("element", fin_type(N))
    substitution = StaticSubstitution(indices=(("n", IndexLiteral(value=4, sort=NAT)),))
    four = fin_type(IndexLiteral(value=4, sort=NAT))
    position = substitute_value(
        Ordinal(value=element, axis=fin_type(N), result_type=tensor_type(INT, (N,))),
        substitution,
    )
    assert isinstance(position, Ordinal)
    assert position.axis == four
    assert position.result_type == tensor_type(INT, (IndexLiteral(value=4, sort=NAT),))


def test_substitution_reaches_the_result_type_of_a_projection() -> None:
    substitution = StaticSubstitution(indices=(("n", IndexLiteral(value=4, sort=NAT)),))
    four = fin_type(IndexLiteral(value=4, sort=NAT))
    projected = substitute_value(
        FromOrdinal(value=LiteralValue(value=1, type=INT), result_type=fin_type(N)),
        substitution,
    )
    assert projected == FromOrdinal(
        value=LiteralValue(value=1, type=INT), result_type=four
    )
