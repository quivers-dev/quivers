"""The ordinal of an element and the element at an ordinal, in the kernel.

``Ordinal(v, T)`` is the position of ``v : T`` in the order of ``T``: an
``Int``, or a tensor of ``Int`` shaped like a tensor of elements, taken
only of an element of ``T`` itself, and only where ``T`` is ``Fin e`` or is
built from an abstract family. ``FromOrdinal(k, Fin e)`` is the element at
position ``k``, which must be an ``Int`` (or a tensor of ``Int`` of the
result's shape) and, at run time, below ``e``. An abstract family's
positions exist only once a module realizes it, so neither the reference
machine nor the first-order boundary accepts the ordinal of one.
Substituting static arguments reaches the types both terms carry.

The surface terms that produce these nodes (``int`` of a ``Fin`` value,
``from_int[Fin e]``) are added by another change, so each test here builds
kernel terms; the typing and erasure tests should gain QVR twins once
those terms can be written.
"""

from __future__ import annotations


import pytest

from quivers.qiec import (
    BOOL,
    INT,
    REAL,
    Evaluator,
    FromOrdinal,
    IndexLiteral,
    IndexVariable,
    KernelError,
    KernelRegistry,
    LiteralValue,
    Ordinal,
    Return,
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
from quivers.qiec.types import TypeExpr, fin_type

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
        Ordinal(value=LiteralValue(value=2, type=INT), axis=THREE), CheckContext()
    )
    assert str(error) == "the ordinal of a Fin 3 is taken of a Int"
    assert error.expected == THREE and error.actual == INT


def test_the_ordinal_of_an_element_of_an_abstract_family_is_an_int() -> None:
    word, context = _bound("word", WORDS)
    position = Ordinal(value=word, axis=WORDS)
    assert infer_value(position, _words_registry(), context) == INT


def test_the_ordinal_of_a_tensor_of_elements_is_a_tensor_of_ints() -> None:
    elements, context = _bound("elements", tensor_type(THREE, (TWO,)))
    position = Ordinal(value=elements, axis=THREE)
    assert infer_value(position, _words_registry(), context) == tensor_type(INT, (TWO,))


def test_a_position_that_is_not_an_int_is_refused() -> None:
    error = _refused(
        FromOrdinal(value=LiteralValue(value=1.5, type=REAL), result_type=THREE),
        CheckContext(),
    )
    assert str(error) == "the position projected onto Fin 3 is a Real, not a Int"
    assert error.expected == INT and error.actual == REAL


def test_a_tensor_of_positions_projects_onto_a_tensor_of_elements() -> None:
    positions, context = _bound("positions", tensor_type(INT, (TWO,)))
    result = tensor_type(THREE, (TWO,))
    projected = FromOrdinal(value=positions, result_type=result)
    assert infer_value(projected, _words_registry(), context) == result


def test_one_position_does_not_project_onto_a_tensor_of_elements() -> None:
    error = _refused(
        FromOrdinal(
            value=LiteralValue(value=1, type=INT), result_type=tensor_type(THREE, (TWO,))
        ),
        CheckContext(),
    )
    assert str(error) == "the position projected onto Fin 3 is a Int, not a Int[Fin 2]"


def test_the_ordinal_of_an_abstract_family_does_not_reach_the_first_order_boundary() -> None:
    word, _ = _bound("word", WORDS)
    with pytest.raises(TypeError) as refused:
        erase_axes(Ordinal(value=word, axis=WORDS))
    assert str(refused.value) == (
        "the ordinal of an element of main.F#S:Words reaches the first-order "
        "boundary, which only a checking program's abstract type would"
    )


def test_the_reference_machine_does_not_run_the_ordinal_of_an_abstract_family() -> None:
    position = Ordinal(value=LiteralValue(value=0, type=INT), axis=WORDS)
    with pytest.raises(EvaluationError) as refused:
        Evaluator().evaluate(Return(value=position))
    assert str(refused.value) == (
        "the position of an element of main.F#S:Words is fixed only where its "
        "type is realized"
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
    assert str(refused.value) == "a position projected onto Fin n is not an Int"


def test_substitution_reaches_the_type_of_an_ordinal() -> None:
    element, _ = _bound("element", fin_type(N))
    substitution = StaticSubstitution(indices=(("n", IndexLiteral(value=4, sort=NAT)),))
    four = fin_type(IndexLiteral(value=4, sort=NAT))
    position = substitute_value(Ordinal(value=element, axis=fin_type(N)), substitution)
    assert isinstance(position, Ordinal)
    assert position.axis == four


def test_substitution_reaches_the_result_type_of_a_projection() -> None:
    substitution = StaticSubstitution(indices=(("n", IndexLiteral(value=4, sort=NAT)),))
    four = fin_type(IndexLiteral(value=4, sort=NAT))
    projected = substitute_value(
        FromOrdinal(value=LiteralValue(value=1, type=INT), result_type=fin_type(N)),
        substitution,
    )
    assert projected == FromOrdinal(value=LiteralValue(value=1, type=INT), result_type=four)
