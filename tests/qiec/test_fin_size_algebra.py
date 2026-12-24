"""The size algebra of finite types: sums add, products multiply.

A positional sum ``A + B`` has ``|A| + |B|`` elements and a variant the sum
of its payloads' sizes; a family's size is the sum over its constructors of
the product of their fields' sizes, a constructor without fields counting
one. The sizes here are chosen so that adding and multiplying disagree
(``3 + 2 = 5`` against ``3 * 2 = 6``). The ordinal of an element is
refused outside its type, at a ``Fin`` position past the last and at an
injection into a summand the sum does not have.

Positional sums have no surface spelling yet, so their sizes are stated on
the kernel types; each such test should gain a QVR twin once ``A + B`` is
written in a source.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from quivers.qiec import (
    BOOL,
    INT,
    FiniteAxisError,
    IndexLiteral,
    IndexVariable,
    KernelError,
    KernelRegistry,
    Ordinal,
    RowField,
    TypeApplication,
    TypeRow,
    VariantType,
    axis_cardinality,
    axis_elements,
    element_ordinal,
    infer_value,
    product_type,
)
from quivers.qiec.axes import ElementTree, abstract_alphabets, axis_size
from quivers.qiec.checking import CheckContext
from quivers.qiec.terms import Local, Var
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.kinds import NAT
from quivers.qiec.types import add_indices, fin_type, size_atom, sum_type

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
CELL_ID = FamilyId.derive("tests", "Cell")
PAIR = ConstructorDecl(
    id=ConstructorId.derive(CELL_ID, "Pair"),
    family=CELL_ID,
    name="Pair",
    telescope=(),
    fields=(
        FieldDef(name="left", type=fin_type(IndexLiteral(value=3, sort=NAT))),
        FieldDef(name="right", type=BOOL),
    ),
    result_indices=(),
)
LONE = ConstructorDecl(
    id=ConstructorId.derive(CELL_ID, "Lone"),
    family=CELL_ID,
    name="Lone",
    telescope=(),
    fields=(),
    result_indices=(),
)
CELL_DECL = FamilyDecl(
    id=CELL_ID,
    name="Cell",
    parameters=(),
    indices=(),
    constructors=(PAIR.id, LONE.id),
)
CELL = TypeApplication(constructor=CELL_DECL.type_constructor)


class _Tables:
    """Declarations with the abstract family ``Words`` and the closed ``Cell``."""

    families: Mapping[FamilyId, FamilyDecl] = {
        WORDS_DECL.id: WORDS_DECL,
        CELL_DECL.id: CELL_DECL,
    }
    constructors: Mapping[ConstructorId, ConstructorDecl] = {
        PAIR.id: PAIR,
        LONE.id: LONE,
    }


TABLES = _Tables()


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


def test_a_sum_has_the_sum_of_its_summands_sizes() -> None:
    joined = sum_type(fin_type(_literal(3)), BOOL)
    assert axis_size(joined, TABLES) == _literal(5)
    assert axis_cardinality(joined, TABLES) == 5
    assert len(axis_elements(joined, TABLES)) == 5
    three = sum_type(fin_type(_literal(3)), BOOL, fin_type(_literal(4)))
    assert axis_size(three, TABLES) == _literal(9)
    assert axis_cardinality(three, TABLES) == 9


def test_a_symbolic_sum_adds_its_summands_polynomials() -> None:
    joined = sum_type(fin_type(N), fin_type(_literal(3)))
    assert axis_size(joined, TABLES) == add_indices(N, _literal(3))


def test_a_variant_has_the_sum_of_its_payloads_sizes() -> None:
    variant = VariantType(
        row=TypeRow(
            fields=(
                RowField(label="x", type=fin_type(_literal(3))),
                RowField(label="y", type=BOOL),
            )
        )
    )
    assert axis_size(variant, TABLES) == _literal(5)
    assert axis_cardinality(variant, TABLES) == 5


def test_a_family_multiplies_each_constructor_s_fields_and_adds_constructors() -> None:
    """``Pair : Fin 3, Bool`` gives six elements and ``Lone`` one."""
    assert axis_size(CELL, TABLES) == _literal(7)
    assert axis_cardinality(CELL, TABLES) == 7
    assert axis_size(product_type(CELL, BOOL), TABLES) == _literal(14)


def test_a_position_past_the_last_is_not_an_element_of_fin() -> None:
    three = fin_type(_literal(3))
    assert element_ordinal(three, ElementTree(kind="position", head="2"), TABLES) == 2
    with pytest.raises(FiniteAxisError) as refused:
        element_ordinal(three, ElementTree(kind="position", head="3"), TABLES)
    assert str(refused.value) == "3 is not an element of Fin 3"


@pytest.mark.parametrize("summand", ["-1", "2"])
def test_an_injection_into_a_summand_the_sum_lacks_is_not_an_element(
    summand: str,
) -> None:
    joined = sum_type(fin_type(_literal(2)), BOOL)
    tree = ElementTree(
        kind="injection", head=summand, parts=(ElementTree(kind="bool", head="true"),)
    )
    with pytest.raises(FiniteAxisError) as refused:
        element_ordinal(joined, tree, TABLES)
    assert str(refused.value) == f"inj[{summand}](true) is not an element of (Fin 2 + Bool)"


def test_a_symbolic_fin_is_finite_modulo_the_abstract_families() -> None:
    assert abstract_alphabets(product_type(WORDS, fin_type(N)), TABLES) == (WORDS,)
    assert abstract_alphabets(fin_type(N), TABLES) == ()


def test_a_sum_reaches_the_abstract_families_of_its_summands() -> None:
    joined = sum_type(WORDS, BOOL)
    assert abstract_alphabets(joined, TABLES) == (WORDS,)
    assert axis_size(joined, TABLES) == add_indices(size_atom(WORDS), _literal(2))


@pytest.mark.parametrize(
    "axis",
    [product_type(WORDS, fin_type(N)), sum_type(WORDS, BOOL)],
    ids=["symbolic-product", "sum"],
)
def test_an_element_of_a_type_built_from_an_abstract_family_has_an_ordinal(
    axis: TypeApplication,
) -> None:
    element = Local(name="element", type=axis)
    assert (
        infer_value(
            Ordinal(value=Var(local=element), axis=axis),
            _words_registry(),
            CheckContext().extend(element),
        )
        == INT
    )


def test_an_element_of_a_type_without_an_abstract_family_has_no_ordinal() -> None:
    axis = sum_type(fin_type(_literal(2)), BOOL)
    element = Local(name="element", type=axis)
    with pytest.raises(KernelError) as refused:
        infer_value(
            Ordinal(value=Var(local=element), axis=axis),
            KernelRegistry(),
            CheckContext().extend(element),
        )
    assert refused.value.code == "qiec-axis"
