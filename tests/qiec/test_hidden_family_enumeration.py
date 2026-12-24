"""A family a module hides has no elements its clients can list or count.

Generic code sees a hidden family through its representative: one
constructor standing for every constructor no client can name. The family's
constructor list is closed, but it is not the list of the family's values,
so neither listing its elements, nor counting them, nor ranking one of them
treats the declared constructors as the elements. Each is refused with the
reason, while the family remains an abstract alphabet whose size is its
atom.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from quivers.qiec import (
    FiniteAxisError,
    TypeApplication,
    axis_cardinality,
    axis_elements,
    element_ordinal,
)
from quivers.qiec.abstract_families import (
    enumerable,
    hides_constructors,
    representative_id,
    representative_name,
)
from quivers.qiec.axes import ElementTree, axis_size, is_abstract_alphabet
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.types import size_atom

ITEM_ID = FamilyId.derive("tests", "D.Item")
SPAN = ConstructorDecl(
    id=ConstructorId.derive(ITEM_ID, "span"),
    family=ITEM_ID,
    name="span",
    telescope=(),
    fields=(),
    result_indices=(),
)
_UNLISTED = FamilyDecl(
    id=ITEM_ID, name="D.Item", parameters=(), indices=(), constructors=()
)
REPRESENTATIVE = ConstructorDecl(
    id=representative_id(_UNLISTED),
    family=ITEM_ID,
    name=representative_name("D.Item"),
    telescope=(),
    fields=(),
    result_indices=(),
)
ITEM_DECL = _UNLISTED.with_(constructors=(SPAN.id, REPRESENTATIVE.id))
ITEM = TypeApplication(constructor=ITEM_DECL.type_constructor)
REFUSAL = (
    "D.Item cannot index a tensor axis: a family a module hides has no "
    "constructor list its clients know"
)


class _Tables:
    """Declarations with one hidden family, ``D.Item``."""

    families: Mapping[FamilyId, FamilyDecl] = {ITEM_ID: ITEM_DECL}
    constructors: Mapping[ConstructorId, ConstructorDecl] = {
        SPAN.id: SPAN,
        REPRESENTATIVE.id: REPRESENTATIVE,
    }


TABLES = _Tables()


def test_the_family_is_hidden_closed_and_not_enumerable() -> None:
    assert ITEM_DECL.closed
    assert hides_constructors(ITEM_DECL)
    assert not enumerable(ITEM_DECL)
    assert is_abstract_alphabet(ITEM, TABLES)
    assert axis_size(ITEM, TABLES) == size_atom(ITEM)


def test_the_elements_of_a_hidden_family_are_not_listed() -> None:
    with pytest.raises(FiniteAxisError) as refused:
        axis_elements(ITEM, TABLES)
    assert str(refused.value) == REFUSAL


def test_the_elements_of_a_hidden_family_are_not_counted() -> None:
    with pytest.raises(FiniteAxisError) as refused:
        axis_cardinality(ITEM, TABLES)
    assert str(refused.value) == REFUSAL


def test_a_known_constructor_of_a_hidden_family_has_no_ordinal() -> None:
    with pytest.raises(FiniteAxisError) as refused:
        element_ordinal(ITEM, ElementTree(kind="constructor", head="span"), TABLES)
    assert str(refused.value) == REFUSAL
