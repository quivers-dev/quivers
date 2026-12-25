"""The sizes of abstract families as atoms of the size polynomials.

Where a module leaves a family abstract, its number of elements is fixed
only by the module realizing it. The size of a type built from it is then a
polynomial in that family's atom, ``|W|``, which equals another size exactly
when the two have one normal form. An atom stands only for a family that is
declared and abstract, and never reaches the first-order boundary.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import cast

import pytest

from quivers.qiec import (
    BOOL,
    INT,
    REAL,
    AbstractAxisExtent,
    AxisExtent,
    FiniteAxisError,
    IndexLiteral,
    IndexVariable,
    KernelError,
    KernelRegistry,
    alpha_hash,
    axis_extent,
    check_axis_extent,
    erase_axes,
    product_type,
    render_static,
)
from quivers.qiec.axes import (
    axis_size,
    check_axes,
    dimension_size,
    named_extent,
)
from quivers.qiec.canonical import tensor_type
from quivers.qiec.checking import StaticScope, check_type
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.kinds import NAT
from quivers.qiec.substitution import StaticSubstitution, substitute_type
from quivers.qiec.serialization import dumps, loads
from quivers.qiec.types import (
    IndexTerm,
    RecordType,
    RowField,
    ShapeIndex,
    TypeApplication,
    TypeRow,
    add_indices,
    fin_type,
    multiply_indices,
    size_atom,
    size_atoms,
    sum_type,
)


def _family(name: str, *, closed: bool) -> FamilyDecl:
    return FamilyDecl(
        id=FamilyId.derive("tests", name),
        name=name,
        parameters=(),
        indices=(),
        constructors=(),
        closed=closed,
    )


WORDS_DECL = _family("main.F#S:Words", closed=False)
SLOTS_DECL = _family("main.F#S:Slots", closed=False)
EMPTY_DECL = _family("main.Empty", closed=True)
WORDS = TypeApplication(constructor=WORDS_DECL.type_constructor)
SLOTS = TypeApplication(constructor=SLOTS_DECL.type_constructor)
EMPTY = TypeApplication(constructor=EMPTY_DECL.type_constructor)
N = IndexVariable(name="n", sort=NAT)


class _Tables:
    """Declarations with two abstract families and one closed, empty family."""

    families: Mapping[FamilyId, FamilyDecl] = {
        family.id: family for family in (WORDS_DECL, SLOTS_DECL, EMPTY_DECL)
    }
    constructors: Mapping[ConstructorId, ConstructorDecl] = {}


TABLES = _Tables()


def _literal(value: int) -> IndexLiteral:
    return IndexLiteral(value=value, sort=NAT)


def test_an_abstract_family_has_its_atom_for_a_size() -> None:
    assert axis_size(WORDS, TABLES) == size_atom(WORDS)
    assert render_static(size_atom(WORDS)) == "|main.F#S:Words|"
    dimension = axis_extent(WORDS, TABLES)
    assert isinstance(dimension, AbstractAxisExtent)
    assert dimension.size == size_atom(WORDS)


def test_a_type_built_from_abstract_families_has_a_polynomial_size() -> None:
    joined = sum_type(WORDS, BOOL)
    assert axis_size(joined, TABLES) == add_indices(size_atom(WORDS), _literal(2))
    pair = product_type(WORDS, fin_type(N))
    assert axis_size(pair, TABLES) == multiply_indices(size_atom(WORDS), N)
    check_axis_extent(axis_extent(pair, TABLES), TABLES)


def test_two_paths_to_one_family_give_one_atom() -> None:
    """An atom is keyed by its family, not by its spelling."""
    again = TypeApplication(constructor=WORDS_DECL.type_constructor)
    assert size_atom(again) == size_atom(WORDS)
    assert hash(size_atom(again)) == hash(size_atom(WORDS))
    assert size_atom(WORDS) != size_atom(SLOTS)
    renamed = IndexVariable(name="|other|", sort=NAT, size_of=WORDS)
    assert renamed == size_atom(WORDS)
    assert IndexVariable(name="|main.F#S:Words|", sort=NAT) != size_atom(WORDS)


def test_atoms_and_static_variables_commute_in_the_normal_form() -> None:
    """``Fin nat_add(n, |W|)`` and ``Fin nat_add(|W|, n)`` are one type."""
    left = add_indices(N, size_atom(WORDS))
    right = add_indices(size_atom(WORDS), N)
    assert left == right
    assert fin_type(left) == fin_type(right)
    assert add_indices(size_atom(WORDS), size_atom(SLOTS)) == add_indices(
        size_atom(SLOTS), size_atom(WORDS)
    )
    assert add_indices(size_atom(WORDS), _literal(3)) != _literal(3)


def _positional(extent: IndexTerm) -> tuple[TypeApplication, IndexTerm]:
    return fin_type(extent), extent


def _named(axis: TypeApplication) -> tuple[TypeApplication, IndexTerm]:
    return axis, axis_extent(axis, TABLES)


@pytest.mark.parametrize(
    "parts",
    [
        (_positional(_literal(2)), _named(product_type(BOOL, BOOL))),
        (_named(WORDS), _named(SLOTS)),
        (_named(WORDS), _positional(_literal(3))),
        (_positional(N), _named(WORDS)),
    ],
    ids=["concrete", "abstract", "mixed", "symbolic"],
)
def test_a_sum_named_from_its_summands_sizes_is_its_axis(
    parts: tuple[tuple[TypeApplication, IndexTerm], ...],
) -> None:
    """``named_extent`` needs no declarations once the parts' dimensions are known."""
    joined = sum_type(*(axis for axis, _ in parts))
    size = add_indices(*(dimension_size(dimension) for _, dimension in parts))
    named = named_extent(joined, size)
    assert named == axis_extent(joined, TABLES)
    assert type(named) is type(axis_extent(joined, TABLES))
    assert dimension_size(named) == axis_size(joined, TABLES)


def test_the_size_of_a_dimension_is_read_without_declarations() -> None:
    assert dimension_size(_literal(5)) == _literal(5)
    assert dimension_size(axis_extent(product_type(BOOL, BOOL), TABLES)) == _literal(4)
    assert dimension_size(axis_extent(WORDS, TABLES)) == size_atom(WORDS)
    closed = named_extent(product_type(BOOL, BOOL), _literal(4))
    assert isinstance(closed, AxisExtent) and closed.value == 4


def test_an_atom_is_admitted_only_for_a_declared_abstract_family() -> None:
    check_axes(tensor_type(REAL, (axis_extent(WORDS, TABLES),)), TABLES)
    undeclared = TypeApplication(
        constructor=_family("other", closed=False).type_constructor
    )
    with pytest.raises(FiniteAxisError, match="not declared here"):
        check_axes(tensor_type(REAL, (add_indices(size_atom(undeclared), N),)), TABLES)
    with pytest.raises(FiniteAxisError, match="elements are known here"):
        check_axes(tensor_type(REAL, (size_atom(EMPTY),)), TABLES)


def test_a_claimed_size_with_a_foreign_atom_is_refused() -> None:
    claimed = AbstractAxisExtent(axis=WORDS, size=size_atom(SLOTS))
    with pytest.raises(FiniteAxisError, match="not the claimed size"):
        check_axis_extent(claimed, TABLES)


def test_an_atom_is_bound_by_no_binder_and_replaced_by_no_substitution() -> None:
    generic = tensor_type(REAL, (add_indices(size_atom(WORDS), N),))
    check_type(generic, StaticScope(indices=(("n", NAT),)))
    substituted = substitute_type(
        generic,
        StaticSubstitution(
            indices=(("n", _literal(2)), (size_atom(WORDS).name, _literal(7)))
        ),
    )
    assert substituted == tensor_type(
        REAL, (add_indices(size_atom(WORDS), _literal(2)),)
    )
    assert size_atoms(add_indices(size_atom(WORDS), size_atom(SLOTS), N)) == (
        size_atom(SLOTS),
        size_atom(WORDS),
    )


def test_an_atom_outside_the_abstract_axis_it_sizes_is_refused_at_erasure() -> None:
    with pytest.raises(TypeError, match="first-order boundary"):
        erase_axes(tensor_type(REAL, (add_indices(size_atom(WORDS), N),)))


def test_an_abstract_axis_survives_erasure_with_its_axis_erased() -> None:
    """A checking program's abstract axis keeps its atom; its ``Fin`` summand is erased."""
    axis = sum_type(WORDS, fin_type(N))
    extent = axis_extent(axis, TABLES)
    assert isinstance(extent, AbstractAxisExtent)
    (erased,) = cast(
        TypeApplication, erase_axes(tensor_type(REAL, (extent,)))
    ).arguments[1:]
    assert isinstance(erased, ShapeIndex)
    (dimension,) = erased.dimensions
    assert isinstance(dimension, AbstractAxisExtent)
    assert dimension.size == extent.size
    assert dimension.axis == sum_type(WORDS, INT)


def test_a_closed_size_erases_to_its_plain_extent() -> None:
    record = RecordType(row=TypeRow(fields=(RowField(label="flag", type=BOOL),)))
    extent = named_extent(sum_type(record, fin_type(N)), add_indices(_literal(2), N))
    assert isinstance(extent, AbstractAxisExtent)
    erased = cast(TypeApplication, erase_axes(tensor_type(REAL, (extent,))))
    assert erased == tensor_type(REAL, (add_indices(_literal(2), N),))


def test_the_atom_s_family_is_part_of_the_content_hash() -> None:
    words = tensor_type(REAL, (add_indices(size_atom(WORDS), N),))
    slots = tensor_type(REAL, (add_indices(size_atom(SLOTS), N),))
    assert alpha_hash(words) != alpha_hash(slots)
    spelled_alike = [
        tensor_type(REAL, (IndexVariable(name="|x|", sort=NAT, size_of=family),))
        for family in (WORDS, SLOTS)
    ]
    assert alpha_hash(spelled_alike[0]) != alpha_hash(spelled_alike[1])


def test_a_variable_that_sizes_no_family_keeps_its_wire_form() -> None:
    """A core without size atoms serializes, and so hashes, as before atoms.

    Only an atom carries ``size_of`` on the wire, and it reads back with
    its family; an ordinary variable has no such field.
    """
    plain = json.loads(dumps(N))["root"]["fields"]
    assert [field["name"] for field in plain] == ["name", "sort", "identity", "tag"]
    atom = size_atom(WORDS)
    fields = json.loads(dumps(atom))["root"]["fields"]
    assert "size_of" in [field["name"] for field in fields]
    assert loads(dumps(atom)) == atom
    assert loads(dumps(N)) == N


def test_an_atom_is_a_nat_or_refused() -> None:
    registry = KernelRegistry()
    registry.register_family(WORDS_DECL)
    registry.validate_type(tensor_type(REAL, (axis_extent(WORDS, registry),)))
    with pytest.raises(KernelError, match="names a family not declared here"):
        registry.validate_type(tensor_type(REAL, (size_atom(SLOTS),)))
