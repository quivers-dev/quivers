"""Each variable sort of an index sort with binders has its own indices.

A two-sorted sort holds terms and proofs: ``Gen`` binds a term variable,
``Imp`` a proof variable, ``Unpack`` one of each, and ``Hyp`` names a
variable of an index sort, which ``Note`` binds. The operations on ground
values and the kernel's closed instantiation are compared with
substitution on terms with named variables.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import count

from hypothesis import given
from hypothesis import strategies as st

from quivers.qiec import _ground_binding as binding
from quivers.qiec.kinds import NAT, UserIndexSort
from quivers.qiec.types import (
    IndexConstructor,
    IndexLiteral,
    IndexTerm,
    instantiate_indices,
)

TERM, PROOF, NOTE = 0, 1, 2
NAMES = ("At", "Gen", "Hyp", "Imp", "Note", "Unpack", "pvar", "tvar")
ARITIES = (2, 1, 1, 1, 1, 2, 1, 1)
SORT = UserIndexSort(
    name="Term",
    constructors=NAMES,
    arities=ARITIES,
    nat_fields=((2, 0), (6, 0), (7, 0)),
    variable_sorts=("Term", "Proof", "Mark"),
    variable_constructors=((6, PROOF), (7, TERM)),
    binding_fields=(
        (1, 0, TERM, 1),
        (3, 0, PROOF, 1),
        (4, 0, NOTE, 1),
        (5, 1, TERM, 1),
        (5, 1, PROOF, 1),
    ),
    reference_fields=((2, 0, NOTE),),
)

VARIABLES = {"tvar": TERM, "pvar": PROOF, "Hyp": NOTE}
BINDERS = {"Gen": (TERM,), "Imp": (PROOF,), "Note": (NOTE,), "Unpack": (TERM, PROOF)}

type Named = str | tuple["Named", ...]
"""A term with named variables: ``("tvar", x)``, ``("Gen", x, body)``. Every
binder has a name of its own, so substitution cannot capture."""

type Context = tuple[tuple[str, ...], ...]
"""The names in scope in each space, outermost first."""


def named(term: binding.Ground, context: Context, fresh: Iterator[int]) -> Named:
    """The term with a new name for each binder."""
    assert isinstance(term, tuple) and isinstance(term[0], str)
    label = term[0]
    if label in VARIABLES:
        assert isinstance(term[1], int)
        return label, context[VARIABLES[label]][-1 - term[1]]
    *plain, body = term[1:]
    if label not in BINDERS:
        return label, *(named(part, context, fresh) for part in term[1:])
    names = tuple(f"b{next(fresh)}" for _ in BINDERS[label])
    inner = context
    for space, name in zip(BINDERS[label], names, strict=True):
        inner = (*inner[:space], (*inner[space], name), *inner[space + 1 :])
    before = tuple(named(part, context, fresh) for part in plain)
    return label, *names, *before, named(body, inner, fresh)


def indexed(term: Named, context: Context) -> binding.Ground:
    """The de Bruijn term of a term with names."""
    assert isinstance(term, tuple) and isinstance(term[0], str)
    label = term[0]
    if label in VARIABLES:
        assert isinstance(term[1], str)
        return label, context[VARIABLES[label]][::-1].index(term[1])
    count = len(BINDERS.get(label, ()))
    inner = context
    for space, name in zip(BINDERS.get(label, ()), term[1 : 1 + count], strict=True):
        assert isinstance(name, str)
        inner = (*inner[:space], (*inner[space], name), *inner[space + 1 :])
    *plain, body = term[1 + count :]
    return label, *(indexed(part, context) for part in plain), indexed(body, inner)


def substituted(term: Named, images: dict[str, Named]) -> Named:
    """The term with each named variable replaced by its image."""
    if isinstance(term, str):
        return term
    if term[0] in ("tvar", "pvar"):
        assert isinstance(term[1], str)
        return images.get(term[1], term)
    return tuple(substituted(part, images) for part in term)


@st.composite
def terms(
    draw: st.DrawFn, scope: tuple[int, int, int], size: int = 4
) -> binding.Ground:
    """A term whose free variables lie in a scope."""
    leaves = [name for name, space in VARIABLES.items() if scope[space]]
    label = draw(st.sampled_from([*leaves, *BINDERS, "At"] if size else leaves))
    if label in VARIABLES:
        return label, draw(st.integers(0, scope[VARIABLES[label]] - 1))
    if label == "At":
        return label, draw(terms(scope, size // 2)), draw(terms(scope, size // 2))
    bound = tuple(scope[s] + BINDERS[label].count(s) for s in range(3))
    body = draw(terms(bound, size - 1))
    if label == "Unpack":
        return label, draw(terms(scope, size // 2)), body
    return label, body


def names(prefix: str, scope: tuple[int, int, int]) -> Context:
    """Distinct names for the variables of a scope."""
    return tuple(
        tuple(f"{prefix}{space}_{i}" for i in range(count))
        for space, count in enumerate(scope)
    )


OUTER = (2, 2, 2)
DEPTHS = st.tuples(st.integers(0, 2), st.integers(0, 2), st.integers(0, 2))
LABELS = st.lists(st.sampled_from(["tvar", "pvar"]), max_size=3)


def closed(term: binding.Ground) -> IndexTerm:
    """The kernel's index term of a ground value."""
    if isinstance(term, int):
        return IndexLiteral(value=term, sort=NAT)
    assert isinstance(term, tuple) and isinstance(term[0], str)
    return IndexConstructor(
        name=term[0], arguments=tuple(closed(part) for part in term[1:]), sort=SORT
    )


def test_a_binder_of_another_sort_does_not_move_an_index():
    # x is Term.var(0) under Implication, and x and h are both 0 under Unpack
    assert binding.shift(("Imp", ("tvar", 0)), (2, 5, 0), SORT) == ("Imp", ("tvar", 2))
    assert binding.shift(("Gen", ("tvar", 0)), (2, 5, 0), SORT) == ("Gen", ("tvar", 0))
    body = ("At", ("pvar", 0), ("tvar", 0))
    assert binding.free_variables(("Unpack", ("pvar", 4), body), SORT) == {(PROOF, 4)}


def test_a_free_proof_variable_and_a_free_term_variable_stay_apart():
    """A free hypothesis 0 and an eigenvariable 0 are two variables."""
    value = ("At", ("pvar", 0), ("tvar", 0))
    assert binding.free_variables(value, SORT) == {(PROOF, 0), (TERM, 0)}
    opened = binding.instantiate(value, (("tvar", 7),), ("tvar",), (0, 0, 0), SORT)
    assert opened == ("At", ("pvar", 0), ("tvar", 7))


def test_a_reference_is_a_variable_of_its_own_sort():
    assert binding.free_variables(("Hyp", 3), SORT) == {(NOTE, 3)}
    assert binding.shift(("Imp", ("Hyp", 0)), (4, 4, 1), SORT) == ("Imp", ("Hyp", 1))
    assert binding.shift(("Note", ("Hyp", 0)), (4, 4, 1), SORT) == ("Note", ("Hyp", 0))


@given(st.data())
def test_instantiation_is_substitution_on_named_terms(data: st.DataObject) -> None:
    """The engines' and the kernel's instantiation agree with substitution on
    terms with named variables, under any mix of binders of the three sorts."""
    depth = data.draw(DEPTHS)
    labels = data.draw(LABELS)
    spaces = [VARIABLES[label] for label in labels]
    widths = tuple(OUTER[s] + spaces.count(s) for s in range(3))
    body = data.draw(terms(widths))
    inner = tuple(OUTER[s] + depth[s] for s in range(3))
    values = tuple(data.draw(terms(inner, 2)) for _ in labels)

    outer, crossed = names("f", OUTER), names("d", depth)
    place = tuple(o + d for o, d in zip(outer, crossed, strict=True))
    context = outer
    parameters = [f"p{i}" for i in range(len(labels))]
    for space, name in zip(spaces, parameters, strict=True):
        context = (*context[:space], (*context[space], name), *context[space + 1 :])
    fresh = count()
    images = {
        name: named(value, place, fresh)
        for name, value in zip(parameters, values, strict=True)
    }
    expected = indexed(substituted(named(body, context, fresh), images), place)

    found = binding.instantiate(body, values, labels, depth, SORT)
    assert found == expected
    kernel = instantiate_indices(
        closed(body), tuple(map(closed, values)), tuple(labels), depth, SORT
    )
    assert kernel == closed(expected)


@given(st.data())
def test_abstraction_inverts_instantiation_at_variables(data: st.DataObject) -> None:
    depth = data.draw(DEPTHS)
    inner = tuple(OUTER[s] + depth[s] for s in range(3))
    choices = [("tvar", i) for i in range(inner[TERM])]
    choices += [("pvar", i) for i in range(inner[PROOF])]
    chosen = data.draw(st.lists(st.sampled_from(choices), max_size=3, unique=True))
    labels = [label for label, _ in chosen]
    value = data.draw(terms(inner))
    body = binding.abstract(value, [i for _, i in chosen], labels, depth, SORT)
    bound = {
        (space, index)
        for space, index in binding.free_variables(value, SORT)
        if index < depth[space]
    }
    named_variables = {(VARIABLES[label], index) for label, index in chosen}
    assert (body is None) == bool(bound - named_variables)
    if body is not None:
        assert binding.instantiate(body, chosen, labels, depth, SORT) == value


@given(st.data())
def test_shifting_agrees_with_naming(data: st.DataObject) -> None:
    amount = data.draw(DEPTHS)
    term = data.draw(terms(OUTER))
    outer = names("f", OUTER)
    wider = tuple(o + n for o, n in zip(outer, names("n", amount), strict=True))
    expected = indexed(named(term, outer, count()), wider)
    assert binding.shift(term, amount, SORT) == expected
