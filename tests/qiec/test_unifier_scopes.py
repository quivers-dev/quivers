"""Unification of terms whose metavariables see different variables.

A metavariable's level is a count per variable sort, so two levels need not
be comparable. Each test states what a unifier may bind a metavariable to:
a term that mentions only variables the metavariable sees.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import count

from hypothesis import given
from hypothesis import strategies as st

from quivers.qiec import _ground_binding as binding
from quivers.qiec._schematic_search import (
    Binders,
    Unifier,
    meta_number,
    metavariable,
    metavariables,
)
from quivers.qiec.kinds import BinderDepths, UserIndexSort

SORT = UserIndexSort(
    name="Term",
    constructors=("At", "Gen", "Imp", "pvar", "tvar"),
    arities=(2, 1, 1, 1, 1),
    nat_fields=((3, 0), (4, 0)),
    variable_sorts=("Term", "Proof"),
    variable_constructors=((3, 1), (4, 0)),
    binding_fields=((1, 0, 0, 1), (2, 0, 1, 1)),
)
BINDS: dict[str, BinderDepths] = {"Gen": (1, 0), "Imp": (0, 1)}
X, Y = metavariable(0), metavariable(1)


def _unifier(levels: dict[int, BinderDepths]) -> tuple[Unifier, list[None]]:
    """An empty unifier over two metavariables, and its record of giving up."""
    fresh = count(2)
    given_up: list[None] = []
    return (
        Unifier(
            Binders(SORT),
            levels,
            lambda _count: next(fresh),
            lambda: given_up.append(None),
        ),
        given_up,
    )


def test_a_metavariable_inside_a_binding_loses_the_variables_it_hides() -> None:
    """``X`` sees no binder, so in ``X = At(Y, Y)`` under ``Gen`` the body
    ``Y`` cannot be the bound variable, though alone it could."""
    unifier, _ = _unifier({1: (1, 0)})
    assert unifier.unify(("Gen", X), ("Gen", ("At", Y, Y)))
    assert not unifier.copy().unify(Y, ("tvar", 0), (1, 0))
    assert unifier.unify(Y, ("tvar", 4), (1, 0))
    assert unifier.resolve(X) == ("At", ("tvar", 3), ("tvar", 3))


def test_metavariables_of_incomparable_levels_meet() -> None:
    """``X`` sees the term binder and ``Y`` the proof binder; equal, they see
    neither."""
    unifier, _ = _unifier({0: (1, 0), 1: (0, 1)})
    assert unifier.unify(X, Y, (1, 1))
    for number, depth in ((0, (1, 0)), (1, (0, 1))):
        for name in ("tvar", "pvar"):
            index = 0
            if depth[0 if name == "tvar" else 1]:
                assert not unifier.copy().unify(
                    metavariable(number), (name, index), depth
                )
    assert unifier.unify(X, ("tvar", 2), (1, 0))
    assert unifier.resolve(Y, (0, 1)) == ("tvar", 1)


def test_a_binding_no_level_describes_is_given_up_and_reported() -> None:
    """``Y`` sees the binder around the term and the one inside it. ``X`` may
    see the second and not the first, which a count cannot say."""
    unifier, given_up = _unifier({1: (2, 0)})
    assert not unifier.unify(("Gen", X), ("Gen", ("Gen", Y)))
    assert given_up


def test_a_binder_of_another_sort_hides_nothing() -> None:
    """``Y`` sees a term binder inside ``X``'s value; ``X`` misses only the
    proof binder, which ``Y`` does not see."""
    unifier, given_up = _unifier({1: (1, 0)})
    assert unifier.unify(("Imp", X), ("Imp", ("Gen", Y)))
    assert unifier.unify(Y, ("tvar", 0), (1, 1))
    assert unifier.resolve(X) == ("Gen", ("tvar", 0))
    assert not given_up


@st.composite
def _terms(draw: st.DrawFn, scope: BinderDepths, size: int) -> binding.Ground:
    """A ground term in a scope."""
    names = [n for n, s in (("tvar", 0), ("pvar", 1)) if scope[s]]
    label = draw(st.sampled_from([*names, "At", "Gen", "Imp"] if size else names))
    if label in names:
        return label, draw(st.integers(0, scope[0 if label == "tvar" else 1] - 1))
    if label == "At":
        return label, *(draw(_terms(scope, size // 2)) for _ in range(2))
    return label, draw(_terms(binding.extend(scope, BINDS[label]), size - 1))


@st.composite
def _patterns(
    draw: st.DrawFn,
    term: binding.Ground,
    depth: BinderDepths,
    numbers: Iterator[int],
    values: dict[int, binding.Ground],
    levels: dict[int, BinderDepths],
) -> binding.Ground:
    """A term with some subterms made metavariables that can stand for them."""
    assert isinstance(term, tuple)
    if draw(st.integers(0, 2)) == 0:
        level = tuple(draw(st.integers(0, bound)) for bound in depth)
        hidden = tuple(map(int.__sub__, depth, level))
        free = binding.free_variables(term, SORT)
        if all(index >= hidden[space] for space, index in free):
            number = next(numbers)
            if any(level):
                levels[number] = level
            values[number] = binding.shift(term, tuple(-h for h in hidden), SORT)
            return metavariable(number)
    label = term[0]
    if label in ("tvar", "pvar"):
        return term
    assert isinstance(label, str)
    inner = binding.extend(depth, BINDS[label]) if label in BINDS else depth
    return label, *(
        draw(_patterns(part, inner, numbers, values, levels)) for part in term[1:]
    )


@given(st.data())
def test_unification_is_sound_and_gives_up_only_aloud(data: st.DataObject) -> None:
    """Two patterns of one ground term unify, or the search is told that they
    may; the unifier makes them equal, no metavariable's value mentions a
    variable it cannot see, and the ground term stays an instance."""
    ground = data.draw(_terms((2, 2), 5))
    numbers = count()
    values: dict[int, binding.Ground] = {}
    levels: dict[int, BinderDepths] = {}
    left = data.draw(_patterns(ground, (0, 0), numbers, values, levels))
    right = data.draw(_patterns(ground, (0, 0), numbers, values, levels))
    given_up: list[None] = []

    def allocate(_count: int) -> int:
        return next(numbers)

    unifier = Unifier(Binders(SORT), levels, allocate, lambda: given_up.append(None))
    if not unifier.unify(left, right):
        assert given_up
        return
    assert unifier.resolve(left) == unifier.resolve(right)
    for number in values:
        level = unifier.level(number)
        value = unifier.resolve(metavariable(number), level)
        assert all(index >= 0 for _, index in binding.free_variables(value, SORT))
    # the ground term is an instance: fixing every metavariable at the value
    # it stood for is consistent with the unifier
    for number, value in values.items():
        assert unifier.unify(metavariable(number), value, unifier.level(number))
    solved = unifier.resolve(left)
    assert not set(metavariables(solved)) and meta_number(solved) is None
    assert solved == ground
