"""Reference fields of an index sort name variables by their index.

A syntax constructor's argument of an `index` sort holds a de Bruijn index
naming a variable in scope, so shifting renumbers it as it renumbers a
variable term. The variables of each sort are numbered on their own, so an
instantiation leaves the references to another sort's variables, and the
variables of another sort, as they are. The ground operations the engines use and the kernel's closed
instantiation agree on all of it.
"""

from __future__ import annotations

import pytest
from didactic.api import ValidationError

from quivers.qiec import _ground_binding
from quivers.qiec.kinds import NAT, UserIndexSort
from quivers.qiec.rules import evaluate_index
from quivers.qiec.serialization import dumps, loads
from quivers.qiec.types import (
    IndexConstructor,
    IndexLiteral,
    IndexVariable,
    instantiate_indices,
)

# Terms: All(x. body) and Use(h. body), Hyp(i) with a reference field, Lit(n) with a plain
# number, the variables of the term sort and of the formula sort, a constant.
SORT = UserIndexSort(
    name="Term",
    constructors=("All", "Hyp", "Lit", "c", "fvar", "tvar", "Use"),
    arities=(1, 1, 1, 0, 1, 1, 1),
    nat_fields=((1, 0), (2, 0), (4, 0), (5, 0)),
    variable_sorts=("Term", "Formula", "Hyp"),
    variable_constructors=((4, 1), (5, 0)),
    binding_fields=((0, 0, 0, 1), (6, 0, 2, 1)),
    reference_fields=((1, 0, 2),),
)


def test_shifting_renumbers_a_reference_and_keeps_a_number():
    amount = (0, 0, 2)
    assert _ground_binding.shift(("Use", ("Hyp", 0)), amount, SORT) == (
        "Use",
        ("Hyp", 0),
    )
    assert _ground_binding.shift(("Use", ("Hyp", 1)), amount, SORT) == (
        "Use",
        ("Hyp", 3),
    )
    assert _ground_binding.shift(("Hyp", 3), amount, SORT) == ("Hyp", 5)
    assert _ground_binding.shift(("Lit", 3), amount, SORT) == ("Lit", 3)
    assert _ground_binding.free_variables(("Use", ("Hyp", 2)), SORT) == {(2, 1)}
    assert _ground_binding.free_variables(("Lit", 2), SORT) == set()


def test_a_binder_of_another_sort_does_not_move_a_reference():
    """``All`` binds a term, so the reference under it is as free as it was."""
    for term in (("All", ("Hyp", 0)), ("Use", ("tvar", 0))):
        moved = _ground_binding.shift(term, (1, 0, 1), SORT)
        assert moved == (term[0], (term[1][0], 1))


@pytest.mark.parametrize(
    "body",
    [("Hyp", 0), ("fvar", 0), ("All", ("Hyp", 1))],
    ids=["reference", "variable of another sort", "reference under a binder"],
)
def test_an_instantiation_leaves_the_variables_of_other_sorts(body):
    for value in ("c", ("tvar", 4)):
        assert (
            _ground_binding.instantiate(body, (value,), ("tvar",), (0, 0, 0), SORT)
            == body
        )
        closed = instantiate_indices(
            _index(body), (_index(value),), ("tvar",), (0, 0, 0), SORT
        )
        assert evaluate_index(closed, {}) == body
    assert _ground_binding.abstract(body, (0,), ("tvar",), (0, 0, 0), SORT) == body


def test_an_instantiation_under_binders_of_every_sort_moves_each_its_own_way():
    """The body's free variables of a sort pass the variables of that sort
    bound around the occurrence."""
    body = ("All", ("Use", ("Hyp", 1)))
    for depth in ((0, 0, 0), (2, 0, 0), (0, 0, 3), (1, 1, 1)):
        ground = _ground_binding.instantiate(body, ("c",), ("tvar",), depth, SORT)
        assert ground == ("All", ("Use", ("Hyp", 1 + depth[2])))


def test_the_kernel_and_the_engines_instantiate_alike():
    for body, values in (
        (("Use", ("Hyp", 4)), (("tvar", 1),)),
        (("Hyp", 2), ("c",)),
        (("All", ("tvar", 1)), ("c",)),
        (("All", ("tvar", 3)), (("tvar", 0),)),
    ):
        for depth in ((1, 0, 0), (0, 1, 2)):
            ground = _ground_binding.instantiate(body, values, ("tvar",), depth, SORT)
            closed = instantiate_indices(
                _index(body), tuple(map(_index, values)), ("tvar",), depth, SORT
            )
            assert evaluate_index(closed, {}) == ground
    variable = instantiate_indices(
        IndexVariable(name="A", sort=SORT), (_index("c"),), ("tvar",), (0, 0, 0), SORT
    )
    assert evaluate_index(variable, {"A": ("All", ("tvar", 1))}) == ("All", "c")


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (((2, 0, 2), (1, 0, 2)), "reference fields must be distinct and in order"),
        (((0, 0, 2),), "a reference field is a natural-number field"),
        (((4, 0, 2),), "that is no variable constructor"),
    ],
)
def test_a_malformed_reference_field_is_refused(fields, message):
    with pytest.raises(ValidationError, match=message):
        SORT.with_(reference_fields=fields)


def test_reference_fields_survive_the_wire_and_change_the_identity():
    assert loads(dumps(SORT)) == SORT
    moved = SORT.with_(binding_fields=((0, 0, 0, 1), (6, 0, 2, 2)))
    assert dumps(moved) != dumps(SORT)


def _index(term: _ground_binding.Ground) -> IndexConstructor | IndexLiteral:
    """The closed index term of a ground term of `SORT`.

    Parameters
    ----------
    term : Ground
        The term.

    Returns
    -------
    IndexConstructor or IndexLiteral
        The same term as the kernel writes it.
    """
    if isinstance(term, str):
        return IndexLiteral(value=term, sort=SORT)
    assert isinstance(term, tuple) and isinstance(term[0], str)
    arguments = tuple(
        IndexLiteral(value=part, sort=NAT) if isinstance(part, int) else _index(part)
        for part in term[1:]
    )
    return IndexConstructor(name=term[0], arguments=arguments, sort=SORT)


@pytest.mark.parametrize("index", range(-2, 5))
def test_a_scope_bounds_a_variable_and_a_reference_on_both_sides(index: int) -> None:
    """Every occurrence in a space is at least zero and below its own scope.

    A binder of the space widens the scope inside it, and a binder of another
    space does not. Variables of other spaces and plain numbers are not read.
    """
    within = _ground_binding.within_scope
    inside, widened = 0 <= index < 2, 0 <= index < 3
    assert within(("tvar", index), SORT, 0, 2) is inside
    assert within(("All", ("tvar", index)), SORT, 0, 2) is widened
    assert within(("Use", ("tvar", index)), SORT, 0, 2) is inside
    assert within(("Hyp", index), SORT, 2, 2) is inside
    assert within(("Use", ("Hyp", index)), SORT, 2, 2) is widened
    assert within(("All", ("Hyp", index)), SORT, 2, 2) is inside
    for other in (("fvar", index), ("Lit", index), ("Hyp", index)):
        assert within(other, SORT, 0, 2)
