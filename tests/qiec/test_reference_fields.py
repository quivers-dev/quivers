"""Reference fields of an index sort name variables by their index.

A syntax constructor's argument of an `index` sort holds a de Bruijn index
naming a variable in scope, so shifting renumbers it as it renumbers a
variable term. A parameter of an instantiation is a variable of the sort
its variable constructor builds; a body that names it at a reference
field, or as a variable of another sort, is ill-sorted there and has no
instance, and a value that names an abstracted variable that way has no
body. The ground operations the engines use and the kernel's closed
instantiation agree on all of it.
"""

from __future__ import annotations

import pytest
from didactic.api import ValidationError

from quivers.qiec import _ground_binding
from quivers.qiec.kinds import NAT, UserIndexSort
from quivers.qiec.rules import UndefinedInstance, evaluate_index
from quivers.qiec.serialization import dumps, loads
from quivers.qiec.types import (
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexVariable,
    instantiate_indices,
)

# Terms: All(x. body), Hyp(i) with a reference field, Lit(n) with a plain
# number, the variables of the term sort and of the formula sort, a constant.
SORT = UserIndexSort(
    name="Term",
    constructors=("All", "Hyp", "Lit", "c", "fvar", "tvar"),
    arities=(1, 1, 1, 0, 1, 1),
    nat_fields=((1, 0), (2, 0), (4, 0), (5, 0)),
    binding_fields=((0, 0, 1),),
    variable_constructors=(4, 5),
    reference_fields=((1, 0),),
)


def test_shifting_renumbers_a_reference_and_keeps_a_number():
    assert _ground_binding.shift(("All", ("Hyp", 0)), 2, SORT) == ("All", ("Hyp", 0))
    assert _ground_binding.shift(("All", ("Hyp", 1)), 2, SORT) == ("All", ("Hyp", 3))
    assert _ground_binding.shift(("Hyp", 3), 2, SORT) == ("Hyp", 5)
    assert _ground_binding.shift(("Lit", 3), 2, SORT) == ("Lit", 3)
    assert _ground_binding.free_variables(("All", ("Hyp", 2)), SORT) == {1}
    assert _ground_binding.free_variables(("Lit", 2), SORT) == set()


def test_a_reference_moves_with_the_variables_an_instantiation_removes():
    # Under one parameter, Hyp(3) names the item's variable 2.
    instance = _ground_binding.instantiate(
        ("Hyp", 3), (("tvar", 0),), ("tvar",), 0, SORT
    )
    assert instance is not None
    assert instance == ("Hyp", 2)
    assert _ground_binding.abstract(instance, (0,), ("tvar",), 0, SORT) == ("Hyp", 3)


@pytest.mark.parametrize(
    "body",
    [("Hyp", 0), ("fvar", 0), ("All", ("Hyp", 1))],
    ids=["reference", "variable of another sort", "reference under a binder"],
)
def test_a_body_that_names_its_parameter_ill_sorted_has_no_instance(body):
    assert _ground_binding.instantiate(body, ("c",), ("tvar",), 0, SORT) is None
    assert _ground_binding.instantiate(body, (("tvar", 4),), ("tvar",), 0, SORT) is None
    closed = instantiate_indices(_index(body), (_index("c"),), ("tvar",), 0, SORT)
    assert isinstance(closed, IndexInstantiation)
    with pytest.raises(UndefinedInstance, match="other than as a variable of its sort"):
        evaluate_index(closed, {})


def test_a_value_that_names_the_abstracted_variable_ill_sorted_has_no_body():
    assert _ground_binding.abstract(("Hyp", 2), (2,), ("tvar",), 0, SORT) is None
    assert _ground_binding.abstract(("fvar", 2), (2,), ("tvar",), 0, SORT) is None
    assert _ground_binding.abstract(("tvar", 2), (2,), ("tvar",), 0, SORT) == (
        "tvar",
        0,
    )
    assert _ground_binding.abstract(("Hyp", 3), (2,), ("tvar",), 0, SORT) == ("Hyp", 4)


def test_the_kernel_and_the_engines_instantiate_alike():
    for body, values in (
        (("All", ("Hyp", 4)), (("tvar", 1),)),
        (("Hyp", 2), ("c",)),
        (("All", ("tvar", 1)), ("c",)),
    ):
        ground = _ground_binding.instantiate(body, values, ("tvar",), 1, SORT)
        closed = instantiate_indices(
            _index(body), tuple(map(_index, values)), ("tvar",), 1, SORT
        )
        assert ground is not None
        assert evaluate_index(closed, {}) == ground
    variable = instantiate_indices(
        IndexVariable(name="A", sort=SORT), (_index("c"),), ("tvar",), 0, SORT
    )
    assert evaluate_index(variable, {"A": ("Hyp", 1)}) == ("Hyp", 0)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (((2, 0), (1, 0)), "reference fields must be distinct and in order"),
        (((0, 0),), "a reference field is a natural-number field"),
        (((4, 0),), "that is no variable constructor"),
    ],
)
def test_a_malformed_reference_field_is_refused(fields, message):
    with pytest.raises(ValidationError, match=message):
        SORT.with_(reference_fields=fields)


def test_reference_fields_survive_the_wire_and_change_the_identity():
    assert loads(dumps(SORT)) == SORT
    plain = SORT.with_(reference_fields=())
    assert dumps(plain) != dumps(SORT)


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
