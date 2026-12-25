"""Extent equations solve Nat arithmetic exactly and bind opaque extents whole.

An abstract alphabet's extent hides its cardinality, so no arithmetic
applies to it. An open variable equal to it is bound to it; any other
equation over it determines nothing, and Nat equations keep their exact
solver.
"""

from __future__ import annotations

import pytest

from quivers.qiec import (
    NAT,
    AbstractAxisExtent,
    FamilyShapeSignature,
    IndexBinder,
    IndexLiteral,
    IndexVariable,
    StaticVariableId,
    TypeApplication,
    TypeConstructorRef,
    TypeId,
    add_indices,
    match_family_shapes,
    multiply_indices,
    shift_index,
    solve_extent,
    solve_index_equation,
)
from quivers.qiec.types import size_atom


def _nat(value: int) -> IndexLiteral:
    """A Nat literal.

    Parameters
    ----------
    value : int
        The literal's value.

    Returns
    -------
    IndexLiteral
        The literal.
    """
    return IndexLiteral(value=value, sort=NAT)


def _variable(name: str) -> IndexVariable:
    """A nonrigid Nat variable.

    Parameters
    ----------
    name : str
        The variable's name.

    Returns
    -------
    IndexVariable
        The variable.
    """
    return IndexVariable(name=name, sort=NAT)


def _alphabet(name: str) -> AbstractAxisExtent:
    """The hidden extent of an abstract alphabet.

    Parameters
    ----------
    name : str
        The alphabet's name.

    Returns
    -------
    AbstractAxisExtent
        The extent ranging over the alphabet.
    """
    family = TypeApplication(
        constructor=TypeConstructorRef(id=TypeId.derive("tests", name), name=name),
        arguments=(),
    )
    return AbstractAxisExtent(axis=family, size=size_atom(family))


def test_an_open_extent_equal_to_an_alphabet_is_the_alphabet() -> None:
    n = _variable("n")
    state = _alphabet("State")
    assert solve_extent(n, state, n) == state
    assert solve_extent(state, n, n) == state


def test_arithmetic_over_an_alphabet_determines_nothing() -> None:
    n, m = _variable("n"), _variable("m")
    state = _alphabet("State")
    assert solve_extent(shift_index(n, 1), state, n) is None
    assert solve_extent(add_indices(n, n), state, n) is None
    assert solve_extent(m, state, n) is None
    assert solve_extent(_alphabet("Input"), state, n) is None


def test_nat_equations_keep_their_exact_solver() -> None:
    n, m, k = _variable("n"), _variable("m"), _variable("k")
    cases = (
        (shift_index(n, 1), _nat(4)),
        (add_indices(n, n), _nat(6)),
        (add_indices(n, n), _nat(5)),
        (n, multiply_indices(m, k)),
        (shift_index(n, 1), m),
        (n, n),
    )
    for left, right in cases:
        assert solve_extent(left, right, n) == solve_index_equation(left, right, n)
    assert solve_extent(n, multiply_indices(m, k), n) is None
    assert solve_extent(add_indices(n, n), _nat(6), n) == _nat(3)


def test_only_a_nonrigid_nat_variable_is_solved() -> None:
    rigid = IndexVariable(
        name="n", sort=NAT, identity=StaticVariableId.derive("nat", "branch")
    )
    with pytest.raises(TypeError, match="nonrigid Nat variable"):
        solve_extent(rigid, _alphabet("State"), rigid)


def test_a_family_over_an_alphabet_matches_its_parameter_extent() -> None:
    k = _variable("k")
    state = _alphabet("State")
    signature = FamilyShapeSignature(
        telescope=(IndexBinder(name="k", sort=NAT),),
        parameter_shapes=(("probs", (k,)),),
        event_shape=(k,),
    )
    assert match_family_shapes(signature, {"probs": (state,)}) == (state,)
    assert match_family_shapes(signature, {"probs": (state,)}, (state,)) == (state,)


def test_a_family_over_two_alphabets_is_refused() -> None:
    k = _variable("k")
    signature = FamilyShapeSignature(
        telescope=(IndexBinder(name="k", sort=NAT),),
        parameter_shapes=(("probs", (k,)),),
        event_shape=(k,),
    )
    with pytest.raises(ValueError, match="incompatible"):
        match_family_shapes(
            signature, {"probs": (_alphabet("State"),)}, (_alphabet("Input"),)
        )
