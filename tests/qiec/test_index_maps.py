"""Structural index maps check their clauses and map rigid open indices."""

from __future__ import annotations

import didactic.api as dx
import pytest

from quivers.qiec.identifiers import StaticVariableId
from quivers.qiec.index_maps import IndexMap, IndexMapClause
from quivers.qiec.kinds import UserIndexSort
from quivers.qiec.types import IndexConstructor, IndexLiteral, IndexVariable

CAT = UserIndexSort(
    name="Cat",
    constructors=("S", "NP", "Fwd", "Bwd", "Keep", "Duplicate"),
    arities=(0, 0, 2, 2, 2, 1),
)
TYPE = UserIndexSort(
    name="Type", constructors=("Truth", "Entity", "Arr"), arities=(0, 0, 2)
)
S = IndexLiteral(value="S", sort=CAT)
NP = IndexLiteral(value="NP", sort=CAT)
TRUTH = IndexLiteral(value="Truth", sort=TYPE)
ENTITY = IndexLiteral(value="Entity", sort=TYPE)
LEFT = IndexVariable(name="left", sort=TYPE)
RIGHT = IndexVariable(name="right", sort=TYPE)


def _clauses() -> tuple[IndexMapClause, ...]:
    arrow = IndexConstructor(name="Arr", arguments=(RIGHT, LEFT), sort=TYPE)
    continuation = IndexConstructor(
        name="Arr",
        arguments=(
            IndexConstructor(name="Arr", arguments=(LEFT, TRUTH), sort=TYPE),
            IndexConstructor(name="Arr", arguments=(LEFT, TRUTH), sort=TYPE),
        ),
        sort=TYPE,
    )
    return (
        IndexMapClause(constructor="S", parameters=(), body=TRUTH),
        IndexMapClause(constructor="NP", parameters=(), body=ENTITY),
        IndexMapClause(constructor="Fwd", parameters=("left", "right"), body=arrow),
        IndexMapClause(constructor="Bwd", parameters=("left", "right"), body=arrow),
        IndexMapClause(constructor="Keep", parameters=("left", "right"), body=LEFT),
        IndexMapClause(
            constructor="Duplicate", parameters=("left",), body=continuation
        ),
    )


def test_the_category_map_preserves_nested_arrows_and_erases_slash_direction() -> None:
    meaning = IndexMap(source=CAT, target=TYPE, clauses=_clauses())
    forward = IndexConstructor(name="Fwd", arguments=(S, NP), sort=CAT)
    backward = IndexConstructor(name="Bwd", arguments=(S, NP), sort=CAT)
    arrow = IndexConstructor(name="Arr", arguments=(ENTITY, TRUTH), sort=TYPE)
    assert meaning.image(forward) == meaning.image(backward) == arrow

    raised = IndexConstructor(name="Bwd", arguments=(S, forward), sort=CAT)
    expected = IndexConstructor(name="Arr", arguments=(arrow, TRUTH), sort=TYPE)
    assert meaning.image(raised) == expected

    kept = IndexConstructor(name="Keep", arguments=(forward, S), sort=CAT)
    duplicate = IndexConstructor(name="Duplicate", arguments=(NP,), sort=CAT)
    assert meaning.image(kept) == arrow
    assert meaning.image(duplicate) == IndexConstructor(
        name="Arr", arguments=(arrow, arrow), sort=TYPE
    )


def test_open_images_are_matched_by_identity_and_substituted_once() -> None:
    meaning = IndexMap(source=CAT, target=TYPE, clauses=_clauses())
    variable = IndexVariable(
        name="c", sort=CAT, identity=StaticVariableId.derive("first")
    )
    same_name = variable.with_(identity=StaticVariableId.derive("second"))
    open_term = IndexConstructor(name="Fwd", arguments=(variable, NP), sort=CAT)
    # The image itself has the name of the right clause parameter.
    assert meaning.image(open_term, {variable: RIGHT}) == IndexConstructor(
        name="Arr", arguments=(ENTITY, RIGHT), sort=TYPE
    )
    with pytest.raises(ValueError, match="no image for source index variable 'c'"):
        meaning.image(open_term, {same_name: RIGHT})


def test_nullary_constructor_images_use_the_literal_representation() -> None:
    first, *others = _clauses()
    raw_truth = IndexConstructor(name="Truth", arguments=(), sort=TYPE)
    changed = first.with_(body=raw_truth)
    meaning = IndexMap(source=CAT, target=TYPE, clauses=(*others, changed))
    assert meaning == IndexMap(source=CAT, target=TYPE, clauses=_clauses())
    assert meaning.image(IndexConstructor(name="S", arguments=(), sort=CAT)) == TRUTH
    variable = IndexVariable(name="c", sort=CAT)
    assert meaning.image(variable, {variable: raw_truth}) == TRUTH


def test_partial_map_checks_coverage_even_beneath_erasing_clauses() -> None:
    meaning = IndexMap(
        source=CAT,
        target=TYPE,
        clauses=tuple(clause for clause in _clauses() if clause.constructor != "S"),
        total=False,
    )
    assert meaning.image(NP) == ENTITY
    kept = IndexConstructor(name="Keep", arguments=(NP, S), sort=CAT)
    with pytest.raises(ValueError, match="missing index map clauses for 'S'"):
        meaning.image(kept)


@pytest.mark.parametrize(
    ("clauses", "message"),
    [
        (_clauses()[:-1], "missing index map clauses for 'Duplicate'"),
        ((*_clauses(), _clauses()[0]), "duplicate index map clause for 'S'"),
        (
            (*_clauses(), _clauses()[0].with_(constructor="Other")),
            "is not a constructor of index sort 'Cat'",
        ),
        (
            (_clauses()[0].with_(parameters=("extra",)), *_clauses()[1:]),
            "expects 0 parameters, got 1",
        ),
        (
            (*_clauses()[:2], _clauses()[2].with_(parameters=("left", "left"))),
            "needs distinct nonempty parameters",
        ),
        (
            (_clauses()[0].with_(body=S), *_clauses()[1:]),
            "expected an index of target sort 'Type'",
        ),
        (
            (_clauses()[0].with_(body=LEFT), *_clauses()[1:]),
            "unbound index map parameter 'left'",
        ),
    ],
)
def test_an_invalid_clause_is_refused(
    clauses: tuple[IndexMapClause, ...], message: str
) -> None:
    with pytest.raises(dx.ValidationError, match=message):
        IndexMap(source=CAT, target=TYPE, clauses=clauses)


def test_a_clause_cannot_capture_a_rigid_variable_by_name() -> None:
    rigid = LEFT.with_(identity=StaticVariableId.derive("rigid"))
    changed = _clauses()[2].with_(
        body=IndexConstructor(name="Arr", arguments=(RIGHT, rigid), sort=TYPE)
    )
    clauses = (*_clauses()[:2], changed, *_clauses()[3:])
    with pytest.raises(dx.ValidationError, match="unbound index map parameter 'left'"):
        IndexMap(source=CAT, target=TYPE, clauses=clauses)


def test_images_check_the_sorts_of_the_term_and_variable_assignments() -> None:
    meaning = IndexMap(source=CAT, target=TYPE, clauses=_clauses())
    with pytest.raises(ValueError, match="expected an index of source sort 'Cat'"):
        meaning.image(TRUTH)
    with pytest.raises(ValueError, match="variables must belong to source sort 'Cat'"):
        meaning.image(S, {LEFT: TRUTH})
    variable = IndexVariable(name="c", sort=CAT)
    with pytest.raises(ValueError, match="expected an index of target sort 'Type'"):
        meaning.image(variable, {variable: S})
