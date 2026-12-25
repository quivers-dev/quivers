"""What a body calls and installs is found by one walk of it."""

from __future__ import annotations

import pytest

import quivers.qiec.module as module_language
from quivers.dsl import Compiler, parse
from quivers.qiec import dumps
from quivers.qiec.module import (
    NamedComputation,
    called_computations,
    installed_handlers,
)
from quivers.qiec.terms import Computation

SOURCE = """effect Ask
    ask : Real

instance asking : Ask

handler answered for Ask : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    ask resumes 1 =>
        let answer <- one()
        resume(answer)

define one() : Real !{} =
    return 1.0

define two() : Real !{asking} =
    let a <- one()
    let b <- perform asking.ask()
    return a + b

define asked() : Real !{} =
    handle asking with answered in
        two()
"""


def _computations() -> dict[str, NamedComputation]:
    """The checked computations of `SOURCE`, by name.

    Returns
    -------
    dict[str, NamedComputation]
        The computations.
    """
    module = Compiler(parse(SOURCE)).qiec_module
    assert module is not None
    return {item.name: item for item in module.computations}


def test_a_body_reports_its_calls_and_its_handlers() -> None:
    found = _computations()
    assert called_computations(found["one"].body) == frozenset()
    assert called_computations(found["two"].body) == {found["one"].id}
    assert installed_handlers(found["two"].body) == frozenset()
    assert called_computations(found["asked"].body) == {found["two"].id}
    assert len(installed_handlers(found["asked"].body)) == 1


def test_a_body_is_walked_once_for_both_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = _computations()
    body = found["two"].body.with_()
    walked: list[Computation] = []
    children = module_language._structural_children

    def counted(term: Computation) -> tuple[Computation, ...]:
        """Record a visit and make it.

        Parameters
        ----------
        term : Computation
            The term visited.

        Returns
        -------
        tuple[Computation, ...]
            Its subcomputations.
        """
        walked.append(term)
        return children(term)

    monkeypatch.setattr(module_language, "_structural_children", counted)
    first = called_computations(body)
    visits = len(walked)
    assert visits > 1
    assert installed_handlers(body) == frozenset()
    assert called_computations(body) == first
    assert len(walked) == visits


def test_what_a_body_keeps_is_not_part_of_it() -> None:
    found = _computations()
    body, other = found["two"].body, found["asked"].body
    fresh = body.with_()
    assert called_computations(body)
    assert body == fresh
    assert hash(body) == hash(fresh)
    assert dumps(body) == dumps(fresh)
    assert called_computations(other) != called_computations(body)
