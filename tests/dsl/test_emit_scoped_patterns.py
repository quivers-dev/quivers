"""The emitter prints scopes, offsets, scoped binder sorts and family weights.

A rule's pattern may bind a scope, ``All(x. M[x])``, and offset a position,
``has(N + 1, ...)``; a rule's static binder may range over the terms of a
scope depth, ``T : Logic.Term[N]``; and a relation signature's weights may
be a family, ``weights : Parameters``. Each prints back as written, and
printing is a fixed point of parsing and printing again.
"""

from __future__ import annotations

import pytest

from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import parse

_SYNTAX = """import std.semiring

object Domain : FinSet 1

syntax Logic
    sorts
        Term : object
        Formula : object
        Name : data
    constructors
        Con : Name -> Term
        Rel : Name, Term, Term -> Formula
        All : (x : Term).Formula -> Formula

deduction Checks[W = std.semiring.Boolean] : Domain -> Domain
    constructor has : Int * Logic.Formula -> Item
    constructor term : Logic.Term -> Item
"""

SCOPE_AND_OFFSET = (
    _SYNTAX
    + "    rule gen : has(N + 1, M[Logic.Term.var(N)]) |- has(N, All(x. M[x]))\n"
)

SCOPED_BINDER = (
    _SYNTAX
    + "    rule pick[T : Logic.Term[N]] : has(N, All(x. M[x])), term(T) |- has(N, M[T])\n"
)

FAMILY_WEIGHTS = """signature Session
    alphabet Input
    family Parameters : Type
    relation answer [algebra=markov]
        input Input
        output Input
        weights : Parameters
"""

CASES = [
    pytest.param(
        SCOPE_AND_OFFSET,
        ("has(N + 1, M[Logic.Term.var(N)])", "All(x. M[x])"),
        id="scope-and-offset",
    ),
    pytest.param(SCOPED_BINDER, ("[T : Logic.Term[N]]",), id="scoped-binder-sort"),
    pytest.param(FAMILY_WEIGHTS, ("weights : Parameters",), id="family-weights"),
]


@pytest.mark.parametrize(("source", "forms"), CASES)
def test_the_form_prints_back_as_written(source: str, forms: tuple[str, ...]) -> None:
    """Print each form as written, at a fixed point of parse and print.

    Parameters
    ----------
    source
        A module using the form.
    forms
        The spellings the printed module must contain.
    """
    emitted = module_to_source(parse(source))
    for form in forms:
        assert form in emitted
    assert module_to_source(parse(emitted)) == emitted
