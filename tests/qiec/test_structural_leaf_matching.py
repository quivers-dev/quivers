"""The cost and the results of matching a leaf pattern modulo commutativity and associativity.

A premise such as ``take(X, with(given(X), R))`` picks one hypothesis out
of a context that is a multiset. Its leaf pattern ``given(X)`` can only be
one leaf, and once ``X`` is bound it fixes the leaf. Matching should then
cost about the context's size. Building every split of the context first,
and testing the leaf afterwards, costs the size squared per match, and a
derivation that consumes its hypotheses one at a time pays that once per
row: cubic in the context.

The work is counted in the quotient's steps, the units a run's fuel pays.
Each test checks the count against a bound that grows linearly, and the
mutation tests check that the eager form exceeds that bound. A further
test checks that the leaf-first form returns the same matches, in the same
order, as the eager form.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from random import Random

import pytest

from quivers.qiec.structural_laws import (
    PatternHole,
    StructuralQuotient,
    Term,
    TermPattern,
    _Part,
    _Structure,
    _Witness,
)

x, y, z = PatternHole(name="x"), PatternHole(name="y"), PatternHole(name="z")
X, Y, R = PatternHole(name="X"), PatternHole(name="Y"), PatternHole(name="R")

OPERATIONS = [("with", ("with", x, y), ("x", "y"))]
ASSOCIATE = ("associate", ("with", ("with", x, y), z), ("with", x, ("with", y, z)))
EXCHANGE = ("exchange", ("with", x, y), ("with", y, x))


def _with(left: TermPattern, right: TermPattern) -> TermPattern:
    """The operation applied to two patterns.

    Parameters
    ----------
    left, right : TermPattern
        Its arguments.

    Returns
    -------
    TermPattern
        The application.
    """
    return ("with", left, right)


def _key(index: int) -> Term:
    """A hypothesis key.

    Parameters
    ----------
    index : int
        The key's number.

    Returns
    -------
    Term
        The key.
    """
    return ("k", str(index))


def _context(size: int) -> Term:
    """A context of ``size`` hypotheses, built left-nested.

    Parameters
    ----------
    size : int
        At least two.

    Returns
    -------
    Term
        ``with(... with(given(k0), given(k1)) ..., given(k{size-1}))``.
    """
    term: Term = ("given", _key(0))
    for index in range(1, size):
        term = ("with", term, ("given", _key(index)))
    return term


def _quotient() -> StructuralQuotient:
    """The quotient by commutativity and associativity.

    Returns
    -------
    StructuralQuotient
        A fresh quotient, with empty caches.
    """
    return StructuralQuotient(OPERATIONS, [ASSOCIATE, EXCHANGE], 10**9)


type _Case = Callable[[int], tuple[TermPattern, Term]]

CASES: dict[str, _Case] = {
    "a key bound in the same premise": lambda size: (
        ("take", X, _with(("given", X), R)),
        ("take", _key(size // 2), _context(size)),
    ),
    "a key bound with the leaf second": lambda size: (
        ("take", X, _with(R, ("given", X))),
        ("take", _key(size // 2), _context(size)),
    ),
    "two keys": lambda size: (
        ("take", X, Y, _with(("given", X), _with(("given", Y), R))),
        ("take", _key(1), _key(size - 2), _context(size)),
    ),
}
"""Premises whose leaf patterns are fixed by variables they bind."""


def _steps(quotient: StructuralQuotient, pattern: TermPattern, term: Term) -> int:
    """The quotient steps one match of a pattern against a term spends.

    Parameters
    ----------
    quotient : StructuralQuotient
        The quotient.
    pattern : TermPattern
        The premise.
    term : Term
        The item.

    Returns
    -------
    int
        The number of steps.
    """
    spent = [0]

    def spend() -> None:
        """Count one step."""
        spent[0] += 1

    with quotient.metered(spend):
        matches = quotient.members(pattern, term)
    assert len(matches) == 1
    return spent[0]


def _linear(case: _Case) -> bool:
    """Whether a case's steps stay within a linear bound up to 64 hypotheses.

    Parameters
    ----------
    case : _Case
        The premise and item at each size.

    Returns
    -------
    bool
        True when matching at 64 hypotheses spends at most five times
        the steps at 16; a linear cost spends four times, a quadratic one
        sixteen.
    """
    small = _steps(_quotient(), *case(16))
    large = _steps(_quotient(), *case(64))
    return large <= 5 * small


@pytest.mark.parametrize("label", sorted(CASES))
def test_a_fixed_leaf_costs_the_context_size(label: str) -> None:
    """A leaf a bound variable fixes is matched in steps linear in the
    context's size."""
    assert _linear(CASES[label])


def test_steps_at_one_size_are_pinned() -> None:
    """The step count of the first case at 32 hypotheses is pinned, so a
    change in the matcher's cost shows up as a change here."""
    assert _steps(_quotient(), *CASES["a key bound in the same premise"](32)) == 333


def _eager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore the eager form: every split built before the leaf is tested,
    and the occurrences of a variable compared only once a match is whole.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The fixture that undoes the patch.
    """

    def every_split(
        self: StructuralQuotient,
        structure: _Structure,
        term: Term,
        _pattern: TermPattern,
        parts: tuple[_Part, _Part],
        _binding: dict[str, Term],
        **_options: bool | Mapping[str, tuple[str, ...]] | None,
    ) -> tuple[tuple[tuple[str, tuple[Term, ...]], Term], ...]:
        """The eager candidates: every admitted split, whatever the leaf.

        Parameters
        ----------
        self : StructuralQuotient
            The quotient.
        structure : _Structure
            The operation's structure.
        term : Term
            The class.
        _pattern : TermPattern
            The pattern, which the eager form does not read.
        parts : tuple of _Part and _Part
            What the pattern's arguments admit.
        _binding : dict of str to Term
            The binding, which the eager form does not read.
        **_options : bool or Mapping or None
            ``canonical_variables`` and ``peers``, which it does not read.

        Returns
        -------
        tuple of tuple of decomposition and Term
            Every admitted split, as `_ordered_splits` builds them.
        """
        return self._ordered_splits(structure, term, *parts)

    monkeypatch.setattr(StructuralQuotient, "_leaf_splits", every_split)
    monkeypatch.setattr(StructuralQuotient, "_agrees", lambda *_: True)


@pytest.mark.parametrize("label", sorted(CASES))
def test_mutation_the_eager_form_exceeds_the_bound(
    label: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation caught: the eager form spends superlinear steps, so the
    bound above refuses it."""
    _eager(monkeypatch)
    assert not _linear(CASES[label])


def _random_patterns(seed: int) -> Iterator[tuple[TermPattern, Term]]:
    """Premises with leaf patterns, bound and unbound, against small contexts.

    Parameters
    ----------
    seed : int
        The generator's seed.

    Yields
    ------
    tuple of TermPattern and Term
        A premise and an item.
    """
    random = Random(seed)
    for _ in range(40):
        size = random.randint(2, 6)
        keys = [random.randint(0, 3) for _ in range(size)]
        context: Term = ("given", _key(keys[0]))
        for key in keys[1:]:
            context = ("with", context, ("given", _key(key)))
        bound = _key(random.choice(keys + [9]))
        leaf: TermPattern = ("given", random.choice((X, Y)))
        body = random.choice(
            (
                _with(leaf, R),
                _with(R, leaf),
                _with(leaf, ("given", Y)),
                _with(leaf, _with(("given", X), R)),
                _with(_with(R, ("given", Y)), leaf),
            )
        )
        yield ("take", X, body), ("take", bound, context)


type _Found = tuple[
    Term, tuple[tuple[str, Term], ...], tuple[Term, ...], _Witness | None
]


def _matches(pattern: TermPattern, term: Term) -> tuple[_Found, ...]:
    """Every match under a fresh quotient, field by field.

    A match holds its witness by identity, so two runs are compared on the
    witness's value.

    Parameters
    ----------
    pattern : TermPattern
        The premise.
    term : Term
        The item.

    Returns
    -------
    tuple of tuple
        Each match's member, bindings, labelled values and witness.
    """
    return tuple(
        (match.member, match.bindings, match.labelled, match.witness)
        for match in _quotient().members(pattern, term)
    )


def test_the_leaf_first_form_finds_the_eager_matches_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching a leaf first skips only decompositions the full match
    refuses: matches, members, bindings and witnesses are those of the
    eager form, in the same order."""
    cases = list(_random_patterns(14))
    leaf_first = [_matches(pattern, term) for pattern, term in cases]
    _eager(monkeypatch)
    eager = [_matches(pattern, term) for pattern, term in cases]
    assert leaf_first == eager
    assert any(len(found) > 1 for found in leaf_first)
    assert any(not found for found in leaf_first)
