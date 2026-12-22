"""Classes, matches and conversions modulo permutative laws, against brute force.

The oracle closes a term under every law at every position in both
directions, by breadth-first search over syntactic rewrites, and reads
matches off the closed class. It shares no code with the quotient, which
works on top decompositions and never enumerates a class.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import factorial

import pytest

from quivers.qiec.structural_laws import (
    PatternHole,
    StructuralClassLimit,
    StructuralQuotient,
    StructuralStep,
    StructuralStepError,
)

type Term = str | tuple["Term", ...]
type Pattern = str | PatternHole | tuple["Pattern", ...]

x, y, z = PatternHole(name="x"), PatternHole(name="y"), PatternHole(name="z")
X, Y = PatternHole(name="X"), PatternHole(name="Y")


def fork(left: Pattern, right: Pattern) -> tuple[Pattern, ...]:
    return ("fork", "plain", left, right)


def hyp(label: str) -> tuple[str, str]:
    return ("hyp", label)


OPERATIONS = [("fork", fork(x, y), ("x", "y"))]
EXCHANGE = ("NLP.exchange", fork(x, y), fork(y, x))
ASSOCIATE = ("L.associate", fork(fork(x, y), z), fork(x, fork(y, z)))
CALCULI = {
    "NL": [],
    "NLP": [EXCHANGE],
    "L": [ASSOCIATE],
    "LP": [ASSOCIATE, EXCHANGE],
}


def _match(pattern: Pattern, term: Term, binding: dict[str, Term]) -> bool:
    if isinstance(pattern, PatternHole):
        if pattern.name in binding:
            return binding[pattern.name] == term
        binding[pattern.name] = term
        return True
    if isinstance(pattern, str) or isinstance(term, str):
        return pattern == term
    return len(pattern) == len(term) and all(
        _match(p, t, binding) for p, t in zip(pattern, term, strict=True)
    )


def _fill(pattern: Pattern, binding: dict[str, Term]) -> Term:
    if isinstance(pattern, PatternHole):
        return binding[pattern.name]
    if isinstance(pattern, str):
        return pattern
    return tuple(_fill(item, binding) for item in pattern)


def _rewrites(term: Term, laws: list[tuple[str, Pattern, Pattern]]) -> Iterator[Term]:
    for _, lhs, rhs in laws:
        for source, target in ((lhs, rhs), (rhs, lhs)):
            binding: dict[str, Term] = {}
            if _match(source, term, binding):
                yield _fill(target, binding)
    if isinstance(term, tuple):
        for index, argument in enumerate(term):
            for rewritten in _rewrites(argument, laws):
                yield (*term[:index], rewritten, *term[index + 1 :])


def closure(term: Term, laws: list[tuple[str, Pattern, Pattern]]) -> frozenset[Term]:
    seen = {term}
    frontier = [term]
    while frontier:
        current = frontier.pop()
        for rewritten in _rewrites(current, laws):
            if rewritten not in seen:
                seen.add(rewritten)
                frontier.append(rewritten)
    return frozenset(seen)


def oracle_matches(term: Term, laws: list[tuple[str, Pattern, Pattern]]) -> int:
    """Distinct pairs of argument classes over the members of ``fork(X, Y)``."""
    found = set()
    for member in closure(term, laws):
        binding: dict[str, Term] = {}
        if _match(fork(X, Y), member, binding):
            found.add((closure(binding["X"], laws), closure(binding["Y"], laws)))
    return len(found)


def left_comb(leaves: int) -> Term:
    term: Term = hyp("0")
    for index in range(1, leaves):
        term = fork(term, hyp(str(index)))  # type: ignore[assignment]
    return term


THREE = fork(fork(hyp("a"), hyp("b")), hyp("c"))


@pytest.mark.parametrize("calculus", CALCULI)
def test_class_sizes_and_canonical_members_agree_with_brute_force(
    calculus: str,
) -> None:
    laws = CALCULI[calculus]
    quotient = StructuralQuotient(OPERATIONS, laws)
    members = closure(THREE, laws)
    assert quotient.class_size(THREE) == len(members)
    assert {"NL": 1, "NLP": 4, "L": 2, "LP": 12}[calculus] == len(members)
    canonical = {quotient.canonical(member) for member in members}
    assert len(canonical) == 1
    assert canonical.pop() in members


@pytest.mark.parametrize("calculus", CALCULI)
def test_matches_agree_with_brute_force(calculus: str) -> None:
    laws = CALCULI[calculus]
    quotient = StructuralQuotient(OPERATIONS, laws)
    assert len(quotient.members(fork(X, Y), THREE)) == oracle_matches(THREE, laws)


@pytest.mark.parametrize("leaves", range(2, 6))
def test_lp_classes_and_splits_follow_the_closed_forms(leaves: int) -> None:
    quotient = StructuralQuotient(OPERATIONS, [ASSOCIATE, EXCHANGE])
    term = left_comb(leaves)
    catalan = factorial(2 * (leaves - 1)) // (factorial(leaves) * factorial(leaves - 1))
    assert quotient.class_size(term) == factorial(leaves) * catalan
    assert len(quotient.members(fork(X, Y), term)) == 2**leaves - 2
    if leaves <= 4:
        laws = [ASSOCIATE, EXCHANGE]
        assert len(closure(term, laws)) == factorial(leaves) * catalan
        assert oracle_matches(term, laws) == 2**leaves - 2


def test_equal_labels_keep_both_occurrences() -> None:
    term = fork(hyp("np"), hyp("np"))
    commutative = StructuralQuotient(OPERATIONS, [EXCHANGE])
    matches = commutative.members(fork(X, Y), term)
    assert len(matches) == 2
    assert sorted(
        len(commutative.conversion(term, fork(X, Y), match)) for match in matches
    ) == [0, 1]
    assert len(StructuralQuotient(OPERATIONS, []).members(fork(X, Y), term)) == 1


def test_a_swap_and_its_inverse_give_no_new_match() -> None:
    quotient = StructuralQuotient(OPERATIONS, [EXCHANGE])
    term = fork(hyp("a"), hyp("b"))
    step = StructuralStep(
        law="NLP.exchange", direction="forward", substitution=(), position=()
    )
    swapped = quotient.apply_step(
        term, step.with_(substitution=(("x", hyp("a")), ("y", hyp("b"))))
    )
    back = quotient.apply_step(
        swapped, step.with_(substitution=(("x", hyp("b")), ("y", hyp("a"))))
    )
    assert back == term
    assert len(quotient.members(fork(X, Y), back)) == len(
        quotient.members(fork(X, Y), term)
    )


def test_a_step_its_law_does_not_license_is_refused() -> None:
    quotient = StructuralQuotient(OPERATIONS, [EXCHANGE])
    term = fork(hyp("a"), hyp("b"))
    with pytest.raises(StructuralStepError):
        quotient.apply_step(
            term,
            StructuralStep(
                law="L.associate", direction="forward", substitution=(), position=()
            ),
        )
    with pytest.raises(StructuralStepError):
        quotient.apply_step(
            term,
            StructuralStep(
                law="NLP.exchange",
                direction="forward",
                substitution=(("x", hyp("b")), ("y", hyp("a"))),
                position=(),
            ),
        )
    with pytest.raises(StructuralStepError):
        quotient.apply_step(
            term,
            StructuralStep(
                law="NLP.exchange",
                direction="forward",
                substitution=(("x", hyp("a")), ("y", hyp("b"))),
                position=(1,),
            ),
        )


def test_the_class_limit_stops_with_the_class_and_the_limit() -> None:
    quotient = StructuralQuotient(OPERATIONS, [ASSOCIATE, EXCHANGE], class_limit=10)
    with pytest.raises(StructuralClassLimit, match="10"):
        quotient.class_size(left_comb(5))
