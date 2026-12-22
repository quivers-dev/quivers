"""Classes, matches and conversions modulo permutative laws, against brute force.

The oracle closes a term under every law at every position in both
directions, by breadth-first search over syntactic rewrites, and reads
matches off the closed class. It shares no code with the quotient, which
works on top decompositions and never enumerates a class.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import factorial
from random import Random
from typing import cast

import pytest

from quivers.qiec.structural_laws import (
    PatternHole,
    StructuralClassLimit,
    StructuralQuotient,
    StructuralStep,
    StructuralStepError,
    Term,
    _Part,
    _Structure,
)

type Pattern = str | PatternHole | tuple["Pattern", ...]

x, y, z = PatternHole(name="x"), PatternHole(name="y"), PatternHole(name="z")
X, Y = PatternHole(name="X"), PatternHole(name="Y")


def fork(left: Pattern, right: Pattern) -> tuple[Pattern, ...]:
    return ("fork", "plain", left, right)


def hyp(label: str) -> tuple[str, str]:
    return ("hyp", label)


def node(left: Term, right: Term) -> Term:
    return ("fork", "plain", left, right)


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
    if not isinstance(pattern, tuple) or not isinstance(term, tuple):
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
        term = node(term, hyp(str(index)))
    return term


THREE = node(node(hyp("a"), hyp("b")), hyp("c"))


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
    term = node(hyp("np"), hyp("np"))
    commutative = StructuralQuotient(OPERATIONS, [EXCHANGE])
    matches = commutative.members(fork(X, Y), term)
    assert len(matches) == 2
    assert sorted(
        len(commutative.conversion(term, fork(X, Y), match)) for match in matches
    ) == [0, 1]
    assert len(StructuralQuotient(OPERATIONS, []).members(fork(X, Y), term)) == 1


def test_a_swap_and_its_inverse_give_no_new_match() -> None:
    quotient = StructuralQuotient(OPERATIONS, [EXCHANGE])
    term = node(hyp("a"), hyp("b"))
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
    term = node(hyp("a"), hyp("b"))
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


# -- recognized associativity and commutativity --------------------------
#
# A binary operation whose laws are its associativity and commutativity
# has its canonical members computed by flattening and sorting, its
# decompositions generated as splits of the flattened arguments, and its
# normalizations as rotations and adjacent exchanges. The same laws read
# as arbitrary permutative equations go through enumeration; the two must
# agree class for class, and both must agree with the closure.

ASSOCIATE_BACKWARD = ("L.associate", fork(x, fork(y, z)), fork(fork(x, y), z))
LEFT_EXCHANGE = (
    "N.left_exchange",
    fork(x, fork(y, z)),
    fork(y, fork(x, z)),
)


def _enumerating(quotient: StructuralQuotient) -> StructuralQuotient:
    """The same quotient with no operation recognized."""
    quotient._structures = {}  # noqa: SLF001
    return quotient


def _random_term(random: Random, leaves: list[Term]) -> Term:
    if len(leaves) == 1:
        return leaves[0]
    cut = random.randrange(1, len(leaves))
    return node(_random_term(random, leaves[:cut]), _random_term(random, leaves[cut:]))


def _terms(count: int) -> list[Term]:
    random = Random(7)
    found = []
    for _ in range(count):
        size = random.randrange(2, 6)
        leaves: list[Term] = [hyp(random.choice("abcd")) for _ in range(size)]
        random.shuffle(leaves)
        found.append(_random_term(random, leaves))
    return found


def oracle_pattern_matches(
    pattern: Pattern, term: Term, laws: list[tuple[str, Pattern, Pattern]]
) -> set[tuple[frozenset[Term], ...]]:
    """The tuples of argument classes over the members a pattern meets."""
    found = set()
    for member in closure(term, laws):
        binding: dict[str, Term] = {}
        if _match(pattern, member, binding):
            found.add(tuple(closure(binding[name], laws) for name in sorted(binding)))
    return found


RECOGNIZED = {
    "NLP": [EXCHANGE],
    "L": [ASSOCIATE],
    "L backward": [ASSOCIATE_BACKWARD],
    "LP": [ASSOCIATE, EXCHANGE],
    "LP backward": [EXCHANGE, ASSOCIATE_BACKWARD],
}
PATTERNS = [
    fork(X, Y),
    fork(X, ("hyp", Y)),
    fork(("hyp", Y), X),
    fork(X, fork(Y, PatternHole(name="Z"))),
    fork(X, ("fork", PatternHole(name="M"), Y, PatternHole(name="Z"))),
    ("fork", PatternHole(name="M"), X, ("hyp", Y)),
]


@pytest.mark.parametrize("calculus", RECOGNIZED)
def test_recognized_operations_are_recognized(calculus: str) -> None:
    quotient = StructuralQuotient(OPERATIONS, RECOGNIZED[calculus])
    assert set(quotient._structures) == {"fork"}  # noqa: SLF001
    assert not StructuralQuotient(
        OPERATIONS, [*RECOGNIZED[calculus], LEFT_EXCHANGE]
    )._structures  # noqa: SLF001


@pytest.mark.parametrize("calculus", RECOGNIZED)
def test_sorted_canonical_members_name_the_closed_classes(calculus: str) -> None:
    laws = RECOGNIZED[calculus]
    quotient = StructuralQuotient(OPERATIONS, laws)
    for term in _terms(12):
        members = closure(term, laws)
        canonical = {quotient.canonical(member) for member in members}
        assert len(canonical) == 1
        assert canonical.pop() in members
        for member in members:
            quotient.normalization(member)


@pytest.mark.parametrize("calculus", RECOGNIZED)
def test_generated_splits_agree_with_enumeration_and_the_closure(calculus: str) -> None:
    laws = RECOGNIZED[calculus]
    for term in _terms(12):
        recognized = StructuralQuotient(OPERATIONS, laws)
        enumerated = _enumerating(StructuralQuotient(OPERATIONS, laws))
        assert recognized.class_size(term) == enumerated.class_size(term)
        assert recognized.class_size(term) == len(closure(term, laws))
        for pattern in PATTERNS:
            found = recognized.members(pattern, term)
            assert len(found) == len(enumerated.members(pattern, term))
            classes = {
                tuple(
                    closure(cast(Term, value), laws)
                    for _, value in sorted(match.bindings)
                )
                for match in found
            }
            assert classes == oracle_pattern_matches(pattern, term, laws)
            for match in found:
                recognized.conversion(term, pattern, match)


def test_a_split_lost_from_generation_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation caught: a generator that drops a split disagrees with the closure."""
    split = StructuralQuotient._split  # noqa: SLF001

    def fewer(
        self: StructuralQuotient,
        structure: _Structure,
        term: Term,
        first: _Part,
        second: _Part,
    ) -> list[tuple[str, tuple[Term, ...]]]:
        return split(self, structure, term, first, second)[:-1]

    monkeypatch.setattr(StructuralQuotient, "_split", fewer)
    laws = [ASSOCIATE, EXCHANGE]
    term = left_comb(4)
    quotient = StructuralQuotient(OPERATIONS, laws)
    assert len(quotient.members(fork(X, Y), term)) != oracle_matches(term, laws)


def test_an_unsorted_canonical_member_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation caught: flattening without sorting leaves a class two canonical members."""
    monkeypatch.setattr(
        StructuralQuotient,
        "_sorted",
        lambda self, structure, arguments: self._nested(  # noqa: SLF001
            structure.operation,
            self._leaves(structure.operation, arguments),  # noqa: SLF001
        ),
    )
    laws = [ASSOCIATE, EXCHANGE]
    quotient = StructuralQuotient(OPERATIONS, laws)
    term = node(hyp("b"), hyp("a"))
    assert len({quotient.canonical(member) for member in closure(term, laws)}) == 2


@pytest.mark.parametrize("leaves", [8, 12, 16])
def test_a_leaf_pattern_meets_a_large_class_in_linear_work(leaves: int) -> None:
    """Picking one argument out of an associative and commutative class
    generates one split per distinct argument, not every split: the class
    of 16 arguments has 65534 splits and a limit of 100 does not stop it."""
    quotient = StructuralQuotient(OPERATIONS, [ASSOCIATE, EXCHANGE], class_limit=100)
    term = left_comb(leaves)
    assert len(quotient.members(fork(X, ("hyp", Y)), term)) == leaves
    with pytest.raises(StructuralClassLimit):
        quotient.members(fork(X, Y), term)


def _work(quotient: StructuralQuotient, leaves: int) -> int:
    """The quotient's work units to pick each hypothesis out of a context."""
    spent = [0]

    def spend() -> None:
        spent[0] += 1

    term = left_comb(leaves)
    pick = fork(X, ("hyp", Y))
    with quotient.metered(spend):
        for match in quotient.members(pick, term):
            quotient.conversion(term, pick, match)
    return spent[0]


@pytest.mark.parametrize(
    ("calculus", "degree", "sizes"),
    [("LP", 3, (16, 32)), ("L", 2, (16, 32, 64)), ("NLP", 1, (16, 32, 64))],
)
def test_picking_a_hypothesis_costs_polynomial_work(
    calculus: str, degree: int, sizes: tuple[int, ...]
) -> None:
    """Doubling the context multiplies the work of matching and converting by
    at most ``2 ** degree``: n matches, each converted by O(n^2) adjacent
    exchanges under exchange and associativity, O(n) rotations under
    associativity alone, and one exchange under exchange alone."""
    laws = CALCULI[calculus]
    work = [
        _work(StructuralQuotient(OPERATIONS, laws, class_limit=10**9), leaves)
        for leaves in sizes
    ]
    assert all(later <= 2**degree * earlier for earlier, later in zip(work, work[1:]))


def test_enumerating_the_class_is_exponential() -> None:
    """Mutation caught: the same laws read as arbitrary equations enumerate
    the class, and the work at six hypotheses already exceeds the
    recognized work at thirty-two."""
    laws = [ASSOCIATE, EXCHANGE]
    recognized = _work(StructuralQuotient(OPERATIONS, laws), 32)
    enumerated = _work(_enumerating(StructuralQuotient(OPERATIONS, laws)), 6)
    assert enumerated > recognized
