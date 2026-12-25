"""When an extension keeps the equality of the terms it inherits.

`reflects_equality` claims it under three conditions. A search over small
random equation sets decides equality by brute force on both sides, among
all terms up to a size, and looks for two inherited terms that only the
extension equates. It must find none where a claim is made, and it must
find one for each of two weaker conditions, which shows that it can.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Iterable

import didactic.api as dx
import pytest

from quivers.core.laws import Assumed, Proved
from quivers.structural.conservativity import added_constructors, reflects_equality
from quivers.structural.patterns import (
    Metavariable,
    PatternApplication,
    PatternArgument,
    PatternError,
    PatternVariable,
)
from quivers.structural.rewriting import (
    Equation,
    EquationalTheory,
    RewriteError,
    check_theory,
    make_equation,
)
from quivers.structural.signature import (
    BoundVariable,
    Constructor,
    InheritedSort,
    Signature,
    Sort,
)

type Tree = tuple[str | "Tree", ...]


class Case(dx.Model):
    """An extension: its signature and the constructors a search uses.

    Parameters
    ----------
    signature : Signature
        The extension, with its base.
    base : tuple of str
        The base constructors.
    """

    signature: Signature
    base: tuple[str, ...]


def extension(base: Iterable[Constructor], added: Iterable[Constructor]) -> Case:
    """An extension of every sort of a base signature.

    Parameters
    ----------
    base : Iterable of Constructor
        The base constructors.
    added : Iterable of Constructor
        The added ones, over the primed sorts.

    Returns
    -------
    Case
        The signature with a copy of each base constructor.
    """
    base = tuple(base)
    sorts = tuple(dict.fromkeys(c.codomain for c in base))
    copies = tuple(
        Constructor(
            name=f"{c.codomain}'.{c.name}",
            domain=tuple(f"{sort}'" for sort in c.domain),
            codomain=f"{c.codomain}'",
            scopes=tuple(
                tuple(
                    BoundVariable(name=v.name, sort=f"{v.sort}'", annotation=None)
                    for v in scope
                )
                for scope in c.scopes
            ),
            copies=c.name,
        )
        for c in base
    )
    return Case(
        signature=Signature(
            name="S",
            sorts_t=(
                *(Sort(name=sort, kind="object") for sort in sorts),
                *(Sort(name=f"{s}'", kind="object", extends=s) for s in sorts),
            ),
            constructors_t=(*base, *copies, *added),
            inherited=tuple(InheritedSort(sort=sort, owner="A") for sort in sorts),
        ),
        base=tuple(c.name for c in base),
    )


def _constructor(name: str, *domain: str, into: str = "F") -> Constructor:
    """A constructor that binds nothing."""
    return Constructor(name=name, domain=domain, codomain=into)


PLAIN = extension(
    (_constructor("a"), _constructor("b"), _constructor("k", "F", "F")),
    (_constructor("all", "F'", into="F'"),),
)
"""A sort with two constants and a binary constructor, and one unary addition."""

EMPTY = extension(
    (
        _constructor("a"),
        _constructor("b"),
        _constructor("j", "E"),
        _constructor("k", "E", "F"),
        _constructor("e", "E", into="E"),
    ),
    (_constructor("new", into="E'"),),
)
"""A sort ``E`` with no closed term, and an addition that gives it one."""


def universe(
    signature: Signature, sorts: Iterable[str], bound: int
) -> dict[str, dict[Tree, int]]:
    """Every closed term of some sorts up to a size, with its size.

    Parameters
    ----------
    signature : Signature
        The signature.
    sorts : Iterable of str
        The sorts.
    bound : int
        The largest number of constructors.

    Returns
    -------
    dict of str to dict of Tree to int
        The terms of each sort.
    """
    found: dict[str, dict[Tree, int]] = {sort: {} for sort in sorts}
    for size in range(1, bound + 1):
        for constructor in signature.constructors_t:
            if constructor.codomain not in found:
                continue
            pools = [
                [item for item in found[sort].items() if item[1] < size]
                for sort in constructor.domain
            ]
            for chosen in itertools.product(*pools):
                if 1 + sum(count for _, count in chosen) == size:
                    tree = (constructor.name, *(term for term, _ in chosen))
                    found[constructor.codomain][tree] = size
    return found


def instance(pattern: PatternArgument, values: dict[str, Tree]) -> Tree:
    """A pattern with its metavariables, which take no arguments, replaced."""
    if isinstance(pattern, Metavariable):
        return values[pattern.name]
    assert isinstance(pattern, PatternApplication)
    return (pattern.op, *(instance(argument, values) for argument in pattern.args))


def classes(
    signature: Signature, sorts: Iterable[str], equations: list[Equation], bound: int
) -> Callable[[Tree], Tree]:
    """Equality by equations among the terms up to a size, by exhaustion.

    Parameters
    ----------
    signature : Signature
        The signature.
    sorts : Iterable of str
        The sorts whose terms count.
    equations : list of Equation
        The equations between them.
    bound : int
        The largest size of a term in a derivation.

    Returns
    -------
    Callable[[Tree], Tree]
        The representative of a term's class.
    """
    terms = universe(signature, sorts, bound)
    parent = {term: term for pool in terms.values() for term in pool}

    def find(term: Tree) -> Tree:
        while parent[term] != term:
            parent[term] = parent[parent[term]]
            term = parent[term]
        return term

    for equation in equations:
        names = list(equation.metas)
        pools = [terms[equation.metas[name].result] for name in names]
        for chosen in itertools.product(*pools):
            values = dict(zip(names, chosen, strict=True))
            left = instance(equation.left, values)
            right = instance(equation.right, values)
            if left in parent and right in parent:
                parent[find(left)] = find(right)
    joined = True
    while joined:
        joined = False
        seen: dict[Tree, Tree] = {}
        for term in parent:
            key = (term[0], *(find(child) for child in term[1:]))
            other = seen.setdefault(key, term)
            if find(other) != find(term):
                parent[find(other)] = find(term)
                joined = True
    return find


def primed(node: PatternArgument, signature: Signature) -> PatternArgument:
    """The image of a base pattern at the extending sorts."""
    if not isinstance(node, PatternApplication):
        return node
    sort = signature.constructors[node.op].codomain
    return PatternApplication(
        op=f"{sort}'.{node.op}",
        args=tuple(primed(argument, signature) for argument in node.args),
    )


def identified(
    case: Case, inherited: list[Equation], images: list[Equation], own: list[Equation]
) -> tuple[Tree, Tree] | None:
    """Two inherited terms that only the extension equates, if any are found.

    Parameters
    ----------
    case : Case
        The extension.
    inherited, images, own : list of Equation
        The base equations, their images, and the added equations.

    Returns
    -------
    tuple of Tree and Tree or None
        The two terms. The base is searched to a larger size than the
        extension, so a base derivation through larger terms is not
        mistaken for its absence.
    """
    old = [s.sort for s in case.signature.inherited]
    new = [f"{sort}'" for sort in old]
    before = classes(case.signature, old, inherited, 7)
    after = classes(case.signature, new, [*images, *own], 5)

    def image(term: Tree) -> Tree:
        sort = case.signature.constructors[str(term[0])].codomain
        return (f"{sort}'.{term[0]}", *(image(child) for child in term[1:]))

    for pool in universe(case.signature, old, 3).values():
        for left, right in itertools.combinations(pool, 2):
            if before(left) != before(right) and after(image(left)) == after(
                image(right)
            ):
                return left, right
    return None


def random_side(
    rng: random.Random, signature: Signature, sort: str, names: list[str], size: int
) -> PatternArgument:
    """A random pattern over some constructors and three metavariables."""
    options = [
        c for c in signature.constructors_t if c.name in names and c.codomain == sort
    ]
    options = [c for c in options if size > 1 or not c.domain]
    if not options or rng.random() < 0.3:
        return Metavariable(name=rng.choice("XY") + sort.strip("'"))
    chosen = rng.choice(options)
    return PatternApplication(
        op=chosen.name,
        args=tuple(
            random_side(rng, signature, inner, names, size - 1)
            for inner in chosen.domain
        ),
    )


def random_equations(
    rng: random.Random, case: Case, names: list[str], sort: str, inherited: bool
) -> list[Equation]:
    """One or two random equations that `make_equation` accepts."""
    found: list[Equation] = []
    oriented = rng.random() < 0.5
    wanted = rng.randint(1, 2)
    while len(found) < wanted:
        left, right = (
            random_side(rng, case.signature, sort, names, 3) for _ in range(2)
        )
        equation = made(f"e{len(found)}", left, right, case, oriented, inherited)
        if equation is not None and left != right:
            found.append(equation)
    return found


def made(
    name: str,
    left: PatternArgument,
    right: PatternArgument,
    case: Case,
    oriented: bool,
    inherited: bool,
) -> Equation | None:
    """An equation, or ``None`` when its sides do not make one."""
    if isinstance(left, Metavariable) or not isinstance(
        right, PatternApplication | Metavariable
    ):
        return None
    assert isinstance(left, PatternApplication)
    try:
        equation = make_equation(name, left, right, case.signature, oriented=oriented)
    except PatternError, RewriteError:
        return None
    return equation.with_(inherited=inherited)


def images_of(case: Case, equations: list[Equation]) -> list[Equation]:
    """The images of base equations, as an extension copies them."""
    found = [
        made(
            f"image.{e.name}",
            primed(e.left, case.signature),
            primed(e.right, case.signature),
            case,
            e.oriented,
            True,
        )
        for e in equations
    ]
    assert None not in found
    return [e for e in found if e is not None]


def claimed(case: Case, equations: list[Equation]) -> bool | None:
    """Whether the claim is made, or ``None`` for a refused theory."""
    try:
        report = check_theory(
            EquationalTheory(
                signature=case.signature,
                rules=tuple(e for e in equations if e.oriented),
                laws=tuple(e for e in equations if not e.oriented),
            )
        )
    except RewriteError:
        return None
    found = reflects_equality(case.signature, equations, report, typed=False)
    assert (found.claim is None) == bool(found.obstacle)
    return found.claim is not None


def both_sides_have_an_addition(case: Case, equations: list[Equation]) -> bool:
    """The condition that each added equation has an addition on both sides."""
    added = added_constructors(case.signature)

    def mentions(node: PatternArgument) -> bool:
        return isinstance(node, PatternApplication) and (
            node.op in added or any(mentions(argument) for argument in node.args)
        )

    return all(
        mentions(e.left) and mentions(e.right) for e in equations if not e.inherited
    )


@pytest.mark.parametrize("case", [PLAIN, EMPTY], ids=["plain", "empty sort"])
def test_no_claimed_extension_identifies_inherited_terms(case: Case) -> None:
    rng = random.Random(20261224)
    new = [c.name for c in case.signature.constructors_t if c.name not in case.base]
    granted = refuted = 0
    for _ in range(400):
        base = random_equations(rng, case, list(case.base), "F", True)
        # Half of the inherited sets drop a metavariable, and half of the
        # added ones have an addition on both sides of every equation, where
        # the conditions are easiest to get wrong.
        while rng.random() < 0.5 and not any(
            isinstance(e.right, Metavariable) for e in base
        ):
            base = random_equations(rng, case, list(case.base), "F", True)
        images = images_of(case, base)
        own = (
            random_equations(rng, case, new, "F'", False) if rng.random() < 0.8 else []
        )
        while rng.random() < 0.5 and not both_sides_have_an_addition(case, own):
            own = random_equations(rng, case, new, "F'", False)
        # The two sets together, named apart.
        own = [e.with_(name=f"own.{e.name}") for e in own]
        equations = [*base, *images, *own]
        verdict = claimed(case, equations)
        pair = identified(case, base, images, own)
        if verdict:
            granted += 1
            assert pair is None, [e.text(case.signature) for e in equations]
        elif pair is not None:
            refuted += 1
    assert granted >= 30
    assert refuted >= 30


def _node(op: str, *args: PatternArgument) -> PatternApplication:
    """A constructor applied to patterns."""
    return PatternApplication(op=op, args=args)


X, Y, M, Z = (Metavariable(name=name) for name in "XYMZ")


def _theory(
    case: Case,
    base: list[tuple[PatternArgument, PatternArgument]],
    own: list[tuple[PatternArgument, PatternArgument]],
    oriented: bool = False,
) -> tuple[list[Equation], list[Equation], list[Equation]]:
    """The base equations, their images and the added ones."""
    old = [made(f"old{i}", l, r, case, oriented, True) for i, (l, r) in enumerate(base)]
    new = [made(f"new{i}", l, r, case, oriented, False) for i, (l, r) in enumerate(own)]
    assert None not in old and None not in new
    kept = [e for e in old if e is not None]
    return kept, images_of(case, kept), [e for e in new if e is not None]


def test_every_small_extension_of_a_dropping_equation_is_judged_soundly() -> None:
    """All added laws between two small sides with an addition, over each
    inherited law that drops one argument of ``k``. An addition on both
    sides does not suffice there, and the claim is still made for some."""
    plain = [X, Y]
    boxed = [_node("all", side) for side in plain]
    pairs = [_node("F'.k", *two) for two in itertools.product(plain, plain)]
    sides = [
        *boxed,
        *(_node("all", side) for side in (*boxed, *pairs)),
        *(_node("F'.k", box, side) for box in boxed for side in plain),
        *(_node("F'.k", side, box) for box in boxed for side in plain),
    ]
    granted = refuted = 0
    for kept in plain:
        for left, right in itertools.combinations(sides, 2):
            old, images, new = _theory(
                PLAIN, [(_node("k", X, Y), kept)], [(left, right)]
            )
            assert both_sides_have_an_addition(PLAIN, new)
            pair = identified(PLAIN, old, images, new)
            if claimed(PLAIN, [*old, *images, *new]):
                granted += 1
                assert pair is None, new[0].text(PLAIN.signature)
            else:
                refuted += pair is not None
    assert granted >= 20
    assert refuted >= 20


COLLAPSING = {
    # K(M, X) = X drops M, so the addition enters from the right.
    "an inherited equation that drops a metavariable": (
        PLAIN,
        [(_node("k", M, X), X)],
        [(_node("F'.k", _node("all", Z), X), _node("F'.k", X, _node("all", Z)))],
    ),
    # No term of the base has an E, and the extension has one.
    "an extended sort with no term": (
        EMPTY,
        [(_node("k", M, X), X), (_node("k", M, X), _node("j", M))],
        [],
    ),
    "an added equation over inherited constructors": (
        PLAIN,
        [],
        [(_node("F'.k", X, Y), X)],
    ),
}


@pytest.mark.parametrize("name", COLLAPSING)
def test_an_extension_that_identifies_inherited_terms_gets_no_claim(name: str) -> None:
    case, base, own = COLLAPSING[name]
    old, images, new = _theory(case, base, own)
    assert identified(case, old, images, new) is not None
    assert claimed(case, [*old, *images, *new]) is False


def test_each_condition_grants_the_claim() -> None:
    box = _node("all", X)
    dropping = [(_node("k", M, X), X)]
    keeping = [(_node("k", X, Y), _node("k", Y, X))]
    headed = [(_node("all", _node("all", X)), box)]
    inside = [(_node("F'.k", box, Y), _node("F'.k", Y, box))]
    rewritten = [(_node("all", _node("all", X)), X)]
    for base, own, oriented, expected in (
        (dropping, headed, False, True),
        (keeping, inside, False, True),
        (dropping, inside, False, False),
        (dropping, rewritten, True, True),
        (keeping, rewritten, False, False),
    ):
        old, images, new = _theory(PLAIN, base, own, oriented)
        assert claimed(PLAIN, [*old, *images, *new]) is expected


def test_an_addition_inside_a_metavariables_argument_does_not_count() -> None:
    """``M[all(X)]`` has no ``all`` when ``M`` ignores its argument."""
    case = extension(
        (
            _constructor("a"),
            _constructor("b"),
            Constructor(
                name="lam",
                domain=("F", "F"),
                codomain="F",
                scopes=((BoundVariable(name="x", sort="F", annotation=None),), ()),
            ),
        ),
        (_constructor("all", "F'", into="F'"),),
    )
    under = Metavariable(name="M", args=(PatternVariable(sort="F'", index=0),))
    left = _node("F'.lam", under, _node("all", X))
    right = Metavariable(name="M", args=(_node("all", X),))
    beta = made("beta", left, right, case, False, False)
    assert beta is not None
    assert claimed(case, [beta]) is False


def test_the_evidence_is_an_assumption_when_termination_is_one() -> None:
    old, images, new = _theory(
        PLAIN,
        [(_node("k", M, X), X)],
        [(_node("all", _node("all", X)), X)],
        oriented=True,
    )
    equations = [*old, *images, *new]
    for assumed, kind in ((False, Proved), (True, Assumed)):
        report = check_theory(
            EquationalTheory(
                signature=PLAIN.signature,
                rules=tuple(equations),
                assume_terminating=assumed,
            )
        )
        found = reflects_equality(PLAIN.signature, equations, report, typed=False)
        assert found.claim is not None
        assert isinstance(found.claim.evidence, kind)
    typed = reflects_equality(PLAIN.signature, equations, report, typed=True)
    assert typed.claim is None and "type directed" in typed.obstacle
