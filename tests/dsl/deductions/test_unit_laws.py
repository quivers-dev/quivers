"""Deductions taken modulo unit laws, checked against an independent oracle.

`Oracle` decides everything from the definition. It lists every term over
some leaves up to a number of leaves, joins two terms when one law rewrites
one to the other at one position, in either direction, and reads classes off
the connected components. A derivation of an equation never needs a term
with more leaves than the larger side: a unit can be removed first, and the
other laws keep the number of leaves. The bounded list thus decides equality
of the terms it holds, and a larger term is rewritten step by step until it
is one of them. A match of a pattern is an assignment of classes to
its variables whose instance is in the item's class, found by trying every
assignment. The oracle uses no code of `quivers.qiec.structural_laws`: it
neither reduces a term nor enumerates the choices of variables that take the
unit.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import load_deduction, loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.deduction_composition import CompositionError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import RuntimeConstructor, deduction_item, run_named
from quivers.qiec.execution import RuntimeConfiguration, RuntimeSelection
from quivers.qiec.module import QiecModule, reached_handlers
from quivers.qiec.program_runtime import foreign_handler_configuration, run_deduction
from quivers.qiec.structural_laws import (
    PatternHole,
    StructuralQuotient,
    StructuralStep,
    StructuralStepError,
    Term,
    TermPattern,
    UnitIncoherence,
)
from tests.dsl.deductions.test_deduction_bounds import _outcomes

type Tree = str | tuple[Tree, Tree]
"""A leaf, or a fork of two trees."""

type Law = tuple[Tree, Tree]
"""Two trees over the variables ``x``, ``y`` and ``z``."""

LAWS: dict[str, Law] = {
    "left_unit": (("e", "x"), "x"),
    "right_unit": (("x", "e"), "x"),
    "associate": ((("x", "y"), "z"), ("x", ("y", "z"))),
    "exchange": (("x", "y"), ("y", "x")),
}

THEORIES = {
    "left": ("left_unit",),
    "right": ("right_unit",),
    "two-sided": ("left_unit", "right_unit"),
    "associative": ("left_unit", "right_unit", "associate"),
    "commutative": ("left_unit", "right_unit", "exchange"),
    "associative-commutative": ("left_unit", "right_unit", "associate", "exchange"),
}

VARIABLES = ("x", "y", "z")


def _trees(leaves: tuple[str, ...], size: int) -> list[Tree]:
    """Every tree with exactly ``size`` leaves."""
    if size == 1:
        return list(leaves)
    return [
        (left, right)
        for split in range(1, size)
        for left in _trees(leaves, split)
        for right in _trees(leaves, size - split)
    ]


def _instance(tree: Tree, values: dict[str, Tree]) -> Tree:
    """A tree with its variables replaced."""
    if isinstance(tree, str):
        return values.get(tree, tree)
    return (_instance(tree[0], values), _instance(tree[1], values))


def _unify(side: Tree, tree: Tree, values: dict[str, Tree]) -> bool:
    """Match a law's side against a tree, extending the variables' values."""
    if isinstance(side, str):
        if side in VARIABLES:
            return values.setdefault(side, tree) == tree
        return side == tree
    return (
        isinstance(tree, tuple)
        and _unify(side[0], tree[0], values)
        and _unify(side[1], tree[1], values)
    )


class Oracle:
    """The classes of the trees over some leaves with at most ``bound`` leaves."""

    def __init__(self, laws: tuple[str, ...], leaves: tuple[str, ...], bound: int):
        self.laws = [LAWS[name] for name in laws]
        self.trees = [
            tree
            for size in range(1, bound + 1)
            for tree in _trees(("e", *leaves), size)
        ]
        self.parent: dict[Tree, Tree] = {tree: tree for tree in self.trees}
        for tree in self.trees:
            for other in self._removals(tree):
                self.parent[self.root(tree)] = self.root(other)
        # The list holds the trees by their number of leaves, so the first
        # member met is one with the fewest.
        self.smallest: dict[Tree, Tree] = {}
        for tree in self.trees:
            self.smallest.setdefault(self.root(tree), tree)

    def _removals(self, tree: Tree) -> Iterator[Tree]:
        """The trees one law gives from its first side to its second.

        A step from the second side to the first is found from its result,
        which is in the list too.
        """
        for lhs, rhs in self.laws:
            values: dict[str, Tree] = {}
            if _unify(lhs, tree, values):
                yield _instance(rhs, values)
        if isinstance(tree, tuple):
            for left in self._removals(tree[0]):
                yield (left, tree[1])
            for right in self._removals(tree[1]):
                yield (tree[0], right)

    def root(self, tree: Tree) -> Tree:
        """The chosen member of a tree's class."""
        while self.parent[tree] != tree:
            tree = self.parent[tree]
        return tree

    def class_of(self, tree: Tree) -> Tree | None:
        """The chosen member of the class of a tree of any size.

        A tree larger than the list is rewritten by single steps that never
        add a leaf until one of them is in the list; ``None`` says that no
        member is, so the tree equals no tree of the list.
        """
        seen = {tree}
        pending = [tree]
        while pending:
            current = pending.pop()
            if current in self.parent:
                return self.root(current)
            for other in self._steps(current):
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
        return None

    def _steps(self, tree: Tree) -> Iterator[Tree]:
        """The trees one step gives, in either direction, without a new leaf."""
        yield from self._removals(tree)
        for lhs, rhs in self.laws:
            values: dict[str, Tree] = {}
            if not isinstance(rhs, str) and _unify(rhs, tree, values):
                yield _instance(lhs, values)
        if isinstance(tree, tuple):
            for left in self._steps(tree[0]):
                yield (left, tree[1])
            for right in self._steps(tree[1]):
                yield (tree[0], right)

    def matches(self, pattern: Tree, item: Tree) -> set[tuple[Tree, ...]]:
        """The assignments of classes to a pattern's variables that match.

        Every law keeps the leaves other than ``e``, so a value holds none
        that the item lacks, and an instance holds as many as the item.
        """
        names = _names(pattern)
        wanted = _content(item)
        values = [
            (root, member)
            for root, member in self.smallest.items()
            if _content(member) <= wanted
        ]
        root = self.root(item)
        found: set[tuple[Tree, ...]] = set()
        chosen_values: list[tuple[tuple[Tree, Tree], ...]] = [()]
        for _ in names:
            chosen_values = [
                (*chosen, value)
                for chosen in chosen_values
                for value in values
                if sum((_content(m) for _, m in (*chosen, value)), Counter()) <= wanted
            ]
        for chosen in chosen_values:
            instance = _instance(
                pattern,
                {name: member for name, (_, member) in zip(names, chosen, strict=True)},
            )
            if _content(instance) == wanted and self.class_of(instance) == root:
                found.add(tuple(value for value, _ in chosen))
        return found


def _content(tree: Tree) -> Counter[str]:
    """The leaves of a tree other than the unit, with their counts."""
    return Counter(leaf for leaf in _leaves(tree) if leaf != "e")


def _names(tree: Tree) -> list[str]:
    """The variables of a tree, once each."""
    if isinstance(tree, str):
        return [tree] if tree in VARIABLES else []
    return list(dict.fromkeys((*_names(tree[0]), *_names(tree[1]))))


def _spelled(tree: Tree) -> TermPattern:
    """A tree as the quotient reads it, its variables as holes."""
    if isinstance(tree, str):
        return PatternHole(name=tree) if tree in VARIABLES else tree
    return ("fork", "plain", _spelled(tree[0]), _spelled(tree[1]))


def _quotient(laws: tuple[str, ...]) -> StructuralQuotient:
    """The quotient of the trees by some laws."""
    return StructuralQuotient(
        (
            ("fork", _spelled(("x", "y")), ("x", "y")),
            ("unit", "e", ()),
        ),
        tuple((name, *(_spelled(side) for side in LAWS[name])) for name in laws),
    )


PATTERNS: tuple[Tree, ...] = (
    "x",
    "e",
    ("x", "y"),
    ("x", "x"),
    ("e", "x"),
    ("a", "x"),
    ("x", ("y", "z")),
    (("x", "y"), "z"),
    (("x", "a"), "y"),
    ("x", ("y", "x")),
)


@pytest.mark.parametrize("theory", sorted(THEORIES))
def test_canonical_members_are_the_oracles_classes(theory: str) -> None:
    """Two trees have one canonical member exactly when the laws relate them."""
    laws = THEORIES[theory]
    oracle = Oracle(laws, ("a", "b"), 4)
    quotient = _quotient(laws)
    assert quotient.incoherence() is None
    canonical = {tree: quotient.canonical(_spelled(tree)) for tree in oracle.trees}
    by_canonical: dict[object, set[Tree]] = {}
    for tree, member in canonical.items():
        by_canonical.setdefault(member, set()).add(oracle.root(tree))
    assert all(len(roots) == 1 for roots in by_canonical.values())
    assert len(by_canonical) == len(oracle.smallest)


@pytest.mark.parametrize("theory", sorted(THEORIES))
def test_matches_are_the_oracles_assignments(theory: str) -> None:
    """Every assignment is found once, whichever variables take the unit, and
    its conversion replays from the item to the member by the laws' steps."""
    laws = THEORIES[theory]
    oracle = Oracle(laws, ("a", "b", "c"), 4)
    quotient = _quotient(laws)
    classes = {
        quotient.canonical(_spelled(tree)): oracle.root(tree) for tree in oracle.trees
    }
    items: tuple[Tree, ...] = (
        "e",
        "a",
        ("a", "b"),
        ("b", "a"),
        ("a", "a"),
        (("a", "b"), "c"),
        ("a", ("b", "c")),
    )
    for pattern in PATTERNS:
        for item in items:
            expected = oracle.matches(pattern, item)
            spelled = _spelled(pattern)
            term = quotient.canonical(_spelled(item))
            found = quotient.members(spelled, term)
            read = [
                tuple(classes[value] for _, value in match.bindings) for match in found
            ]
            assert set(read) == expected, (pattern, item)
            if len(set(_leaves(item))) == len(_leaves(item)):
                # Distinct leaves are distinct occurrences, so labels split
                # no assignment.
                assert len(read) == len(expected), (pattern, item)
            for match in found:
                reached = term
                for step in quotient.conversion(term, spelled, match):
                    reached = quotient.apply_step(reached, step)
                assert reached == match.member, (pattern, item)


def _leaves(tree: Tree) -> list[str]:
    """The leaves of a tree, in order."""
    return [tree] if isinstance(tree, str) else [*_leaves(tree[0]), *_leaves(tree[1])]


def _ground(tree: Tree) -> Term:
    """A tree without variables as the quotient spells it."""
    if isinstance(tree, str):
        return tree
    return ("fork", "plain", _ground(tree[0]), _ground(tree[1]))


def test_a_unit_step_rewrites_only_an_instance_of_its_side() -> None:
    """Removing a unit needs the unit in the law's place, with the kept
    argument the step names, at the step's position."""
    quotient = _quotient(THEORIES["left"])
    term = _ground(("e", "a"))

    def step(value: str, position: tuple[int, ...] = ()) -> StructuralStep:
        return StructuralStep(
            law="left_unit",
            direction="forward",
            substitution=(("x", value),),
            position=position,
        )

    assert quotient.apply_step(term, step("a")) == "a"
    assert quotient.apply_step("a", step("a").inverse()) == term
    for wrong, forged in (
        (term, step("b")),
        (term, step("a", (2,))),
        (_ground(("a", "e")), step("a")),
        (_ground(("b", "a")), step("a")),
        ("b", step("a").inverse()),
    ):
        with pytest.raises(StructuralStepError):
            quotient.apply_step(wrong, forged)


# ------------------------------------------------------------- coherence


def _refused(*laws: tuple[str, TermPattern, TermPattern]) -> UnitIncoherence:
    """The incoherence of some laws over two operations and two constants."""
    x, y = PatternHole(name="x"), PatternHole(name="y")
    found = StructuralQuotient(
        (
            ("fork", ("fork", x, y), ("x", "y")),
            ("comma", ("comma", x, y), ("x", "y")),
            ("mark", ("mark", x), ("x",)),
            ("unit", "e", ()),
            ("other", "d", ()),
        ),
        laws,
    ).incoherence()
    assert found is not None
    return found


X, Y, Z = (PatternHole(name=name) for name in VARIABLES)


def test_two_units_of_one_operation_are_refused() -> None:
    """``fork(e, d)`` would be both ``d`` and ``e``."""
    found = _refused(("left", ("fork", "e", X), X), ("right", ("fork", X, "d"), X))
    assert found.law == "right"
    assert "so the operation applied to the two reduces to both" in found.reason


def test_one_unit_of_two_operations_must_respect_a_law_between_them() -> None:
    """At ``y := e`` the law makes ``fork(x, z)`` and ``comma(x, z)`` equal,
    which no law states of them once the units are gone."""
    units = (
        ("fork_left", ("fork", "e", X), X),
        ("fork_right", ("fork", X, "e"), X),
        ("comma_left", ("comma", "e", X), X),
        ("comma_right", ("comma", X, "e"), X),
    )
    found = _refused(
        *units,
        ("mixed", ("fork", ("comma", X, Y), Z), ("comma", X, ("fork", Y, Z))),
    )
    assert found.law == "mixed"
    assert found.reason == (
        "with y := e, the unit laws reduce its sides to fork(x, z) and "
        "comma(x, z), which the other laws do not equate"
    )


def test_a_unit_inside_another_operations_template_is_refused() -> None:
    """The image ``box(cell(x, y), z)`` of ``wide`` holds an image of
    ``cell``, whose unit law would leave ``box(x, z)``, no image of ``wide``."""
    found = StructuralQuotient(
        (
            ("wide", ("box", ("cell", X, Y), Z), ("x", "y", "z")),
            ("cell", ("cell", X, Y), ("x", "y")),
            ("unit", "e", ()),
        ),
        (("cell_right", ("cell", X, "e"), X),),
    ).incoherence()
    assert found is not None and found.law == "cell_right"
    assert "the image of 'wide' contains an application of 'cell'" in found.reason


def test_a_law_the_unit_breaks_is_refused_and_one_it_respects_is_not() -> None:
    """Moving a mark across a fork is coherent; dropping it at a unit is not."""
    left = ("left", ("fork", "e", X), X)
    right = ("right", ("fork", X, "e"), X)
    lift = ("lift", ("fork", ("mark", X), Y), ("mark", ("fork", X, Y)))
    swap = ("swap", ("fork", ("mark", X), Y), ("fork", Y, ("mark", X)))
    holes = (
        ("fork", ("fork", X, Y), ("x", "y")),
        ("mark", ("mark", X), ("x",)),
        ("unit", "e", ()),
    )
    assert StructuralQuotient(holes, (left, right, lift)).incoherence() is None
    assert StructuralQuotient(holes, (left, right, swap)).incoherence() is None
    slide = ("slide", ("fork", ("mark", X), Y), ("fork", X, ("mark", Y)))
    found = StructuralQuotient(holes, (left, slide)).incoherence()
    assert found is not None and found.law == "slide"


# ------------------------------------------------------------- deductions

THEORY = """theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory Unital
    include NL
    operations
        nothing : Structure
    equations
        left_unit : fork(nothing, x) = x
        right_unit : fork(x, nothing) = x

theory Associative
    include Unital
    equations
        associate : fork(fork(x, y), z) = fork(x, fork(y, z))

theory Commutative
    include Unital
    equations
        exchange : fork(x, y) = fork(y, x)
"""


def _source(
    rules: str, theory: str = "Unital", semiring: str = "Counting", extra: str = ""
) -> str:
    """A deduction over items modulo a theory with a two-sided unit."""
    return f"""import std.semiring

{THEORY}
deduction signature Base
    atoms plain, fork, empty, s, t, pair, goal, a, b, c

view structures : {theory} -> Base
    Structure => Item
    fork(x, y) => fork(plain, x, y)
    nothing => empty

object Word : FinSet 1
deduction G[W = std.semiring.{semiring}] : Word -> Word [start=goal]
    extends Base, structures
{rules}{extra}"""


def _item(tree: Tree) -> Term:
    """A tree as an item of the deduction."""
    if isinstance(tree, str):
        return ("atom", "empty" if tree == "e" else tree)
    return ("fork", ("atom", "plain"), _item(tree[0]), _item(tree[1]))


def _agenda(source: str, facts: list[Tree], directory: Path) -> dict[Term, float]:
    """The agenda engine's chart from facts ``s(tree)`` of weight one."""
    path = directory / "units.qvr"
    path.write_text(source)
    chart = load_deduction(path, "G").run(
        [(("s", _item(tree)), torch.tensor(1.0)) for tree in facts]
    )
    return {item: float(weight) for item, weight in chart.chart.items()}


def _checked(source: str, facts: list[Tree]) -> float:
    """The goal's weight on the checked chart, from facts of weight one."""
    module = loads(source).qiec
    assert module is not None

    def item(tree: Tree) -> RuntimeConstructor:
        if isinstance(tree, str):
            return deduction_item(module, "G", "empty" if tree == "e" else tree)
        plain = deduction_item(module, "G", "plain")
        return deduction_item(module, "G", "fork", plain, item(tree[0]), item(tree[1]))

    run = run_deduction(
        module,
        "G",
        axioms=[deduction_item(module, "G", "s", item(tree)) for tree in facts],
        axiom_weights=[1] * len(facts),
        fuel=2_000_000,
    )
    assert isinstance(run.weight, torch.Tensor)
    return float(run.weight)


GOAL: Term = ("atom", "goal")

SPLIT = """    rule split : s(fork(plain, X, Y)) |- pair(X, Y)
    rule finish : pair(X, Y) |- goal
"""


@pytest.mark.parametrize(
    ("theory", "laws"),
    [
        ("Unital", THEORIES["two-sided"]),
        ("Associative", THEORIES["associative"]),
        ("Commutative", THEORIES["commutative"]),
    ],
)
@pytest.mark.parametrize("fact", ["e", "a", ("a", "b"), (("a", "b"), "c")], ids=str)
def test_both_engines_count_the_oracles_splits(
    theory: str, laws: tuple[str, ...], fact: Tree, tmp_path: Path
) -> None:
    """``split`` derives the goal once per pair of classes whose fork is the
    fact, which the oracle counts; the empty structure splits once, into
    itself twice."""
    source = _source(SPLIT, theory)
    expected = len(Oracle(laws, ("a", "b", "c"), 4).matches(("x", "y"), fact))
    assert _agenda(source, [fact], tmp_path)[GOAL] == expected
    assert _checked(source, [fact]) == expected


def test_a_fact_with_units_written_in_is_one_item(tmp_path: Path) -> None:
    """Three spellings of ``a`` are one item of weight 3."""
    facts: list[Tree] = ["a", ("e", "a"), (("a", "e"), "e")]
    chart = _agenda(_source("    rule finish : s(a) |- goal\n"), facts, tmp_path)
    assert chart == {("s", ("atom", "a")): 3.0, GOAL: 3.0}
    assert _checked(_source("    rule finish : s(a) |- goal\n"), facts) == 3.0


def test_adding_a_unit_reaches_its_fixed_point_in_one_round(tmp_path: Path) -> None:
    """``pad`` concludes ``fork(empty, X)``, which is ``X``: into another
    form it adds one item of the fact's weight, and into its own form it is
    a cycle, which adds no item in an idempotent semiring."""
    apart = (
        "    rule pad : s(X) |- t(fork(plain, empty, X))\n"
        "    rule finish : t(a) |- goal\n"
    )
    chart = _agenda(_source(apart), ["a"], tmp_path)
    assert chart == {("s", ("atom", "a")): 1.0, ("t", ("atom", "a")): 1.0, GOAL: 1.0}
    assert _checked(_source(apart), ["a"]) == 1.0
    onto = "    rule pad : s(X) |- s(fork(plain, empty, X))\n    rule finish : s(a) |- goal\n"
    chart = _agenda(_source(onto, semiring="Boolean"), ["a"], tmp_path)
    assert chart == {("s", ("atom", "a")): 1.0, GOAL: 1.0}


@pytest.mark.parametrize(
    "rule",
    [
        "    rule pad : s(X) |- s(fork(plain, empty, X))\n",
        "    rule drop : s(fork(plain, X, Y)) |- s(X)\n",
    ],
    ids=["pad", "drop"],
)
def test_a_cycle_through_a_unit_is_refused_without_a_fixpoint(rule: str) -> None:
    """``drop`` shrinks a fork of two structures, and at ``Y := empty`` its
    conclusion is its premise. Without the unit laws both rules are bounded."""
    loads(_source(rule, theory="NL").replace("    nothing => empty\n", ""))
    loads(_source(rule, semiring="Boolean"))
    with pytest.raises(CompileError, match="form a cycle"):
        loads(_source(rule))


def test_a_rule_that_shrinks_at_every_unit_is_no_cycle() -> None:
    """``peel`` removes a constructor no unit law removes."""
    loads(_source("    rule peel : s(t(fork(plain, X, Y))) |- s(X)\n"))


CERTIFIED = """
define search() : G.WitnessResult !{} =
    G.Certificate.search(G.weighted_cons(G.s(G.a), true, G.weighted_nil), G.goal, 100, 10000, G.SearchOrder.Earliest)

define replay(proof : G.Certificate) : G.WitnessResult !{} =
    G.Certificate.check(G.weighted_cons(G.s(G.a), true, G.weighted_nil), G.goal, proof)
"""


def _query(module: QiecModule, name: str, *args: HeldValue) -> RuntimeConstructor:
    """The value of one of the module's queries."""
    root = next(item for item in module.computations if item.name == name)
    handlers = foreign_handler_configuration(
        module, reached=reached_handlers(module, root.id)
    )
    runtime = RuntimeConfiguration(
        selections=(RuntimeSelection(provider="core", options={"handlers": handlers}),)
    )
    value = run_named(module, name, args, runtime=runtime, record_trace=False).value
    assert isinstance(value, RuntimeConstructor)
    return value


def _label(module: QiecModule, value: RuntimeConstructor) -> str:
    """The flat name of a value's constructor."""
    return next(
        item.name for item in module.constructors if item.id == value.constructor
    )


def _changed(
    module: QiecModule,
    value: HeldValue,
    change: Callable[[RuntimeConstructor], RuntimeConstructor],
) -> HeldValue:
    """A proof with each structural step replaced by its change."""
    if not isinstance(value, RuntimeConstructor):
        return value
    if _label(module, value) == "G.StructuralConversion.next":
        value = change(value)
    return value.with_(
        fields=tuple(_changed(module, field, change) for field in value.fields)
    )


def test_a_certificate_records_the_unit_it_inserts_and_no_other() -> None:
    """The fact ``s(a)`` fills ``s(fork(X, b)) `` nowhere and
    ``s(fork(X, a))`` with ``X`` the unit, by the left unit law backward. A
    step that names the other law, or runs the other way, is refused."""
    rules = "    rule finish : s(fork(plain, X, a)) |- goal\n"
    module = loads(_source(rules, semiring="Boolean", extra=CERTIFIED)).qiec
    assert module is not None
    found = _query(module, "search")
    assert _label(module, found) == "G.WitnessResult.Proved"
    (proof,) = found.fields
    steps: list[tuple[HeldValue, ...]] = []

    def record(step: RuntimeConstructor) -> RuntimeConstructor:
        steps.append(step.fields[:2])
        return step

    assert _changed(module, proof, record) == proof
    assert steps == [("Unital.left_unit", "backward")]
    assert _label(module, _query(module, "replay", proof)) == "G.WitnessResult.Valid"
    for fields in (
        ("Unital.right_unit", "backward"),
        ("Unital.left_unit", "forward"),
    ):
        forged = _changed(
            module, proof, lambda step: step.with_(fields=(*fields, *step.fields[2:]))
        )
        verdict = _label(module, _query(module, "replay", forged))
        assert verdict == "G.WitnessResult.Invalid_certificate"
    refuted = _source(
        "    rule finish : s(fork(plain, X, b)) |- goal\n",
        semiring="Boolean",
        extra=CERTIFIED,
    )
    module = loads(refuted).qiec
    assert module is not None
    assert _label(module, _query(module, "search")) == "G.WitnessResult.Refuted"


def test_an_incoherent_unit_is_refused_at_the_deduction() -> None:
    """A second constant that is a unit on the right only."""
    source = (
        _source(SPLIT)
        .replace(
            "        nothing : Structure\n",
            "        nothing : Structure\n        void : Structure\n",
        )
        .replace("fork(x, nothing) = x", "fork(x, void) = x")
        .replace("    nothing => empty\n", "    nothing => empty\n    void => c\n")
    )
    with pytest.raises((CompileError, CompositionError, QiecDiagnosticError)) as caught:
        loads(source)
    assert (
        "the unit laws do not respect the structural law 'right_unit' of 'Unital'"
    ) in str(caught.value)


def test_a_premise_that_is_a_structure_matches_a_fact_of_another_form(
    tmp_path: Path,
) -> None:
    """The premise ``fork(X, a)`` holds of the item ``a``, whose head is no
    fork, and of ``fork(b, a)``, and not of ``b``."""
    path = tmp_path / "whole.qvr"
    path.write_text(_source("    rule whole : fork(plain, X, a) |- goal\n"))
    system = load_deduction(path, "G")
    for fact, expected in (("a", 1.0), (("b", "a"), 1.0), ("b", None)):
        chart = dict(system.run([(_item(fact), torch.tensor(1.0))]).chart.items())
        assert (float(chart[GOAL]) if GOAL in chart else None) == expected


_CALCULUS = """import std.semiring

object Domain : FinSet 1

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Over : Formula, Formula -> Formula

theory Unital
    sorts Structure
    operations
        node : Structure, Structure -> Structure
        empty : Structure
    equations
        left_unit : node(empty, x) = x
        right_unit : node(x, empty) = x

deduction signature Core
    atoms nothing, need, sub, done
    constructor hyp : Formula -> Item
    constructor node : Item, Item -> Item
    rule demand : need(G, C) |- sub(G)
    rule left_part : sub(node(X, Y)) |- sub(X)
    rule right_part : sub(node(X, Y)) |- sub(Y)
    rule axiom : sub(hyp(A)) |- done(hyp(A), A)
    rule open : need(G, Over(A, B)) |- need(node(G, hyp(B)), A)
    rule intro : need(G, Over(A, B)), done(node(G, hyp(B)), A) |- done(G, Over(A, B))
    rule minor : sub(node(X, Y)), done(X, Over(A, B)) |- need(Y, B)
    rule over : sub(node(X, Y)), done(X, Over(A, B)), done(Y, B) |- done(node(X, Y), A)

view unital : Unital -> Core
    Structure => Item
    node(x, y) => node(x, y)
    empty => nothing

deduction Lawful[W = std.semiring.Boolean] : Domain -> Domain
    extends Core, unital

deduction Ruled[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    rule drop_left : sub(node(nothing, X)), done(X, A) |- done(node(nothing, X), A)
    rule drop_right : sub(node(X, nothing)), done(X, A) |- done(node(X, nothing), A)
    rule keep_left : need(node(nothing, X), A) |- need(X, A)
    rule keep_right : need(node(X, nothing), A) |- need(X, A)
    rule minor_empty : sub(X), done(X, Over(A, B)) |- need(nothing, B)
    rule over_empty : sub(X), done(X, Over(A, B)), done(nothing, B) |- done(X, A)
"""

_A, _B = 'Atom("a")', 'Atom("b")'
_SEQUENTS = {
    "an identity from nothing": ("{K}.nothing", f"Over({_A}, {_A})", True),
    "no proof from nothing": ("{K}.nothing", f"Over({_A}, {_B})", False),
    "an empty argument": (
        f"{{K}}.hyp(Over({_A}, Over({_B}, {_B})))",
        _A,
        True,
    ),
    "an argument written empty": (
        f"{{K}}.node({{K}}.hyp(Over({_A}, Over({_B}, {_B}))), {{K}}.nothing)",
        _A,
        True,
    ),
    "a word beside nothing": (
        f"{{K}}.node({{K}}.nothing, {{K}}.node({{K}}.hyp(Over({_A}, {_B})), {{K}}.hyp({_B})))",
        _A,
        True,
    ),
    "the other order": (
        f"{{K}}.node({{K}}.hyp({_B}), {{K}}.hyp(Over({_A}, {_B})))",
        _A,
        False,
    ),
    "a missing argument": (f"{{K}}.hyp(Over({_A}, {_B}))", _A, False),
}
"""Sequents and whether each is derivable, worked out by hand. ``b/b`` holds of
the empty structure, by its axiom and the unit; ``b`` does not."""


def unit_program(deduction: str) -> str:
    """The sequents decided by one of the two calculi.

    Parameters
    ----------
    deduction : str
        ``Lawful``, whose units are laws, or ``Ruled``, whose units are rules.

    Returns
    -------
    str
        The program, with a test for each sequent.
    """
    text = (
        _CALCULUS
        + f"""
define derives(structure : {deduction}.Item, formula : Formula) : Int !{{}} =
    let facts = {deduction}.weighted_cons({deduction}.need(structure, formula), true, {deduction}.weighted_nil)
    let result <- {deduction}.Certificate.search(facts, {deduction}.done(structure, formula), 200, 40000, {deduction}.SearchOrder.Earliest)
    case result
        {deduction}.WitnessResult.Proved(_) =>
            return 1
        {deduction}.WitnessResult.Refuted =>
            return 0
        _ =>
            return -1
"""
    )
    for name, (structure, formula, derivable) in _SEQUENTS.items():
        call = f"derives({structure.replace('{K}', deduction)}, {formula})"
        text += f'\ntest "{name}" =\n    expect {call} == {int(derivable)}\n'
    return text


@pytest.mark.parametrize("deduction", ["Lawful", "Ruled"])
def test_unit_laws_and_unit_rules_decide_the_same_sequents(deduction: str) -> None:
    """Both give the verdict worked out by hand, and a search that a limit cuts
    is neither."""
    assert _outcomes(unit_program(deduction), {}) == dict.fromkeys(_SEQUENTS, "passed")
