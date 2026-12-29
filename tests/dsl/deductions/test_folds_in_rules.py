"""Rules that call computations defined by derived folds.

A rule computes a conclusion, or decides a guard, by calling a computation
of its module, and that computation may call a member the meta phase
generates, such as the fold a ``deriving`` clause gives a family. A fold
takes functions, so the rule reaches function values. These tests pin the
search, the forward closure and the agenda engine in each position a rule
calls a computation from, under a module, a functor and a deduction
signature; that the described program is the one run; and that a rule that
reaches a computation with no totality proof is refused, a function held in
data among the ways to hide a cycle.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.program import Program
from quivers.qiec import dumps
from quivers.qiec import loads as restored
from quivers.qiec._program_scope import core_dependencies, dependency_closure
from quivers.qiec.elimination import eliminate, is_first_order
from quivers.stochastic.agenda import DeductionSystem
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

TREES = """import std.semiring

object Domain : FinSet 1

syntax Trees
    sorts
        Tree : object
    constructors
        Leaf : Tree
        Node : Tree, Tree -> Tree

deriving (Fold) for Trees.Tree

define mirror(x : Trees.Tree) : Trees.Tree !{} =
    Trees.Tree.fold[Trees.Tree](leaf, node, x)
where
    define leaf(nothing : Unit) : Trees.Tree !{} =
        return Leaf
    define node(left : Trees.Tree, right : Trees.Tree) : Trees.Tree !{} =
        return Node(right, left)
"""

#: Whether a deduction ``D`` derives a goal from one fact, with the found
#: certificate checked, and whether its closure holds the goal.
QUERIES = """
define proves(fact : D.Item, goal : D.Item) : Bool !{} =
    let facts = D.weighted_cons(fact, true, D.weighted_nil)
    let found <- D.Certificate.search(facts, goal, 20, 2000, D.SearchOrder.Earliest)
    case found
        D.WitnessResult.Proved(proof) =>
            let checked <- D.Certificate.check(facts, goal, proof)
            case checked
                D.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define holds(rows : D.WeightedItems, goal : D.Item) : Bool !{} =
    case rows
        D.weighted_nil =>
            return false
        D.weighted_cons(item, weight, tail) =>
            if item == goal then
                return weight
            else
                holds(tail, goal)

define closes(fact : D.Item, goal : D.Item) : Bool !{} =
    let rows <- D.closure(D.weighted_cons(fact, true, D.weighted_nil))
    holds(rows, goal)
"""

DEDUCTION = """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor have : Trees.Tree -> Item
    constructor got : Trees.Tree -> Item
"""

FLIP = "    rule flip : have(X) |- got(mirror(X))\n"

#: A tree that is not its own mirror image, and that image.
LEANING = "Node(Node(Leaf, Leaf), Leaf)"
MIRRORED = "Node(Leaf, Node(Leaf, Leaf))"

THROUGH = """
define again(x : Trees.Tree) : Trees.Tree !{} =
    let y <- mirror(x)
    return Node(y, Leaf)
"""

IN_WHERE = """
define wrapped(x : Trees.Tree) : Trees.Tree !{} =
    inner(x)
where
    define inner(y : Trees.Tree) : Trees.Tree !{} =
        mirror(y)
"""

SYMMETRIC = """
define symmetric(x : Trees.Tree) : Bool !{} =
    let y <- mirror(x)
    return y == x
"""


REPEATED = """
define outward(x : Trees.Tree) : Trees.Tree !{} =
    case x
        Leaf =>
            return Leaf
        Node(l, r) =>
            let a <- outward(l)
            let b <- mirror(r)
            return Node(a, b)
"""


def _outcomes(text: str, modules: dict[str, str] | None = None) -> dict[str, str]:
    """Each QVR test's outcome in a source, by title."""
    flat = interpret_source(text, loader=MappingLoader(modules or {}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _asks(*expectations: tuple[bool, str, str]) -> str:
    """Two tests, of the search and of the closure, with one set of answers."""
    text = ""
    for title, ask in (("search", "proves"), ("closure", "closes")):
        text += f'\ntest "{title}" =\n'
        for derived, fact, goal in expectations:
            negation = "" if derived else "not "
            text += f"    expect {negation}{ask}(D.{fact}, D.{goal})\n"
    return text


BOTH = {"search": "passed", "closure": "passed"}

POSITIONS = {
    "conclusion": (
        "",
        FLIP,
        (True, f"have({LEANING})", f"got({MIRRORED})"),
        (False, f"have({LEANING})", f"got({LEANING})"),
    ),
    "under-a-constructor": (
        "",
        "    rule flip : have(X) |- got(Node(mirror(X), Leaf))\n",
        (True, f"have({LEANING})", f"got(Node({MIRRORED}, Leaf))"),
        (False, f"have({LEANING})", f"got({MIRRORED})"),
    ),
    "through-a-computation": (
        THROUGH,
        "    rule flip : have(X) |- got(again(X))\n",
        (True, f"have({LEANING})", f"got(Node({MIRRORED}, Leaf))"),
        (False, f"have({LEANING})", f"got(Node({LEANING}, Leaf))"),
    ),
    "in-a-local-definition": (
        IN_WHERE,
        "    rule flip : have(X) |- got(wrapped(X))\n",
        (True, f"have({LEANING})", f"got({MIRRORED})"),
        (False, f"have({LEANING})", f"got({LEANING})"),
    ),
    "through-a-recursion": (
        REPEATED,
        "    rule flip : have(X) |- got(outward(X))\n",
        (True, f"have(Node(Leaf, {LEANING}))", f"got(Node(Leaf, {MIRRORED}))"),
        (False, f"have(Node(Leaf, {LEANING}))", f"got(Node(Leaf, {LEANING}))"),
    ),
    "guard": (
        SYMMETRIC,
        "    rule keep : have(X) |- got(X) when symmetric(X)\n",
        (True, "have(Node(Leaf, Leaf))", "got(Node(Leaf, Leaf))"),
        (False, f"have({LEANING})", f"got({LEANING})"),
    ),
    "conclusion-and-guard": (
        SYMMETRIC,
        "    rule flip : have(X) |- got(mirror(X)) when symmetric(X) == false\n",
        (True, f"have({LEANING})", f"got({MIRRORED})"),
        (False, "have(Node(Leaf, Leaf))", "got(Node(Leaf, Leaf))"),
    ),
}


@pytest.mark.parametrize("position", POSITIONS)
def test_a_fold_is_computed_where_a_rule_calls_it(position: str) -> None:
    """The search and the closure derive the fold's value and no other."""
    helpers, rule, *expectations = POSITIONS[position]
    source = TREES + helpers + DEDUCTION + rule + QUERIES + _asks(*expectations)
    assert _outcomes(source) == BOTH


def test_the_agenda_engine_computes_the_fold() -> None:
    """The expected value is a constant another rule of the chart states."""
    rules = (
        f"    constructor wanted : Trees.Tree -> Item\n{FLIP}"
        f"    rule seed : |- have({LEANING})\n"
        f"    rule expected : |- wanted({MIRRORED})\n"
        f"    rule given : |- same({LEANING})\n"
        "    constructor same : Trees.Tree -> Item\n"
    )
    (system,) = loads(TREES + DEDUCTION + rules).deductions.values()
    assert isinstance(system, DeductionSystem)
    chart = system.run([], extra_axioms=[]).chart
    held = {
        head: [item[1:] for item, _ in chart.items() if item[0] == head]
        for head in ("got", "wanted", "same")
    }
    assert len(held["got"]) == 1
    assert held["got"] == held["wanted"]
    assert held["got"] != held["same"]


def test_a_fold_that_builds_functions_is_computed() -> None:
    """A fold whose result is a function, applied to a value."""
    helpers = """
define spine(x : Trees.Tree) : Trees.Tree !{} =
    let build <- Trees.Tree.fold[Trees.Tree -> Trees.Tree](leaf, node, x)
    build(Leaf)
where
    define leaf(nothing : Unit) : (Trees.Tree -> Trees.Tree) !{} =
        return (rest -> Node(Leaf, rest))
    define node(left : Trees.Tree -> Trees.Tree, right : Trees.Tree -> Trees.Tree) : (Trees.Tree -> Trees.Tree) !{} =
        return (rest -> left(rest))
"""
    source = (
        TREES
        + helpers
        + DEDUCTION
        + "    rule flip : have(X) |- got(spine(X))\n"
        + QUERIES
        + _asks(
            (True, f"have({LEANING})", "got(Node(Leaf, Leaf))"),
            (False, f"have({LEANING})", "got(Leaf)"),
        )
    )
    assert _outcomes(source) == BOTH


def test_a_function_chosen_at_run_time_is_applied() -> None:
    """The function a rule's computation applies depends on what it matched."""
    helpers = """
define choose(b : Bool) : (Trees.Tree -> Trees.Tree) !{} =
    if b then
        return (t -> Node(t, t))
    else
        return (t -> t)

define grow(x : Trees.Tree) : Trees.Tree !{} =
    let f <- choose(x == Leaf)
    f(x)
"""
    source = (
        TREES
        + helpers
        + DEDUCTION
        + "    rule flip : have(X) |- got(grow(X))\n"
        + QUERIES
        + _asks(
            (True, "have(Leaf)", "got(Node(Leaf, Leaf))"),
            (False, "have(Leaf)", "got(Leaf)"),
            (True, f"have({LEANING})", f"got({LEANING})"),
        )
    )
    assert _outcomes(source) == BOTH


SHARED = """
define choose(b : Bool) : (Trees.Tree -> Trees.Tree) !{} =
    if b then
        return (t -> Node(t, t))
    else
        return (t -> t)

define grow(x : Trees.Tree) : Trees.Tree !{} =
    let f <- choose(x == Leaf)
    f(x)

define twice(b : Bool, x : Trees.Tree) : Trees.Tree !{} =
    let f <- choose(b)
    let y <- f(x)
    f(y)

define step(b : Bool) : (Int -> Int) !{} =
    if b then
        return (n -> n + 1)
    else
        return (n -> n + 2)

define stepped(b : Bool) : Int !{} =
    let g <- step(b)
    g(1)

define others() : Bool !{} =
    let t <- twice(true, Leaf)
    let n <- stepped(false)
    return t == Node(Node(Leaf, Leaf), Node(Leaf, Leaf)) && n == 3
"""


VARIED = """
define tagged(v : <leaf, node : Trees.Tree>) : Trees.Tree !{} =
    case v
        leaf =>
            return Leaf
        node(t) =>
            return Node(t, t)

define grow(x : Trees.Tree) : Trees.Tree !{} =
    if x == Leaf then
        tagged(<node = x>)
    else
        return x

define others() : Bool !{} =
    let pair = Node(Leaf, Leaf)
    let t <- tagged(<node = pair>)
    let u <- tagged(<leaf>)
    return t == Node(Node(Leaf, Leaf), Node(Leaf, Leaf)) && u == Leaf
"""

#: The trees without their fold, so that no function type of a fold is
#: translated before those the program writes.
UNFOLDED = TREES.partition("deriving")[0]


@pytest.mark.parametrize("helpers", [SHARED, VARIED], ids=["functions", "variants"])
def test_a_computation_a_rule_calls_keeps_its_other_callers(helpers: str) -> None:
    """One that takes or returns a higher type is called from a rule and beside it."""
    source = (
        UNFOLDED
        + helpers
        + DEDUCTION
        + "    rule flip : have(X) |- got(grow(X))\n"
        + QUERIES
    )
    asked = _asks(
        (True, "have(Leaf)", "got(Node(Leaf, Leaf))"),
        (False, "have(Leaf)", "got(Leaf)"),
    )
    outside = '\ntest "outside" =\n    expect others()\n'
    assert _outcomes(source + asked + outside) == {**BOTH, "outside": "passed"}
    program = loads(source)
    assert isinstance(program, Program)
    module = program.qiec
    assert module is not None
    assert restored(dumps(module)) == module
    translated = eliminate(module).module
    assert is_first_order(translated)
    names = [family.name for family in translated.families]
    assert len(names) == len(set(names))


SIGNED = """
deduction signature Flipping
    constructor have : Trees.Tree -> Item
    constructor got : Trees.Tree -> Item
    rule flip : have(X) |- got(mirror(X))

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Flipping
"""

PROVER = """
module Prover(K : Deduction[W = std.semiring.Boolean] extends Flipping)
    export define proved(x : Trees.Tree, y : Trees.Tree) : Bool !{} =
        let facts = K.weighted_cons(K.have(x), true, K.weighted_nil)
        let found <- K.Certificate.search(facts, K.got(y), 20, 2000, K.SearchOrder.Earliest)
        case found
            K.WitnessResult.Proved(proof) =>
                return true
            _ =>
                return false
"""


def test_a_deduction_signature_states_the_rule() -> None:
    """A deduction that extends the signature runs its rule."""
    source = TREES + SIGNED + QUERIES + _asks(*POSITIONS["conclusion"][2:])
    assert _outcomes(source) == BOTH


def test_a_functor_runs_the_calculus_it_is_given() -> None:
    """A functor over the signature searches the deduction it is applied to."""
    source = (
        TREES
        + SIGNED
        + PROVER
        + "\nmodule P = Prover(D)\n"
        + '\ntest "applied" =\n'
        + f"    expect P.proved({LEANING}, {MIRRORED})\n"
        + f"    expect not P.proved({LEANING}, {LEANING})\n"
    )
    assert _outcomes(source) == {"applied": "passed"}


def test_a_functor_body_states_the_rule() -> None:
    """A rule of a functor calls a fold through the functor's argument."""
    source = (
        TREES
        + """
signature Change
    define change(x : Trees.Tree) : Trees.Tree !{}

module Mirror : Change
    export define change(x : Trees.Tree) : Trees.Tree !{} =
        mirror(x)

module Same : Change
    export define change(x : Trees.Tree) : Trees.Tree !{} =
        return x

module Search(C : Change)
    export deduction G[W = std.semiring.Boolean] : Domain -> Domain
        constructor have : Trees.Tree -> Item
        constructor got : Trees.Tree -> Item
        rule flip : have(X) |- got(C.change(X))

    export define proved(x : Trees.Tree, y : Trees.Tree) : Bool !{} =
        let found <- G.Certificate.search(G.weighted_cons(G.have(x), true, G.weighted_nil), G.got(y), 20, 2000, G.SearchOrder.Earliest)
        case found
            G.WitnessResult.Proved(proof) =>
                return true
            _ =>
                return false

module M = Search(Mirror)
module S = Search(Same)
"""
        + '\ntest "instances" =\n'
        + f"    expect M.proved({LEANING}, {MIRRORED})\n"
        + f"    expect not M.proved({LEANING}, {LEANING})\n"
        + f"    expect S.proved({LEANING}, {LEANING})\n"
        + f"    expect not S.proved({LEANING}, {MIRRORED})\n"
    )
    assert _outcomes(source) == {"instances": "passed"}


def test_the_fold_of_an_imported_module_is_computed() -> None:
    """The family, its fold and the computation are another module's."""
    library = TREES.replace("syntax Trees", "export syntax Trees").replace(
        "define mirror", "export define mirror"
    )
    source = (
        "import std.semiring\nimport trees as T\n\nobject Domain : FinSet 1\n"
        + (DEDUCTION + FLIP + QUERIES)
        .replace("Trees.Tree", "T.Trees.Tree")
        .replace("mirror(X)", "T.mirror(X)")
        + _asks(*POSITIONS["conclusion"][2:])
        .replace("Node(", "T.Node(")
        .replace("Leaf", "T.Leaf")
    )
    assert _outcomes(source, {"trees": library}) == BOTH


def test_the_program_translates_and_is_restored() -> None:
    """The first-order translation checks, and so does the wire form."""
    program = loads(TREES + DEDUCTION + FLIP + QUERIES)
    assert isinstance(program, Program)
    module = program.qiec
    assert module is not None
    assert restored(dumps(module)) == module
    assert is_first_order(eliminate(module).module)


def test_a_search_reaches_the_computations_its_rules_call() -> None:
    """A program that searches keeps every computation the rule's fold needs."""
    program = loads(TREES + DEDUCTION + FLIP + QUERIES)
    assert isinstance(program, Program)
    module = program.qiec
    assert module is not None
    bodies = {body.name: body for body in module.computations}
    graph = core_dependencies(module)
    reached = dependency_closure(graph, {bodies["proves"].id})
    computed = next(body for name, body in bodies.items() if ".value_flip" in name)
    assert computed.id in reached
    assert dependency_closure(graph, {computed.id}) <= reached
    assert dependency_closure(graph, {computed.id}) != {computed.id}


LOOPING = """
define spin(f : Trees.Tree -> Trees.Tree, x : Trees.Tree) : Trees.Tree !{} =
    let y <- f(x)
    spin(f, y)

define endless(x : Trees.Tree) : Trees.Tree !{} =
    spin(t -> Node(t, t), x)
"""

KNOTTED = """
family Knot : Type
    constructor Tie : (Knot -> Trees.Tree) -> Knot

define run(k : Knot) : Trees.Tree !{} =
    case k
        Tie(f) =>
            f(k)

define endless(x : Trees.Tree) : Trees.Tree !{} =
    let k : Knot = Tie(y -> run(y))
    run(k)
"""


@pytest.mark.parametrize(
    ("helpers", "callee"),
    [(LOOPING, "spin"), (KNOTTED, "run")],
    ids=["a-function-parameter", "a-function-held-in-data"],
)
@pytest.mark.parametrize(
    "rule",
    [
        "    rule flip : have(X) |- got(endless(X))\n",
        "    rule flip : have(X) |- got(X) when endless(X) == X\n",
    ],
    ids=["conclusion", "guard"],
)
def test_a_cycle_through_a_function_is_refused(
    helpers: str, callee: str, rule: str
) -> None:
    """Each cycle would run for ever, and the refusal names it as written."""
    source = TREES + helpers + DEDUCTION + rule
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    message = str(raised.value)
    assert raised.value.code == "qiec-deduction-rule-guard"
    assert f"calls {callee!r} in a cycle with no decrease" in message
    assert f":{source[: source.index('    rule flip')].count(chr(10)) + 1}:" in message
