"""The order a certificate search takes its open items in: ``D.SearchOrder``.

The deduction asks a question of a height, and answers it by either of two
questions one lower; every question at height 0 has an answer. The counts are
worked out by hand for a question of height ``h``, whose tree has
``2**(h + 1) - 1`` questions and as many answers:

- Taking the earliest item first settles every question at a height before
  one lower, then every answer before one higher, so the answer to the root is
  the last of all ``2 * (2**(h + 1) - 1)`` items.
- Taking the latest item first follows the second question of each pair to
  height 0, and its answer back to the root. That takes ``h + 1`` questions
  and ``h + 1`` answers. The ``h`` questions passed over were concluded too.

A search without budgets records an item when a rule concludes it, and one
with budgets, or with schematic rules, when it is taken. The item limit counts
the recorded items, so the least limit that admits the goal is ``3 * h + 2``
in the first case and ``2 * h + 2`` in the others, taking the latest first.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from quivers._values import HeldValue
from quivers.dsl import loads
from quivers.qiec import RuntimeConstructor, run_named
from quivers.qiec._boolean_chart import boolean_discoveries
from quivers.qiec._graded_chart import GradedClosure
from quivers.qiec._search_order import SearchOrder
from quivers.qiec.elimination import first_order_module
from quivers.qiec.entries import HostValue
from quivers.qiec.execution import RuntimeConfiguration, RuntimeSelection
from quivers.qiec.foreign import DeductionWitness
from quivers.qiec.module import QiecModule, reached_handlers
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.rules import Ground, Item, RulePresentation
from quivers.stochastic.indexed import IndexedChart

HEADER = """import std.semiring

object Domain : FinSet 1

family Path : Type deriving (Eq, Show)
    constructor Root : Path
    constructor First : Path -> Path
    constructor Second : Path -> Path

deduction Tree[W = std.semiring.Boolean] : Domain -> Domain
    atoms never, extra
    constructor need : Nat, Path -> Item
    constructor refused : Nat, Path -> Item
    constructor done : Nat, Path -> Item
    constructor seen : Path -> Item
    rule ask_first : need(N + 1, P) |- need(N, First(P))
    rule ask_second : need(N + 1, P) |- need(N, Second(P))
    rule by_first : need(N + 1, P), done(N, First(P)) |- done(N + 1, P)
    rule by_second : need(N + 1, P), done(N, Second(P)) |- done(N + 1, P)
    rule refuse_first : refused(N + 1, P) |- refused(N, First(P))
    rule refuse_second : refused(N + 1, P) |- refused(N, Second(P))
"""

LEAF = "    rule leaf : need(0, P) |- done(0, P)\n"

QUERIES = """
define search(goal : Tree.Item, given : Tree.Item, items : Int, work : Int{parameter}, order : Tree.SearchOrder) : Tree.WitnessResult !{{}} =
    let facts = Tree.weighted_cons(given, true, Tree.weighted_nil)
    Tree.Certificate.search(facts, goal, items, work{argument}, order)

define answered(height : Int, items : Int, work : Int{parameter}, order : Tree.SearchOrder) : Int !{{}} =
    let given = Tree.need(height, Root)
    let goal = Tree.done(height, Root)
    let facts = Tree.weighted_cons(given, true, Tree.weighted_nil)
    let found <- search(goal, given, items, work{argument}, order)
    case found
        Tree.WitnessResult.Proved(proof) =>
            let checked <- Tree.Certificate.check(facts, goal, proof{argument})
            case checked
                Tree.WitnessResult.Valid =>
                    return 1
                _ =>
                    return -1
        Tree.WitnessResult.Refuted =>
            return 0
        _ =>
            return 2

define refuted(height : Int, items : Int, work : Int{parameter}, order : Tree.SearchOrder) : Int !{{}} =
    let given = Tree.refused(height, Root)
    let found <- search(Tree.done(height, Root), given, items, work{argument}, order)
    case found
        Tree.WitnessResult.Refuted =>
            return 0
        _ =>
            return 2

define early() : Tree.SearchOrder !{{}} =
    return Tree.SearchOrder.Earliest

define late() : Tree.SearchOrder !{{}} =
    return Tree.SearchOrder.Latest
"""

BUDGET = {"parameter": ", spare : Int", "argument": ", spare"}
NO_BUDGET = {"parameter": "", "argument": ""}

SOURCES = {
    "plain": HEADER + LEAF + QUERIES.format(**NO_BUDGET),
    # The bounded rule spends its unit on an item no other rule reads.
    "bounded": HEADER
    + LEAF
    + "    rule aside : need(N, P) |- extra #[uses = spare]\n"
    + QUERIES.format(**BUDGET),
    # Every answer spends one unit, so each counts more than any question.
    "bounded leaf": HEADER
    + LEAF.rstrip("\n")
    + " #[uses = spare]\n"
    + QUERIES.format(**BUDGET),
    "schematic": HEADER
    + LEAF
    + "    rule any : never |- seen(P)\n"
    + QUERIES.format(**NO_BUDGET),
}
UNBOUNDED = 10**7


@pytest.fixture(scope="module")
def modules() -> dict[str, QiecModule]:
    """Each deduction with its queries, checked."""
    found = {}
    for name, source in SOURCES.items():
        checked = loads(source).qiec
        assert checked is not None
        found[name] = checked
    return found


def _run(module: QiecModule, name: str, *args: HostValue | HeldValue) -> HeldValue:
    """Run a computation of a module with its foreign handlers.

    Parameters
    ----------
    module : QiecModule
        The module.
    name : str
        The computation.
    *args : HostValue | HeldValue
        Its arguments.

    Returns
    -------
    HeldValue
        Its value.
    """
    root = next(item for item in module.computations if item.name == name)
    handlers = foreign_handler_configuration(
        module, reached=reached_handlers(module, root.id)
    )
    runtime = RuntimeConfiguration(
        selections=(RuntimeSelection(provider="core", options={"handlers": handlers}),)
    )
    return run_named(
        module, name, args, runtime=runtime, record_trace=False, fuel=10**8
    ).value


def _verdict(
    module: QiecModule, query: str, order: str, height: int, items: int, work: int
) -> HeldValue:
    """Ask a question of a height at an order, with one unit of any budget."""
    chosen = _run(module, order)
    assert isinstance(chosen, RuntimeConstructor)
    root = next(item for item in module.computations if item.name == query)
    spare = (1,) if len(root.parameters) == 5 else ()
    return _run(module, query, height, items, work, *spare, chosen)


PROVED, REFUTED, UNFINISHED = 1, 0, 2


@pytest.mark.parametrize("height", [1, 3])
@pytest.mark.parametrize(
    ("name", "order", "least"),
    [
        ("plain", "early", lambda h: 2 * (2 ** (h + 1) - 1)),
        ("plain", "late", lambda h: 3 * h + 2),
        ("bounded", "early", lambda h: 2 * (2 ** (h + 1) - 1)),
        ("bounded", "late", lambda h: 2 * h + 2),
        ("bounded leaf", "early", lambda h: 2 * (2 ** (h + 1) - 1)),
        # No question spends a unit and every answer does, so all the
        # questions come first in either order.
        ("bounded leaf", "late", lambda h: 2 ** (h + 1) - 1 + h + 1),
        ("schematic", "early", lambda h: 2 * (2 ** (h + 1) - 1)),
        ("schematic", "late", lambda h: 2 * h + 2),
    ],
)
def test_the_goal_is_the_item_the_order_makes_it(modules, name, order, least, height):
    """The least item limit that proves the goal is its place in the order."""
    limit = least(height)
    module = modules[name]
    assert _verdict(module, "answered", order, height, limit, UNBOUNDED) == PROVED
    assert (
        _verdict(module, "answered", order, height, limit - 1, UNBOUNDED) == UNFINISHED
    )


@pytest.mark.parametrize("name", SOURCES)
def test_a_tall_tree_needs_one_branch_only_taking_the_latest_first(modules, name):
    """A thousand units settle one branch of height 12 and not its tree.

    The tree has 8191 questions, and taking one costs a unit. Where an answer
    counts more than a question, the latest item first settles them all too.
    """
    late = UNFINISHED if name == "bounded leaf" else PROVED
    assert _verdict(modules[name], "answered", "late", 12, 10**6, 1000) == late
    assert _verdict(modules[name], "answered", "early", 12, 10**6, 1000) == UNFINISHED


@pytest.mark.parametrize("order", ["early", "late"])
@pytest.mark.parametrize("name", SOURCES)
def test_a_finished_search_refutes_in_either_order(modules, name, order):
    """No rule answers a refused question, so the closure is its 15 items."""
    assert _verdict(modules[name], "refuted", order, 3, 15, UNBOUNDED) == REFUTED


def _questions(height: int, path: Ground = "Root") -> Iterator[tuple[int, Ground]]:
    """The questions of a tree, by height and path."""
    yield height, path
    if height:
        for step in ("Path::First", "Path::Second"):
            yield from _questions(height - 1, (step, path))


def _item(presentation: RulePresentation, judgment: str, *arguments: Ground) -> Item:
    """An item of a presentation, by its judgment form's name."""
    (form,) = (form for form in presentation.judgments if form.name == judgment)
    return Item(family=form.id, arguments=arguments)


def _read(presentation: RulePresentation, item: Item) -> tuple[Ground, ...]:
    """An item as its judgment form's name and its arguments."""
    (form,) = (form for form in presentation.judgments if form.id == item.family)
    return (form.name, *item.arguments)


def _adapter(module: QiecModule) -> tuple[RulePresentation, DeductionWitness]:
    """The rules of a module's certificate search and its descriptor."""
    adapter = next(
        handler.foreign
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionWitness)
        and handler.foreign.mode == "witness"
    )
    assert isinstance(adapter.presentation, RulePresentation)
    return adapter.presentation, adapter


@pytest.mark.parametrize("asked", ["need", "refused"])
@pytest.mark.parametrize("order", ["earliest", "latest"])
def test_the_closure_is_the_same_set_in_either_order(modules, order, asked):
    """Every question of the tree, and every answer when it is not refused."""
    chosen: SearchOrder = order
    presentation, _ = _adapter(modules["plain"])
    tree = set(_questions(3))
    expected = {(asked, n, path) for n, path in tree}
    if asked == "need":
        expected |= {("done", n, path) for n, path in tree}
    found = [
        item
        for item, _ in boolean_discoveries(
            IndexedChart(presentation),
            [(_item(presentation, asked, 3, "Root"), None)],
            lambda item: True,
            lambda: None,
            order=chosen,
        )
    ]
    assert len(found) == len(set(found))
    assert {_read(presentation, item) for item in found} == expected


@pytest.mark.parametrize("order", ["earliest", "latest"])
def test_the_graded_closure_is_the_same_set_in_either_order(modules, order):
    """A question at no unit, an answer at one, and the unit's cut at zero."""
    chosen: SearchOrder = order
    presentation, adapter = _adapter(modules["bounded leaf"])
    tree = set(_questions(3))
    asked = {(("need", n, path), (0,)) for n, path in tree}
    answered = {(("done", n, path), (1,)) for n, path in tree}
    for budget, expected in ((1, asked | answered), (0, asked)):
        closure = GradedClosure(
            IndexedChart(presentation),
            {rule: (1,) for rule, _ in adapter.budgets},
            (budget,),
            lambda item: True,
            lambda: None,
            order=chosen,
        )
        given = [(_item(presentation, "need", 3, "Root"), None)]
        found = [
            (_read(presentation, item), grade)
            for item, grade, _ in closure.discoveries(given)
        ]
        assert len(found) == len(expected)
        assert set(found) == expected
        assert (closure.new_cut() is None) == (budget == 1)


@pytest.mark.parametrize("elements", [True, False], ids=["positions", "elements"])
def test_a_first_order_module_searches_in_the_order_it_is_given(modules, elements):
    """An order is held as its position where the elements of finite families are.

    Latest first needs eleven items at height 3, and earliest first thirty.
    """
    module = first_order_module(modules["plain"], elements=elements)
    early, late = _run(module, "early"), _run(module, "late")
    assert isinstance(late, RuntimeConstructor) != elements
    assert _run(module, "answered", 3, 11, 10**6, late) == PROVED
    assert _run(module, "answered", 3, 10, 10**6, late) == UNFINISHED
    assert _run(module, "answered", 3, 30, 10**6, early) == PROVED
    assert _run(module, "answered", 3, 29, 10**6, early) == UNFINISHED


DIAMOND = """import std.semiring

object Domain : FinSet 1

deduction Ways[W = std.semiring.Boolean] : Domain -> Domain
    atoms start, near, far, target, farther
    rule near : start |- near
    rule far : start |- far
    rule across : near |- target
    rule on : far |- farther
    rule back : farther |- target

define listed() : Ways.WeightedItems !{} =
    Ways.closure(Ways.weighted_cons(Ways.start, true, Ways.weighted_nil))
"""

SEARCHED = """
define found() : Ways.WitnessResult !{} =
    let facts = Ways.weighted_cons(Ways.start, true, Ways.weighted_nil)
    Ways.Certificate.search(facts, Ways.target, 10, 100, Ways.SearchOrder.Latest)
"""


LEXICAL = DIAMOND.replace(
    "    atoms start,", "    atoms span, S, word, start,"
).replace(
    """
define listed() : Ways.WeightedItems !{} =
    Ways.closure(Ways""",
    """    lexicon
        "word" : S = word

define listed(words : String[Fin 1]) : Ways.WeightedItems !{} =
    Ways.goals(words, Ways""",
)


def _listed(module: QiecModule, *arguments: tuple[str, ...]) -> list[str]:
    """The atoms a chart lists, in its order, without the spans of its words."""
    names = {item.id: item.name for item in module.constructors}
    listed, cells = _run(module, "listed", *arguments), []
    while isinstance(listed, RuntimeConstructor) and listed.fields:
        item, _, listed = listed.fields
        assert isinstance(item, RuntimeConstructor)
        if not item.fields:
            cells.append(names[item.constructor].removeprefix("Ways."))
    return cells


@pytest.mark.parametrize("searched", [False, True], ids=["alone", "searched"])
@pytest.mark.parametrize(
    ("source", "sentence", "arguments"),
    [(DIAMOND, "(", ()), (LEXICAL, '[1](["word"], ', (("word",),))],
    ids=["rules", "lexicon"],
)
def test_a_chart_lists_its_items_by_round_beside_a_search_of_any_order(
    source: str, sentence: str, arguments: tuple[tuple[str, ...], ...], searched: bool
):
    """`target` is one step from `near`, though the latest-first search goes by `far`.

    A chart lists an item by the fewest rounds that conclude it, so `target`
    stands beside `farther`, before it in the order of the atoms. The goals of
    a sentence and the closure of facts are listed alike.
    """
    query = SEARCHED.replace("search(", f"search{sentence}") if searched else ""
    module = loads(source + query).qiec
    assert module is not None
    assert _listed(module, *arguments) == ["start", "near", "far", "target", "farther"]


def test_a_latest_first_search_proves_by_the_latest_item():
    """`far` is concluded after `near`, so its consequences are taken first."""
    module = loads(DIAMOND + SEARCHED).qiec
    assert module is not None
    names = {item.id: item.name for item in module.constructors}
    proved = _run(module, "found")
    assert isinstance(proved, RuntimeConstructor)
    (proof,) = proved.fields
    assert isinstance(proof, RuntimeConstructor)
    assert names[proof.constructor] == "Ways.Certificate.rule.back"
