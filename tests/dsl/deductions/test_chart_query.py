"""The chart query's record: its identity, its references and its checks."""

import re
import sys
from collections.abc import Callable, Mapping

import didactic.api as dx
import pytest
import torch

from quivers._values import HashedTuple, HeldValue
from quivers.dsl import loads
from quivers.qiec import _weighted_chart
from quivers.qiec._ground_values import Ground, hashed
from quivers.qiec.checking import KernelError
from quivers.qiec._program_scope import core_dependencies
from quivers.qiec.content_hash import ModuleContent
from quivers.qiec.entries import invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.foreign import DeductionChart
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.program_runtime import deduction_item, run_deduction
from quivers.qiec.rules import Item, RulePresentation
from quivers.qiec.serialization import dumps
from quivers.qiec.serialization import loads as load_core

#: Two integers that Python hashes to one number.
COLLIDING = (0, 2**61 - 1)

NUMBERED = """import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Counting] : Domain -> Domain
    atoms done
    constructor at : Int -> Item
    constructor seen : Int -> Item
    rule see : at(X) |- seen(X)
    rule pair : at(X), seen(Y) |- done

define listed(x : Int, y : Int) : D.WeightedItems !{} =
    D.closure(D.weighted_cons(D.at(x), 2, D.weighted_cons(D.at(y), 3, D.weighted_nil)))
"""

GUARDED = """import std.semiring

object Token : FinSet 2

deduction D[W = std.semiring.LogProb] : Token -> Token [start=whole]
    atoms A, B, state, whole, word
    rule seed : span(I, J, X) |- state(I, J, X) #[learnable]
    rule join : state(I, K, X), state(K, J, Y) |- state(I, J, Y) when X != Y
    rule done : state(I, J, X) |- whole(I, J)
    lexicon
        "a" : A = word #[learnable]
        "b" : B = word

define listed[n : Nat](tokens : String[Fin n]) : D.WeightedItems !{params} =
    D.closure(tokens, D.weighted_nil)
"""


HOLDING = """import std.semiring

object Token : FinSet 4

deduction G[W = std.semiring.Counting] : Token -> Token [start=accepted]
    atoms span, state, accepted, leaf
    constructor hold : Nat, Nat, Item -> Item
    rule push : span(I, J, leaf) |- state(hold(I, J, leaf))
    rule pop : state(hold(I, K, X)), state(hold(K, J, X)) |- accepted(I, J)
    lexicon
        "x" : leaf = leaf
"""


def _module(source: str) -> QiecModule:
    """Load a source and lower it.

    Parameters
    ----------
    source : str
        The module's text.

    Returns
    -------
    QiecModule
        The checked module.
    """
    module = loads(source).qiec
    assert module is not None
    return module


def _integer(value: HeldValue | None) -> int:
    """The integer a scalar holds.

    Parameters
    ----------
    value : HeldValue or None
        The scalar.

    Returns
    -------
    int
        Its value.
    """
    assert isinstance(value, torch.Tensor)
    return int(value)


def _goal_chart(module: QiecModule) -> DeductionChart:
    """The module's query of a goal's weight.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    DeductionChart
        The query's record.
    """
    (chart,) = (
        handler.foreign
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionChart)
        and handler.foreign.mode == "goal"
        and handler.foreign.productions is None
    )
    return chart


def _changed(
    module: QiecModule, change: Callable[[DeductionChart], DeductionChart]
) -> QiecModule:
    """The module with each chart query's record changed.

    Parameters
    ----------
    module : QiecModule
        The module.
    change : Callable
        The change.

    Returns
    -------
    QiecModule
        The module, not checked again.
    """
    return module.with_(
        handlers=tuple(
            handler.with_(foreign=change(handler.foreign))
            if isinstance(handler.foreign, DeductionChart)
            else handler
            for handler in module.handlers
        )
    )


@pytest.mark.parametrize("constant", [False, True], ids=["numbers", "every-item"])
def test_items_of_one_hash_stay_apart(
    monkeypatch: pytest.MonkeyPatch, constant: bool
) -> None:
    """Items are interned by value, so a shared hash merges no weights."""
    assert hash(COLLIDING[0]) == hash(COLLIDING[1])
    module = _module(NUMBERED)
    if constant:
        monkeypatch.setattr(Item, "__hash__", lambda self: 7)
    rows = invoke_entry(
        module, "listed", tuple(map(torch.tensor, COLLIDING)), record_trace=False
    ).value
    names = {item.id: item.name for item in module.constructors}
    found: dict[tuple[str, tuple[int, ...]], int] = {}
    while isinstance(rows, RuntimeConstructor) and rows.fields:
        item, weight, rows = rows.fields
        assert isinstance(item, RuntimeConstructor)
        fields = tuple(_integer(field) for field in item.fields)
        found[names[item.constructor], fields] = _integer(weight)
    first, second = COLLIDING
    assert found == {
        ("D.at", (first,)): 2,
        ("D.at", (second,)): 3,
        ("D.seen", (first,)): 2,
        ("D.seen", (second,)): 3,
        ("D.done", ()): 25,
    }


@pytest.mark.parametrize("source", [NUMBERED, GUARDED], ids=["facts", "lexical"])
def test_a_chart_query_survives_the_wire(source: str) -> None:
    module = _module(source)
    returned = load_core(dumps(module))
    assert returned == module
    assert isinstance(returned, QiecModule)
    assert ModuleContent(returned).hashes.module == ModuleContent(module).hashes.module


def test_the_content_hash_reads_the_chart_and_not_the_names_of_its_variables() -> None:
    """Renamed rule variables give the same hash; another bound gives another."""
    unguarded = GUARDED.replace(" when X != Y", "")
    module = _module(unguarded)
    wanted = ModuleContent(module).hashes.declaration("computation", "D.run").hash

    def run_hash(changed: QiecModule) -> str:
        return ModuleContent(changed).hashes.declaration("computation", "D.run").hash

    renamed = unguarded
    for old, new in (("I", "P"), ("J", "Q"), ("K", "R"), ("X", "U"), ("Y", "V")):
        renamed = re.sub(rf"\b{old}\b", new, renamed)
    assert renamed != unguarded
    assert run_hash(_module(renamed)) == wanted
    for change in (
        lambda chart: chart.with_(depth=1),
        lambda chart: chart.with_(start="state"),
        lambda chart: chart.with_(
            lexicon=(("c", chart.lexicon[0][1]), chart.lexicon[1])
        ),
        lambda chart: chart.with_(rule_weights=()),
        lambda chart: chart.with_(
            rule_weights=((*chart.rule_weights[0][:2], chart.rule_weights[0][2][::-1]),)
        ),
    ):
        assert run_hash(_changed(module, change)) != wanted


def test_a_program_keeps_the_weights_and_guards_its_chart_runs() -> None:
    module = _module(GUARDED)
    graph = core_dependencies(module)
    chart = _goal_chart(module)
    assert isinstance(chart.presentation, RulePresentation)
    assert len(chart.weight_computations) == 2
    guards = {guard.id for guard in chart.presentation.conditions}
    assert guards
    (kept,) = (
        graph[handler.id] for handler in module.handlers if handler.foreign == chart
    )
    assert guards | set(chart.weight_computations) <= kept


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda chart: chart.with_(
                item_constructors=(*chart.item_constructors, chart.item_constructors[0])
            ),
            "a deduction's term labels repeat a label",
        ),
        (
            lambda chart: chart.with_(item_constructors=chart.item_constructors[1:]),
            "item labels must be its whole family",
        ),
        (
            lambda chart: chart.with_(lexicon=(("a", ()), chart.lexicon[1])),
            "invalid deduction chart lexical entry",
        ),
        (
            lambda chart: chart.with_(
                rule_weights=(("absent", *chart.rule_weights[0][1:]),)
            ),
            "weights do not match its rules",
        ),
        (
            lambda chart: chart.with_(
                rule_weights=((*chart.rule_weights[0][:2], ("Z",)),)
            ),
            "reads a variable it does not bind",
        ),
        (
            lambda chart: chart.with_(rule_weights=((*chart.rule_weights[0][:2], ()),)),
            "weight computation has another type",
        ),
        (
            lambda chart: chart.with_(lexicon=None, entry_weights=()),
            "invalid deduction chart operation signature",
        ),
        (
            lambda chart: chart.with_(productions=3),
            "weight computation has another type",
        ),
    ],
    ids=[
        "repeated-label",
        "missing-label",
        "lexical-fields",
        "unknown-rule",
        "unbound-variable",
        "weight-type",
        "input",
        "table",
    ],
)
def test_a_changed_chart_record_is_refused(
    change: Callable[[DeductionChart], DeductionChart], message: str
) -> None:
    module = _module(GUARDED)
    with pytest.raises(KernelError, match=message):
        validate_module(_changed(module, change))


def test_a_rule_reads_the_numbers_inside_a_term() -> None:
    """The two spans of a pushed state meet at the position it holds."""
    module = _module(HOLDING)
    for length, wanted in ((1, 0), (2, 1), (4, 3)):
        found = run_deduction(module, "G", tokens=("x",) * length).weight
        assert _integer(found) == wanted


def test_a_run_reads_the_deduction_from_its_declaration() -> None:
    """A schematic rule leaves a deduction to its certificate queries."""
    module = _module("""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, goal
    constructor pred : Item -> Item
    rule specialize : need(goal) |- need(pred(T))
    rule close : need(pred(X)) |- done
""")
    assert module.structures
    with pytest.raises(ValueError) as declared:
        run_deduction(module, "D", tokens=())
    assert str(declared.value) == (
        "deduction 'D' has no goal weight to run; only its certificate queries run it"
    )
    with pytest.raises(KeyError, match="has no deduction 'E'"):
        run_deduction(module, "E", tokens=())


NUMERALS = """import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Counting] : Domain -> Domain
    atoms zero
    constructor succ : Item -> Item
    constructor seen : Item -> Item
    rule see : succ(X) |- seen(X)

define listed(x : D.Item) : D.WeightedItems !{} =
    D.closure(D.weighted_cons(x, 2, D.weighted_nil))
"""


def test_an_item_may_be_nested_deeper_than_the_call_stack() -> None:
    """A chart reads, compares, orders and lists terms without recursion."""
    module = _module(NUMERALS)
    item = deduction_item(module, "D", "zero")
    for _ in range(48 * sys.getrecursionlimit()):
        item = deduction_item(module, "D", "succ", item)
    rows = invoke_entry(module, "listed", (item,), record_trace=False).value
    weights = []
    while isinstance(rows, RuntimeConstructor) and rows.fields:
        weights.append(_integer(rows.fields[1]))
        rows = rows.fields[2]
    assert weights == [2, 2]


def _parts(value: HeldValue) -> list[HeldValue]:
    """Every object reachable from a value through its fields and items.

    Parameters
    ----------
    value : HeldValue
        The value.

    Returns
    -------
    list of HeldValue
        The value and what its models, tuples, lists and mappings hold.
    """
    seen: set[int] = set()
    found: list[HeldValue] = []
    pending = [value]
    while pending:
        part = pending.pop()
        if id(part) in seen:
            continue
        seen.add(id(part))
        found.append(part)
        if isinstance(part, dx.Model):
            pending.extend(getattr(part, name) for name in type(part).__field_specs__)
        elif isinstance(part, Mapping):
            pending.extend((*part.keys(), *part.values()))
        elif isinstance(part, tuple | list | set | frozenset):
            pending.extend(part)
    return found


def test_no_term_of_a_chart_leaves_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A query and a run answer runtime values, never the chart's own terms."""
    kept: list[Ground] = []

    def keeping(value: Ground) -> Ground:
        """Note each term the chart keeps."""
        kept.append(hashed(value))
        return kept[-1]

    monkeypatch.setattr(_weighted_chart, "hashed", keeping)
    module = _module(NUMERALS)
    item = deduction_item(module, "D", "zero")
    for _ in range(3):
        item = deduction_item(module, "D", "succ", item)
    listing = invoke_entry(module, "listed", (item,))
    assert any(isinstance(term, HashedTuple) for term in kept)
    parts = _parts(listing)
    assert item in [part for part in parts if isinstance(part, RuntimeConstructor)]
    assert not [part for part in parts if isinstance(part, HashedTuple)]

    kept.clear()
    run = run_deduction(_module(HOLDING), "G", tokens=("x",) * 4, record_trace=True)
    assert any(isinstance(term, HashedTuple) for term in kept)
    assert not [part for part in _parts(run) if isinstance(part, HashedTuple)]
