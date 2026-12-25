"""The weighted chart against the iteration that recomputes every round.

`_naive` is the reference: each round it recomputes the facts and every rule
instance over the whole previous chart. The generated chart adds in a round
only the derivations of that round's height, so the two have to agree on the
settled weights, on which items are listed, and on the round in which each
item enters. A listing is ordered by that round and, within one, by the
structural order of the items.
"""

import random
from collections.abc import Callable, Sequence
from itertools import product

import didactic.api as dx
import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.entries import invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.module import QiecModule


class Algebra(dx.Model):
    """A standard semiring whose sums and products are exact on small integers."""

    name: str
    weights: tuple[int, ...]
    zero: float
    plus: Callable[[float, float], float] = dx.field(opaque=True)
    times: Callable[[float, float], float] = dx.field(opaque=True)
    literal: Callable[[int], str] = dx.field(opaque=True)


class Fact(dx.Model):
    """A numbered atom and its weight."""

    item: int
    weight: int


class Rule(dx.Model):
    """A rule of unit weight over numbered atoms."""

    premises: tuple[int, ...]
    conclusion: int


class Rules(dx.Model):
    """A propositional system."""

    facts: tuple[Fact, ...]
    rules: tuple[Rule, ...]


ATOMS = 7
COUNTING = Algebra(
    name="Counting",
    weights=(1, 2, 3),
    zero=0.0,
    plus=lambda a, b: a + b,
    times=lambda a, b: a * b,
    literal=str,
)
BOOLEAN = Algebra(
    name="Boolean",
    weights=(1,),
    zero=0.0,
    plus=max,
    times=min,
    literal=lambda weight: "true",
)
TROPICAL = Algebra(
    name="Tropical",
    weights=(0, 1, 4),
    zero=float("inf"),
    plus=min,
    times=lambda a, b: a + b,
    literal=lambda weight: f"{weight}.0",
)


def _naive(algebra: Algebra, system: Rules) -> list[tuple[int, float]]:
    """The settled chart, in order of entry round and then of declaration."""
    chart: dict[int, float] = {}
    entered: dict[int, int] = {}
    for round_ in range(1, 200):
        following: dict[int, float] = {}
        contributions = [(fact.item, float(fact.weight)) for fact in system.facts]
        for rule in system.rules:
            premises = rule.premises
            if all(chart.get(item, algebra.zero) != algebra.zero for item in premises):
                weight = chart[premises[0]]
                for item in premises[1:]:
                    weight = algebra.times(weight, chart[item])
                contributions.append((rule.conclusion, weight))
        for item, weight in contributions:
            following[item] = algebra.plus(following.get(item, algebra.zero), weight)
            entered.setdefault(item, round_)
        if following == chart:
            return sorted(chart.items(), key=lambda pair: (entered[pair[0]], pair[0]))
        chart = following
    raise AssertionError("the reference iteration does not settle")


def _random(algebra: Algebra, seed: int, cyclic: bool) -> Rules:
    """A system whose rules conclude later atoms, or any atom when cyclic."""
    draw = random.Random(seed)
    facts = tuple(
        Fact(item=draw.randrange(3), weight=draw.choice(algebra.weights))
        for _ in range(draw.randint(1, 4))
    )
    rules = []
    for _ in range(draw.randint(4, 10)):
        conclusion = draw.randrange(ATOMS) if cyclic else draw.randrange(1, ATOMS)
        below = ATOMS if cyclic else conclusion
        premises = tuple(draw.randrange(below) for _ in range(draw.randint(1, 3)))
        rules.append(Rule(premises=premises, conclusion=conclusion))
    return Rules(facts=facts, rules=tuple(rules))


def _module(algebra: Algebra, system: Rules) -> QiecModule:
    """The system as a deduction whose closure over the facts is listed."""
    rules = "\n".join(
        f"    rule r{index} : {', '.join(f'p{item}' for item in rule.premises)} |- p{rule.conclusion}"
        for index, rule in enumerate(system.rules)
    )
    facts = "D.weighted_nil"
    for fact in reversed(system.facts):
        weight = algebra.literal(fact.weight)
        facts = f"D.weighted_cons(D.p{fact.item}, {weight}, {facts})"
    module = loads(f"""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.{algebra.name}] : Domain -> Domain
    atoms {", ".join(f"p{item}" for item in range(ATOMS))}
{rules}

define listed() : D.WeightedItems !{{}} =
    D.closure({facts})
""").qiec
    assert module is not None
    return module


def _entries(module: QiecModule, name: str) -> list[tuple[RuntimeConstructor, float]]:
    """The items and weights of a listing, in order."""
    rows = invoke_entry(module, name, (), record_trace=False).value
    entries: list[tuple[RuntimeConstructor, float]] = []
    while isinstance(rows, RuntimeConstructor) and rows.fields:
        item, weight, rows = rows.fields
        assert isinstance(item, RuntimeConstructor)
        assert isinstance(weight, torch.Tensor)
        entries.append((item, float(weight)))
    return entries


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(
    ("algebra", "cyclic"),
    [(COUNTING, False), (BOOLEAN, True), (TROPICAL, False)],
    ids=["counting", "boolean-cyclic", "tropical"],
)
def test_the_chart_agrees_with_recomputing_every_round(
    algebra: Algebra, cyclic: bool, seed: int
) -> None:
    system = _random(algebra, seed, cyclic)
    module = _module(algebra, system)
    names = {
        constructor.id: constructor.name.rpartition(".p")[2]
        for constructor in module.constructors
        if constructor.name.startswith("D.p")
    }
    listed = [
        (int(names[item.constructor]), weight)
        for item, weight in _entries(module, "listed")
    ]
    assert listed == _naive(algebra, system)


@pytest.mark.parametrize("premises", list(product((0, 1), repeat=3)), ids=str)
def test_premises_of_one_height_count_each_derivation_once(
    premises: tuple[int, ...],
) -> None:
    """Atom 1 enters one round after atom 0, so over the eight rules every
    premise is in turn the first of the last height, one after it, and one
    before it; each instance multiplies three weights of two."""
    system = Rules(
        facts=(Fact(item=0, weight=2),),
        rules=(
            Rule(premises=(0,), conclusion=1),
            Rule(premises=premises, conclusion=2),
        ),
    )
    listed = _entries(_module(COUNTING, system), "listed")
    assert sorted(weight for _, weight in listed) == [2, 2, 8]


def test_a_semiring_whose_weights_can_cancel_is_refused() -> None:
    """A sum of nonzero weights is nonzero in every chart, so a round that
    adds nothing is the end of the derivations."""
    with pytest.raises(QiecDiagnosticError, match="relies on 'zero-sum-free'"):
        loads("""import std.semiring as SR

semiring Signed : SR.Semiring = algebra Real on Real

object Domain : FinSet 1

deduction D[W = Signed] : Domain -> Domain
    atoms a, b
    rule step : a |- b
""")


ORDERED = """import std.semiring

object Domain : FinSet 1

family Label : Type
    constructor Second : Label
    constructor First : Label
    constructor Named : String -> Label
    constructor Both : Label, Label -> Label

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms z, a
    constructor at : Nat, Nat -> Item
    constructor tag : String, Item -> Item
    constructor has : Label -> Item
    rule keep : has(X) |- has(X)

define listed() : D.WeightedItems !{} =
    D.closure(FACTS)
"""

# in their structural order: constructors as declared, then fields
ITEMS = (
    "D.z",
    "D.a",
    "D.at(2, 9)",
    "D.at(2, 10)",
    "D.at(10, 0)",
    'D.tag("", D.a)',
    'D.tag("B", D.z)',
    'D.tag("a", D.z)',
    'D.tag("a", D.a)',
    'D.tag("a", D.at(1, 1))',
    'D.tag("\u00e9", D.z)',
    "D.has(Second)",
    "D.has(First)",
    'D.has(Named("x"))',
    "D.has(Both(Second, First))",
    "D.has(Both(First, Second))",
)


def _ordered(items: Sequence[str]) -> QiecModule:
    """The closure of the items as facts, given in one order."""
    facts = "D.weighted_nil"
    for item in reversed(items):
        facts = f"D.weighted_cons({item}, true, {facts})"
    module = loads(ORDERED.replace("FACTS", facts)).qiec
    assert module is not None
    return module


def test_the_items_of_one_round_are_listed_in_their_structural_order() -> None:
    shuffled = list(ITEMS)
    random.Random(3).shuffle(shuffled)
    assert shuffled != list(ITEMS)
    straight = [item for item, _ in _entries(_ordered(ITEMS), "listed")]
    mixed = [item for item, _ in _entries(_ordered(shuffled), "listed")]
    assert len(mixed) == len(ITEMS)
    assert mixed == straight


def test_the_order_is_total_and_ties_exactly_the_equal_items() -> None:
    module = _ordered(ITEMS)
    items = [item for item, _ in _entries(module, "listed")]
    for (i, left), (j, right) in product(enumerate(items), repeat=2):
        order = invoke_entry(
            module, "D.$order", (left, right), record_trace=False
        ).value
        equal = invoke_entry(module, "D.$eq", (left, right), record_trace=False).value
        assert isinstance(order, torch.Tensor)
        assert int(order) == (i > j) - (i < j)
        assert bool(equal) == (i == j)


LEXICAL = """import std.semiring

object Token : FinSet 2

deduction D[W = std.semiring.Boolean] : Token -> Token
    atoms span, S, T, word, late, early
    constructor seen : Item -> Item
    rule second : seen(late) |- seen(early)
    rule third : span(I, J, T) |- seen(late)
    rule first : span(I, J, S) |- span(I, J, T)
    rule fourth : span(I, J, S) |- seen(S)
    lexicon
        "x" : S = word

define goals(tokens : String[Fin 1]) : D.WeightedItems !{} =
    D.goals(tokens, FACTS)

define closure(tokens : String[Fin 1]) : D.WeightedItems !{} =
    D.closure(tokens, FACTS)

define listed() : D.WeightedItems !{} =
    goals(["x"])

define closed() : D.WeightedItems !{} =
    closure(["x"])
"""


def test_the_indexed_goals_and_the_closure_list_items_in_one_order() -> None:
    """With no start pattern every item over the sentence is a goal, so the
    indexed chart that answers ``goals`` and the generated one that answers
    ``closure`` list the same items."""
    facts = "D.weighted_cons(D.word, true, D.weighted_cons(D.S, true, D.weighted_nil))"
    module = loads(LEXICAL.replace("FACTS", facts)).qiec
    assert module is not None
    goals = _entries(module, "listed")
    assert len(goals) == 7
    assert goals == _entries(module, "closed")
