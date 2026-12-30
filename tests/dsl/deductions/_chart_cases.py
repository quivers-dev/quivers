"""Weighted charts whose rounds are recomputed independently of the engine.

Each `Shape` states one rule system twice: as a QVR deduction, and as Python
functions from premise items to a conclusion. `rounds` recomputes every rule
over the whole chart until the chart repeats, with the semiring's operations
on Python numbers, so it shares no matching, indexing, or arithmetic with the
machine. Weights are drawn from a seeded generator.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from itertools import product

import didactic.api as dx

type Term = str | int | tuple[Term, ...]
"""An item: an atom, a position, or a constructor before its fields."""

type Number = int | float

type Occurrence = tuple[Term, Number]
"""An axiom or a fact with its weight."""


class Algebra(dx.Model):
    """A standard semiring on Python numbers.

    Parameters
    ----------
    name : str
        Its name in ``std.semiring``.
    carrier : str
        The QVR type of its elements.
    zero, unit : int or float
        The identities of its sum and product.
    exact : bool
        Whether sums and products of its elements do not round.
    learned : bool
        Whether rules and lexical entries may carry learned weights.
    plus, times : Callable
        Its operations.
    draw : Callable
        Draws an element that is not the zero.
    """

    name: str
    carrier: str
    zero: int | float
    unit: int | float
    exact: bool
    learned: bool
    plus: Callable[[Number, Number], Number] = dx.field(opaque=True)
    times: Callable[[Number, Number], Number] = dx.field(opaque=True)
    draw: Callable[[random.Random], Number] = dx.field(opaque=True)


def _log_sum(left: Number, right: Number) -> Number:
    """The logarithm of the sum of two exponentials.

    Parameters
    ----------
    left, right : int or float
        The logarithms.

    Returns
    -------
    int or float
        The logarithm of their sum.
    """
    high, low = max(left, right), min(left, right)
    return high if low == -math.inf else high + math.log1p(math.exp(low - high))


def _sum(left: Number, right: Number) -> Number:
    """Add two numbers.

    Parameters
    ----------
    left, right : int or float
        The numbers.

    Returns
    -------
    int or float
        Their sum.
    """
    return left + right


ALGEBRAS = (
    Algebra(
        name="LogProb",
        carrier="LogWeight",
        zero=-math.inf,
        unit=0.0,
        exact=False,
        learned=True,
        plus=_log_sum,
        times=_sum,
        draw=lambda draw: draw.uniform(-3.0, 1.0),
    ),
    Algebra(
        name="Viterbi",
        carrier="LogWeight",
        zero=-math.inf,
        unit=0.0,
        exact=False,
        learned=True,
        plus=max,
        times=_sum,
        draw=lambda draw: draw.uniform(-3.0, 1.0),
    ),
    Algebra(
        name="Boolean",
        carrier="Bool",
        zero=0,
        unit=1,
        exact=True,
        learned=False,
        plus=max,
        times=min,
        draw=lambda draw: 1,
    ),
    Algebra(
        name="Counting",
        carrier="Int",
        zero=0,
        unit=1,
        exact=True,
        learned=False,
        plus=_sum,
        times=lambda left, right: left * right,
        draw=lambda draw: draw.randint(1, 4),
    ),
    Algebra(
        name="Tropical",
        carrier="Real",
        zero=math.inf,
        unit=0.0,
        exact=False,
        learned=False,
        plus=min,
        times=_sum,
        draw=lambda draw: draw.uniform(0.0, 3.0),
    ),
    Algebra(
        name="Godel",
        carrier="Real",
        zero=0.0,
        unit=1.0,
        exact=False,
        learned=False,
        plus=max,
        times=min,
        draw=lambda draw: draw.uniform(0.1, 1.0),
    ),
)


class Rule(dx.Model):
    """One rule as a function of its premise items.

    Parameters
    ----------
    name : str
        The rule's name.
    arity : int
        The number of its premises.
    conclude : Callable
        The conclusion of a premise tuple, or ``None`` when the rule does
        not apply to it.
    key : str or None
        The name its learned weight is stored under, as a format of the
        premises' written fields, or ``None`` for a rule of unit weight.
    keys : tuple of str
        The names the format takes in the tests' inputs.
    """

    name: str
    arity: int
    conclude: Callable[..., Term | None] = dx.field(opaque=True)
    key: str | None = None
    keys: tuple[str, ...] = ()


class Shape(dx.Model):
    """One rule system, in QVR and in Python.

    Parameters
    ----------
    name : str
        A label for test identifiers.
    text : str
        The deduction, with ``SEMIRING`` for its semiring and ``LEARNED``
        for the attribute of a rule or entry with a learned weight.
    rules : tuple of Rule
        The same rules as functions.
    lexicon : tuple of tuple of str, Term and str or None
        Each entry's word, category and stored weight name.
    goal : Callable
        Whether an item is a goal over a sentence of a given length.
    longest : int
        The longest sentence a test draws.
    facts : Callable
        Draws extra facts over a sentence of a given length.
    """

    name: str
    text: str
    rules: tuple[Rule, ...] = dx.field(opaque=True)
    lexicon: tuple[tuple[str, Term, str | None], ...] = dx.field(opaque=True)
    goal: Callable[[Term, int], bool] = dx.field(opaque=True)
    longest: int
    facts: Callable[[random.Random, int], tuple[Term, ...]] = dx.field(opaque=True)


def _join(left: Term, right: Term) -> Term | None:
    """Join two adjacent states.

    Parameters
    ----------
    left, right : Term
        The premise items.

    Returns
    -------
    Term or None
        The state over both, or ``None``.
    """
    match left, right:
        case ("state", i, k, x), ("state", k2, j, y) if k == k2 and x == y:
            return ("state", i, j, x)
    return None


def _covers(category: str) -> Callable[[Term, int], bool]:
    """Whether an item is a span of a category over a sentence.

    Parameters
    ----------
    category : str
        The start category.

    Returns
    -------
    Callable
        The test of an item and a sentence's length.
    """
    return lambda item, length: item == ("span", 0, length, category)


def _states(draw: random.Random, length: int) -> tuple[Term, ...]:
    """Draw states over parts of a sentence, one of them possibly twice.

    Parameters
    ----------
    draw : random.Random
        The generator.
    length : int
        The sentence's length.

    Returns
    -------
    tuple of Term
        The items.
    """
    found: list[Term] = []
    for _ in range(draw.randint(1, 3)):
        start = draw.randrange(length)
        found.append(("state", start, draw.randint(start + 1, length), "S"))
    return tuple(found)


JOINING = Shape(
    name="joining",
    text="""
deduction D[W = std.semiring.SEMIRING] : Token -> Token [start=S]
    atoms S, A, B, state, word
    rule seed : span(I, J, A) |- state(I, J, S) LEARNED
    rule other : span(I, J, B) |- state(I, J, S) LEARNED
    rule join : state(I, K, X), state(K, J, X) |- state(I, J, X) LEARNED
    rule done : state(I, J, S) |- span(I, J, S)
    lexicon
        "a" : A = word LEARNED
        "a" : B = word LEARNED
        "b" : B = word
""",
    rules=(
        Rule(
            name="seed",
            arity=1,
            key="D.rule.seed:",
            keys=("D.rule.seed:",),
            conclude=lambda p: (
                ("state", p[1], p[2], "S") if p[0] == "span" and p[3] == "A" else None
            ),
        ),
        Rule(
            name="other",
            arity=1,
            key="D.rule.other:",
            keys=("D.rule.other:",),
            conclude=lambda p: (
                ("state", p[1], p[2], "S") if p[0] == "span" and p[3] == "B" else None
            ),
        ),
        Rule(
            name="join",
            arity=2,
            key="D.rule.join:{0[3]}",
            keys=("D.rule.join:S",),
            conclude=_join,
        ),
        Rule(
            name="done",
            arity=1,
            conclude=lambda p: (
                ("span", p[1], p[2], "S") if p[0] == "state" and p[3] == "S" else None
            ),
        ),
    ),
    lexicon=(
        ("a", "A", "D.lex.0"),
        ("a", "B", "D.lex.1"),
        ("b", "B", None),
    ),
    goal=_covers("S"),
    longest=5,
    facts=_states,
)


def _states_of_a(draw: random.Random, length: int) -> tuple[Term, ...]:
    """Draw states of the category ``A`` over parts of a sentence.

    Parameters
    ----------
    draw : random.Random
        The generator.
    length : int
        The sentence's length.

    Returns
    -------
    tuple of Term
        The items.
    """
    return tuple(
        (*item[:3], "A") for item in _states(draw, length) if isinstance(item, tuple)
    )


def _climb(item: Term) -> Term | None:
    """Add one wrapper to a held item of fewer than three.

    Parameters
    ----------
    item : Term
        The premise item.

    Returns
    -------
    Term or None
        The wrapped item, or ``None``.
    """
    match item:
        case ("held", _, _, ("wrap", ("wrap", ("wrap", _)))):
            return None
        case ("held", start, end, inner):
            return ("held", start, end, ("wrap", inner))
    return None


def _open(item: Term) -> Term | None:
    """Forget an item wrapped at least twice, but not where it is.

    Parameters
    ----------
    item : Term
        The premise item.

    Returns
    -------
    Term or None
        The open span, or ``None``.
    """
    match item:
        case ("held", start, end, ("wrap", ("wrap", _))):
            return ("open", start, end)
    return None


CHAINING = Shape(
    name="chaining",
    text="""
deduction D[W = std.semiring.SEMIRING] : Token -> Token [start=S, depth=4]
    atoms S, A, held, open, word
    constructor wrap : Item -> Item
    rule enter : span(I, J, A) |- held(I, J, A) LEARNED
    rule climb : held(I, J, X) |- held(I, J, wrap(X)) LEARNED
    rule leave : held(I, J, wrap(wrap(X))) |- open(I, J)
    rule merge : open(I, K), open(K, J) |- open(I, J)
    rule done : open(I, J) |- span(I, J, S)
    lexicon
        "a" : A = word LEARNED
        "b" : A = word
""",
    rules=(
        Rule(
            name="enter",
            arity=1,
            key="D.rule.enter:",
            keys=("D.rule.enter:",),
            conclude=lambda p: (
                ("held", p[1], p[2], "A") if p[0] == "span" and p[3] == "A" else None
            ),
        ),
        Rule(
            name="climb",
            arity=1,
            key="D.rule.climb:{0[3]}",
            keys=(
                "D.rule.climb:A",
                "D.rule.climb:wrap(A)",
                "D.rule.climb:wrap(wrap(A))",
            ),
            conclude=_climb,
        ),
        Rule(
            name="leave",
            arity=1,
            conclude=_open,
        ),
        Rule(
            name="merge",
            arity=2,
            conclude=lambda p, q: (
                ("open", p[1], q[2])
                if p[0] == q[0] == "open" and p[2] == q[1]
                else None
            ),
        ),
        Rule(
            name="done",
            arity=1,
            conclude=lambda p: ("span", p[1], p[2], "S") if p[0] == "open" else None,
        ),
    ),
    lexicon=(("a", "A", "D.lex.0"), ("b", "A", None)),
    goal=_covers("S"),
    longest=3,
    facts=lambda draw, length: (("held", 0, length, ("wrap", "A")),) * 2,
)

GUARDED = Shape(
    name="guarded",
    text="""
deduction D[W = std.semiring.SEMIRING] : Token -> Token [start=whole]
    atoms A, B, state, whole, word
    rule seed : span(I, J, X) |- state(I, J, X)
    rule join : state(I, K, X), state(K, J, X) |- state(I, J, X) when X != B LEARNED
    rule bridge : state(I, K, A), state(K, M, B), state(M, J, A) |- state(I, J, A)
    rule done : state(I, J, X) |- whole(I, J)
    lexicon
        "a" : A = word LEARNED
        "b" : B = word LEARNED
        "a" : B = word
""",
    rules=(
        Rule(
            name="seed",
            arity=1,
            conclude=lambda p: ("state", *p[1:]) if p[0] == "span" else None,
        ),
        Rule(
            name="join",
            arity=2,
            key="D.rule.join:{0[3]}",
            keys=("D.rule.join:A",),
            conclude=lambda p, q: (
                ("state", p[1], q[2], p[3])
                if p[0] == q[0] == "state" and p[2] == q[1] and p[3] == q[3] != "B"
                else None
            ),
        ),
        Rule(
            name="bridge",
            arity=3,
            conclude=lambda p, q, r: (
                ("state", p[1], r[2], "A")
                if p[0] == q[0] == r[0] == "state"
                and (p[2], q[2]) == (q[1], r[1])
                and (p[3], q[3], r[3]) == ("A", "B", "A")
                else None
            ),
        ),
        Rule(
            name="done",
            arity=1,
            conclude=lambda p: ("whole", p[1], p[2]) if p[0] == "state" else None,
        ),
    ),
    lexicon=(
        ("a", "A", "D.lex.0"),
        ("b", "B", "D.lex.1"),
        ("a", "B", None),
    ),
    goal=lambda item, length: isinstance(item, tuple) and item[0] == "whole",
    longest=5,
    facts=_states_of_a,
)

SEEDED = Shape(
    name="seeded",
    text="""
deduction D[W = std.semiring.SEMIRING] : Token -> Token [start=whole]
    atoms A, B, state, seen, whole, word
    rule axiom : |- seen(B)
    rule take : span(I, J, X), seen(B) |- state(I, J, X) LEARNED
    rule pair : state(I, K, X), seen(Y), state(K, J, Y) |- whole(I, J)
    lexicon
        "a" : A = word LEARNED
        "b" : B = word LEARNED
        "a" : B = word
""",
    rules=(
        Rule(name="axiom", arity=0, conclude=lambda: ("seen", "B")),
        Rule(
            name="take",
            arity=2,
            key="D.rule.take:{0[3]}",
            keys=("D.rule.take:A", "D.rule.take:B"),
            conclude=lambda p, q: (
                ("state", *p[1:]) if p[0] == "span" and q == ("seen", "B") else None
            ),
        ),
        Rule(
            name="pair",
            arity=3,
            conclude=lambda p, q, r: (
                ("whole", p[1], r[2])
                if p[0] == r[0] == "state"
                and q[0] == "seen"
                and p[2] == r[1]
                and q[1] == r[3]
                else None
            ),
        ),
    ),
    lexicon=GUARDED.lexicon,
    goal=lambda item, length: isinstance(item, tuple) and item[0] == "whole",
    longest=5,
    facts=lambda draw, length: (("seen", "B"), ("seen", "A")),
)

SHAPES = (JOINING, CHAINING, GUARDED, SEEDED)


def source(shape: Shape, algebra: Algebra, facts: Sequence[Occurrence]) -> str:
    """The deduction with a computation listing every item from given facts.

    Parameters
    ----------
    shape : Shape
        The rule system.
    algebra : Algebra
        The semiring.
    facts : Sequence of tuple of Term and int or float
        The facts, whose weights are the listing's arguments.

    Returns
    -------
    str
        The module's text, with ``listed`` over the tokens and one weight
        for each fact.
    """
    text = shape.text.replace("SEMIRING", algebra.name).replace(
        " LEARNED", " #[learnable]" if algebra.learned else ""
    )
    rows = "D.weighted_nil"
    for index, (item, _) in reversed(tuple(enumerate(facts))):
        rows = f"D.weighted_cons({written(item)}, w{index}, {rows})"
    weights = "".join(f", w{index} : {algebra.carrier}" for index in range(len(facts)))
    row = "!{params}" if algebra.learned else "!{}"
    return f"""import std.semiring

object Token : FinSet 2
{text}
define listed[n : Nat](tokens : String[Fin n]{weights}) : D.WeightedItems {row} =
    D.closure(tokens, {rows})
"""


def written(item: Term) -> str:
    """An item as a QVR value.

    Parameters
    ----------
    item : Term
        The item.

    Returns
    -------
    str
        Its spelling, with every symbol qualified by the deduction.
    """
    if isinstance(item, int):
        return str(item)
    if isinstance(item, str):
        return f"D.{item}"
    return f"D.{item[0]}({', '.join(written(field) for field in item[1:])})"


def _written_fields(item: Term) -> tuple[str, ...]:
    """An item's label and fields as a weight's name writes them.

    Parameters
    ----------
    item : Term
        The item.

    Returns
    -------
    tuple of str
        Each part, unqualified.
    """
    parts = item if isinstance(item, tuple) else (item,)
    return tuple(written(part).replace("D.", "") for part in parts)


def axioms(
    shape: Shape,
    algebra: Algebra,
    tokens: Sequence[str],
    parameters: Mapping[str, float],
) -> tuple[Occurrence, ...]:
    """The lexical items of a sentence with their weights.

    Parameters
    ----------
    shape : Shape
        The rule system.
    algebra : Algebra
        The semiring.
    tokens : Sequence of str
        The sentence.
    parameters : Mapping of str to float
        The learned weights.

    Returns
    -------
    tuple of tuple of Term and int or float
        One occurrence for each entry of each token.
    """
    return tuple(
        (
            ("span", position, position + 1, category),
            parameters.get(key, algebra.unit) if key else algebra.unit,
        )
        for position, token in enumerate(tokens)
        for word, category, key in shape.lexicon
        if word == token
    )


def rounds(
    shape: Shape,
    algebra: Algebra,
    occurrences: Sequence[Occurrence],
    parameters: Mapping[str, float],
) -> tuple[dict[Term, Number], dict[Term, int]]:
    """Recompute every rule over the whole chart until the chart repeats.

    Parameters
    ----------
    shape : Shape
        The rule system.
    algebra : Algebra
        The semiring.
    occurrences : Sequence of tuple of Term and int or float
        The axioms and the facts.
    parameters : Mapping of str to float
        The learned weights.

    Returns
    -------
    tuple of dict and dict
        Each item's weight, and the round it entered the chart in.

    Raises
    ------
    AssertionError
        If the chart does not repeat within a hundred rounds.
    """
    chart: dict[Term, Number] = {}
    entered: dict[Term, int] = {}
    for round_ in range(1, 100):
        following: dict[Term, Number] = {}
        contributions = list(occurrences)
        for rule in shape.rules:
            for premises in product(chart, repeat=rule.arity):
                try:
                    conclusion = rule.conclude(*premises)
                except IndexError, TypeError:
                    conclusion = None
                if conclusion is None:
                    continue
                weight = algebra.unit
                for premise in premises:
                    weight = algebra.times(weight, chart[premise])
                if rule.key is not None:
                    key = rule.key.format(*map(_written_fields, premises))
                    learned = parameters.get(key, algebra.unit)
                    weight = algebra.times(weight, learned)
                contributions.append((conclusion, weight))
        for item, weight in contributions:
            if weight == algebra.zero:
                continue
            following[item] = (
                algebra.plus(following[item], weight) if item in following else weight
            )
            entered.setdefault(item, round_)
        if following == chart:
            return chart, entered
        chart = following
    raise AssertionError("the chart does not repeat within a hundred rounds")
