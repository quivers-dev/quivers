"""Conclusions that compute the values their item holds.

A conclusion writes an expression of the variables its premises matched
where its item holds a number, a string or a data value: a sum, or a call
of one of the program's computations. These tests pin the derived items and
their number on the generated chart, the forward closure, the agenda
engine, certificate search and certificate checking; that an expression
reads the names its module sees, in a module, a signature and a functor;
that it composes with a rule's guard, its views, its learned weight and a
polymorphic lexical entry; and that an expression a rule cannot evaluate is
refused where it is written.
"""

from __future__ import annotations

import re

import didactic.api as dx
import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import dumps
from quivers.qiec import loads as restored
from quivers.qiec.foreign import DeductionWitness
from quivers.qiec.rules import (
    Ground,
    Rule,
    RulePresentation,
    text_ground,
)
from quivers.stochastic.agenda import DeductionSystem
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

HEADER = """import std.semiring

object Domain : FinSet 1
"""

#: Whether a deduction ``D`` derives a goal from facts, with the found
#: certificate checked, and whether its closure holds an item.
QUERIES = """
define proves(facts : D.WeightedItems, goal : D.Item) : Bool !{} =
    let found <- D.Certificate.search(facts, goal, 200, 20000, D.SearchOrder.Earliest)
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

define closes(facts : D.WeightedItems, goal : D.Item) : Bool !{} =
    let rows <- D.closure(facts)
    holds(rows, goal)
"""

DOUBLE = """
define double(n : Int) : Int !{} =
    return n + n
"""


def _outcomes(text: str, modules: dict[str, str] | None = None) -> dict[str, str]:
    """Each QVR test's outcome in a source, by title."""
    flat = interpret_source(text, loader=MappingLoader(modules or {}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _passes(text: str, modules: dict[str, str] | None = None) -> None:
    """Require a source to have tests and each of them to pass."""
    outcomes = _outcomes(text, modules)
    assert outcomes and set(outcomes.values()) == {"passed"}, outcomes


TOTALS = (
    HEADER
    + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor number : Nat, Int -> Item
    constructor total : Nat, Int -> Item
    rule start : number(0, I) |- total(1, I)
    rule add : total(N, I), number(N, J) |- total(N + 1, I + J)
"""
)


def test_search_and_closure_derive_the_sums_of_the_numbers_read() -> None:
    _passes(
        TOTALS
        + QUERIES
        + """
define facts() : D.WeightedItems !{} =
    return D.weighted_cons(D.number(0, 1), true, D.weighted_cons(D.number(0, 2), true, D.weighted_cons(D.number(1, 3), true, D.weighted_nil)))

test "certificate search and its checker" =
    expect proves(facts(), D.total(2, 4))
    expect proves(facts(), D.total(2, 5))
    expect not proves(facts(), D.total(2, 6))
    expect not proves(facts(), D.total(1, 4))

test "the closure" =
    expect closes(facts(), D.total(2, 4))
    expect closes(facts(), D.total(2, 5))
    expect not closes(facts(), D.total(2, 6))
"""
    )


COUNTED = (
    HEADER
    + """
deduction D[W = std.semiring.Counting] : Domain -> Domain
    constructor first : Int -> Item
    constructor second : Int -> Item
    constructor total : Int -> Item
    rule add : first(I), second(J) |- total(I + J)
"""
)


def test_a_sum_is_one_item_however_many_ways_reach_it() -> None:
    """One plus two and two plus one are two derivations of three."""
    _passes(
        COUNTED
        + """
define count(rows : D.WeightedItems, goal : D.Item) : Int !{} =
    case rows
        D.weighted_nil =>
            return 0
        D.weighted_cons(item, weight, tail) =>
            if item == goal then
                return weight
            else
                count(tail, goal)

define total(n : Int) : Int !{} =
    let rows <- D.closure(D.weighted_cons(D.first(1), 1, D.weighted_cons(D.first(2), 1, D.weighted_cons(D.second(1), 1, D.weighted_cons(D.second(2), 1, D.weighted_nil)))))
    count(rows, D.total(n))

test "the closure counts" =
    expect total(2) == 1
    expect total(3) == 2
    expect total(4) == 1
    expect total(5) == 0
"""
    )


def test_the_agenda_engine_counts_the_same_sums() -> None:
    (system,) = loads(COUNTED).deductions.values()
    assert isinstance(system, DeductionSystem)
    facts = [(side, value) for side in ("first", "second") for value in (1, 2)]
    chart = system.run(
        [], extra_axioms=[(fact, torch.tensor(1)) for fact in facts]
    ).chart
    assert {
        item: float(weight) for item, weight in chart.items() if item[0] == "total"
    } == {("total", 2): 1.0, ("total", 3): 2.0, ("total", 4): 1.0}


YIELD = (
    HEADER
    + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=ok]
    atoms ok, d, v
    constructor said : String, Item -> Item
    rule seed_d : |- said("him", d)
    rule seed_v : |- said("helps", v)
    rule merge : said(S, v), said(T, d) |- said(S + T, ok)
    rule check : said(U, ok), said(S, v), said(T, d) |- said(U, done) when U == S + T
    atoms done
"""
)


def test_a_yield_is_the_concatenation_of_its_parts() -> None:
    _passes(
        YIELD
        + QUERIES
        + """
test "in the order the conclusion writes" =
    expect proves(D.weighted_nil, D.said("helpshim", D.ok))
    expect not proves(D.weighted_nil, D.said("himhelps", D.ok))

test "a guard compares a concatenation" =
    expect proves(D.weighted_nil, D.said("helpshim", D.done))

test "in the closure" =
    expect closes(D.weighted_nil, D.said("helpshim", D.ok))
    expect not closes(D.weighted_nil, D.said("himhelps", D.ok))
"""
    )


#: ``less`` may be negative, which no position is.
POSITIONS = (
    HEADER
    + """
define less(a : Int, b : Int) : Int !{} =
    return a - b

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor at : Nat -> Item
    constructor by : Int -> Item
    constructor back : Nat -> Item
    constructor far : Nat -> Item
    constructor gap : Int -> Item
    rule step : at(I), by(K) |- back(less(I, K))
    rule jump : at(I), at(J) |- far(I + J + 1)
    rule note : at(I), by(K) |- gap(less(I, K))
"""
)


def test_a_computed_position_is_a_natural_number_or_no_conclusion() -> None:
    _passes(
        POSITIONS
        + QUERIES
        + """
define facts(k : Int) : D.WeightedItems !{} =
    return D.weighted_cons(D.at(3), true, D.weighted_cons(D.by(k), true, D.weighted_nil))

define length(rows : D.WeightedItems) : Int !{} =
    case rows
        D.weighted_nil =>
            return 0
        D.weighted_cons(_, _, tail) =>
            let rest <- length(tail)
            return rest + 1

define closed(k : Int) : Int !{} =
    let given <- facts(k)
    let rows <- D.closure(given)
    length(rows)

test "search" =
    expect proves(facts(2), D.back(1))
    expect proves(facts(2), D.far(7))
    expect proves(facts(5), D.gap(0 - 2))

test "closure" =
    expect closes(facts(3), D.back(0))
    expect closed(3) == 5
    expect closes(facts(4), D.gap(0 - 1))
    expect closed(4) == 4
"""
    )


#: Each sum and difference a conclusion may write, over 7 and 2.
WRITTEN = (
    HEADER
    + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor at : Int -> Item
    constructor by : Int -> Item
    constructor word : String -> Item
    constructor out : Int, Int -> Item
    constructor said : String -> Item
    rule less : at(I), by(K) |- out(0, I - K)
    rule left : at(I), by(K) |- out(1, I - K - 1)
    rule nested : at(I), by(K) |- out(2, I - (K - 1))
    rule sum : at(I), by(K) |- out(3, I + K - 1)
    rule numeral : at(I) |- out(4, 1 + I)
    rule negative : at(I) |- out(-1, I - -1)
    rule suffix : word(S) |- said(S + "s")
"""
)


def test_a_conclusion_writes_sums_and_differences() -> None:
    _passes(
        WRITTEN
        + QUERIES
        + """
define facts() : D.WeightedItems !{} =
    return D.weighted_cons(D.at(7), true, D.weighted_cons(D.by(2), true, D.weighted_cons(D.word("cat"), true, D.weighted_nil)))

test "search" =
    expect proves(facts(), D.out(0, 5))
    expect proves(facts(), D.out(1, 4))
    expect proves(facts(), D.out(2, 6))
    expect proves(facts(), D.out(3, 8))
    expect proves(facts(), D.out(4, 8))
    expect proves(facts(), D.out(0 - 1, 8))
    expect proves(facts(), D.said("cats"))
    expect not proves(facts(), D.out(1, 6))
    expect not proves(facts(), D.out(2, 4))

test "closure" =
    expect closes(facts(), D.out(2, 6))
    expect closes(facts(), D.out(0 - 1, 8))
    expect closes(facts(), D.said("cats"))
"""
    )


def test_the_agenda_engine_refuses_a_negative_position() -> None:
    (system,) = loads(POSITIONS).deductions.values()
    assert isinstance(system, DeductionSystem)
    facts = [("at", 3), ("by", 3), ("by", 4)]
    chart = system.run(
        [], extra_axioms=[(fact, torch.tensor(True)) for fact in facts]
    ).chart
    derived = {item for item, _ in chart.items() if item not in facts}
    assert derived == {("back", 0), ("far", 7), ("gap", 0), ("gap", -1)}


CATEGORIES = """
family Cat : Type deriving (Eq, Show)
    constructor Base : Cat
    constructor Slash : Cat, Cat -> Cat

define flip(c : Cat) : Cat !{} =
    case c
        Base =>
            return Base
        Slash(a, b) =>
            return Slash(b, a)
"""


def test_a_conclusion_calls_a_computation_on_data() -> None:
    _passes(
        HEADER
        + CATEGORIES
        + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms seed, done
    constructor cat : Int, Cat -> Item
    constructor pair : Item, Cat -> Item
    rule begin : seed |- cat(3, Slash(Base, Slash(Base, Base)))
    rule turn : cat(N, X) |- cat(N + 1, flip(X)) when N < 5
    rule both : cat(3, X) |- pair(cat(0, flip(flip(X))), Slash(flip(X), Base)) when flip(flip(X)) == X
    rule check : cat(4, Slash(Slash(Base, Base), Base)) |- done
"""
        + QUERIES
        + """
test "a call, a numeral added to an integer, and a guard" =
    let given = D.weighted_cons(D.seed, true, D.weighted_nil)
    expect proves(given, D.done)
    expect proves(given, D.cat(5, Slash(Base, Slash(Base, Base))))
    expect not proves(given, D.cat(5, Slash(Slash(Base, Base), Base)))
    expect not proves(given, D.cat(6, Slash(Slash(Base, Base), Base)))

test "calls below an item and below a constructor" =
    let given = D.weighted_cons(D.seed, true, D.weighted_nil)
    let x = Slash(Base, Slash(Base, Base))
    expect proves(given, D.pair(D.cat(0, x), Slash(Slash(Slash(Base, Base), Base), Base)))
"""
    )


def test_an_expression_written_twice_is_one_value() -> None:
    """One hidden variable stands for each expression at each type."""
    presentation = _presentation(
        HEADER
        + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor n : Int -> Item
    constructor m : Int, Int, Nat -> Item
    constructor at : Nat -> Item
    rule add : n(I), at(J) |- m(I + J, I + J, I + J)
"""
    )
    (rule,) = presentation.rules
    assert [view.arguments for view in rule.views] == [("I", "J"), ("I", "J")]
    integer, again, position = rule.conclusion.arguments
    assert integer == again
    assert integer != position


def _presentation(source: str) -> RulePresentation:
    """The checked rule presentation of a source's one deduction."""
    module = loads(source + QUERIES).qiec
    assert module is not None
    presentation = next(
        handler.foreign.presentation
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionWitness)
    )
    assert isinstance(presentation, RulePresentation)
    return presentation


CALLED = """
    rule merge : n(I) |- n({call}) when I < 10
"""


@pytest.mark.parametrize(
    ("before", "call", "modules"),
    [
        (
            "module M\n    export define double(n : Int) : Int !{} =\n"
            "        return n + n\n",
            "M.double(I)",
            {},
        ),
        ("import Lib\n", "Lib.double(I)", {"Lib": DOUBLE}),
        ("import Lib\nopen Lib (double)\n", "double(I)", {"Lib": DOUBLE}),
        ("import Lib as L\n", "L.double(I)", {"Lib": DOUBLE}),
        (DOUBLE, "double(I)", {}),
    ],
    ids=["held module", "import", "opened", "alias", "own"],
)
def test_a_call_is_read_where_the_rule_is_written(
    before: str, call: str, modules: dict[str, str]
) -> None:
    exported = {
        name: text.replace("define", "export define") for name, text in modules.items()
    }
    imports = before if before.startswith("import") else ""
    _passes(
        imports
        + HEADER
        + (before if not imports else "")
        + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor n : Int -> Item"""
        + CALLED.format(call=call)
        + QUERIES
        + """
test "doubles twice and stops" =
    let given = D.weighted_cons(D.n(3), true, D.weighted_nil)
    expect proves(given, D.n(12))
    expect not proves(given, D.n(24))
""",
        exported,
    )


def test_a_module_and_a_functor_compute_with_their_own_names() -> None:
    """A signature's rule calls a member of the functor's parameter, and a
    deduction in a module the module's own computations, in its conclusion
    and in its guard."""
    _passes(
        HEADER
        + """
signature Meanings
    family M : Type
    define compose(f : M, a : M) : M !{}

module Chart(S : Meanings)
    export deduction signature Core
        constructor cat : Nat, Nat, S.M -> Item
        rule apply : cat(I, K, F), cat(K, J, A) |- cat(I, J, S.compose(F, A))
    export deduction D[W = std.semiring.Boolean] : Domain -> Domain
        extends Core

module Words
    export family M : Type = String
    export define compose(f : M, a : M) : M !{} =
        return f + " " + a

module C = Chart(Words)

module Own
    define double(n : Int) : Int !{} =
        return n + n
    define small(n : Int) : Bool !{} =
        return n < 5
    export deduction D[W = std.semiring.Boolean] : Domain -> Domain
        constructor n : Int -> Item
        rule more : n(I) |- n(double(I)) when small(I)
"""
        + QUERIES.replace("D.", "C.D.")
        + QUERIES.replace("D.", "Own.D.")
        .replace("proves", "own_proves")
        .replace("holds", "own_holds")
        .replace("closes", "own_closes")
        + """
test "a member of the parameter" =
    let given = C.D.weighted_cons(C.D.cat(0, 1, "a"), true, C.D.weighted_cons(C.D.cat(1, 2, "b"), true, C.D.weighted_cons(C.D.cat(2, 3, "c"), true, C.D.weighted_nil)))
    expect proves(given, C.D.cat(0, 3, "a b c"))
    expect not proves(given, C.D.cat(0, 3, "a c b"))
    expect closes(given, C.D.cat(0, 3, "a b c"))

test "the module's own" =
    let given = Own.D.weighted_cons(Own.D.n(3), true, Own.D.weighted_nil)
    expect own_proves(given, Own.D.n(6))
    expect not own_proves(given, Own.D.n(12))
"""
    )


def test_a_symbol_of_the_deduction_hides_a_computation() -> None:
    _passes(
        HEADER
        + """
module M
    define f(n : Int) : Int !{} =
        return n
    export deduction D[W = std.semiring.Boolean] : Domain -> Domain
        atoms f
        constructor n : Int -> Item
        constructor box : Item -> Item
        rule wrap : n(I) |- box(f(n(I)))
"""
        + QUERIES.replace("D.", "M.D.")
        + """
test "the atom is written" =
    expect proves(M.D.weighted_cons(M.D.n(3), true, M.D.weighted_nil), M.D.box(M.D.f(M.D.n(3))))
"""
    )


def test_instances_that_compute_different_values_are_different_rules() -> None:
    _passes(
        HEADER
        + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor n : Int -> Item
    constructor m : Int -> Item
    rule add[k : Nat] : n(I), n(J) |- m(I + J + k)
    rules add[k <= 2]
"""
        + QUERIES
        + """
test "each instance adds its own number" =
    let given = D.weighted_cons(D.n(3), true, D.weighted_nil)
    expect proves(given, D.m(6))
    expect proves(given, D.m(8))
    expect not proves(given, D.m(9))
"""
    )


def test_instances_that_compute_one_value_are_one_rule() -> None:
    source = (
        HEADER
        + """
index Dir = Leftward | Rightward

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor n : Int -> Item
    constructor m : Int -> Item
    rule add[e : Dir] : n(I), n(J) |- m(I + J)
    rules add
"""
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        _outcomes(source)
    assert "are the same rule (n(_0), n(_1) |- m(_0 + _1))" in str(caught.value)


def test_instances_that_differ_under_a_binder_are_different_rules() -> None:
    program = loads(
        HEADER
        + """
syntax Logic
    sorts
        T : object
    constructors
        Fst : T -> T
        Snd : T -> T
        All : (x : T).T -> T

index Side = Fst | Snd

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms seed
    constructor has : Logic.T -> Item
    rule open[e : Side] : seed |- has(All(x. e(x)))
    rules open
"""
    )
    (system,) = program.deductions.values()
    assert isinstance(system, DeductionSystem)
    chart = system.run([], extra_axioms=[(("atom", "seed"), torch.tensor(True))]).chart
    assert len([item for item, _ in chart.items() if item[0] == "has"]) == 2


def test_a_scope_that_binds_a_parameter_is_refused() -> None:
    source = (
        HEADER
        + """
syntax Logic
    sorts
        T : object
    constructors
        Fst : T -> T
        All : (x : T).T -> T

index Side = Fst | Snd

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms seed
    constructor has : Logic.T -> Item
    rule open[e : Side] : seed |- has(All(e. Fst(e)))
    rules open
"""
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        _outcomes(source)
    assert "binds 'e', which is a parameter of the schema" in str(caught.value)


ITEMS = """
define weigh(x : D.Item) : Int !{} =
    case x
        D.leaf(n) =>
            return n
        D.fork(a, b) =>
            let l <- weigh(a)
            let r <- weigh(b)
            return l + r
        _ =>
            return 0
"""


def test_a_total_recursive_computation_reads_a_matched_item() -> None:
    _passes(
        HEADER
        + """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor leaf : Int -> Item
    constructor fork : Item, Item -> Item
    constructor whole : Item -> Item
    constructor weight : Int -> Item
    rule read : whole(X) |- weight(weigh(X))
"""
        + ITEMS
        + QUERIES
        + """
test "the weight of a tree" =
    let given = D.weighted_cons(D.whole(D.fork(D.leaf(2), D.fork(D.leaf(3), D.leaf(4)))), true, D.weighted_nil)
    expect proves(given, D.weight(9))
    expect not proves(given, D.weight(7))
"""
    )


#: Items taken up to exchange, by a signature that names a view.
EXCHANGE = """
theory Pairs
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Core
    constructor leaf : Int -> Item
    constructor fork : Item, Item -> Item
    constructor size : Item, Int -> Item
    rule one : leaf(I) |- size(leaf(I), I)
    rule two : size(X, I), size(Y, J) |- size(fork(X, Y), {argument})

view swapped : Pairs -> Core
    Structure => Item
    fork(x, y) => fork(x, y)

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Core, swapped
"""


def test_a_number_is_computed_under_structural_laws() -> None:
    _passes(
        HEADER
        + EXCHANGE.replace("{argument}", "I + J")
        + QUERIES
        + """
test "in either order" =
    let given = D.weighted_cons(D.leaf(2), true, D.weighted_cons(D.leaf(3), true, D.weighted_nil))
    expect proves(given, D.size(D.fork(D.leaf(2), D.leaf(3)), 5))
    expect proves(given, D.size(D.fork(D.leaf(3), D.leaf(2)), 5))
    expect not proves(given, D.size(D.fork(D.leaf(3), D.leaf(2)), 6))
"""
    )


REFUSED = """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor n : Int -> Item
    constructor s : String -> Item
    constructor box : Item -> Item
    constructor cat : Cat -> Item
    atoms plain
    rule bad : {rule}
"""

PARTIAL = """
define turns(n : Int) : Int !{} =
    turns(n)

define label(n : Int) : String !{} =
    return "a"
"""


@pytest.mark.parametrize(
    ("rule", "code", "message"),
    [
        (
            "n(I), s(S) |- n(I + S)",
            "qiec-primitive",
            "operands of `+` have types Int and String",
        ),
        (
            "n(I), s(S) |- s(S + I)",
            "qiec-primitive",
            "operands of `+` have types String and Int",
        ),
        (
            "n(I + J) |- n(I)",
            "qiec-deduction",
            "`I + J` is an expression written where a rule matches a value",
        ),
        (
            "n(I) |- n(I + J)",
            "qiec-deduction",
            "rule 'bad' computes `I + J` from 'J', which no premise binds",
        ),
        (
            "n(I) |- plain(I + I)",
            "qiec-deduction",
            "writes `I + I`, a sum, in a slot that is not declared to hold a number",
        ),
        (
            "n(I) |- box(I + I)",
            "qiec-deduction",
            "writes `I + I`, a sum, in a slot that is not declared to hold a number",
        ),
        (
            "n(I) |- cat(I + I)",
            "qiec-deduction",
            "`I + I` is a sum, a number or a string, written where a value of Cat",
        ),
        (
            "n(I) |- n(I * I)",
            "qiec-deduction",
            "a conclusion may compute it with `+`, `-` and calls",
        ),
        (
            "n(I) |- n(I) + n(I)",
            "qiec-deduction",
            "the conclusion `n(I) + n(I)` is a sum; a conclusion is an item",
        ),
        (
            "n(I) |- n(label(I))",
            "qiec-deduction",
            "`label(I)` computes a string, written where an integer is expected",
        ),
        (
            "s(S) |- n(turns(S))",
            "qiec-call",
            "call to 'turns' argument 0: expected Int, got String",
        ),
        (
            "n(I) |- n(turns(I))",
            "qiec-deduction-rule-guard",
            "rule 'bad' computes `turns(I)`: computation 'D.value_bad_0' reaches a "
            "recursive computation that Quivers does not prove total",
        ),
    ],
)
def test_an_expression_no_rule_evaluates_is_refused(
    rule: str, code: str, message: str
) -> None:
    source = HEADER + CATEGORIES + PARTIAL + REFUSED.format(rule=rule)
    with pytest.raises(QiecDiagnosticError) as caught:
        _outcomes(source)
    assert caught.value.code == code
    assert message in str(caught.value)
    line = next(i for i, text in enumerate(source.split("\n"), 1) if "rule bad" in text)
    assert caught.value.line == line
    assert "object_" not in str(caught.value)
    assert "ObjectCoproduct" not in str(caught.value)


def test_an_item_is_not_computed_from_under_structural_laws() -> None:
    """The weight of the left leaf differs between the items of a class."""
    source = (
        HEADER
        + EXCHANGE.replace("{argument}", "left(X)")
        + """
define left(x : D.Item) : Int !{} =
    case x
        D.leaf(n) =>
            return n
        _ =>
            return 0
"""
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        _outcomes(source)
    assert (
        "reads the item 'X'; under the structural laws of 'swapped' an item stands "
        "for every item its class holds, and a value computed from one of them need "
        "not agree on the others"
    ) in str(caught.value)


def _totals_rule() -> tuple[RulePresentation, Rule]:
    """The presentation of ``TOTALS`` and its rule that adds."""
    presentation = _presentation(TOTALS)
    return presentation, next(rule for rule in presentation.rules if rule.views)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"arguments": ("I", "Z")}, "'Z'"),
        ({"arguments": ("I",)}, "is not a computation of 1 value"),
        ({"arguments": ("I", "J", "J")}, "is not a computation of 3 value"),
        ({"hidden": "I"}, "'I'"),
    ],
    ids=["unbound", "too few", "too many", "a matched variable"],
)
def test_the_kernel_refuses_a_value_that_is_no_function_of_the_premises(
    changes: dict[str, str | tuple[str, ...]], message: str
) -> None:
    presentation, rule = _totals_rule()
    (view,) = rule.views
    with pytest.raises(dx.ValidationError, match=re.escape(message)):
        presentation.with_(
            rules=tuple(
                item.with_(views=(view.with_(**changes),)) if item == rule else item
                for item in presentation.rules
            )
        )


def test_a_presentation_with_computed_values_is_restored_from_its_wire_form() -> None:
    presentation, _ = _totals_rule()
    assert restored(dumps(presentation)) == presentation


def test_composing_a_composed_module_changes_nothing() -> None:
    flat = interpret_source(TOTALS, loader=MappingLoader({})).module
    composed = compose_deductions(flat)
    assert compose_deductions(composed) == composed


def test_a_learned_weight_does_not_read_the_computed_value() -> None:
    (system,) = loads(
        HEADER
        + """
deduction D[W = std.semiring.LogProb] : Domain -> Domain
    constructor word : String -> Item
    constructor two : String -> Item
    rule add : word(S), word(T) |- two(S + T) #[learnable]
"""
    ).deductions.values()
    assert isinstance(system, DeductionSystem)
    axioms = [(("word", text_ground("a")), torch.tensor(0.0))]
    system.run([], extra_axioms=axioms)
    ((name, _),) = system.named_parameters()
    assert "__value" not in name
    assert "aa" not in name


@pytest.mark.parametrize("mode", ["", " #[instantiate=lazy]"], ids=["bounded", "lazy"])
def test_a_rule_specialized_to_a_lexical_entry_computes_its_conclusion(
    mode: str,
) -> None:
    """Lazy instantiation fixes ``X`` and ``Y``, one of which the value reads."""
    (system,) = loads(
        HEADER
        + """
define size(x : D.Item) : Int !{} =
    case x
        D.S =>
            return 7
        _ =>
            return 5

deduction D[W = std.semiring.LogProb] : Domain -> Domain [start=S, depth=4]
    atoms S, NP, span, Fwd, both
    categories C = S, NP
    constructor read : Int, Nat -> Item
    rule use : span(I, K, Fwd(X, Y)), span(K, J, Y) |- read(size(Y) + 1, I + J)
    lexicon
        "both" : ∀ X in C. Fwd(X, X) = bothMODE
        "john" : NP = NP
""".replace("MODE", mode)
    ).deductions.values()
    assert isinstance(system, DeductionSystem)
    chart = system.run(["both", "john"]).chart
    assert [item for item, _ in chart.items() if item[0] == "read"] == [("read", 6, 2)]


def _built(source: str) -> set[Ground]:
    """The items a deduction's agenda derives from no axioms."""
    (system,) = loads(source).deductions.values()
    assert isinstance(system, DeductionSystem)
    return {item for item, _ in system.run([], extra_axioms=[]).chart.items()}


def test_the_agenda_engine_builds_strings() -> None:
    assert ("said", text_ground("helpshim"), ("atom", "ok")) in _built(YIELD)


def test_a_conclusion_helper_can_reuse_its_callers_pattern_names() -> None:
    """The callee's x is fresh even when the caller uses x after the call."""
    _passes(
        HEADER
        + """
family Box : Type deriving (Eq)
    constructor One : Int -> Box

define unbox(b : Box) : Int !{} =
    let One(x) = b
    return x

define query(s : Box) : Int !{} =
    let One(x) = s
    let n <- unbox(One(3))
    return x + n

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor ask : Box -> Item
    constructor done : Int -> Item
    rule q : ask(S) |- done(query(S))
"""
        + QUERIES
        + """
define facts() : D.WeightedItems !{} =
    return D.weighted_cons(D.ask(One(7)), true, D.weighted_nil)

test "the caller retains the seven after the helper reads three" =
    expect proves(facts(), D.done(10))
    expect closes(facts(), D.done(10))
    expect not proves(facts(), D.done(6))
"""
    )
