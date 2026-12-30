"""Rules that take apart a value of an abstract type through a view of its signature.

A deduction written in the body of a functor holds values of a type its
parameter's signature leaves abstract, ``F.Formula``. When the signature
states an operation from that type to a declared family, a view such as
``define view(a : Formula) : Shape[Formula]``, a rule pattern writes a
constructor of the family where a formula is expected, and matches a
formula whose image under the view matches the pattern. These tests run
one categorial calculus written that way at two formula languages whose
constructors differ, and pin that it decides each sequent exactly as the
same calculus written over each language's own constructors, on the forward
closure and on certificate search. A counting deduction pins the number of
derivations through nested, guarded and recursive views on the generated
chart and on the agenda engine. They also pin what a view pattern may not
do: name a constructor no codomain has, name one two views share, stand in
a conclusion for a value no premise holds, or read an item; and that a
certificate step whose view image does not match is refused.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import didactic.api as dx
import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import _deduction_guards, dumps
from quivers.qiec import loads as restored
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.foreign import DeductionWitness
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.program_runtime import deduction_item, run_deduction
from quivers.qiec.rules import (
    Ground,
    Rule,
    RuleError,
    RulePresentation,
    RuleView,
    text_ground,
)
from quivers.qiec.types import TypeApplication
from quivers.stochastic.agenda import DeductionSystem
from quivers.stochastic.indexed import views_match
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

HEADER = """import std.semiring

object Domain : FinSet 1

family Direction : Type deriving (Eq, Show)
    constructor Leftward : Direction
    constructor Rightward : Direction

family Shape[Fm : Type] : Type deriving (Eq, Show)
    constructor Atomic : Shape[Fm]
    constructor Residual : Direction, Fm, Fm -> Shape[Fm]
"""

RULES = """        atoms sub, done
        constructor hyp : {formula} -> Item
        constructor node : Item, Item -> Item
        rule axiom : sub(hyp(A)) |- done(hyp(A), A)
        rule over_elim : done(X, {over}), done(Y, B), sub(node(X, Y)) |- done(node(X, Y), A)
        rule under_elim : done(X, B), done(Y, {under}), sub(node(X, Y)) |- done(node(X, Y), A)
"""

FUNCTOR = (
    HEADER
    + """
signature Formulas
    family Formula : Type
    define view(a : Formula) : Shape[Formula] !{}

module Calculus(F : Formulas)
    export deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=done]
"""
    + RULES.format(
        formula="F.Formula",
        over="Residual(Rightward, A, B)",
        under="Residual(Leftward, A, B)",
    )
)

# Two formula languages: one with a single slash written ``Over``, read as
# a rightward residual, and one with both slashes and integer atoms.
SIMPLE = """
module Simple
    export family Formula : Type deriving (Eq, Show)
        constructor Atom : String -> Formula
        constructor Over : Formula, Formula -> Formula
        constructor Under : Formula, Formula -> Formula
    export define view(a : Formula) : Shape[Formula] !{} =
        case a
            Atom(s) =>
                return Atomic
            Over(x, y) =>
                return Residual(Rightward, x, y)
            Under(x, y) =>
                return Residual(Leftward, x, y)
"""

NUMBERED = """
module Numbered
    export family Formula : Type deriving (Eq, Show)
        constructor Base : Int -> Formula
        constructor Right : Formula, Formula -> Formula
        constructor Left : Formula, Formula -> Formula
    export define view(a : Formula) : Shape[Formula] !{} =
        case a
            Base(n) =>
                return Atomic
            Right(x, y) =>
                return Residual(Rightward, x, y)
            Left(x, y) =>
                return Residual(Leftward, x, y)
"""

# The atoms and slashes of each language, as the queries write them.
LANGUAGES = {
    "Simple": ('Atom("a")', 'Atom("b")', 'Atom("c")', "Over", "Under"),
    "Numbered": ("Base(0)", "Base(1)", "Base(2)", "Right", "Left"),
}

# Each case: a title, the two formulas the leaves hold (as templates over
# the atoms a, b, c and the slashes over, under), the formula asked of the
# pair, and whether the calculus derives it.
CASES = (
    ("forward application", "{over}({a}, {b})", "{b}", "{a}", True),
    ("backward application", "{b}", "{under}({a}, {b})", "{a}", True),
    ("a mismatched argument", "{over}({a}, {b})", "{c}", "{a}", False),
    ("the wrong direction", "{under}({a}, {b})", "{b}", "{a}", False),
    (
        "a nested result",
        "{over}({over}({a}, {c}), {b})",
        "{b}",
        "{over}({a}, {c})",
        True,
    ),
    ("an atom applied", "{a}", "{b}", "{a}", False),
)

QUERIES = """
define facts(f : {formula}, g : {formula}) : {deduction}.WeightedItems !{{}} =
    let l = {deduction}.hyp(f)
    let r = {deduction}.hyp(g)
    return {deduction}.weighted_cons({deduction}.sub(l), true, {deduction}.weighted_cons({deduction}.sub(r), true, {deduction}.weighted_cons({deduction}.sub({deduction}.node(l, r)), true, {deduction}.weighted_nil)))

define searched(f : {formula}, g : {formula}, a : {formula}) : Bool !{{}} =
    let items <- facts(f, g)
    let goal = {deduction}.done({deduction}.node({deduction}.hyp(f), {deduction}.hyp(g)), a)
    let r <- {deduction}.Certificate.search(items, goal, 1000, 100000, {deduction}.SearchOrder.Earliest)
    case r
        {deduction}.WitnessResult.Proved(proof) =>
            let checked <- {deduction}.Certificate.check(items, goal, proof)
            case checked
                {deduction}.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        {deduction}.WitnessResult.Refuted =>
            return false
        _ =>
            return false

define refuted(f : {formula}, g : {formula}, a : {formula}) : Bool !{{}} =
    let items <- facts(f, g)
    let goal = {deduction}.done({deduction}.node({deduction}.hyp(f), {deduction}.hyp(g)), a)
    let r <- {deduction}.Certificate.search(items, goal, 1000, 100000, {deduction}.SearchOrder.Earliest)
    case r
        {deduction}.WitnessResult.Refuted =>
            return true
        _ =>
            return false

define closed(f : {formula}, g : {formula}, a : {formula}) : Bool !{{}} =
    let items <- facts(f, g)
    let rows <- {deduction}.closure(items)
    derived(rows, {deduction}.node({deduction}.hyp(f), {deduction}.hyp(g)), a)

define derived(rows : {deduction}.WeightedItems, x : {deduction}.Item, a : {formula}) : Bool !{{}} =
    case rows
        {deduction}.weighted_nil =>
            return false
        {deduction}.weighted_cons({deduction}.done(y, b), true, tail) =>
            if y == x && b == a then
                return true
            else
                derived(tail, x, a)
        {deduction}.weighted_cons(_, _, tail) =>
            derived(tail, x, a)
"""


def _concrete(language: str) -> str:
    """The calculus written over one language's own constructors, in its module."""
    module = SIMPLE if language == "Simple" else NUMBERED
    _, _, _, over, under = LANGUAGES[language]
    return (
        HEADER
        + module.replace(f"module {language}\n", "module Written\n")
        + "    export deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=done]\n"
        + RULES.format(formula="Formula", over=f"{over}(A, B)", under=f"{under}(A, B)")
    )


def _viewed(language: str) -> str:
    """The calculus written once over the signature, instantiated at a language."""
    module = SIMPLE if language == "Simple" else NUMBERED
    return FUNCTOR + module + f"\nmodule Written = Calculus({language})\n"


def _tests(language: str, formulas: str) -> str:
    """The queries over ``Written.D`` and one test per case and engine.

    ``formulas`` is the module whose constructors build the language's
    formulas.
    """
    a, b, c, over, under = LANGUAGES[language]
    names = {
        "a": f"{formulas}.{a}",
        "b": f"{formulas}.{b}",
        "c": f"{formulas}.{c}",
        "over": f"{formulas}.{over}",
        "under": f"{formulas}.{under}",
    }
    text = QUERIES.format(formula=f"{formulas}.Formula", deduction="Written.D")
    for title, left, right, asked, derives in CASES:
        arguments = ", ".join(
            template.format(**names) for template in (left, right, asked)
        )
        verdict = "true" if derives else "false"
        text += f'\ntest "{title} by search" =\n    expect searched({arguments}) == {verdict}\n'
        text += f'\ntest "{title} by closure" =\n    expect closed({arguments}) == {verdict}\n'
        if not derives:
            text += f'\ntest "{title} is refuted" =\n    expect refuted({arguments})\n'
    return text


def _outcomes(text: str) -> dict[str, str]:
    """Each QVR test's outcome in a source, by title."""
    flat = interpret_source(text, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize("language", sorted(LANGUAGES))
@pytest.mark.parametrize("written", ["through the view", "over the constructors"])
def test_the_calculus_decides_each_sequent_alike(language: str, written: str) -> None:
    viewed = written == "through the view"
    source = _viewed(language) if viewed else _concrete(language)
    outcomes = _outcomes(source + _tests(language, language if viewed else "Written"))
    expected = sum(3 if not derives else 2 for *_, derives in CASES)
    assert len(outcomes) == expected
    assert set(outcomes.values()) == {"passed"}, outcomes


@pytest.mark.parametrize("language", sorted(LANGUAGES))
def test_the_schematic_search_decides_each_sequent_alike(language: str) -> None:
    """One rule whose conclusion leaves a formula open sends every query to
    the search over items with metavariables, which reads the views itself.
    Its items hold a position, so they share no judgment form with the items
    whose formulas the views read."""
    source = _viewed(language).replace(
        "        rule axiom :",
        "        constructor maybe : Nat, F.Formula -> Item\n"
        "        rule guess : sub(hyp(A)) |- maybe(0, B)\n        rule axiom :",
    )
    text = _tests(language, language)
    text = "".join(
        block
        for block in re.split(r"(?m)^(?=test |define )", text)
        if " by closure" not in block and not block.startswith("define closed")
    )
    outcomes = _outcomes(source + text)
    assert len(outcomes) == sum(2 if not derives else 1 for *_, derives in CASES)
    assert set(outcomes.values()) == {"passed"}, outcomes


def _refusal(source: str) -> QiecDiagnosticError:
    """The diagnostic checking a source raises."""
    with pytest.raises(QiecDiagnosticError) as caught:
        _outcomes(source)
    return caught.value


def _with_rule(rule: str, signature: str = "") -> str:
    """The calculus at Simple with one more rule and signature member."""
    source = _viewed("Simple").replace(
        "        rule axiom :", f"        rule {rule}\n        rule axiom :"
    )
    return source.replace(
        "    define view(a : Formula) : Shape[Formula] !{}\n",
        "    define view(a : Formula) : Shape[Formula] !{}\n" + signature,
    )


def test_a_constructor_no_view_reads_is_refused_at_its_rule() -> None:
    refusal = _refusal(_with_rule("odd : done(X, Missing(A)) |- done(X, A)"))
    assert refusal.code == "qiec-deduction"
    assert (
        "'Missing' is written where a main.Simple:Formula is expected; "
        "main.Simple:Formula is abstract here, so a pattern reads it through a "
        "view of its signature (`view` to Shape[main.Simple:Formula]), and no "
        "codomain has a constructor 'Missing'"
    ) in str(refusal)
    assert (refusal.line, refusal.column) == (22, 8)


def test_a_constructor_two_views_read_is_refused_as_ambiguous() -> None:
    refusal = _refusal(
        _with_rule(
            "odd : done(X, Residual(Leftward, A, B)) |- done(X, A)",
            "    define flipped(a : Formula) : Shape[Formula] !{}\n",
        ).replace(
            "    export define view(a : Formula)",
            "    export define flipped(a : Formula) : Shape[Formula] !{} =\n"
            "        return Atomic\n    export define view(a : Formula)",
        )
    )
    assert (
        "'Residual' is written where a main.Simple:Formula is expected, and it is "
        "a constructor of the codomain of several views of the signature (`view` "
        "to Shape[main.Simple:Formula], `flipped` to Shape[main.Simple:Formula]), "
        "so the pattern does not say which one reads the value"
    ) in str(refusal)


def test_a_view_pattern_only_a_conclusion_writes_is_refused() -> None:
    refusal = _refusal(
        _with_rule("build : done(X, A) |- done(X, Residual(Rightward, A, A))")
    )
    assert (
        "rule 'build' reads Residual(Rightward, A, A) through view `view` where no "
        "premise holds the value; a view is applied to a value a premise matched "
        "and is never inverted, so a premise must hold the value it reads"
    ) in str(refusal)
    assert (refusal.line, refusal.column) == (22, 8)


# The calculus over the signature, its sequents' structures taken modulo
# exchange by a signature that names a view: one signature states the
# rules over an abstract formula sort, and another states the law, so the
# commutative calculus decides an application written in either order.
EXCHANGE = (
    HEADER
    + """
theory Pairs
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)

signature Formulas
    family Formula : Type
    define view(a : Formula) : Shape[Formula] !{}

module Calculus(F : Formulas)
    export deduction signature Core
        atoms sub, done
        constructor hyp : F.Formula -> Item
        constructor fork : Item, Item -> Item
        rule axiom : sub(hyp(A)) |- done(hyp(A), A)
        rule over_elim : done(X, Residual(Rightward, A, B)), done(Y, B), sub(fork(X, Y)) |- done(fork(X, Y), A)

    export view swapped : Pairs -> Core
        Structure => Item
        fork(x, y) => fork(x, y)

    export deduction signature Commutative
        extends Core, swapped

    export deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=done]
        extends {extends}
"""
    + SIMPLE
    + """
module Written = Calculus(Simple)

define asked(f : Simple.Formula, g : Simple.Formula, a : Simple.Formula) : Written.D.WitnessResult !{} =
    let l = Written.D.hyp(f)
    let r = Written.D.hyp(g)
    let items = Written.D.weighted_cons(Written.D.sub(l), true, Written.D.weighted_cons(Written.D.sub(r), true, Written.D.weighted_cons(Written.D.sub(Written.D.fork(l, r)), true, Written.D.weighted_nil)))
    Written.D.Certificate.search(items, Written.D.done(Written.D.fork(l, r), a), 1000, 100000, Written.D.SearchOrder.Earliest)

define proved(f : Simple.Formula, g : Simple.Formula, a : Simple.Formula) : Bool !{} =
    let r <- asked(f, g, a)
    case r
        Written.D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

define refuted(f : Simple.Formula, g : Simple.Formula, a : Simple.Formula) : Bool !{} =
    let r <- asked(f, g, a)
    case r
        Written.D.WitnessResult.Refuted =>
            return true
        _ =>
            return false

test "the functor applies in the written order" =
    expect proved(Simple.Over(Simple.Atom("a"), Simple.Atom("b")), Simple.Atom("b"), Simple.Atom("a"))

test "the functor applies in the exchanged order {verdict}" =
    expect {exchanged}(Simple.Atom("b"), Simple.Over(Simple.Atom("a"), Simple.Atom("b")), Simple.Atom("a"))

test "a mismatched argument is refuted in either order" =
    expect refuted(Simple.Atom("c"), Simple.Over(Simple.Atom("a"), Simple.Atom("b")), Simple.Atom("a"))
"""
)


@pytest.mark.parametrize(
    ("extends", "exchanged"),
    [("Commutative", "proved"), ("Core", "refuted")],
)
def test_views_and_signature_laws_decide_the_commutative_calculus(
    extends: str, exchanged: str
) -> None:
    source = (
        EXCHANGE.replace("{extends}", extends)
        .replace("{exchanged}", exchanged)
        .replace("{verdict}", "is " + exchanged)
    )
    outcomes = _outcomes(source)
    assert len(outcomes) == 3
    assert set(outcomes.values()) == {"passed"}, outcomes


#: Formulas with a negation the view reads through, so the view is
#: recursive, under a deduction that counts derivations.
COUNTED = (
    HEADER
    + """
signature Formulas
    family Formula : Type
    define view(a : Formula) : Shape[Formula] !{}

module Calculus(F : Formulas)
    export deduction D[W = std.semiring.Counting] : Domain -> Domain
        constructor have : F.Formula -> Item
        constructor atom : F.Formula -> Item
        constructor got : F.Formula -> Item
        rule apply : have(Residual(Rightward, A, B)), have(B) |- got(A)
        rule nested : have(Residual(Leftward, Residual(Rightward, A, B), C)) |- got(A)
        rule leaf : have(A), have(Atomic) |- atom(Atomic)
        rule apart : have(Residual(Leftward, A, B)) |- got(B) when not (A == B)

module Signed
    export family Formula : Type deriving (Eq, Show)
        constructor Atom : String -> Formula
        constructor Neg : Formula -> Formula
        constructor Over : Formula, Formula -> Formula
        constructor Under : Formula, Formula -> Formula
    export define view(a : Formula) : Shape[Formula] !{} =
        case a
            Atom(s) =>
                return Atomic
            Neg(x) =>
                view(x)
            Over(x, y) =>
                return Residual(Rightward, x, y)
            Under(x, y) =>
                return Residual(Leftward, x, y)

module Written = Calculus(Signed)

define count(rows : Written.D.WeightedItems, x : Written.D.Item) : Int !{} =
    case rows
        Written.D.weighted_nil =>
            return 0
        Written.D.weighted_cons(item, weight, tail) =>
            if item == x then
                return weight
            else
                count(tail, x)

define one(f : Signed.Formula, g : Signed.Formula, x : Written.D.Item) : Int !{} =
    let rows <- Written.D.closure(Written.D.weighted_cons(Written.D.have(f), 1, Written.D.weighted_cons(Written.D.have(g), 1, Written.D.weighted_nil)))
    count(rows, x)

test "a recursive view reads through negation" =
    let p = Signed.Atom("p")
    let q = Signed.Atom("q")
    expect one(Signed.Neg(Signed.Neg(Signed.Over(p, q))), q, Written.D.got(p)) == 1
    expect one(Signed.Neg(Signed.Under(p, q)), q, Written.D.got(p)) == 0

test "a pattern nested in a pattern reads through two views" =
    let p = Signed.Atom("p")
    let q = Signed.Atom("q")
    let r = Signed.Atom("r")
    expect one(Signed.Under(Signed.Neg(Signed.Over(p, q)), r), Signed.Neg(r), Written.D.got(p)) == 1
    expect one(Signed.Under(Signed.Under(p, q), r), Signed.Neg(r), Written.D.got(p)) == 0

test "a condition reads what a view binds" =
    let p = Signed.Atom("p")
    let q = Signed.Atom("q")
    expect one(Signed.Under(p, q), p, Written.D.got(q)) == 1
    expect one(Signed.Under(p, p), q, Written.D.got(p)) == 0

test "a nullary pattern repeated in the conclusion is one value" =
    let p = Signed.Atom("p")
    let q = Signed.Atom("q")
    expect one(p, q, Written.D.atom(p)) == 2
"""
)

COUNTED_TITLES = (
    "a recursive view reads through negation",
    "a pattern nested in a pattern reads through two views",
    "a condition reads what a view binds",
    "a nullary pattern repeated in the conclusion is one value",
)


def test_the_chart_counts_derivations_through_views() -> None:
    assert _outcomes(COUNTED) == dict.fromkeys(COUNTED_TITLES, "passed")


FORMULA = "main.Signed:Formula::main.Signed:"


def _built(name: str, *fields: Ground) -> Ground:
    """A formula of ``Signed`` as the agenda's chart writes it."""
    return (FORMULA + name, *fields)


P, Q, R = (_built("Atom", text_ground(name)) for name in "pqr")


@pytest.mark.parametrize(
    ("facts", "derived"),
    [
        (
            [_built("Neg", _built("Neg", _built("Over", P, Q))), Q],
            {("got", P): 1.0, ("atom", Q): 2.0},
        ),
        (
            [_built("Under", _built("Neg", _built("Over", P, Q)), R)],
            {("got", P): 1.0, ("got", R): 1.0},
        ),
        ([_built("Under", P, P)], {}),
        ([P, Q], {("atom", P): 2.0, ("atom", Q): 2.0}),
    ],
    ids=["recursive", "nested", "guarded", "one value"],
)
def test_the_agenda_engine_counts_the_same(
    facts: list[Ground], derived: dict[Ground, float]
) -> None:
    (system,) = loads(COUNTED).deductions.values()
    assert isinstance(system, DeductionSystem)
    axioms = [(("have", fact), torch.tensor(1)) for fact in facts]
    chart = system.run([], extra_axioms=axioms).chart
    given = {item for item, _ in axioms}
    assert {
        item: float(weight) for item, weight in chart.items() if item not in given
    } == derived


#: A deduction outside the functor extends its signature and adds a rule
#: over the formula type's own constructors. Two functor arguments implement
#: the abstract type by one family under two views, and a third by strings.
EXTENDED = (
    HEADER
    + """
signature Formulas
    family Formula : Type
    define view(a : Formula) : Shape[Formula] !{}

module Calculus(F : Formulas)
    export deduction signature Core
        constructor have : F.Formula -> Item
        rule apply : have(Residual(Rightward, A, B)), have(B) |- have(A)
"""
    + """
family Category : Type deriving (Eq, Show)
    constructor Atom : String -> Category
    constructor Over : Category, Category -> Category
    constructor Under : Category, Category -> Category

module Plain
    export family Formula : Type = Category
    export define view(a : Formula) : Shape[Formula] !{} =
        case a
            Atom(s) =>
                return Atomic
            Over(x, y) =>
                return Residual(Rightward, x, y)
            Under(x, y) =>
                return Residual(Leftward, x, y)

module Renamed
    export family Formula : Type = Category
    export define view(a : Formula) : Shape[Formula] !{} =
        case a
            Atom(s) =>
                return Atomic
            Over(x, y) =>
                return Residual(Leftward, x, y)
            Under(x, y) =>
                return Residual(Rightward, x, y)

module Spelled
    export family Formula : Type = String
    export define view(a : Formula) : Shape[Formula] !{} =
        if a == "p/q" then
            return Residual(Rightward, "p", "q")
        else
            return Atomic

module Read = Calculus(Spelled)

deduction G[W = std.semiring.Boolean] : Domain -> Domain
    extends Read.Core

define spelled(f : String, g : String, a : String) : Bool !{} =
    let r <- G.Certificate.search(G.weighted_cons(G.have(f), true, G.weighted_cons(G.have(g), true, G.weighted_nil)), G.have(a), 100, 10000, G.SearchOrder.Earliest)
    case r
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "strings are read through a view" =
    expect spelled("p/q", "q", "p")
    expect not spelled("p/q", "p", "q")

module Written = Calculus(Plain)
module Flipped = Calculus(Renamed)

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Written.Core
    rule swap : have(Under(A, B)) |- have(Over(A, B))

deduction E[W = std.semiring.Boolean] : Domain -> Domain
    extends Flipped.Core

define swapped(f : Category, g : Category, a : Category) : Bool !{} =
    let r <- D.Certificate.search(D.weighted_cons(D.have(f), true, D.weighted_cons(D.have(g), true, D.weighted_nil)), D.have(a), 100, 10000, D.SearchOrder.Earliest)
    case r
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

define flipped(f : Category, g : Category, a : Category) : Bool !{} =
    let r <- E.Certificate.search(E.weighted_cons(E.have(f), true, E.weighted_cons(E.have(g), true, E.weighted_nil)), E.have(a), 100, 10000, E.SearchOrder.Earliest)
    case r
        E.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "own constructors beside inherited views" =
    let p = Atom("p")
    let q = Atom("q")
    expect swapped(Over(p, q), q, p)
    expect swapped(Under(p, q), q, p)
    expect not swapped(q, p, Over(p, q))

test "an aliased type is read by its own view" =
    let p = Atom("p")
    let q = Atom("q")
    expect flipped(Under(p, q), q, p)
    expect not flipped(Over(p, q), q, p)
"""
)


def test_views_travel_with_the_rules_that_match_through_them() -> None:
    assert _outcomes(EXTENDED) == {
        "strings are read through a view": "passed",
        "own constructors beside inherited views": "passed",
        "an aliased type is read by its own view": "passed",
    }


def _presentation() -> RulePresentation:
    """The checked rule presentation of the calculus at ``Simple``."""
    module = loads(_viewed("Simple") + _tests("Simple", "Simple")).qiec
    assert module is not None
    presentation = next(
        handler.foreign.presentation
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionWitness)
    )
    assert isinstance(presentation, RulePresentation)
    return presentation


def _simple(name: str, *fields: Ground) -> Ground:
    """A formula of ``Simple`` as the presentation's items hold it."""
    return ("main.Simple:Formula::main.Simple:" + name, *fields)


def test_a_view_is_evaluated_once_per_value(monkeypatch: pytest.MonkeyPatch) -> None:
    presentation = _presentation()
    rule = next(rule for rule in presentation.rules if rule.name == "over_elim")
    (view,) = rule.views
    evaluated: list[Ground] = []
    image = _deduction_guards.view_image

    def counted(
        owner: RulePresentation,
        computation: NamedComputation,
        values: tuple[Ground, ...],
    ) -> Ground:
        evaluated.extend(values)
        return image(owner, computation, values)

    monkeypatch.setattr(_deduction_guards, "view_image", counted)
    a, b = (_simple("Atom", text_ground(name)) for name in "ab")
    applied = _simple("Over", a, b)
    for _ in range(3):
        binding = {view.hidden: applied}
        assert views_match(presentation, rule, binding)
        assert (binding["A"], binding["B"]) == (a, b)
        assert not views_match(presentation, rule, {view.hidden: a})
    assert evaluated == [applied, a]


def test_a_binding_the_image_contradicts_does_not_match() -> None:
    """A checker holding a forged value of a view's variable refuses it."""
    presentation = _presentation()
    rule = next(rule for rule in presentation.rules if rule.name == "over_elim")
    (view,) = rule.views
    a, b = (_simple("Atom", text_ground(name)) for name in "ab")
    binding = {view.hidden: _simple("Over", a, b), "B": a}
    assert not views_match(presentation, rule, binding)


#: ``accepts`` searches for a proof that the pair derives ``a`` and asks
#: the checker whether it proves that the pair derives ``c``.
FORGED = """
define accepts(f : Simple.Formula, g : Simple.Formula, a : Simple.Formula, c : Simple.Formula) : Bool !{} =
    let items <- facts(f, g)
    let x = Written.D.node(Written.D.hyp(f), Written.D.hyp(g))
    let r <- Written.D.Certificate.search(items, Written.D.done(x, a), 1000, 100000, Written.D.SearchOrder.Earliest)
    case r
        Written.D.WitnessResult.Proved(proof) =>
            let checked <- Written.D.Certificate.check(items, Written.D.done(x, c), proof)
            case checked
                Written.D.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

test "a proof of one conclusion is no proof of another" =
    let a = Simple.Atom("a")
    let b = Simple.Atom("b")
    expect accepts(Simple.Over(a, b), b, a, a)
    expect not accepts(Simple.Over(a, b), b, a, b)
"""


def test_a_certificate_proves_only_what_the_view_gives() -> None:
    queries = QUERIES.format(formula="Simple.Formula", deduction="Written.D")
    assert _outcomes(_viewed("Simple") + queries + FORGED) == {
        "a proof of one conclusion is no proof of another": "passed"
    }


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        (
            lambda view: view.with_(arguments=("A",), hidden="A"),
            "reads 'A', a variable no premise and no earlier view binds",
        ),
        (
            lambda view: view.with_(arguments=("X",), hidden="X"),
            "reads 'X' at another type",
        ),
        (
            lambda view: view.with_(computation=None),
            "names no computation the presentation carries",
        ),
    ],
    ids=["unbound", "item", "unattached"],
)
def test_the_kernel_refuses_a_view_that_is_no_function_of_the_premises(
    changed: Callable[[RuleView], RuleView], message: str
) -> None:
    presentation = _presentation()

    def forged(rule: Rule) -> Rule:
        return rule.with_(views=tuple(changed(view) for view in rule.views))

    with pytest.raises((RuleError, dx.ValidationError), match=message):
        broken = presentation.with_(
            rules=tuple(forged(rule) for rule in presentation.rules)
        )
        for rule in broken.rules:
            for view in rule.views:
                broken.view_computation(view)


def test_a_presentation_with_views_is_restored_from_its_wire_form() -> None:
    presentation = _presentation()
    assert any(rule.views for rule in presentation.rules)
    assert restored(dumps(presentation)) == presentation


#: A learned rule over views in a deduction with a goal, and one that a
#: polymorphic lexical entry specializes at its other premises.
WEIGHED = (
    HEADER
    + """
signature Formulas
    family Formula : Type
    define view(a : Formula) : Shape[Formula] !{}

module Calculus(F : Formulas)
    export deduction D[W = std.semiring.LogProb] : Domain -> Domain [start=done]
        atoms done
        constructor have : F.Formula -> Item
        constructor got : F.Formula -> Item
        constructor wanted : F.Formula -> Item
        rule apply : have(Residual(Rightward, A, B)), have(B) |- got(A) #[learnable]
        rule finish : got(A), wanted(A) |- done
"""
    + SIMPLE
    + """
module Written = Calculus(Simple)
"""
)


def _runtime(module: QiecModule, value: Ground) -> RuntimeConstructor | str:
    """A formula of ``Simple``, or an atom's name, as the evaluator holds it."""
    assert isinstance(value, tuple)
    if value == text_ground(str(value[-1])):
        return str(value[-1])
    name = str(value[0]).partition("::")[2]
    constructor = next(item for item in module.constructors if item.name == name)
    family = next(item for item in module.families if item.id == constructor.family)
    return RuntimeConstructor(
        constructor=constructor.id,
        static_arguments=(),
        fields=tuple(_runtime(module, field) for field in value[1:]),
        result_type=TypeApplication(constructor=family.type_constructor, arguments=()),
    )


def test_a_learned_weight_is_keyed_by_the_variables_the_rule_writes() -> None:
    program = loads(WEIGHED)
    (system,) = program.deductions.values()
    assert isinstance(system, DeductionSystem)
    a, b = (_simple("Atom", text_ground(name)) for name in "ab")
    facts = [("have", _simple("Over", a, b)), ("have", b), ("wanted", a)]
    axioms = [(fact, torch.tensor(0.0)) for fact in facts]
    system.run([], extra_axioms=axioms)
    ((name, parameter),) = system.named_parameters()
    assert "__view" not in name
    with torch.no_grad():
        parameter.fill_(0.5)
    chart = system.run([], extra_axioms=axioms).chart
    assert float(dict(chart.items())["atom", "done"]) == pytest.approx(0.5)

    module = program.qiec
    assert module is not None
    (deduction,) = program.deductions

    def item(symbol: str, value: Ground) -> RuntimeConstructor:
        return deduction_item(module, deduction, symbol, _runtime(module, value))

    label = "main.Simple:Formula::main.Simple:Atom"
    run = run_deduction(
        module,
        deduction,
        axioms=[item(symbol, value) for symbol, value in facts],
        axiom_weights=[0.0] * len(facts),
        parameters={f'{deduction}.rule.apply:{label}("a")|{label}("b")': 0.5},
    )
    assert run.weight == pytest.approx(0.5)


@pytest.mark.parametrize("mode", ["", " #[instantiate=lazy]"], ids=["bounded", "lazy"])
def test_a_rule_specialized_to_a_lexical_entry_keeps_its_views(mode: str) -> None:
    source = (
        HEADER
        + """
signature Formulas
    family Formula : Type
    define view(a : Formula) : Shape[Formula] !{}

module Calculus(F : Formulas)
    export deduction D[W = std.semiring.LogProb] : Domain -> Domain [start=S, depth=4]
        atoms S, NP, span, Fwd, both
        categories C = S, NP
        constructor licence : F.Formula -> Item
        constructor read : F.Formula -> Item
        rule use : span(I, K, Fwd(X, Y)), span(K, J, Y), licence(Residual(Rightward, A, B)) |- read(A)
        lexicon
            "both" : ∀ X in C. Fwd(X, X) = bothMODE
            "john" : NP = NP
""".replace("MODE", mode)
        + SIMPLE
        + """
module Written = Calculus(Simple)
"""
    )
    (system,) = loads(source).deductions.values()
    assert isinstance(system, DeductionSystem)
    a, b = (_simple("Atom", text_ground(name)) for name in "ab")
    axioms = [
        (("licence", formula), torch.tensor(0.0))
        for formula in (_simple("Over", a, b), _simple("Under", b, a), b)
    ]
    chart = system.run(["both", "john"], extra_axioms=axioms).chart
    assert [item for item, _ in chart.items() if item[0] == "read"] == [("read", a)]
