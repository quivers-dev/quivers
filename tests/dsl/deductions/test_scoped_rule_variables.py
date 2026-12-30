"""Rule variables whose free variables a scope bounds, and numbers ``N + k``.

A binder ``T : S[N]`` of a rule ranges over the terms of a syntax sort whose
free variables all lie below the number ``N``. With items that count the
eigenvariables a derivation has introduced, ``N`` is that count, and the
scope is the eigenvariable condition of a first-order sequent calculus: a
quantifier rule may instantiate at a term built from constants and the
eigenvariables already introduced, never at one introduced later. These
tests run such a calculus through certificate search, where the scoped
variable is schematic and the search carries the scope on its
metavariable, and check that the scope is what refutes the converse of
quantifier exchange. They run a scoped variable a premise binds through
the elaborated chart, certificate search and the agenda engine, which must
agree; pin the lowering of scopes through unification; and pin every
refusal by its diagnostic. A number ``N + k`` matches in a premise and is
computed in a conclusion, in every engine and in rule schemata.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import _schematic_search
from quivers.qiec._schematic_search import Binders, Unifier, metavariable
from quivers.qiec.execution import (
    RuntimeConfiguration,
    RuntimeSelection,
    run_named,
)
from quivers.qiec.foreign import DeductionWitness
from quivers.qiec.module import QiecModule, reached_handlers
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.rules import Binding, Ground, Rule, RulePresentation, text_ground
from quivers.stochastic import indexed
from quivers.stochastic.agenda import DeductionSystem, Item
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

LOGIC = """syntax Logic
    sorts
        Term : object
        Formula : object
        Name : data
    constructors
        Fun : Name -> Term
        Pred : Name, Term, Term -> Formula
        All : (x : Term).Formula -> Formula
        Exists : (x : Term).Formula -> Formula
"""

#: A goal-directed sequent calculus for one hypothesis and one conclusion.
#: ``need(N, A, C)`` asks for a proof of ``A |- C`` once ``N`` eigenvariables
#: are introduced, which are the free variables ``0, ..., N - 1``; ``done``
#: records a proof. The right rule for a universal and the left rule for an
#: existential introduce the eigenvariable ``N``; the left rule for a
#: universal and the right rule for an existential pick a term whose free
#: variables are eigenvariables already introduced, which the scope states.
CALCULUS = """
    constructor need : Nat, Logic.Formula, Logic.Formula -> Item
    constructor done : Nat, Logic.Formula, Logic.Formula -> Item
    constructor pick : Nat, Logic.Formula, Logic.Term, Logic.Formula -> Item
    rule identity : need(N, A, A) |- done(N, A, A)
    rule all_right : need(N, B, All(x. M[x])) |- need(N + 1, B, M[Logic.Term.var(N)])
    rule all_right_done : need(N, B, All(x. M[x])), done(N + 1, B, M[Logic.Term.var(N)]) |- done(N, B, All(x. M[x]))
    rule exists_left : need(N, Exists(x. M[x]), C) |- need(N + 1, M[Logic.Term.var(N)], C)
    rule exists_left_done : need(N, Exists(x. M[x]), C), done(N + 1, M[Logic.Term.var(N)], C) |- done(N, Exists(x. M[x]), C)
    rule all_left[T : Logic.Term[N]] : need(N, All(x. M[x]), C) |- pick(N, All(x. M[x]), T, C)
    rule all_left_need : pick(N, All(x. M[x]), T, C) |- need(N, M[T], C)
    rule all_left_done : pick(N, All(x. M[x]), T, C), done(N, M[T], C) |- done(N, All(x. M[x]), C)
    rule exists_right[T : Logic.Term[N]] : need(N, B, Exists(x. M[x])) |- pick(N, Exists(x. M[x]), T, B)
    rule exists_right_need : pick(N, Exists(x. M[x]), T, B) |- need(N, B, M[T])
    rule exists_right_done : pick(N, Exists(x. M[x]), T, B), done(N, B, M[T]) |- done(N, B, Exists(x. M[x]))
"""

HEADER = (
    "import std.semiring\n\nobject Domain : FinSet 1\n\n"
    + LOGIC
    + "\ndeduction G[W = std.semiring.Boolean] : Domain -> Domain\n"
)

VERDICTS = """
define verdict(a : Logic.Formula, c : Logic.Formula) : String !{} =
    let facts = G.weighted_cons(G.need(0, a, c), true, G.weighted_nil)
    let r <- G.Certificate.search(facts, G.done(0, a, c), 2000, 200000, G.SearchOrder.Earliest)
    case r
        G.WitnessResult.Proved(proof) =>
            let checked <- G.Certificate.check(facts, G.done(0, a, c), proof)
            case checked
                G.WitnessResult.Valid =>
                    return "proved"
                _ =>
                    return "invalid"
        G.WitnessResult.Refuted =>
            return "refuted"
        _ =>
            return "incomplete"

# In ``All(Exists(p(1, 0)))`` the bound variable 0 is the inner existential's
# and 1 the outer universal's: the formula is ``forall x. exists y. p(x, y)``.
test "exists-forall gives forall-exists" =
    let ea = Exists(All(Pred("p", Logic.Term.var(0), Logic.Term.var(1))))
    let ae = All(Exists(Pred("p", Logic.Term.var(1), Logic.Term.var(0))))
    expect verdict(ea, ae) == "proved"

test "forall-exists does not give exists-forall" =
    let ae = All(Exists(Pred("p", Logic.Term.var(1), Logic.Term.var(0))))
    let ea = Exists(All(Pred("p", Logic.Term.var(0), Logic.Term.var(1))))
    expect verdict(ae, ea) == "refuted"

test "a closed term instantiates a universal" =
    let c = Fun("c")
    let all_p = All(Pred("p", Logic.Term.var(0), Logic.Term.var(0)))
    expect verdict(all_p, Pred("p", c, c)) == "proved"
    expect verdict(Pred("p", c, c), all_p) == "refuted"
"""

FIRST_ORDER = HEADER + CALCULUS + VERDICTS

#: The same calculus with the scopes dropped: the picked term may be an
#: eigenvariable introduced later, which is unsound.
UNSCOPED = FIRST_ORDER.replace("[T : Logic.Term[N]]", "")

TITLES = (
    "exists-forall gives forall-exists",
    "forall-exists does not give exists-forall",
    "a closed term instantiates a universal",
)


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a source, by title.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    dict[str, str]
        Each test's status.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def test_the_scoped_calculus_proves_and_refutes_quantifier_exchange():
    """Certificate search proves and checks the valid exchange and refutes
    the invalid one, which needs the existential witness to be the
    eigenvariable the universal introduces after it."""
    assert _outcomes(FIRST_ORDER) == dict.fromkeys(TITLES, "passed")


def test_without_the_scope_the_invalid_exchange_is_proved():
    """The scope is what refutes: dropped, the search picks the later
    eigenvariable and proves the invalid sequent."""
    outcomes = _outcomes(UNSCOPED)
    assert outcomes["forall-exists does not give exists-forall"] != "passed"
    assert outcomes["exists-forall gives forall-exists"] == "passed"


def test_a_search_that_ignores_scopes_is_caught(monkeypatch: pytest.MonkeyPatch):
    """Mutation caught: a unifier that binds a scoped metavariable to a term
    with a free variable at or above its bound."""

    def anything(self: Unifier, term: Ground, bound: int, level: int = 0) -> bool:
        return True

    monkeypatch.setattr(Unifier, "restrict", anything)
    outcomes = _outcomes(FIRST_ORDER)
    assert outcomes["forall-exists does not give exists-forall"] == "failed"


def _binders() -> Binders:
    """The binders of the calculus's terms.

    Returns
    -------
    Binders
        Where ``All`` and ``Exists`` bind, and the variable constructor.
    """
    module = loads(FIRST_ORDER).qiec
    assert module is not None
    presentation = next(
        handler.foreign.presentation
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionWitness)
    )
    assert isinstance(presentation, RulePresentation)
    return Binders(_schematic_search._binder_sort(presentation))


PRED, ALL = "Logic.Formula::Pred", "Logic.Formula::All"
VAR, FUN = "Logic.Term::Logic.Term.var", "Logic.Term::Fun"


def _pred(left: Ground, right: Ground) -> Ground:
    return (PRED, text_ground("p"), left, right)


def _unallocated(count: int) -> int:
    """Refuse a fresh metavariable: nothing here is pruned."""
    raise AssertionError(f"asked for {count} fresh metavariables")


def _unreported() -> None:
    """Refuse a binding given up: every unifier here is decided."""
    raise AssertionError("gave a binding up")


def test_a_scope_is_lowered_onto_the_metavariables_a_binding_holds():
    """Binding a metavariable scoped below one bounds the metavariables of
    its value below one too, including one under a binder, whose own free
    variables are counted outside it."""
    binders = _binders()
    assert binders.scopes[ALL] == ((1,),)
    unifier = Unifier(binders, {}, _unallocated, _unreported)
    assert unifier.scope(0, 0, 1)
    assert unifier.unify(metavariable(0), _pred(metavariable(1), metavariable(2)))
    assert unifier.scopes == {0: {0: 1}, 1: {0: 1}, 2: {0: 1}}
    assert unifier.copy().unify(metavariable(1), (VAR, 0))
    assert not unifier.copy().unify(metavariable(1), (VAR, 1))
    nested = unifier.copy()
    assert nested.unify(metavariable(2), (ALL, _pred(metavariable(3), (VAR, 0))))
    assert nested.scopes[3] == {0: 1}
    assert nested.copy().unify(metavariable(3), (VAR, 0))
    assert not nested.copy().unify(metavariable(3), (VAR, 1))
    assert nested.resolve(metavariable(0)) == _pred(
        metavariable(1), (ALL, _pred(metavariable(3), (VAR, 0)))
    )


def test_a_metavariable_below_its_occurrence_sees_no_variable_bound_between():
    """A metavariable of level zero met under one binder stands for its value
    moved under it: it binds to a term that does not mention the binder,
    lowered; a metavariable of level one may mention it, and met under a
    second binder its variable is one further out."""
    binders = _binders()
    unifier = Unifier(binders, {5: (1,)}, _unallocated, _unreported)
    assert not unifier.copy().unify(metavariable(4), (VAR, 0), (1,))
    lowered = unifier.copy()
    assert lowered.unify(metavariable(4), (VAR, 1), (1,))
    assert lowered.resolve(metavariable(4)) == (VAR, 0)
    assert lowered.resolve(metavariable(4), (1,)) == (VAR, 1)
    assert unifier.unify(metavariable(5), (VAR, 0), (1,))
    assert unifier.resolve(metavariable(5), (1,)) == (VAR, 0)
    assert unifier.resolve(metavariable(5), (2,)) == (VAR, 1)


#: A scoped variable a premise binds: ``term`` facts supply the candidates,
#: and the scope admits those whose free variables lie below ``N``.
GROUND = (
    HEADER
    + """    atoms done
    constructor hyp : Nat, Logic.Formula -> Item
    constructor term : Logic.Term -> Item
    constructor back : Nat -> Item
    rule all_elim[T : Logic.Term[N]] : hyp(N, All(x. M[x])), term(T) |- hyp(N, M[T])
    rule down : back(N + 1) |- back(N)

define facts() : G.WeightedItems !{} =
    let law = All(Pred("p", Logic.Term.var(0), Logic.Term.var(1)))
    return G.weighted_cons(G.hyp(1, law), true, G.weighted_cons(G.term(Logic.Term.var(0)), true, G.weighted_cons(G.term(Logic.Term.var(1)), true, G.weighted_cons(G.term(Fun("c")), true, G.weighted_cons(G.back(2), true, G.weighted_nil)))))

define holds(rows : G.WeightedItems, wanted : G.Item) : Bool !{} =
    case rows
        G.weighted_nil =>
            return false
        G.weighted_cons(item, weight, tail) =>
            let same = item == wanted
            if same then
                return weight
            else
                holds(tail, wanted)

define closed(wanted : G.Item) : Bool !{} =
    let start <- facts()
    let rows <- G.closure(start)
    holds(rows, wanted)

define searched(wanted : G.Item) : Bool !{} =
    let start <- facts()
    let result <- G.Certificate.search(start, wanted, 50, 10000, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "a term in scope instantiates" =
    let inside = G.hyp(1, Pred("p", Logic.Term.var(0), Logic.Term.var(0)))
    let constant = G.hyp(1, Pred("p", Fun("c"), Logic.Term.var(0)))
    expect closed(inside)
    expect searched(inside)
    expect closed(constant)
    expect searched(constant)

test "a term out of scope does not" =
    let outside = G.hyp(1, Pred("p", Logic.Term.var(1), Logic.Term.var(0)))
    expect not closed(outside)
    expect not searched(outside)

test "a number less one is matched and computed" =
    expect closed(G.back(0))
    expect searched(G.back(0))
    expect not closed(G.back(3))
    expect not searched(G.back(3))
"""
)

GROUND_TITLES = (
    "a term in scope instantiates",
    "a term out of scope does not",
    "a number less one is matched and computed",
)


def test_a_premise_bound_scope_is_checked_by_the_chart_and_the_search():
    assert _outcomes(GROUND) == dict.fromkeys(GROUND_TITLES, "passed")


def test_a_ground_engine_that_ignores_scopes_is_caught(
    monkeypatch: pytest.MonkeyPatch,
):
    """Mutation caught: certificate search admitting every scope."""

    def anything(rule: Rule, binding: Binding) -> bool:
        return True

    monkeypatch.setattr(indexed, "scopes_hold", anything)
    outcomes = _outcomes(GROUND)
    assert outcomes["a term out of scope does not"] != "passed"


def _agenda(axioms: list[Item]) -> set[Item]:
    """The items the agenda engine derives from axioms of weight one.

    Parameters
    ----------
    axioms : list of Item
        The axioms, in the chart's representation.

    Returns
    -------
    set of Item
        The derived items.
    """
    system = loads(GROUND).deductions["G"]
    assert isinstance(system, DeductionSystem)
    result = system.run([], extra_axioms=[(a, torch.tensor(1.0)) for a in axioms])
    return {item for item, weight in result.chart.items() if float(weight) > 0}


def test_the_agenda_engine_agrees():
    """The agenda engine checks the scope after the join, and matches and
    computes a number less one, as the chart and the search do."""
    law = (ALL, _pred((VAR, 0), (VAR, 1)))
    items = _agenda(
        [
            ("hyp", 1, law),
            ("term", (VAR, 0)),
            ("term", (VAR, 1)),
            ("term", (FUN, text_ground("c"))),
            ("back", 2),
        ]
    )
    assert ("hyp", 1, _pred((VAR, 0), (VAR, 0))) in items
    assert ("hyp", 1, _pred((FUN, text_ground("c")), (VAR, 0))) in items
    assert ("hyp", 1, _pred((VAR, 1), (VAR, 0))) not in items
    assert {item for item in items if item[0] == "back"} == {
        ("back", 2),
        ("back", 1),
        ("back", 0),
    }


SCHEMA = (
    "import std.semiring\n\nobject Domain : FinSet 1\n\n"
    "deduction G[W = std.semiring.Boolean] : Domain -> Domain\n"
    "    constructor back : Nat -> Item\n"
    "    rule grow[n : Nat] : back(n) |- back(n + 1)\n"
    "    rules grow[n <= 2]\n"
    """
define grown(k : Int) : Bool !{} =
    let facts = G.weighted_cons(G.back(0), true, G.weighted_nil)
    let result <- G.Certificate.search(facts, G.back(k), 50, 10000, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "a schema parameter plus a numeral is a numeral" =
    expect grown(3)
    expect not grown(4)
"""
)


def test_a_schema_parameter_plus_a_numeral_is_instantiated():
    """``n + 1`` at ``n = 2`` is the numeral ``3``: the instances grow from
    ``back(0)`` up to ``back(3)`` and no further."""
    assert _outcomes(SCHEMA) == {
        "a schema parameter plus a numeral is a numeral": "passed"
    }


BASE = HEADER + CALCULUS


@pytest.mark.parametrize(
    ("rule", "error", "message"),
    [
        (
            "    rule bad[T : Logic.Term[K]] : need(N, A, C) |- pick(N, A, T, C)\n",
            CompileError,
            "rule 'bad' declares `T : Logic.Term[K]`, and 'K' is no variable of "
            "its premises or its conclusion",
        ),
        (
            "    rule bad[T : Logic.Term[A]] : need(N, A, C) |- pick(N, A, T, C)\n",
            CompileError,
            "rule 'bad' declares `T : Logic.Term[A]`, and its patterns write 'A' "
            "where a value of Logic.Formula is expected; the bound is a natural number, "
            "which an item constructor's slot written `Nat` holds",
        ),
        (
            "    rule bad[M : Logic.Formula[N]] : need(N, All(x. M[x]), C) |- "
            "need(N, M, C)\n",
            CompileError,
            "deduction 'G': variable 'M' holds the body of a scope with 1 variable, "
            "and is used without values; write M[...] with 1",
        ),
        (
            "    rule bad[T : Logic.Term[N]] : need(N, A, C) |- need(N, T, C)\n",
            CompileError,
            "rule 'bad' declares `T : Logic.Term[N]`, and its patterns write 'T' "
            "where a value of Logic.Formula is expected",
        ),
        (
            "    rule bad[T : Logic.Term[N]] : need(N, A, C) |- need(N, A, C)\n",
            CompileError,
            "rule 'bad' declares `T : Logic.Term[N]`, and 'T' is no variable of "
            "its premises or its conclusion",
        ),
        (
            "    rule bad[T : Logic.Term[K]] : need(N, A, C) |- pick(K, A, T, C)\n",
            QiecDiagnosticError,
            "'bad' scopes 'T' below 'K', which no premise binds; the bound is the "
            "number of parameters an item has introduced, so a premise has to fix "
            "it before the rule fires",
        ),
        (
            "    constructor num : Nat -> Item\n"
            "    constructor box : Item -> Item\n"
            "    rule loose : need(N, A, C) |- box(K)\n"
            '    rule bad[T : Logic.Term[K]] : box(num(K)) |- pick(0, Pred("q", T, T), '
            'T, Pred("q", T, T))\n',
            QiecDiagnosticError,
            "the scope of 'T' in 'bad' is bounded by 'K', which a premise may bind "
            "to a term a schematic rule left open; a scope is bounded by a number",
        ),
        (
            "    rule bad : need(N, A, C) |- need(N, A + 1, C)\n",
            CompileError,
            "`A + 1` is a number, written where a value of Logic.Formula is expected",
        ),
    ],
    ids=[
        "unknown-bound",
        "bound-not-a-number",
        "term-and-body",
        "scoped-at-another-sort",
        "unused-scope",
        "bound-no-premise-binds",
        "bound-left-open",
        "offset-at-a-term",
    ],
)
def test_a_scope_or_offset_outside_its_meaning_is_refused(
    rule: str, error: type[Exception], message: str
):
    with pytest.raises(error) as raised:
        loads(BASE + rule)
    assert message in " ".join(str(raised.value).split())


def test_a_scoped_sort_outside_a_rule_is_refused():
    source = (
        LOGIC
        + "\nfamily Boxed[k : Nat, t : Logic.Term[k]] : Type\n"
        + "    constructor Box : Int -> Boxed\n"
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert (
        "the sort Logic.Term[k] bounds the free variables of a term, which only a "
        "binder of a deduction rule does"
    ) in " ".join(str(raised.value).split())


def test_a_sort_whose_terms_hold_no_variable_is_refused():
    source = BASE.replace(
        "\ndeduction G",
        "\nfamily Color : Type\n    constructor Red : Color\n\ndeduction G",
    ) + (
        "    constructor paint : Nat, Color -> Item\n"
        "    rule bad[T : Color[N]] : paint(N, T) |- paint(N, T)\n"
    )
    with pytest.raises(CompileError) as raised:
        loads(source)
    assert (
        "rule 'bad' declares `T : Color[N]`, and 'Color' is no sort of a syntax "
        "whose terms have variables; a scope bounds the free variables of such a "
        "term"
    ) in " ".join(str(raised.value).split())


def test_vacuous_rule_rejects_negative_indices_in_closure_and_search():
    assert _outcomes("""
import std.semiring
object Domain : FinSet 1

syntax Logic
    sorts
        Term : object
        Formula : object
    constructors
        Const : Term
        Pred : Term -> Formula
        All : (x : Term).Formula -> Formula

deduction Checker[W = std.semiring.Boolean] : Domain -> Domain
    atoms good
    constructor ask : Nat, Logic.Term -> Item
    rule scope[T : Logic.Term[N]] : ask(N, T) |- good

define accepted(i : Int) : Bool !{} =
    let term = Logic.Term.var(i)
    let facts = Checker.weighted_cons(Checker.ask(0, term), true, Checker.weighted_nil)
    let found <- Checker.Certificate.search(facts, Checker.good, 100, 500, Checker.SearchOrder.Earliest)
    case found
        Checker.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

define reaches(i : Int) : Bool !{} =
    let term = Logic.Term.var(i)
    let facts = Checker.weighted_cons(Checker.ask(0, term), true, Checker.weighted_nil)
    let items <- Checker.closure(facts)
    Checker.WeightedItems.fold[Bool](u -> false, cell, items)
where
    define cell(row : Checker.Item * Bool * Bool) : Bool !{} =
        case row
            (Checker.good, true, _) =>
                return true
            (_, _, rest) =>
                return rest

test "scope at world zero excludes free indices" =
    expect not accepted(0)
    expect not accepted(-1)
    expect not reaches(0)
    expect not reaches(-1)
""") == {"scope at world zero excludes free indices": "passed"}


INDICES = """import std.semiring

object Domain : FinSet 1

syntax Logic
    sorts
        Term : object
        Formula : object
    constructors
        Const : Term
        Pred : Term -> Formula
        All : (x : Term).Formula -> Formula

deduction Checker[W = std.semiring.SEMIRING] : Domain -> Domain [start=good]
    atoms good
    constructor ask : Nat, Logic.Term -> Item
    constructor hold : Nat, Logic.Formula -> Item
    rule term[T : Logic.Term[N]] : ask(N, T) |- good
    rule formula[A : Logic.Formula[N]] : hold(N, A) |- good

define bare(n : Int, i : Int) : Checker.Item !{} =
    return Checker.ask(n, Logic.Term.var(i))

define bound(n : Int, i : Int) : Checker.Item !{} =
    return Checker.hold(n, Logic.Formula.All(Logic.Formula.Pred(Logic.Term.var(i))))

define goal(fact : Checker.Item) : CARRIER !{} =
    Checker.run[1]([fact], [UNIT])

define count(fact : Checker.Item) : Int !{} =
    let items <- Checker.closure(Checker.weighted_cons(fact, UNIT, Checker.weighted_nil))
    Checker.WeightedItems.fold[Int](u -> 0, more, items)
where
    define more(row : Checker.Item * CARRIER * Int) : Int !{} =
        case row
            (_, _, rest) =>
                return rest + 1
"""

SEARCHED = """
define found(fact : Checker.Item) : Bool !{} =
    let facts = Checker.weighted_cons(fact, true, Checker.weighted_nil)
    let result <- Checker.Certificate.search(facts, Checker.good, 100, 500, Checker.SearchOrder.Earliest)
    case result
        Checker.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false
"""


def _answer(module: QiecModule, name: str, *arguments: HeldValue) -> HeldValue:
    """Run a computation with the module's own query handlers.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The computation's name.
    *arguments : HeldValue
        Its arguments.

    Returns
    -------
    HeldValue
        What it answers.
    """
    root = next(item for item in module.computations if item.name == name)
    handlers = foreign_handler_configuration(
        module, reached=reached_handlers(module, root.id)
    )
    runtime = RuntimeConfiguration(
        selections=(RuntimeSelection(provider="core", options={"handlers": handlers}),)
    )
    return run_named(module, name, arguments, runtime=runtime).value


@pytest.mark.parametrize(
    ("semiring", "carrier", "unit", "one", "zero"),
    [
        ("Boolean", "Bool", "true", True, False),
        ("Counting", "Int", "1", 1, 0),
        ("LogProb", "LogWeight", "weight(0.0)", 0.0, -math.inf),
        ("Viterbi", "LogWeight", "weight(0.0)", 0.0, -math.inf),
        ("Tropical", "Real", "0.0", 0.0, math.inf),
        ("Godel", "Real", "1.0", 1.0, 0.0),
    ],
)
def test_a_scope_bounds_an_index_on_both_sides_in_every_semiring(
    semiring: str, carrier: str, unit: str, one: float, zero: float
) -> None:
    """An index of a scoped variable is at least zero and below the scope.

    A bare variable at scope one has the index zero alone. Under one binder
    the bound variable is index zero, and the scope's own variable is one.
    Mutations caught: dropping either bound, and bounding in one semiring.
    """
    text = (
        INDICES.replace("SEMIRING", semiring)
        .replace("CARRIER", carrier)
        .replace("UNIT", unit)
    )
    module = loads(text + (SEARCHED if semiring == "Boolean" else "")).qiec
    assert module is not None
    for shape, scope, inside in (
        ("bare", 0, ()),
        ("bare", 1, (0,)),
        ("bound", 0, (0,)),
        ("bound", 1, (0, 1)),
    ):
        for index in range(-2, 4):
            fact = _answer(module, shape, scope, index)
            derived = index in inside
            weight = _answer(module, "goal", fact)
            assert weight == (one if derived else zero), (shape, scope, index)
            assert _answer(module, "count", fact) == 1 + derived
            if semiring == "Boolean":
                assert _answer(module, "found", fact) == derived
