"""How far a judgment's search goes, and what it reports when it fails.

A judgment whose premises descend on an input has no bound but the size of
the input. One whose premises do not must state the greatest height of its
derivations, and a search cut there says so. The expected heights, types
and failures are worked out by hand from the rules.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from quivers.structural.patterns import (
    Metavariable,
    PatternApplication,
    PatternVariable,
    from_term,
)
from quivers.structural.signature import (
    BoundVariable,
    Constructor,
    Signature,
    Sort,
    Term,
    bound_var,
)
from quivers.structural.theories.judgments import (
    ContextValue,
    CyclicTerm,
    ExhaustedBudget,
    Failure,
    FailureStep,
    JudgmentArgument,
    JudgmentError,
    JudgmentFailure,
    JudgmentForm,
    JudgmentSystem,
    JudgmentUndecided,
    NoMatchingRule,
    TermClash,
    UnboundIndex,
    rule_from_text,
)

SIGNATURE = Signature(
    name="Lambda",
    sorts_t=(
        Sort(name="Term", kind="object"),
        Sort(name="Type", kind="object"),
        Sort(name="Entries", kind="object"),
        Sort(name="Name", kind="data"),
    ),
    constructors_t=(
        Constructor(name="Star", codomain="Term"),
        Constructor(name="Const", domain=("Name",), codomain="Term"),
        Constructor(name="App", domain=("Term", "Term"), codomain="Term"),
        Constructor(
            name="Lam",
            domain=("Term",),
            codomain="Term",
            scopes=((BoundVariable(name="x", sort="Term"),),),
        ),
        Constructor(name="O", codomain="Type"),
        Constructor(name="Arr", domain=("Type", "Type"), codomain="Type"),
        Constructor(name="Empty", codomain="Entries"),
        Constructor(
            name="Entry", domain=("Name", "Type", "Entries"), codomain="Entries"
        ),
    ),
)

STAR = Term(op="Star")
BASE = Term(op="O")
EMPTY = ContextValue()


def _form(judgment: str, budget: int | None = None, **modes: str) -> JudgmentForm:
    """A judgment form from ``name="Sort in"`` arguments.

    Parameters
    ----------
    judgment : str
        The judgment.
    budget : int or None
        Its budget.
    **modes : str
        The sort and mode of each argument; ``ctx`` is a context.

    Returns
    -------
    JudgmentForm
        The form.
    """
    arguments = []
    for argument, written in modes.items():
        sort, mode = written.split()
        assert mode == "in" or mode == "out"
        arguments.append(
            JudgmentArgument(
                name=argument, sort=sort, mode=mode, context=argument == "ctx"
            )
        )
    return JudgmentForm(name=judgment, arguments=tuple(arguments), budget=budget)


def _system(
    forms: tuple[JudgmentForm, ...],
    rules: Mapping[str, str],
    schematic: Mapping[str, tuple[str, ...]] | None = None,
) -> JudgmentSystem:
    """A system over `SIGNATURE` from rules in source syntax.

    Parameters
    ----------
    forms : tuple of JudgmentForm
        The judgments.
    rules : Mapping of str to str
        The rules by name, in order.
    schematic : Mapping of str to tuple of str, or None
        The schematic variables of the rules that have some.

    Returns
    -------
    JudgmentSystem
        The system.
    """
    known = {form.name: form for form in forms}
    return JudgmentSystem(
        SIGNATURE,
        forms,
        tuple(
            rule_from_text(
                name, text, known, SIGNATURE, schematic=(schematic or {}).get(name, ())
            )
            for name, text in rules.items()
        ),
    )


TY = _form("Ty", ctx="Type in", t="Term in", ty="Type out")

TYPING = {
    "var": "lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)",
    "lam": "Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(x. M[x]), Arr(A, B))",
    "app": "Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)",
    "star": "|- Ty(ctx, Star, O)",
}


def _typing() -> JudgmentSystem:
    """Simple typing over one constant.

    Returns
    -------
    JudgmentSystem
        The system.
    """
    return _system((TY,), TYPING)


def _failure(system: JudgmentSystem, judgment: str, *inputs: object) -> Failure:
    """The failure of a goal that has no derivation.

    Parameters
    ----------
    system : JudgmentSystem
        The system.
    judgment : str
        The judgment.
    *inputs : object
        The goal's arguments.

    Returns
    -------
    Failure
        Why.
    """
    with pytest.raises(JudgmentFailure) as refused:
        system.derivations(system.goal(judgment, *inputs), limit=1)  # type: ignore[arg-type]
    assert refused.value.failure is not None
    return refused.value.failure


def _app(function: Term, argument: Term) -> Term:
    """An application.

    Parameters
    ----------
    function, argument : Term
        Its parts.

    Returns
    -------
    Term
        The term.
    """
    return Term(op="App", args=(function, argument))


def _lam(body: Term) -> Term:
    """An abstraction.

    Parameters
    ----------
    body : Term
        Its body.

    Returns
    -------
    Term
        The term.
    """
    return Term(op="Lam", args=(body,))


# -- no bound where the rules descend


def test_ten_thousand_nested_applications_have_a_type() -> None:
    """`I (I (... Star))` has the type of `Star`, however deep it is."""
    term = STAR
    for _ in range(10_000):
        term = _app(_lam(bound_var("Term", 0)), term)
    assert _typing().infer("Ty", EMPTY, term, None) == ((from_term(BASE),),)


def test_a_type_as_deep_as_its_term_is_solved_and_written() -> None:
    """`n` abstractions around `Star` have a type of `n` arrows, all distinct."""
    term = STAR
    for _ in range(3_000):
        term = _lam(term)
    ((solved,),) = _typing().infer("Ty", EMPTY, term, None)
    seen: set[str] = set()
    while isinstance(solved, PatternApplication) and solved.op == "Arr":
        domain, solved = solved.args
        assert isinstance(domain, Metavariable)
        seen.add(domain.name)
    assert solved == from_term(BASE)
    assert len(seen) == 3_000


# -- which rules descend

LOOPS: dict[str, tuple[tuple[JudgmentForm, ...], dict[str, str], set[str]]] = {
    "a part of the term": ((TY,), TYPING, set()),
    "a swap that shrinks one side": (
        (_form("P", a="Type in", b="Type in"),),
        {"swap": "P(Y, X) |- P(Arr(X, Z), Y)", "end": "|- P(O, X)"},
        set(),
    ),
    "a swap": (
        (_form("P", a="Type in", b="Type in"),),
        {"swap": "P(Y, X) |- P(X, Y)", "end": "|- P(O, X)"},
        {"P"},
    ),
    "a shorter context": (
        (_form("W", ctx="Type in", t="Term in"),),
        {"weaken": "W(ctx, Star) |- W((ctx, x : A), Star)"},
        set(),
    ),
    "a longer context": (
        (_form("W", ctx="Type in", t="Term in"),),
        {"grow": "W((ctx, x : O), Star) |- W(ctx, Star)"},
        {"W"},
    ),
    "an input the premises guess": (
        (_form("Size", a="Type in"), _form("Any", t="Term in")),
        {"arr": "Size(X) |- Size(Arr(O, X))", "any": "Size(X) |- Any(Star)"},
        {"Size"},
    ),
    "a guess that an earlier output fixes": (
        (
            _form("Size", a="Type in"),
            _form("Pick", t="Term in", a="Type out"),
            _form("Any", t="Term in"),
        ),
        {
            "arr": "Size(X) |- Size(Arr(O, X))",
            "pick": "|- Pick(Star, O)",
            "any": "Pick(t, X), Size(X) |- Any(t)",
        },
        set(),
    ),
    "a contractum": (
        (_form("Ends", t="Term in"),),
        {"beta": "Ends(M[N]) |- Ends(App(Lam(x. M[x]), N))", "star": "|- Ends(Star)"},
        {"Ends"},
    ),
    "two judgments in turn": (
        (_form("P", a="Type in"), _form("Q", a="Type in")),
        {"p": "Q(X) |- P(X)", "q": "P(X) |- Q(X)"},
        {"P", "Q"},
    ),
    "two judgments, one of which descends": (
        (_form("P", a="Type in"), _form("Q", a="Type in")),
        {"p": "Q(X) |- P(X)", "q": "P(X) |- Q(Arr(X, Y))"},
        set(),
    ),
}


@pytest.mark.parametrize("name", LOOPS)
def test_a_loop_is_a_cycle_of_premises_without_descent(name: str) -> None:
    """The judgments that need a budget are exactly these."""
    forms, rules, expected = LOOPS[name]
    assert set(_system(forms, rules).loops) == expected


def test_a_search_without_bound_is_refused_where_it_is_run() -> None:
    """Declaring the rules is accepted; every way to run them names the loop."""
    forms, rules, _ = LOOPS["an input the premises guess"]
    system = _system(forms, rules)
    assert system.unbounded("Any") == ("Size",)
    goal = system.goal("Any", from_term(STAR))
    for run in (
        lambda: next(system.solve(goal)),
        lambda: system.derivations(goal),
        lambda: system.infer("Any", from_term(STAR)),
    ):
        with pytest.raises(JudgmentError, match="premises Size -> Size; state"):
            run()


# -- a stated budget


def _paths(budget: int) -> JudgmentSystem:
    """Paths among types: `O` to `Arr(O, O)` to `Arr(O, Arr(O, O))`, both ways.

    Parameters
    ----------
    budget : int
        The greatest height.

    Returns
    -------
    JudgmentSystem
        The system.
    """
    return _system(
        (_form("E", budget, a="Type in", b="Type in"),),
        {
            "first": "|- E(O, Arr(O, O))",
            "second": "|- E(Arr(O, O), Arr(O, Arr(O, O)))",
            "sym": "E(Y, X) |- E(X, Y)",
            "trans": "E(X, Z), E(Z, Y) |- E(X, Y)",
        },
    )


ONE = Term(op="Arr", args=(BASE, BASE))
TWO = Term(op="Arr", args=(BASE, ONE))


@pytest.mark.parametrize(
    ("start", "end", "height"),
    [(BASE, ONE, 1), (ONE, BASE, 2), (BASE, TWO, 2), (TWO, BASE, 3)],
)
def test_a_budget_is_the_height_of_a_derivation(
    start: Term, end: Term, height: int
) -> None:
    """An edge has height 1, its inverse and a path of two 2, their inverse 3."""
    goal = (from_term(start), from_term(end))
    system = _paths(height)
    assert system.derivations(system.goal("E", *goal), limit=1)
    if height > 1:
        reason = _failure(_paths(height - 1), "E", *goal).reason
        assert reason == ExhaustedBudget(judgment="E", budget=height - 1)


def test_a_context_fact_counts_toward_the_height() -> None:
    """A variable's typing has height 2: the rule and the fact under it."""
    for budget, found in ((1, False), (2, True)):
        form = TY.with_(budget=budget)
        system = _system((form,), TYPING)
        context = ContextValue(entries=(from_term(BASE),))
        goal = system.goal("Ty", context, bound_var("Term", 0), None)
        if found:
            assert system.derivations(goal)
        else:
            with pytest.raises(
                JudgmentUndecided, match="within its budget of height 1"
            ):
                system.derivations(goal)


def test_an_enumeration_that_was_cut_does_not_end_quietly() -> None:
    """The derivations within the budget are given, and then the cut."""
    system = _paths(2)
    found = system.solve(system.goal("E", from_term(BASE), from_term(ONE)))
    next(found)
    with pytest.raises(JudgmentUndecided):
        for _ in found:
            pass


# -- which failure is reported


def _unknown(number: int) -> Metavariable:
    """The unknown with a number.

    Parameters
    ----------
    number : int
        Its number.

    Returns
    -------
    Metavariable
        The unknown.
    """
    return Metavariable(name=f"?{number}")


def _arrow(domain: object, codomain: object) -> PatternApplication:
    """An arrow between types that may hold unknowns.

    Parameters
    ----------
    domain, codomain : object
        The types.

    Returns
    -------
    PatternApplication
        The arrow.
    """
    return PatternApplication(op="Arr", args=(domain, codomain))


def test_each_reason_carries_its_place() -> None:
    """The four reasons of simple typing, at the premise where each arises."""
    system = _typing()
    type_o = from_term(BASE)
    assert _failure(system, "Ty", EMPTY, bound_var("Term", 3), None) == Failure(
        steps=(FailureStep(judgment="Ty", rule="var", premise=0),),
        reason=UnboundIndex(index=3, size=0),
    )
    # Star against an arrow: the rule's inputs match and its output does not.
    assert _failure(system, "Ty", EMPTY, _app(STAR, STAR), None) == Failure(
        steps=(
            FailureStep(judgment="Ty", rule="app", premise=0),
            FailureStep(judgment="Ty", rule="star"),
        ),
        reason=TermClash(
            left=type_o, right=_arrow(_unknown(0), _unknown(1)), sort="Type"
        ),
    )
    # x x: the domain ?0 of the function is the function's own type.
    zero = bound_var("Term", 0)
    assert _failure(system, "Ty", EMPTY, _lam(_app(zero, zero)), None) == Failure(
        steps=(
            FailureStep(judgment="Ty", rule="lam", premise=0),
            FailureStep(judgment="Ty", rule="app", premise=1),
            FailureStep(judgment="Ty", rule="var", premise=0),
        ),
        reason=CyclicTerm(
            unknown=_unknown(0),
            part=_arrow(_unknown(0), _unknown(1)),
            left=_unknown(0),
            right=_arrow(_unknown(0), _unknown(1)),
            sort="Type",
        ),
    )
    constant = Term(op="Const", args=("c",))
    assert _failure(system, "Ty", EMPTY, constant, None) == Failure(
        reason=NoMatchingRule(judgment="Ty", inputs=(EMPTY, constant))
    )


def test_a_check_fails_at_the_output_of_a_rule_whose_inputs_match() -> None:
    """`Star` checked against an arrow is a clash of the rule `star`."""
    system = _typing()
    assert _failure(system, "Ty", EMPTY, STAR, from_term(ONE)) == Failure(
        steps=(FailureStep(judgment="Ty", rule="star"),),
        reason=TermClash(left=from_term(BASE), right=from_term(ONE), sort="Type"),
    )


def test_a_repeated_input_variable_that_differs_does_not_match() -> None:
    """A name that is not listed fails at the end of the list, by `there`."""
    system = _system(
        (_form("Declares", entries="Entries in", name="Name in", ty="Type out"),),
        {
            "here": "|- Declares(Entry(n, A, rest), n, A)",
            "there": "Declares(rest, n, A) |- Declares(Entry(m, B, rest), n, A)",
        },
    )
    entries = Term(op="Empty")
    for name in ("b", "a"):
        entries = Term(op="Entry", args=(name, BASE, entries))
    listed = from_term(entries)
    assert system.infer("Declares", listed, "b", None) == ((from_term(BASE),),)
    assert _failure(system, "Declares", listed, "zz", None) == Failure(
        steps=(FailureStep(judgment="Declares", rule="there", premise=0),) * 2,
        reason=NoMatchingRule(
            judgment="Declares", inputs=(PatternApplication(op="Empty"), "zz")
        ),
    )


def test_the_first_matching_rule_and_premise_give_the_failure() -> None:
    """Later rules, later premises and later derivations are not reported."""
    system = _system(
        (
            _form("Go", t="Term in"),
            _form("Pick", t="Term in", ty="Type out"),
            _form("Is", a="Type in", t="Term in"),
        ),
        {
            "skipped": "Is(O, Star) |- Go(App(t, u))",
            "first": "Pick(t, A), Is(A, t), Is(O, t) |- Go(t)",
            "second": "Is(O, t) |- Go(t)",
            "low": "|- Pick(Star, O)",
            "high": "|- Pick(Star, Arr(O, O))",
            "never": "|- Is(O, App(t, u))",
        },
    )
    # `skipped` does not match Star. `first` picks O first, so its second
    # premise poses Is(O, Star), which no rule concludes.
    star = from_term(STAR)
    assert _failure(system, "Go", star) == Failure(
        steps=(FailureStep(judgment="Go", rule="first", premise=1),),
        reason=NoMatchingRule(judgment="Is", inputs=(from_term(BASE), star)),
    )


def test_a_failure_does_not_depend_on_earlier_queries() -> None:
    """Unknowns are numbered within the failure, not across the system."""
    system = _typing()
    first = _failure(system, "Ty", EMPTY, _app(STAR, STAR), None)
    assert _failure(system, "Ty", EMPTY, _app(STAR, STAR), None) == first
    assert first.message(SIGNATURE) == "rule 'star': cannot unify O with Arr(?0, ?1)"


# -- terms carried from inputs to outputs


def test_an_abstraction_of_the_input_is_carried_to_an_output() -> None:
    """`M[x]` in an output is the body matched, with its own binder."""
    system = _system(
        (_form("Swap", t="Term in", u="Term out"),),
        {"eta": "|- Swap(Lam(x. M[x]), Lam(y. App(M[y], M[Star])))"},
    )
    body = _app(bound_var("Term", 0), bound_var("Term", 1))
    ((found,),) = system.infer("Swap", from_term(_lam(body)), None)
    assert found == from_term(_lam(_app(body, _app(STAR, bound_var("Term", 1)))))


def test_a_term_placed_under_a_binder_keeps_its_free_variables() -> None:
    """Variable 0 of the context is variable 1 under one binder."""
    system = _system(
        (_form("Wrap", ctx="Type in", t="Term in", u="Term out"),),
        {"wrap": "|- Wrap(ctx, App(M, N), Lam(x. M))"},
    )
    term = _app(bound_var("Term", 0), STAR)
    ((found,),) = system.infer("Wrap", EMPTY, term, None)
    assert found == PatternApplication(
        op="Lam", args=(PatternVariable(sort="Term", index=1),)
    )
