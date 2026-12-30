"""Goals refuted at every budget by a finite model of the rules.

A query whose rules count toward a budget refutes a goal when a finite
model of the rules holds its inputs and not the goal. A model is an
over-approximation of what the rules derive, so the tests come in three
parts:

- *Soundness.* Each deduction below has a goal that only a larger budget
  reaches, through a guard, a computed value, a structural law, a
  substitution under a binder, or a fact given at the query. Such a goal
  stays incomplete at the smaller budget. Besides, no item in the closure
  of any of them at a larger budget is refuted, and the state of each lies
  in the closed set of every certificate found.
- *Strength.* Each has a goal that no budget reaches, worked out by hand
  from the leaves its rules preserve, and it is refuted.
- *The checker.* `refutation_defect` rejects a certificate with a judgment
  state removed, for every one it holds; one found without a rule; one for
  another goal; and one whose tables are not total, leave their sort, or
  break a law.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence

import didactic.api as dx
import pytest

from quivers.dsl import loads
from quivers.qiec import RuntimeConstructor, _deduction_witness, run_named
from quivers.qiec._ground_values import Ground, ground_application
from quivers.qiec._graded_chart import GradedClosure
from quivers.qiec._refutation_search import (
    _quotient,
    find_refutation,
)
from quivers.qiec.execution import RuntimeConfiguration, RuntimeSelection
from quivers.qiec.finite_refutation import (
    FiniteModel,
    FiniteRefutation,
    JudgmentForm,
    JudgmentState,
    OperationTable,
    refutation_defect,
)
from quivers.qiec.foreign import DeductionWitness
from quivers.qiec.invariants import InternalInvariantError
from quivers.qiec.kinds import TextSort, UserIndexSort
from quivers.qiec.module import QiecModule, reached_handlers
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.rules import Item, RulePresentation, text_ground
from quivers.stochastic.indexed import IndexedChart

HEADER = """import std.semiring

object Domain : FinSet 1
"""

QUERY = """
define ask(given : D.Item, goal : D.Item, rounds : Int) : D.WitnessResult !{} =
    D.Certificate.search(D.weighted_cons(given, true, D.weighted_nil), goal, 60, 1000000, rounds, D.SearchOrder.Earliest)
"""


class Case(dx.Model):
    """A deduction with a goal beyond a budget and a goal beyond every budget.

    Parameters
    ----------
    source : str
        The declarations, whose deduction is ``D``.
    given : str
        The fact of the query.
    derived : str
        A goal that needs ``uses`` uses of the bounded rule.
    uses : int
        That number.
    absent : str or None
        A goal with no derivation that the model refutes; None where only
        derivable goals are asked.
    """

    source: str
    given: str
    derived: str
    uses: int
    absent: str | None = None


UNIT = """
theory Pointed
    sorts M
    operations
        unit : M
        op : M, M -> M
    equations
        left_unit : op(unit, x) = x

deduction signature S
{rules}
view structures : Pointed -> S
    M => Item
    unit => e
    op(x, y) => fork(x, y)

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends S, structures
"""
"""A deduction modulo a unit law, without its atoms, constructors and rules."""

CASES = {
    # `3` is reached after three steps, and only then does the guard hold.
    "guard": Case(
        source="""
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms done, never
    constructor at : Int -> Item
    rule grow : at(N) |- at(N + 1) #[uses = rounds]
    rule stop : at(N) |- done when N == 3
""",
        given="D.at(0)",
        derived="D.done",
        uses=3,
        absent="D.never",
    ),
    # The function returns strings that no input and no rule writes.
    "computed string": Case(
        source="""
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms done
    constructor label : String -> Item
    constructor other : String -> Item
    rule extend : label(S) |- label(after(S)) #[uses = rounds]

define after(s : String) : String !{} =
    if s == "a" then
        return "b"
    else
        return "c"
""",
        given='D.label("a")',
        derived='D.label("c")',
        uses=2,
        absent='D.other("a")',
    ),
    # `box(a)` is `box(fork(e, a))`, so `strip` applies to it: the law acts
    # below a constructor.
    "unit law": Case(
        source=UNIT.replace(
            "{rules}",
            """    atoms e, a, b
    constructor fork : Item, Item -> Item
    constructor box : Item -> Item
    constructor has : Item -> Item
    rule pad : has(X) |- has(fork(a, X)) #[uses = rounds]
    rule strip : has(box(fork(X, Y))) |- has(Y)
""",
        ),
        given="D.has(D.box(D.a))",
        derived="D.has(D.fork(D.a, D.a))",
        uses=1,
        absent="D.has(D.b)",
    ),
    # The fact `a` is `fork(e, a)`, which the premise matches.
    "unit law at the root, inserted": Case(
        source=UNIT.replace(
            "{rules}",
            """    atoms e, a
    constructor fork : Item, Item -> Item
    constructor got : Item -> Item
    rule split : fork(X, Y) |- got(Y) #[uses = rounds]
""",
        ),
        given="D.a",
        derived="D.got(D.a)",
        uses=1,
    ),
    # The conclusion `fork(e, box(a))` is `box(a)`, which `open` matches.
    "unit law at the root, removed": Case(
        source=UNIT.replace(
            "{rules}",
            """    atoms e, a
    constructor fork : Item, Item -> Item
    constructor box : Item -> Item
    constructor two : Item, Item -> Item
    constructor got : Item -> Item
    rule join : two(X, Y) |- fork(X, Y)
    rule open : box(X) |- got(X) #[uses = rounds]
""",
        ),
        given="D.two(D.e, D.box(D.a))",
        derived="D.got(D.a)",
        uses=1,
    ),
    # A bare variable is an item of any head.
    "any item": Case(
        source="""
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms a, b
    constructor seen : Item -> Item
    rule any : X |- seen(X) #[uses = rounds]
""",
        given="D.b",
        derived="D.seen(D.b)",
        uses=1,
        absent="D.a",
    ),
    # The two substitutions give different terms, and each is any term.
    "two bodies": Case(
        source="""
syntax Logic
    sorts
        Term : object
        Formula : object
        Name : data
    constructors
        Con : Name -> Term
        Pred : Name, Term -> Formula
        All : (x : Term).Formula -> Formula

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor has : Logic.Formula -> Item
    constructor seen : Logic.Formula -> Item
    constructor term : Logic.Term -> Item
    constructor both : Logic.Formula, Logic.Formula -> Item
    rule start : has(F) |- seen(All(x. Pred("Q", x)))
    rule names : has(F) |- term(Con("c"))
    rule meet : has(All(x. M[x])), seen(All(x. N[x])), term(T) |- both(M[T], N[T]) #[uses = rounds]
""",
        given='D.has(All(Pred("P", Logic.Term.var(0))))',
        derived='D.both(Pred("P", Con("c")), Pred("Q", Con("c")))',
        uses=1,
    ),
    # `Pred("P", Con("c"))` is the body with `c` for the bound variable.
    "substitution": Case(
        source="""
syntax Logic
    sorts
        Term : object
        Formula : object
        Name : data
    constructors
        Con : Name -> Term
        Pred : Name, Term -> Formula
        All : (x : Term).Formula -> Formula

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    constructor has : Logic.Formula -> Item
    constructor term : Logic.Term -> Item
    rule names : has(F) |- term(Con("c"))
    rule instance : has(All(x. M[x])), term(T) |- has(M[T]) #[uses = rounds]
""",
        given='D.has(All(Pred("P", Logic.Term.var(0))))',
        derived='D.has(Pred("P", Con("c")))',
        uses=1,
        absent='D.term(Con("d"))',
    ),
    # Copying keeps the leaves of the two sides equal.
    "copy": Case(
        source="""
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms a, b, c
    constructor pair : Item, Item -> Item
    constructor has : Item -> Item
    rule copy : has(X) |- has(pair(X, X)) #[uses = rounds]
    rule swap : has(pair(X, Y)) |- has(pair(Y, X))
    rule first : has(pair(X, Y)) |- has(X)
""",
        given="D.has(D.pair(D.a, D.b))",
        derived="D.has(D.pair(D.b, D.b))",
        uses=1,
        absent="D.a",
    ),
}


def _load(case: Case) -> QiecModule:
    """The checked module of a case with its query.

    Parameters
    ----------
    case : Case
        The case.

    Returns
    -------
    QiecModule
        The module.
    """
    goals = {"derived": case.derived, "absent": case.absent or case.derived}
    module = loads(
        HEADER
        + case.source
        + QUERY
        + "".join(
            f"\ndefine {name}(rounds : Int) : D.WitnessResult !{{}} =\n"
            f"    ask({case.given}, {goal}, rounds)\n"
            for name, goal in goals.items()
        )
        + f"\ndefine given() : D.Item !{{}} =\n    return {case.given}\n"
    ).qiec
    assert isinstance(module, QiecModule)
    return module


class Modules(dict[str, QiecModule]):
    """Each case's module, loaded when it is first read."""

    def __missing__(self, name: str) -> QiecModule:
        """Load a case.

        Parameters
        ----------
        name : str
            The case.

        Returns
        -------
        QiecModule
            Its module.
        """
        self[name] = module = _load(CASES[name])
        return module


@pytest.fixture(scope="module")
def modules() -> Modules:
    """Every case's module, by name."""
    return Modules()


def _verdict(module: QiecModule, name: str, rounds: int) -> str:
    """The verdict of one query.

    Parameters
    ----------
    module : QiecModule
        The module.
    name : str
        The computation that asks it.
    rounds : int
        The budget.

    Returns
    -------
    str
        The verdict's constructor.
    """
    root = next(item for item in module.computations if item.name == name)
    handlers = foreign_handler_configuration(
        module, reached=reached_handlers(module, root.id)
    )
    runtime = RuntimeConfiguration(
        selections=(RuntimeSelection(provider="core", options={"handlers": handlers}),)
    )
    value = run_named(module, name, (rounds,), runtime=runtime, record_trace=False)
    assert isinstance(value.value, RuntimeConstructor)
    label = next(
        item.name for item in module.constructors if item.id == value.value.constructor
    )
    return label.rsplit(".", 1)[1]


@pytest.mark.parametrize("name", CASES)
def test_a_goal_within_reach_of_a_larger_budget_is_not_refuted(
    modules: Modules, name: str
) -> None:
    """Mutants caught: a guard or a number read over states, the image of a
    view or the leaves of a substitution taken as known, a law not imposed."""
    case = CASES[name]
    for rounds in range(case.uses):
        assert _verdict(modules[name], "derived", rounds) == "Incomplete"
    assert _verdict(modules[name], "derived", case.uses) == "Proved"


@pytest.mark.parametrize(
    "name", [name for name, case in CASES.items() if case.absent is not None]
)
def test_a_goal_no_budget_reaches_is_refuted_at_each(
    modules: Modules, name: str
) -> None:
    """The closure is infinite, so at the larger budgets the search for a
    derivation stops at its limit on items, and the model still decides."""
    for rounds in (0, 1, 40):
        assert _verdict(modules[name], "absent", rounds) == "Refuted"


# ---------------------------------------------------------------------------
# certificates over ground items


PAIRS = CASES["copy"]


def _presentation(module: QiecModule) -> tuple[RulePresentation, DeductionWitness]:
    """The rules of a module's one deduction, with its search.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    tuple of RulePresentation and DeductionWitness
        The rules, and the search that carries their budgets.
    """
    adapter = next(
        handler.foreign
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionWitness)
        and handler.foreign.mode == "witness"
    )
    assert isinstance(adapter.presentation, RulePresentation)
    return adapter.presentation, adapter


def _item(presentation: RulePresentation, term: Ground) -> Item:
    """The item of a term in a deduction whose items are terms.

    Parameters
    ----------
    presentation : RulePresentation
        The rules.
    term : Ground
        The term.

    Returns
    -------
    Item
        The item.
    """
    (form,) = presentation.judgments
    return Item(family=form.id, arguments=(term,))


def _closure(
    presentation: RulePresentation,
    adapter: DeductionWitness,
    given: Sequence[Item],
    budget: int,
    limit: int,
) -> list[Item]:
    """Items the rules derive within a budget, by the concrete search.

    Parameters
    ----------
    presentation : RulePresentation
        The rules.
    adapter : DeductionWitness
        The search, for the rules that spend the budget.
    given : Sequence of Item
        The inputs.
    budget : int
        The budget.
    limit : int
        The most items to derive.

    Returns
    -------
    list of Item
        The items, in the order found.
    """
    closure = GradedClosure(
        IndexedChart(presentation),
        {rule: (1,) for rule, _ in adapter.budgets},
        (budget,),
        lambda item: True,
        lambda: None,
        order="earliest",
    )
    found = []
    for item, _, _ in closure.discoveries((item, None) for item in given):
        found.append(item)
        if len(found) == limit:
            break
    return found


GIVEN: dict[str, Ground] = {
    "guard": ("at", 0),
    "computed string": ("label", text_ground("a")),
    "unit law": ("has", ("box", "a")),
    "copy": ("has", ("pair", "a", "b")),
}


def _no_charge() -> None:
    """Charge nothing."""


@pytest.mark.parametrize("name", GIVEN)
def test_no_derivable_item_is_refuted(modules: Modules, name: str) -> None:
    """Forty items of the concrete closure at a larger budget, each a goal."""
    presentation, adapter = _presentation(modules[name])
    given = (_item(presentation, GIVEN[name]),)
    derived = _closure(presentation, adapter, given, 5, 40)
    assert len(derived) >= 3
    for goal in derived:
        assert find_refutation(presentation, given, goal, _no_charge) is None, goal


def _state(model: FiniteModel, value: Ground, sort: UserIndexSort) -> int:
    """A ground term's state, computed from the tables.

    Parameters
    ----------
    model : FiniteModel
        The model.
    value : Ground
        The term.
    sort : UserIndexSort
        Its sort.

    Returns
    -------
    int
        The state.
    """
    name, arguments = ground_application(value)
    classes = dict(model.carriers)[sort.name]
    position = 0
    for argument, field in zip(
        arguments, sort.argument_sorts(name, len(arguments)), strict=True
    ):
        if isinstance(field, UserIndexSort):
            radix, digit = max(classes) + 1, classes[_state(model, argument, field)]
        elif isinstance(field, TextSort):
            assert isinstance(argument, tuple)
            named = argument[1] in model.strings
            digit = (
                model.strings.index(str(argument[1])) if named else len(model.strings)
            )
            radix = len(model.strings) + 1
        else:
            radix, digit = 1, 0
        position = position * radix + digit
    (table,) = (item for item in model.operations if item.constructor == name)
    return table.results[position]


@pytest.fixture(scope="module")
def pairs(
    modules: Modules,
) -> tuple[RulePresentation, tuple[Item, ...], Item, FiniteRefutation]:
    """The rules, inputs, an absent goal and its certificate of ``copy``."""
    presentation, _ = _presentation(modules["copy"])
    given = (_item(presentation, ("has", ("pair", "a", "b"))),)
    goal = _item(presentation, ("has", ("pair", "c", ("pair", "a", "b"))))
    refutation = find_refutation(presentation, given, goal, _no_charge)
    assert refutation is not None
    return presentation, given, goal, refutation


def test_the_closed_set_holds_the_state_of_each_derivable_item(modules, pairs) -> None:
    """The states are read from the tables by this test alone."""
    presentation, given, _, refutation = pairs
    _, adapter = _presentation(modules["copy"])
    held = {(state.form.constructor, state.arguments) for state in refutation.closed}
    (sort,) = presentation.index_sorts
    for item in _closure(presentation, adapter, given, 3, 200):
        name, arguments = ground_application(item.arguments[0])
        states = tuple(_state(refutation.model, part, sort) for part in arguments)
        assert (name, states) in held


def test_a_certificate_is_accepted_for_its_query_alone(pairs) -> None:
    """The goal and the inputs are read from the query, not the certificate."""
    presentation, given, goal, refutation = pairs
    assert refutation_defect(presentation, given, goal, refutation, _no_charge) is None
    other = _item(presentation, ("has", ("pair", "a", "a")))
    assert "another goal" in str(
        refutation_defect(presentation, given, other, refutation, _no_charge)
    )
    wider = (*given, _item(presentation, ("has", "c")))
    assert "lacks the state of an input" in str(
        refutation_defect(presentation, wider, goal, refutation, _no_charge)
    )


def test_a_certificate_lacks_none_of_its_judgment_states(pairs) -> None:
    """The set is the least one, so each state is an input's or some rule's
    conclusion from the others."""
    presentation, given, goal, refutation = pairs
    assert len(refutation.closed) >= 2
    for index in range(len(refutation.closed)):
        closed = (*refutation.closed[:index], *refutation.closed[index + 1 :])
        defect = refutation_defect(
            presentation, given, goal, refutation.with_(closed=closed), _no_charge
        )
        assert defect is not None
        assert "lacks the state" in defect or "not closed under the rule" in defect


def test_a_certificate_that_holds_its_goal_refutes_nothing(pairs) -> None:
    presentation, given, goal, refutation = pairs
    closed = (*refutation.closed, refutation.goal)
    assert "holds the goal's state" in str(
        refutation_defect(
            presentation, given, goal, refutation.with_(closed=closed), _no_charge
        )
    )


@pytest.mark.parametrize(
    ("name", "others", "term"),
    [
        ("copy", ("swap", "first"), ("pair", ("pair", "a", "b"), ("pair", "a", "b"))),
        ("swap", ("first",), ("pair", "b", "a")),
        ("first", ("copy", "swap"), "a"),
    ],
)
def test_a_certificate_found_without_a_rule_is_rejected(
    modules: Modules, name: str, others: tuple[str, ...], term: Ground
) -> None:
    """Each rule derives a goal that the others do not."""
    presentation, _ = _presentation(modules["copy"])
    given = (_item(presentation, ("has", ("pair", "a", "b"))),)
    goal = _item(presentation, ("has", term))
    by_name = {rule.name: rule for rule in presentation.rules}
    fewer = presentation.with_(rules=tuple(by_name[other] for other in others))
    whole = fewer.with_(rules=(*fewer.rules, by_name[name]))
    refutation = find_refutation(fewer, given, goal, _no_charge)
    assert refutation is not None
    assert (
        refutation_defect(whole, given, goal, refutation, _no_charge)
        == f"the set is not closed under the rule {name!r}"
    )


def test_a_model_that_is_no_model_is_rejected(pairs) -> None:
    """A partial table, a state outside the sort, and a missing constructor."""
    presentation, given, goal, refutation = pairs
    model = refutation.model
    first, *rest = model.operations
    size = len(dict(model.carriers)[first.sort])
    for operations, message in (
        ((first.with_(results=first.results[:-1]), *rest), "is not total"),
        ((first.with_(results=(size, *first.results[1:])), *rest), "leaves its sort"),
        (tuple(rest), "no one table for each constructor"),
    ):
        changed = refutation.with_(model=model.with_(operations=operations))
        assert message in str(
            refutation_defect(presentation, given, goal, changed, _no_charge)
        )


def test_a_model_that_breaks_a_law_is_rejected(modules: Modules) -> None:
    """The model found without the laws does not satisfy them."""
    presentation, _ = _presentation(modules["unit law"])
    given = (_item(presentation, ("has", ("box", "a"))),)
    goal = _item(presentation, ("has", ("box", ("fork", "e", "a"))))
    free = presentation.with_(laws=type(presentation.laws)())
    refutation = find_refutation(free, given, goal, _no_charge)
    assert refutation is not None
    assert "does not satisfy the law" in str(
        refutation_defect(presentation, given, goal, refutation, _no_charge)
    )
    assert find_refutation(presentation, given, goal, _no_charge) is None


def test_the_states_that_a_law_merges_have_merged_images(modules: Modules) -> None:
    """In the model below `fork(e, e)` is the state 0, `e` is 1, `a` is 2 and
    every other term is 3, except that `fork(e, x)` is `x` for the other `x`.
    The law merges 0 with 1. The terms `fork(0, a)`, which is 3, and
    `fork(1, a)`, which is 2, are then equal as well, so 2 and 3 merge.
    Without that, the merged model has `fork(e, a)` at 3 and `a` at 2, and the
    check finds the law broken."""
    presentation, _ = _presentation(modules["unit law"])
    (sort,) = presentation.index_sorts
    leaves = {"e": 1, "a": 2}

    def result(name: str, arguments: tuple[int, ...]) -> int:
        """The state of an application in the model.

        Parameters
        ----------
        name : str
            The constructor.
        arguments : tuple of int
            The states of its arguments.

        Returns
        -------
        int
            The state.
        """
        if name == "fork" and arguments[0] == 1:
            return 0 if arguments[1] == 1 else arguments[1]
        return leaves.get(name, 3)

    free = FiniteModel(
        carriers=((sort.name, (0, 1, 2, 3)),),
        strings=(),
        operations=tuple(
            OperationTable(
                sort=sort.name,
                constructor=name,
                results=tuple(
                    result(name, arguments)
                    for arguments in itertools.product(range(4), repeat=arity)
                ),
            )
            for name, arity in zip(sort.constructors, sort.arities, strict=True)
        ),
    )
    goal = _item(presentation, "a")
    elsewhere = JudgmentState(form=JudgmentForm(name="none"))
    for model, defect in (
        (free, "the model does not satisfy the law 'Pointed.left_unit'"),
        (
            _quotient(presentation, free, _no_charge),
            "the certificate states another goal",
        ),
    ):
        refutation = FiniteRefutation(model=model, closed=(), goal=elsewhere)
        assert (
            refutation_defect(presentation, (), goal, refutation, _no_charge) == defect
        )


def test_a_certificate_the_check_rejects_stops_the_query(
    modules: Modules, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search that returns a certificate without its judgment states gives
    an internal error that names the goal, and no verdict."""

    def corrupted(
        presentation: RulePresentation,
        inputs: Sequence[Item],
        goal: Item,
        spend: Callable[[], None],
    ) -> FiniteRefutation:
        """The search's certificate with an empty set.

        Parameters
        ----------
        presentation : RulePresentation
            The rules.
        inputs : Sequence of Item
            The inputs.
        goal : Item
            The goal.
        spend : Callable[[], None]
            Charge one unit of work.

        Returns
        -------
        FiniteRefutation
            The corrupted certificate.
        """
        found = find_refutation(presentation, inputs, goal, spend)
        assert found is not None
        return found.with_(closed=())

    monkeypatch.setattr(_deduction_witness, "find_refutation", corrupted)
    with pytest.raises(InternalInvariantError) as raised:
        _verdict(modules["copy"], "absent", 0)
    message = str(raised.value)
    assert "a refutation of 'a'" in message
    assert "its checker rejects: the set lacks the state of an input" in message


UNBOUNDED = """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms a, b
    constructor pair : Item, Item -> Item
    constructor has : Item -> Item
    rule grow : has(X) |- has(pair(a, X))
"""


@pytest.mark.parametrize("limit", [1, 30])
@pytest.mark.parametrize(
    ("goal", "reached"), [("D.has(D.b)", False), ("D.has(D.pair(D.a, D.a))", True)]
)
def test_a_search_without_a_budget_is_refuted_at_its_item_limit(
    goal: str, reached: bool, limit: int
) -> None:
    """The closure is infinite. The model refutes `has(b)` at each limit, and
    a goal two items away is incomplete at a limit of one, not refuted."""
    program = (
        HEADER
        + UNBOUNDED
        + f"""
define ask() : Int !{{}} =
    let facts = D.weighted_cons(D.has(D.a), true, D.weighted_nil)
    let result <- D.Certificate.search(facts, {goal}, {limit}, 100000, D.SearchOrder.Earliest)
    case result
        D.WitnessResult.Proved(_) =>
            return 1
        D.WitnessResult.Refuted =>
            return 2
        D.WitnessResult.Incomplete(_) =>
            return 3
        _ =>
            return 0
"""
    )
    expected = 2 if not reached else 3 if limit == 1 else 1
    assert loads(program).run("ask").value == expected
