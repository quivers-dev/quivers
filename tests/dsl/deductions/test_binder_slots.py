"""Deduction items whose slots hold terms of a syntax with binders.

A slot of a syntax sort holds a term up to renaming of its bound variables:
a constructor's binding argument is written as a scope ``x. body``, a
pattern variable written ``A[t]`` holds the body of a scope instantiated at
``t``, and a bare variable under a scope holds a term that does not mention
the scope's variables. These tests run first-order rules (instantiation of
a universal, exchange of two quantifiers, vacuous quantification, an
existential proved from a witness) through certificate search, the
elaborated chart and the agenda engine, which must agree; check that the
substitution the kernel computes on index terms agrees with the one engines
compute on ground values; and pin the refusals of patterns that are no
pattern, by their diagnostics.
"""

import hypothesis.strategies as st
import pytest
import torch
from hypothesis import assume, given, settings

from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import _ground_binding
from quivers.qiec.kinds import NAT, UserIndexSort
from quivers.qiec.rules import Ground, evaluate_index, match_index, text_ground
from quivers.qiec.types import (
    IndexConstructor,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    instantiate_indices,
)
from quivers.stochastic.agenda import DeductionSystem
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
        Imp : Formula, Formula -> Formula
        All : (x : Term).Formula -> Formula
        Ex : (x : Term).Formula -> Formula
"""

QUERIES = """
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

define closed_under(facts : G.WeightedItems, wanted : G.Item) : Bool !{} =
    let rows <- G.closure(facts)
    holds(rows, wanted)

define proved(facts : G.WeightedItems, wanted : G.Item) : Bool !{} =
    let result <- G.Certificate.search(facts, wanted, 50, 10000, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false
"""

QUANTIFIERS = (
    "import std.semiring\n\n"
    + LOGIC
    + """
object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms done
    constructor hyp : Logic.Formula -> Item
    constructor term : Logic.Term -> Item
    constructor wk : Logic.Formula -> Item
    rule swap : hyp(All(x. All(y. A[y, x]))) |- hyp(All(y. All(x. A[y, x])))
    rule vacuous : hyp(All(x. B)) |- hyp(B)
    rule weaken : hyp(B), term(T) |- wk(All(x. Imp(B, B)))
    rule all_elim : hyp(All(x. A[x])), term(T) |- hyp(A[T])
"""
    + QUERIES
    + """
define given(law : Logic.Formula) : G.WeightedItems !{} =
    return G.weighted_cons(G.hyp(law), true, G.weighted_cons(G.term(Fun("c")), true, G.weighted_nil))

define derived(law : Logic.Formula, goal : Logic.Formula) : Bool !{} =
    let facts <- given(law)
    closed_under(facts, G.hyp(goal))

define searched(law : Logic.Formula, goal : Logic.Formula) : Bool !{} =
    let facts <- given(law)
    proved(facts, G.hyp(goal))

define weakened(law : Logic.Formula, goal : Logic.Formula) : Bool !{} =
    let facts <- given(law)
    closed_under(facts, G.wk(goal))

# All x. All y. P(y, x): in the body, variable 0 is y and variable 1 is x.
define law() : Logic.Formula !{} =
    return All(All(Pred("p", Logic.Term.var(0), Logic.Term.var(1))))

define swapped() : Logic.Formula !{} =
    return All(All(Pred("p", Logic.Term.var(1), Logic.Term.var(0))))

define first() : Logic.Formula !{} =
    return All(Pred("p", Logic.Term.var(0), Fun("c")))

define second() : Logic.Formula !{} =
    return All(Pred("p", Fun("c"), Logic.Term.var(0)))

define closed() : Logic.Formula !{} =
    return All(Pred("q", Fun("c"), Fun("c")))

define open_() : Logic.Formula !{} =
    return All(Pred("q", Logic.Term.var(0), Fun("c")))

define open_atom() : Logic.Formula !{} =
    return Pred("q", Logic.Term.var(0), Fun("c"))

# Weakening P(x0) under one more binder renumbers its free variable.
define weak_open() : Logic.Formula !{} =
    return All(Imp(Pred("q", Logic.Term.var(1), Fun("c")), Pred("q", Logic.Term.var(1), Fun("c"))))

define weak_captured() : Logic.Formula !{} =
    return All(Imp(Pred("q", Logic.Term.var(0), Fun("c")), Pred("q", Logic.Term.var(0), Fun("c"))))

test "exchanging two universals renames their variables" =
    expect searched(law(), swapped())
    expect derived(law(), swapped())

test "a vacuous universal drops only when its variable does not occur" =
    expect searched(closed(), Pred("q", Fun("c"), Fun("c")))
    expect derived(closed(), Pred("q", Fun("c"), Fun("c")))
    expect not derived(open_(), open_atom())
    expect not searched(open_(), open_atom())

test "instantiation substitutes under the remaining binder" =
    expect derived(law(), first())
    expect searched(law(), first())
    expect derived(law(), second())
    expect searched(law(), second())
    expect derived(law(), Pred("p", Fun("c"), Fun("c")))

test "a term moved under a binder keeps its free variables free" =
    expect weakened(open_atom(), weak_open())
    expect not weakened(open_atom(), weak_captured())
"""
)

WITNESS = (
    "import std.semiring\n\n"
    + LOGIC
    + """
object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms done
    constructor need : Logic.Formula -> Item
    constructor got : Logic.Formula -> Item
    constructor hyp : Logic.Formula -> Item
    constructor term : Logic.Term -> Item
    rule ex_goal : need(Ex(x. A[x])), term(T) |- need(A[T])
    rule ex_done : need(Ex(x. A[x])), term(T), got(A[T]) |- got(Ex(x. A[x]))
    rule atom : need(P), hyp(P) |- got(P)
"""
    + QUERIES
    + """
define goal() : Logic.Formula !{} =
    return Ex(Pred("p", Logic.Term.var(0), Logic.Term.var(0)))

define facts(h : Logic.Formula) : G.WeightedItems !{} =
    let g <- goal()
    return G.weighted_cons(G.need(g), true, G.weighted_cons(G.term(Fun("c")), true, G.weighted_cons(G.term(Fun("d")), true, G.weighted_cons(G.hyp(h), true, G.weighted_nil))))

define derived(h : Logic.Formula) : Bool !{} =
    let g <- goal()
    let start <- facts(h)
    closed_under(start, G.got(g))

define searched(h : Logic.Formula) : Bool !{} =
    let g <- goal()
    let start <- facts(h)
    proved(start, G.got(g))

test "a witness proves the existential it instantiates" =
    expect derived(Pred("p", Fun("d"), Fun("d")))
    expect searched(Pred("p", Fun("d"), Fun("d")))
    expect not derived(Pred("p", Fun("c"), Fun("d")))
    expect not searched(Pred("p", Fun("c"), Fun("d")))
"""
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


def test_first_order_rules_search_and_close_alike():
    """Mutation caught: an instantiation that does not renumber the
    variables under its occurrence, a strengthening that drops an occurring
    variable, or a weakening that captures a free one."""
    assert _outcomes(QUANTIFIERS) == dict.fromkeys(
        (
            "exchanging two universals renames their variables",
            "a vacuous universal drops only when its variable does not occur",
            "instantiation substitutes under the remaining binder",
            "a term moved under a binder keeps its free variables free",
        ),
        "passed",
    )


def test_a_premise_instantiation_waits_for_its_variables():
    """``got(A[T])`` is checked once ``A`` and ``T`` are bound by the
    premises before it, whichever premise a join starts from."""
    assert _outcomes(WITNESS) == {
        "a witness proves the existential it instantiates": "passed"
    }


ALL, IMP, PRED, FUN, EX = (
    "Logic.Formula::All",
    "Logic.Formula::Imp",
    "Logic.Formula::Pred",
    "Logic.Term::Fun",
    "Logic.Formula::Ex",
)
VAR = "Logic.Term::Logic.Term.var"


def _fun(name: str) -> tuple[str, Ground]:
    return (FUN, text_ground(name))


def _var(index: int) -> tuple[str, int]:
    return (VAR, index)


def _pred(name: str, left: Ground, right: Ground) -> Ground:
    return (PRED, text_ground(name), left, right)


def _agenda(source: str, axioms: list[tuple[str, Ground]]) -> set[tuple[str, Ground]]:
    """The items an agenda chart derives from axioms of weight one.

    Parameters
    ----------
    source : str
        The module.
    axioms : list of tuple of str and Ground
        The axioms.

    Returns
    -------
    set of tuple of str and Ground
        The derived items.
    """
    system = loads(source).deductions["G"]
    assert isinstance(system, DeductionSystem)
    result = system.run([], extra_axioms=[(a, torch.tensor(1.0)) for a in axioms])
    return {item for item, weight in result.chart.items() if float(weight) > 0}


def test_the_agenda_engine_agrees_with_the_elaborated_chart():
    """The agenda engine solves a higher-order pattern by abstraction and
    checks a premise instantiation after the join, as the elaborated chart
    does, so both derive the same items."""
    law = (ALL, (ALL, _pred("p", _var(0), _var(1))))
    items = _agenda(QUANTIFIERS, [("hyp", law), ("term", _fun("c"))])
    assert ("hyp", (ALL, (ALL, _pred("p", _var(1), _var(0))))) in items
    assert ("hyp", (ALL, _pred("p", _var(0), _fun("c")))) in items
    assert ("hyp", (ALL, _pred("p", _fun("c"), _var(0)))) in items
    assert ("hyp", _pred("p", _fun("c"), _fun("c"))) in items
    atom = _pred("q", _var(0), _fun("c"))
    items = _agenda(QUANTIFIERS, [("hyp", atom), ("term", _fun("c"))])
    shifted = _pred("q", _var(1), _fun("c"))
    assert ("wk", (ALL, (IMP, shifted, shifted))) in items
    assert ("wk", (ALL, (IMP, atom, atom))) not in items
    items = _agenda(QUANTIFIERS, [("hyp", (ALL, atom)), ("term", _fun("c"))])
    assert ("hyp", atom) not in items
    goal = (EX, _pred("p", _var(0), _var(0)))
    base = [("need", goal), ("term", _fun("c")), ("term", _fun("d"))]
    items = _agenda(WITNESS, [*base, ("hyp", _pred("p", _fun("d"), _fun("d")))])
    assert ("got", goal) in items
    items = _agenda(WITNESS, [*base, ("hyp", _pred("p", _fun("c"), _fun("d")))])
    assert ("got", goal) not in items


def test_bound_names_do_not_matter():
    """Two rules that differ only in the names their scopes bind present
    the same rule."""
    renamed = QUANTIFIERS.replace(
        "rule swap : hyp(All(x. All(y. A[y, x]))) |- hyp(All(y. All(x. A[y, x])))",
        "rule swap : hyp(All(u. All(v. A[v, u]))) |- hyp(All(s. All(t. A[s, t])))",
    )
    assert renamed != QUANTIFIERS
    assert _outcomes(renamed) == _outcomes(QUANTIFIERS)
    one, other = (loads(source).deductions["G"] for source in (QUANTIFIERS, renamed))
    assert isinstance(one, DeductionSystem) and isinstance(other, DeductionSystem)
    assert one.presentation is not None and other.presentation is not None
    assert [rule.premises for rule in one.presentation.rules] == [
        rule.premises for rule in other.presentation.rules
    ]
    assert [rule.conclusion for rule in one.presentation.rules] == [
        rule.conclusion for rule in other.presentation.rules
    ]


REFUSALS = (
    LOGIC
    + """
family Pair : Type deriving (Eq, Show)
    constructor pair : Int, Int -> Pair

object Domain : FinSet 1

deduction G : Domain -> Domain [start=done]
    atoms done
    constructor hyp : Logic.Formula -> Item
    constructor term : Logic.Term -> Item
    constructor box : Pair -> Item
    constructor named : String -> Item
"""
)


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        (
            "rule r : box(P[x]) |- done",
            "P[...] is written where a value of Pair is expected; brackets "
            "instantiate only a term of a syntax, and Pair is a declared family",
        ),
        (
            "rule r : named(N[x]) |- done",
            "N[...] is written where a string is expected; brackets instantiate "
            "only a term of a syntax",
        ),
        (
            "rule r : hyp(done[x]) |- done",
            "done[...] is written at a term of Logic.Formula, a syntax, where "
            "brackets instantiate the body a pattern variable holds, and 'done' "
            "is not a pattern variable",
        ),
        (
            "rule r : hyp(Imp(x. A, B)) |- done",
            "argument 1 of 'Imp' binds no variable, and a scope is written there",
        ),
        (
            "rule r : hyp(All(A)) |- done",
            "argument 1 of 'All' binds 1 variable; write it as a scope with 1 "
            "name, as in 'x0. ...'",
        ),
        (
            "rule r : hyp(All(x. A[x])), hyp(A) |- done",
            "variable 'A' holds the body of a scope with 1 variable, and is used "
            "without values; write A[...] with 1",
        ),
        (
            "rule r : hyp(All(x. A[x])), term(x) |- done",
            "'x' is bound by a scope and also used as a pattern variable outside it",
        ),
    ],
)
def test_a_bracket_or_scope_at_the_wrong_sort_is_refused(rule: str, message: str):
    """Brackets instantiate only at a term of a syntax, and a scope stands
    only where a constructor binds; either elsewhere is named with the sort
    it meets."""
    with pytest.raises(CompileError) as raised:
        loads(REFUSALS + f"    {rule}\n")
    assert message in str(raised.value)


def test_a_premise_instantiation_nothing_fixes_is_refused():
    """``A[T]`` with neither variable bound before it has many solutions,
    or none, so a premise cannot match it."""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(REFUSALS + "    rule r : hyp(A[T]), term(T) |- done\n")
    assert (
        "premise 0 of 'r' instantiates A[T] at T, which is not written as a "
        "variable term, so the matched term is an instance of many bodies or of "
        "none; in a premise an instantiation of a variable at distinct variables "
        "abstracts them, binding the variable to the matched term with no free "
        "occurrence of them, and any other instantiation is computed from "
        "variables bound before it"
    ) in str(raised.value)


# -- substitution on index terms and on ground values -------------------------

SORT = UserIndexSort(
    name="Term",
    constructors=("All", "Imp", "Pred", "c", "var"),
    arities=(1, 2, 2, 0, 1),
    nat_fields=((4, 0),),
    variable_sorts=("Term",),
    variable_constructors=((4, 0),),
    binding_fields=((0, 0, 0, 1),),
)


@st.composite
def _grounds(draw: st.DrawFn, depth: int = 0, size: int = 4) -> Ground:
    """A ground term whose free variables lie below ``depth + 2``.

    Parameters
    ----------
    draw : st.DrawFn
        The draw.
    depth : int
        The binders around the term.
    size : int
        The remaining nesting.

    Returns
    -------
    Ground
        The term.
    """
    choices = ["c", "var"] + (["All", "Imp", "Pred"] if size else [])
    head = draw(st.sampled_from(choices))
    if head == "c":
        return "c"
    if head == "var":
        return ("var", draw(st.integers(0, depth + 1)))
    if head == "All":
        return ("All", draw(_grounds(depth + 1, size - 1)))
    return (
        head,
        draw(_grounds(depth, size - 1)),
        draw(_grounds(depth, size - 1)),
    )


def _index(term: Ground) -> IndexTerm:
    """The closed index term of a ground term.

    Parameters
    ----------
    term : Ground
        The term.

    Returns
    -------
    IndexTerm
        The same term as the kernel writes it.
    """
    if isinstance(term, str):
        return IndexLiteral(value=term, sort=SORT)
    assert isinstance(term, tuple) and isinstance(term[0], str)
    if term[0] == "var":
        assert isinstance(term[1], int)
        return IndexConstructor(
            name="var", arguments=(IndexLiteral(value=term[1], sort=NAT),), sort=SORT
        )
    return IndexConstructor(
        name=term[0], arguments=tuple(_index(part) for part in term[1:]), sort=SORT
    )


@settings(max_examples=300, deadline=None)
@given(
    body=_grounds(),
    values=st.lists(_grounds(), min_size=0, max_size=2),
    depth=st.integers(0, 2),
)
def test_index_and_ground_substitution_agree(
    body: Ground, values: list[Ground], depth: int
):
    """The checker's closed instantiation, the evaluation of an
    instantiation of a variable, and the engines' ground instantiation
    give one term."""
    parameters = ("var",) * len(values)
    ground = _ground_binding.instantiate(
        body, tuple(values), parameters, (depth,), SORT
    )
    closed = instantiate_indices(
        _index(body), tuple(map(_index, values)), parameters, (depth,), SORT
    )
    assert evaluate_index(closed, {}) == ground
    variable = instantiate_indices(
        IndexVariable(name="A", sort=SORT),
        tuple(map(_index, values)),
        parameters,
        (depth,),
        SORT,
    )
    assert evaluate_index(variable, {"A": body}) == ground


@settings(max_examples=300, deadline=None)
@given(body=_grounds(), data=st.data())
def test_matching_a_pattern_recovers_its_body(body: Ground, data: st.DataObject):
    """Abstraction inverts instantiation at distinct bound variables, and
    matching binds exactly the body: the uniqueness of a higher-order
    pattern's solution."""
    depth = data.draw(st.integers(1, 3))
    count = data.draw(st.integers(0, depth))
    indices = tuple(data.draw(st.permutations(range(depth)))[:count])
    values = tuple(("var", index) for index in indices)
    labels = ("var",) * count
    instance = _ground_binding.instantiate(body, values, labels, (depth,), SORT)
    assert _ground_binding.abstract(instance, indices, labels, (depth,), SORT) == body
    pattern = instantiate_indices(
        IndexVariable(name="A", sort=SORT),
        tuple(map(_index, values)),
        ("var",) * count,
        (depth,),
        SORT,
    )
    binding: dict[str, Ground] = {}
    assert match_index(pattern, instance, binding, premise=True)
    assert binding == {"A": body}


def _variables_pattern(indices: tuple[int, ...], depth: int) -> IndexTerm:
    """``A[var(i_1), ..., var(i_n)]`` under ``depth`` binders.

    Parameters
    ----------
    indices : tuple of int
        The index of each variable at the occurrence.
    depth : int
        The binders around the occurrence.

    Returns
    -------
    IndexTerm
        The instantiation.
    """
    return instantiate_indices(
        IndexVariable(name="A", sort=SORT),
        tuple(_index(("var", index)) for index in indices),
        ("var",) * len(indices),
        (depth,),
        SORT,
    )


@settings(max_examples=300, deadline=None)
@given(data=st.data())
def test_abstracting_free_variables_finds_the_eigenvariable_body(
    data: st.DataObject,
):
    """At variables free in the item, the body a premise binds is the one
    with no free occurrence of them: every body that has none and
    instantiates to the term is that body, and its instance is the term."""
    depth = data.draw(st.integers(0, 2))
    count = data.draw(st.integers(1, 2))
    free = tuple(data.draw(st.permutations(range(3)))[:count])
    indices = tuple(depth + index for index in free)
    body = data.draw(_grounds(count))
    named = {(0, count + index) for index in free}
    assume(not named & _ground_binding.free_variables(body, SORT))
    values = tuple(("var", index) for index in indices)
    labels = ("var",) * count
    instance = _ground_binding.instantiate(body, values, labels, (depth,), SORT)
    assert _ground_binding.abstract(instance, indices, labels, (depth,), SORT) == body
    binding: dict[str, Ground] = {}
    assert match_index(
        _variables_pattern(indices, depth), instance, binding, premise=True
    )
    assert binding == {"A": body}


def test_a_premise_body_mentioning_the_variable_is_not_its_abstraction():
    """``A[var(0)]`` against ``Imp(var 0, var 0)``: substitution holds for
    the bodies ``Imp(x, x)``, ``Imp(x, var 0)``, ``Imp(var 0, x)`` and
    ``Imp(var 0, var 0)``, but in a premise the body has no free
    occurrence of ``var 0``, so only ``Imp(x, x)`` matches. A conclusion is
    built by substitution, and matching it accepts each of them."""
    instance = ("Imp", ("var", 0), ("var", 0))
    pattern = _variables_pattern((0,), 0)
    eigen = ("Imp", ("var", 0), ("var", 0))
    mentions = ("Imp", ("var", 0), ("var", 1))
    for body in (eigen, mentions):
        assert match_index(pattern, instance, {"A": body}, premise=False)
    assert match_index(pattern, instance, {"A": eigen}, premise=True)
    assert not match_index(pattern, instance, {"A": mentions}, premise=True)
    found: dict[str, Ground] = {}
    assert match_index(pattern, instance, found, premise=True)
    assert found == {"A": eigen}
