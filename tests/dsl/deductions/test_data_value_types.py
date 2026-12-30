"""A data sort that states its value type, and the vocabulary that closes it.

``Index : data [type=Int]`` holds plain integers: a field of the sort is no
reference to a variable, so instantiating a binder around it, shifting it
under one, and both deduction engines leave it as written, where an
``index`` field would be renumbered. A declared vocabulary closes the values
a field takes: a literal outside it is refused where it is written, in a
program and in a rule, and a value outside it is refused where it crosses
into a structural term. A stated type that contradicts the vocabulary's
literals is refused at the sort.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.structural.families import SignatureFamilyError, signature_families
from quivers.structural.signature import (
    Constructor,
    Signature,
    Sort,
    SortVocabEntry,
    make_term,
)
from quivers.testing.runner import check_module, run_test

_QUERIES = """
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

# The reproduction of an integer field shifted by instantiation: one body
# under a proof binder, one under a term binder and a proof binder, and one
# under a term binder, each opened by instantiating its binders.
OPENED = (
    """import std.semiring

object Domain : FinSet 1

syntax S
    sorts
        Term : object
        Proof : object
        Index : data [type=Int]
    constructors
        Hyp : Index -> Proof
        Mark : Proof
        Use : Proof, Term -> Proof
        Pair : Proof, Proof -> Proof
        One : (h : Proof).Proof -> Proof
        Two : (x : Term, h : Proof).Proof -> Proof
        Gen : (x : Term).Proof -> Proof

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms done
    constructor given : S.Proof -> Item
    constructor opened : S.Proof -> Item
    rule one : given(One(h. P[h])) |- opened(P[Mark])
    rule two : given(Two(x h. P[x, h])) |- opened(P[S.Term.var(0), Mark])
    rule gen : given(Gen(x. P[x])) |- opened(P[S.Term.var(0)])
"""
    + _QUERIES
    + """
define opens(p : S.Proof, q : S.Proof) : Bool !{} =
    let facts = G.weighted_cons(G.given(p), true, G.weighted_nil)
    closed_under(facts, G.opened(q))

test "a proof binder leaves an integer field as written" =
    expect opens(One(Pair(Hyp(7), S.Proof.var(0))), Pair(Hyp(7), Mark))

test "a term binder and a proof binder leave an integer field as written" =
    expect opens(Two(Use(Hyp(7), S.Term.var(1))), Use(Hyp(7), S.Term.var(0)))

test "a term binder leaves an integer field as written" =
    expect opens(Gen(Use(Hyp(7), S.Term.var(0))), Use(Hyp(7), S.Term.var(0)))
"""
)

# The generalization rule of natural deduction, whose second premise
# instantiates the body an eigenvariable opens, over a body that holds an
# integer field above every variable in scope.
GENERALIZED = (
    """import std.semiring

object Domain : FinSet 1

syntax S
    sorts
        Term : object
        Formula : object
        Proof : object
        Index : data [type=Int]
    constructors
        Q : Formula
        All : (x : Term).Formula -> Formula
        Hyp : Index -> Proof
        Gen : (x : Term).Proof -> Proof

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms done
    constructor infer : Nat, S.Proof -> Item
    constructor has : Nat, S.Proof, S.Formula -> Item
    rule generalize : infer(N, Gen(x. P[x])), has(N + 1, P[S.Term.var(N)], M[S.Term.var(N)]) |- has(N, Gen(x. P[x]), All(x. M[x]))
"""
    + _QUERIES
    + """
define facts(p : S.Proof, h : S.Proof) : G.WeightedItems !{} =
    return G.weighted_cons(G.infer(0, p), true, G.weighted_cons(G.has(1, h, Q), true, G.weighted_nil))

define agree(p : S.Proof, h : S.Proof) : Bool * Bool !{} =
    let start <- facts(p, h)
    let c <- closed_under(start, G.has(0, p, All(Q)))
    let s <- proved(start, G.has(0, p, All(Q)))
    return (c, s)

test "both engines generalize over a body with an integer field" =
    expect agree(Gen(Hyp(9)), Hyp(9)) == (true, true)

test "neither engine reads the integer field as a variable" =
    expect agree(Gen(Hyp(9)), Hyp(8)) == (false, false)
"""
)


def _outcomes(source: str) -> dict[str, str]:
    """Each test's status and message in a source, by title.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    dict[str, str]
        Each test's status, with its message when it has one.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    outcomes = {}
    for test in expansion.module.tests:
        result = run_test(checked, test)
        outcomes[test.name] = " ".join(filter(None, (result.status, result.message)))
    return outcomes


def test_instantiating_a_binder_leaves_an_integer_field_as_written():
    """Mutation caught: an integer field renumbered as a reference, which
    gives ``Hyp(6)`` or ``Hyp(5)`` for ``Hyp(7)``."""
    assert _outcomes(OPENED) == {
        "a proof binder leaves an integer field as written": "passed",
        "a term binder and a proof binder leave an integer field as written": "passed",
        "a term binder leaves an integer field as written": "passed",
    }


def test_closure_and_search_agree_on_an_eigenvariable_premise():
    """Mutation caught: an engine that reads the integer field as a
    variable, which matches ``Hyp(8)`` against the opened ``Hyp(9)``."""
    assert _outcomes(GENERALIZED) == {
        "both engines generalize over a body with an integer field": "passed",
        "neither engine reads the integer field as a variable": "passed",
    }


_CLOSED = """
syntax S
    sorts
        Proof : object
        Index : data [type=Int, vocab=[0, 1]]
        Name : data [type=String, vocab=["a", "b"]]
    constructors
        Hyp : Index -> Proof
        Named : Name -> Proof
"""


def _line(source: str, text: str) -> int:
    """The one-based line of the first line of a source that holds a text.

    Parameters
    ----------
    source : str
        The source.
    text : str
        The text.

    Returns
    -------
    int
        The line.
    """
    return next(
        number for number, line in enumerate(source.splitlines(), 1) if text in line
    )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("Hyp(7)", "7 is outside the vocabulary of data sort 'Index'"),
        ('Named("z")', "'z' is outside the vocabulary of data sort 'Name'"),
    ],
    ids=["Int", "String"],
)
def test_a_program_literal_outside_the_vocabulary_is_refused(value: str, message: str):
    source = _CLOSED + f"\ndefine made() : S.Proof !{{}} =\n    return {value}\n"
    loads(source.replace(value, "Hyp(1)"))
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert message in raised.value.message
    assert raised.value.line == _line(source, value)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("Hyp(7)", "argument 1 of 'Hyp' is 7, outside the vocabulary"),
        ('Named("z")', "argument 1 of 'Named' is 'z', outside the vocabulary"),
    ],
    ids=["Int", "String"],
)
def test_a_rule_literal_outside_the_vocabulary_is_refused(value: str, message: str):
    deduction = (
        "import std.semiring\n\nobject Domain : FinSet 1\n"
        + _CLOSED
        + "\ndeduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]\n"
        "    atoms done\n"
        "    constructor given : S.Proof -> Item\n"
        f"    rule r : given({value}) |- done\n"
    )
    loads(deduction.replace(value, "Hyp(1)"))
    with pytest.raises(CompileError) as raised:
        loads(deduction)
    assert message in raised.value.message
    assert raised.value.line == _line(deduction, "rule r")


@pytest.mark.parametrize(
    ("branch", "message"),
    [
        ("Hyp(7)", "7 is outside the vocabulary of data sort 'Index'"),
        ('Named("z")', "'z' is outside the vocabulary of data sort 'Name'"),
    ],
    ids=["Int", "String"],
)
def test_a_case_branch_on_a_value_outside_the_vocabulary_is_refused(
    branch: str, message: str
):
    """A branch no value can reach is refused where its literal is written."""
    source = (
        _CLOSED
        + "\ndefine pick(p : S.Proof) : Int !{} =\n    case p\n"
        + f"        {branch} =>\n            return 1\n"
        + "        _ =>\n            return 0\n"
    )
    loads(source.replace(branch, "Hyp(1)"))
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert message in raised.value.message
    assert "the branch never matches" in raised.value.message
    assert raised.value.line == _line(source, branch)


def test_a_host_value_outside_the_vocabulary_is_refused():
    signature = Signature(
        name="S",
        sorts_t=(
            Sort(name="Proof", kind="object"),
            Sort(
                name="Index",
                kind="data",
                stated_type="Int",
                vocab=(
                    SortVocabEntry(kind="integer", value=0),
                    SortVocabEntry(kind="integer", value=1),
                ),
            ),
        ),
        constructors_t=(Constructor(name="Hyp", domain=("Index",), codomain="Proof"),),
    )
    assert signature.sorts["Index"].admits(1)
    assert not signature.sorts["Index"].admits(True)
    families = signature_families(signature, "main")
    with pytest.raises(SignatureFamilyError, match="7 is outside the vocabulary"):
        families.syntax(make_term("Hyp", 7), "Proof")


@pytest.mark.parametrize(
    ("sort", "message"),
    [
        (
            'Index : data [type=Int, vocab=[0, "a"]]',
            "states type=Int, but its vocabulary entry 'a' is no Int",
        ),
        (
            "Index : data [type=String, vocab=[0]]",
            "states type=String, but its vocabulary entry 0 is no String",
        ),
        ("Index : data [type=Nat]", "a data sort holds Int, String, Real values"),
        ("Index : index [type=Int]", "a sort of kind 'index' has none to state"),
        ("Index : data [typ=Int]", "unknown option 'typ'; did you mean 'type'?"),
    ],
    ids=["Int", "String", "Nat", "index", "misspelled"],
)
def test_a_stated_type_the_sort_cannot_hold_is_refused(sort: str, message: str):
    source = (
        "syntax S\n    sorts\n        Proof : object\n"
        f"        {sort}\n    constructors\n        Hyp : Index -> Proof\n"
    )
    with pytest.raises((CompileError, QiecDiagnosticError)) as raised:
        loads(source)
    assert message in str(raised.value)
