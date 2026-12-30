"""Interpretations that fold the finite certificates of a deduction."""

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

CALCULUS = """import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, both, a, b, c
    rule identity : need(X) |- done(X)
    rule widen : need(b) |- need(a)
    rule pair : need(b), need(c) |- both

interpret size : G -> Int
    rule identity = one_premise
    rule widen = one_premise
    rule pair = two_premises
    axiom fact = leaf

define one_premise(child : Int) : Int !{} =
    return child + 1

define two_premises(left : Int, right : Int) : Int !{} =
    return left + right + 1

define leaf(item : G.Item) : Int !{} =
    return 1

interpret label : G -> String
    rule identity = concluded
    rule widen = widened
    rule pair = paired
    axiom fact = hypothesis

define concluded(x : G.Item, child : String) : String !{} =
    let shown <- G.show(x)
    return "(" + child + " |- " + shown + ")"

define widened(child : String) : String !{} =
    return "widen(" + child + ")"

define paired(left : String, right : String) : String !{} =
    return "pair(" + left + ", " + right + ")"

define hypothesis(item : G.Item, index : Int) : String !{} =
    let shown <- G.show(item)
    if index == 0 then
        return shown
    else
        return shown + "'"

define measured(facts : G.WeightedItems, goal : G.Item) : Int !{} =
    let result <- G.Certificate.search(facts, goal, 10, 100, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(proof) =>
            size(proof)
        _ =>
            return 0

define labelled(facts : G.WeightedItems, goal : G.Item) : String !{} =
    let result <- G.Certificate.search(facts, goal, 10, 100, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(proof) =>
            label(proof)
        _ =>
            return ""

define from_b() : G.WeightedItems !{} =
    return G.weighted_cons(G.need(G.b), true, G.weighted_nil)

define from_b_and_c() : G.WeightedItems !{} =
    return G.weighted_cons(G.need(G.b), true, G.weighted_cons(G.need(G.c), true, G.weighted_nil))

define direct() : Int !{} =
    let facts = G.weighted_cons(G.need(G.a), true, G.weighted_nil)
    measured(facts, G.done(G.a))

define widened_size() : Int !{} =
    let facts <- from_b()
    measured(facts, G.done(G.a))

define paired_size() : Int !{} =
    let facts <- from_b_and_c()
    measured(facts, G.both)

define widened_label() : String !{} =
    let facts <- from_b()
    labelled(facts, G.done(G.a))

define paired_label() : String !{} =
    let facts <- from_b_and_c()
    labelled(facts, G.both)

test "a certificate is interpreted rule by rule" =
    expect direct() == 2
    expect widened_size() == 3
    expect paired_size() == 3

test "an operation may take the bindings and a leaf its fact's position" =
    expect widened_label() == "(widen(need(b)) |- a)"
    expect paired_label() == "pair(need(b), need(c)')"
"""


LEXICAL = """import std.semiring

object Token : FinSet 2

deduction G[Weight = std.semiring.Boolean] : Token -> Token [start=accepted]
    atoms span, S, permit, accepted, word
    rule finish : span(I, J, S), permit(I) |- accepted(I, J)
    lexicon
        "other" : S = word
        "word" : S = word

interpret where : G -> Int
    rule finish = sum
    axiom fact = fact_position
    axiom lexical = entry_position

define sum(left : Int, right : Int) : Int !{} =
    return left + right

define fact_position(item : G.Item, index : Int) : Int !{} =
    return 100 * (index + 1)

define entry_position(item : G.Item, position : Int, entry : Int) : Int !{} =
    return 10 * position + entry

define read(tokens : String[Fin 2]) : Int !{} =
    let facts = G.weighted_cons(G.permit(1), true, G.weighted_nil)
    let result <- G.Certificate.search(tokens, facts, G.accepted(1, 2), 10, 100, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(proof) =>
            where(proof)
        _ =>
            return 0

test "a lexical leaf passes its position and entry" =
    expect read(["other", "word"]) == 111
"""


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a source, by title."""
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize(("source", "count"), ((CALCULUS, 2), (LEXICAL, 1)), ids=str)
def test_certificates_fold_through_an_interpretation(source: str, count: int):
    outcomes = _outcomes(source)
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == count


REFUSALS = {
    "missing leaf": (
        "    axiom fact = leaf\n",
        "",
        "missing interpretation for axiom 'fact'",
    ),
    "missing rule": (
        "    rule pair = two_premises\n    axiom fact = leaf\n",
        "    axiom fact = leaf\n",
        "missing interpretation for rule 'pair'",
    ),
    "unknown slot": (
        "    axiom fact = leaf\n",
        "    axiom fact = leaf\n    axiom lexical = leaf\n",
        "unknown axiom 'lexical' in the certificates of 'G'",
    ),
    "duplicate": (
        "    axiom fact = leaf\n",
        "    axiom fact = leaf\n    axiom fact = leaf\n",
        "duplicate interpretation for axiom 'fact'",
    ),
    "conclusion is no operand": (
        "define two_premises(left : Int, right : Int) : Int !{} =",
        "define two_premises(left : Int, right : Int, item : G.Item) : Int !{} =",
        "operation 'two_premises' takes (Int, Int, G.Item), and rule 'pair' "
        "offers (Int, Int)",
    ),
    "bindings come first": (
        "define one_premise(child : Int) : Int !{} =",
        "define one_premise(child : Int, x : G.Item) : Int !{} =",
        "operation 'one_premise' takes (Int, G.Item), and rule 'identity' offers "
        "(Int) or (G.Item, Int)",
    ),
    "a leaf offers a prefix of its fields": (
        "define leaf(item : G.Item) : Int !{} =",
        "define leaf(index : Int) : Int !{} =",
        "operation 'leaf' takes (Int), and axiom 'fact' offers () or (G.Item) or "
        "(G.Item, Int)",
    ),
    "wrong result": (
        "define leaf(item : G.Item) : Int !{} =\n    return 1",
        'define leaf(item : G.Item) : String !{} =\n    return "x"',
        "operation 'leaf' returns String, and the interpretation's carrier is Int",
    ),
}


@pytest.mark.parametrize(("old", "new", "message"), REFUSALS.values(), ids=REFUSALS)
def test_ill_formed_certificate_interpretations_are_refused(
    old: str, new: str, message: str
):
    assert old in CALCULUS
    with pytest.raises(QiecDiagnosticError) as error:
        _outcomes(CALCULUS.replace(old, new, 1))
    assert message in str(error.value)


def test_a_deduction_without_finite_witnesses_has_no_certificates_to_interpret():
    source = CALCULUS.replace("std.semiring.Boolean", "std.semiring.Counting", 1)
    with pytest.raises(QiecDiagnosticError) as error:
        _outcomes(source)
    assert "finite witnesses require the Boolean semiring" in str(error.value)


LAWS = """import std.semiring

theory NLP
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Base
    atoms plain, fork, hyp, s, pair, done, a, b

view plain_view : NLP -> Base
    Structure => Item
    fork(x, y) => fork(plain, x, y)

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Base, plain_view
    rule seed : |- s(fork(plain, hyp(a), hyp(b)))
    rule split : s(fork(plain, hyp(b), Y)) |- pair(Y)
    rule finish : pair(hyp(a)) |- done

interpret steps : D -> Int
    rule seed = start
    rule split = step
    rule finish = step
    axiom fact = given
    rule exchange = unchanged

define unchanged(value : Int) : Int !{} =
    return value

define start() : Int !{} =
    return 0

define step(child : Int) : Int !{} =
    return child + 1

define given() : Int !{} =
    return 100

define counted() : Int !{} =
    let result <- D.Certificate.search(D.weighted_nil, D.done, 10, 100, D.SearchOrder.Earliest)
    case result
        D.WitnessResult.Proved(proof) =>
            steps(proof)
        _ =>
            return -1

test "a law's clause reads each of its steps" =
    expect counted() == 2
"""

SWAPS = (
    LAWS.replace(
        "    rule exchange = unchanged\n",
        "    rule exchange = swapped\n",
    )
    .replace(
        "define start() : Int !{} =",
        "define swapped(value : Int, direction : String, substitution : D.StructuralSubstitution, position : D.StructuralPosition) : Int !{} =\n"
        "    return value + 10\n\n"
        "define start() : Int !{} =",
    )
    .replace("    expect counted() == 2", "    expect counted() == 12")
)


def test_structural_steps_are_interpreted_by_their_laws():
    assert _outcomes(LAWS) == {"a law's clause reads each of its steps": "passed"}
    assert _outcomes(SWAPS) == {"a law's clause reads each of its steps": "passed"}


LAW_REFUSALS = {
    "every law has a clause": (
        "    rule exchange = unchanged\n",
        "",
        "",
        "missing interpretation for the structural law 'NLP.exchange': a "
        "certificate's steps by it rearrange the items its values were computed "
        "for, so they need a clause `rule exchange = ...`, which may return the "
        "value unchanged",
    ),
    "a law operation takes the value": (
        "    rule exchange = unchanged\n",
        "    rule exchange = given\n",
        "",
        "operation 'given' takes (), and rule 'exchange' offers (Int) or "
        "(Int, String, D.StructuralSubstitution, D.StructuralPosition)",
    ),
    "a rule and a law share a name": (
        "    rule finish : pair(hyp(a)) |- done\n",
        "    rule finish : pair(hyp(a)) |- done\n    rule exchange : done |- done\n",
        "",
        "deduction D: rule 'exchange', declared by deduction D (line 24), and the "
        "structural law 'NLP.exchange' of view 'plain_view' share a name; an "
        "interpretation's `rule` clauses name both the rules and the structural "
        "laws, so rename the rule",
    ),
}


@pytest.mark.parametrize(
    ("old", "new", "extra", "message"), LAW_REFUSALS.values(), ids=LAW_REFUSALS
)
def test_law_clauses_are_refused_where_ill_formed(
    old: str, new: str, extra: str, message: str
):
    assert old in LAWS
    source = LAWS.replace(old, new, 1).replace(
        "define start() : Int !{} =", extra + "define start() : Int !{} =", 1
    )
    with pytest.raises(QiecDiagnosticError) as error:
        _outcomes(source)
    assert message in str(error.value)


def test_a_rule_named_like_a_law_is_refused_without_an_interpretation():
    deduction = LAWS[: LAWS.index("interpret steps")]
    source = deduction.replace(
        "    rule finish : pair(hyp(a)) |- done\n",
        "    rule finish : pair(hyp(a)) |- done\n    rule exchange : done |- done\n",
    )
    with pytest.raises(QiecDiagnosticError) as error:
        _outcomes(source)
    assert "rule 'exchange', declared by deduction D (line 24), and the " in str(
        error.value
    )
