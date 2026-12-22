"""Interpretations that fold the finite certificates of a deduction."""

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module, run_test

CALCULUS = """import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, a, b, c
    rule identity : need(a) |- done(a)
    rule widen : need(b) |- need(a)
    rule pair : need(b), need(c) |- done(b)

interpret size : G -> Int
    rule identity = one_premise
    rule widen = one_premise
    rule pair = two_premises
    axiom fact = leaf

define one_premise(child : Int) : Int !{} =
    return child + 1

define two_premises(left : Int, right : Int) : Int !{} =
    return left + right + 1

define leaf() : Int !{} =
    return 1

interpret label : G -> String
    rule identity = concluded
    rule widen = widened
    rule pair = paired
    axiom fact = hypothesis

define concluded(child : String, item : G.Item) : String !{} =
    let shown <- G.show(item)
    return "(" + child + " |- " + shown + ")"

define widened(child : String) : String !{} =
    return "widen(" + child + ")"

define paired(left : String, right : String) : String !{} =
    return "pair(" + left + ", " + right + ")"

define hypothesis(item : G.Item, index : Int) : String !{} =
    let shown <- G.show(item)
    return shown

define measured(facts : G.WeightedItems, goal : G.Item) : Int !{} =
    let result <- G.Certificate.search(facts, goal, 10, 100)
    case result
        G.WitnessResult.Proved(proof) =>
            size(proof)
        _ =>
            return 0

define labelled(facts : G.WeightedItems, goal : G.Item) : String !{} =
    let result <- G.Certificate.search(facts, goal, 10, 100)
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
    measured(facts, G.done(G.b))

define widened_label() : String !{} =
    let facts <- from_b()
    labelled(facts, G.done(G.a))

define paired_label() : String !{} =
    let facts <- from_b_and_c()
    labelled(facts, G.done(G.b))

test "a certificate is interpreted rule by rule" =
    expect direct() == 2
    expect widened_size() == 3
    expect paired_size() == 3

test "an operation may take the conclusion and a leaf its fact" =
    expect widened_label() == "(widen(need(b)) |- done(a))"
    expect paired_label() == "pair(need(b), need(c))"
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
    let result <- G.Certificate.search(tokens, facts, G.accepted(1, 2), 10, 100)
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
    return {
        test.name: run_test(checked, test).status for test in expansion.module.tests
    }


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
    "too many arguments": (
        "define two_premises(left : Int, right : Int) : Int !{} =",
        "define two_premises(left : Int, right : Int, item : G.Item, extra : Int) : Int !{} =",
        "operation 'two_premises' takes (Int, Int, G.Item, Int), and rule 'pair' "
        "offers a prefix of (Int, Int, G.Item)",
    ),
    "wrong argument type": (
        "define one_premise(child : Int) : Int !{} =",
        "define one_premise(child : String) : Int !{} =",
        "operation 'one_premise' takes (String), and rule 'identity' offers a "
        "prefix of (Int, G.Item)",
    ),
    "wrong result": (
        "define leaf() : Int !{} =\n    return 1",
        'define leaf() : String !{} =\n    return "x"',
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

interpret size : D -> Int
    rule seed = leaf
    rule split = step
    rule finish = step
    axiom fact = leaf

define leaf() : Int !{} =
    return 1

define step(child : Int) : Int !{} =
    return child + 1
"""


def test_a_deduction_with_structural_laws_is_refused_with_its_reason():
    with pytest.raises(QiecDiagnosticError) as error:
        _outcomes(LAWS)
    assert (
        "'D' has structural laws, and a certificate converts each premise "
        "through them, so an interpretation would have to respect every law"
    ) in str(error.value)
