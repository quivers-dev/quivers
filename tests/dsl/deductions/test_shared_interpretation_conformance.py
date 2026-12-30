"""One interpretation shared by a family of categorial calculi.

The calculi are Ajdukiewicz-Bar-Hillel elimination over bracketed structures
(``NL``), taken modulo associativity (``L``), exchange (``NLP``) or both
(``LP``), and a modal extension with one more rule (``Modal``). A functor
interprets their certificates once; the program also writes the same
interpretation over each calculus. The two give the same value at every
calculus and goal, and each value is pinned, since a goal with no derivation
has no fold and would agree under any.

An argument's rule or law without a clause, a clause whose operation has
another type, and a deduction outside the bound are refused in
``test_bound_interpretations`` and ``test_functor_over_deduction_bound``.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.qiec.serialization import dumps
from quivers.qiec.serialization import loads as load_core
from tests.dsl.deductions.test_deduction_bounds import _outcomes

CALCULI = """import std.semiring

theory Structures
    sorts Structure
    operations
        node : Structure, Structure -> Structure

theory Associative
    include Structures
    equations
        associate : node(node(x, y), z) = node(x, node(y, z))

theory Commutative
    include Structures
    equations
        exchange : node(x, y) = node(y, x)

object Domain : FinSet 1

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Over : Formula, Formula -> Formula
    constructor Under : Formula, Formula -> Formula
    constructor Box : Formula -> Formula

deduction signature Core
    atoms need, sub, done, proved
    constructor hyp : Formula -> Item
    constructor node : Item, Item -> Item
    rule demand : need(G, C) |- sub(G)
    rule left_part : sub(node(X, Y)) |- sub(X)
    rule right_part : sub(node(X, Y)) |- sub(Y)
    rule axiom : sub(hyp(A)) |- done(hyp(A), A)
    rule over : done(X, Over(A, B)), done(Y, B), sub(node(X, Y)) |- done(node(X, Y), A)
    rule under : done(X, B), done(Y, Under(B, A)), sub(node(X, Y)) |- done(node(X, Y), A)
    rule finish : need(G, C), done(G, C) |- proved(G, C)

view associates : Associative -> Core
    Structure => Item
    node(x, y) => node(x, y)

view exchanges : Commutative -> Core
    Structure => Item
    node(x, y) => node(x, y)

deduction NL[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

deduction L[W = std.semiring.Boolean] : Domain -> Domain
    extends Core, associates

deduction NLP[W = std.semiring.Boolean] : Domain -> Domain
    extends Core, exchanges

deduction LP[W = std.semiring.Boolean] : Domain -> Domain
    extends Core, associates, exchanges

deduction Modal[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    rule release : done(X, Box(A)) |- done(X, A)
"""

RULES = ("demand", "left_part", "right_part", "axiom", "over", "under", "finish")
FURTHER = {
    "NL": (),
    "L": ("associate",),
    "NLP": ("exchange",),
    "LP": ("associate", "exchange"),
    "Modal": ("release",),
}
"""The rules and laws each calculus has beyond the core's."""

OPERATIONS = """
define given() : Int !{} =
    return 0

define kept(n : Int) : Int !{} =
    return n

define word(n : Int) : Int !{} =
    return 1

define applied(f : Int, a : Int, s : Int) : Int !{} =
    return 2 * f + 3 * a + 1

define reversed(a : Int, f : Int, s : Int) : Int !{} =
    return 5 * f + 7 * a + 2

define answer(n : Int, value : Int) : Int !{} =
    return value

define opened(n : Int) : Int !{} =
    return n + 11
"""

CLAUSES = {
    "demand": "kept",
    "left_part": "kept",
    "right_part": "kept",
    "axiom": "word",
    "over": "applied",
    "under": "reversed",
    "finish": "answer",
    "associate": "kept",
    "exchange": "kept",
    "release": "opened",
}

GOALS = {
    "subject then predicate": (
        '{K}.node({K}.hyp(Atom("n")), {K}.hyp(Under(Atom("n"), Atom("s"))))',
        'Atom("s")',
    ),
    "predicate then subject": (
        '{K}.node({K}.hyp(Under(Atom("n"), Atom("s"))), {K}.hyp(Atom("n")))',
        'Atom("s")',
    ),
    "brackets to the left": (
        '{K}.node({K}.node({K}.hyp(Over(Atom("a"), Atom("b"))), '
        '{K}.hyp(Over(Atom("b"), Atom("c")))), {K}.hyp(Atom("c")))',
        'Atom("a")',
    ),
    "a modal predicate": (
        '{K}.node({K}.hyp(Atom("n")), {K}.hyp(Box(Under(Atom("n"), Atom("s")))))',
        'Atom("s")',
    ),
}

# The word is 1. ``under`` of two words is 5 * 1 + 7 * 1 + 2 = 14; ``over`` of a
# word and an ``over`` of two words is 2 * 1 + 3 * (2 * 1 + 3 * 1 + 1) + 1 = 21;
# and a released predicate is 12, so ``under`` gives 5 * 12 + 7 * 1 + 2 = 69.
VALUES = {
    "NL": (14, -1, -1, -1),
    "L": (14, -1, 21, -1),
    "NLP": (14, 14, -1, -1),
    "LP": (14, 14, 21, -1),
    "Modal": (14, -1, -1, 69),
}


def _interpretation(name: str, deduction: str, slots: tuple[str, ...]) -> str:
    """An interpretation with a clause for each of some slots.

    Parameters
    ----------
    name : str
        Its name.
    deduction : str
        The deduction, or the parameter, it is over.
    slots : tuple[str, ...]
        The rules and laws it interprets.

    Returns
    -------
    str
        The declaration.
    """
    clauses = "".join(f"    rule {slot} = {CLAUSES[slot]}\n" for slot in slots)
    return f"interpret {name} : {deduction} -> Int\n{clauses}    axiom fact = given\n"


def _measure(name: str, deduction: str, fold: str) -> str:
    """A search that replays the certificate it finds and folds it.

    Parameters
    ----------
    name : str
        The computation's name.
    deduction : str
        The deduction or the parameter it searches.
    fold : str
        The interpretation.

    Returns
    -------
    str
        The computation: -1 with no certificate, -2 for one that does not
        replay.
    """
    k = deduction
    return f"""
define {name}(structure : {k}.Item, formula : Formula) : Int !{{}} =
    let facts = {k}.weighted_cons({k}.need(structure, formula), true, {k}.weighted_nil)
    let goal = {k}.proved(structure, formula)
    let result <- {k}.Certificate.search(facts, goal, 40, 4000, {k}.SearchOrder.Earliest)
    case result
        {k}.WitnessResult.Proved(proof) =>
            let replayed <- {k}.Certificate.check(facts, goal, proof)
            case replayed
                {k}.WitnessResult.Valid =>
                    {fold}(proof)
                _ =>
                    return -2
        _ =>
            return -1
"""


def _indented(text: str) -> str:
    """Text one level deeper, blank lines left empty."""
    return "".join(
        f"    {line}" if line.strip() else line for line in text.splitlines(True)
    )


def shared_program(calculi: tuple[str, ...] = tuple(FURTHER)) -> str:
    """The program that interprets the calculi once.

    Parameters
    ----------
    calculi : tuple[str, ...]
        The calculi the functor is applied to.

    Returns
    -------
    str
        The program: the functor and an application ``S_K`` per calculus.
    """
    further = tuple(dict.fromkeys(slot for item in FURTHER.values() for slot in item))
    body = _interpretation("steps", "K", (*RULES, *further)) + _measure(
        "measure", "K", "steps"
    )
    body = body.replace("\ndefine measure", "\nexport define measure")
    applied = "".join(f"module S_{name} = Shared({name})\n" for name in calculi)
    return (
        CALCULI
        + OPERATIONS
        + "\nmodule Shared(K : Deduction[W = std.semiring.Boolean] extends Core)\n"
        + _indented(body)
        + "\n"
        + applied
    )


def copied_program(calculi: tuple[str, ...] = tuple(FURTHER)) -> str:
    """The program that interprets each calculus on its own.

    Parameters
    ----------
    calculi : tuple[str, ...]
        The calculi.

    Returns
    -------
    str
        The program: an interpretation ``d_K`` and its measure ``m_K`` per
        calculus.
    """
    return CALCULI + OPERATIONS + _copies(calculi)


def _copies(calculi: tuple[str, ...]) -> str:
    """An interpretation and its measure over each calculus."""
    return "".join(
        "\n"
        + _interpretation(f"d_{name}", name, (*RULES, *FURTHER[name]))
        + _measure(f"m_{name}", name, f"d_{name}")
        for name in calculi
    )


@pytest.mark.slow
def test_the_shared_interpretation_is_each_calculus_s_own() -> None:
    """Every value is the pinned one, by the functor and by the copy, and
    every certificate replays. Mutation caught: a clause read at the wrong
    rule, a law's step folded twice, or an extension's rule left out."""
    text = shared_program() + _copies(tuple(FURTHER))
    for name, values in VALUES.items():
        text += f'\ntest "{name}" =\n'
        for (structure, formula), value in zip(GOALS.values(), values, strict=True):
            call = f"({structure.replace('{K}', name)}, {formula}) == {value}"
            text += f"    expect S_{name}.measure{call}\n    expect m_{name}{call}\n"
    outcomes = _outcomes(text, {})
    assert outcomes == dict.fromkeys(VALUES, "passed")


def test_instances_are_computations_of_the_checked_module() -> None:
    """Named by the application, with a conversion fold where the argument
    has laws, and kept by serialization."""
    module = loads(shared_program(("NL", "NLP"))).qiec
    assert module is not None
    names = {item.name for item in module.computations}
    lawful, lawless = "main.Shared(main.NLP):steps", "main.Shared(main.NL):steps"
    folds = {name for name in names if ":steps" in name}
    assert folds == {lawful, f"{lawful}.convert", lawless}
    assert load_core(dumps(module)) == module


@pytest.mark.parametrize("calculus", ["NL", "NLP"])
def test_a_certificate_of_another_goal_does_not_replay(calculus: str) -> None:
    """At each instance, a certificate checks at its own goal and at no
    other. Mutation caught: a check that ignores the certificate."""
    text = (
        CALCULI
        + f"""
module Replay(K : Deduction[W = std.semiring.Boolean] extends Core)
    export define replay(structure : K.Item, own : Formula, asked : Formula) : Bool !{{}} =
        let facts = K.weighted_cons(K.need(structure, own), true, K.weighted_nil)
        let result <- K.Certificate.search(facts, K.proved(structure, own), 40, 4000, K.SearchOrder.Earliest)
        case result
            K.WitnessResult.Proved(proof) =>
                let checked <- K.Certificate.check(facts, K.proved(structure, asked), proof)
                case checked
                    K.WitnessResult.Valid =>
                        return true
                    _ =>
                        return false
            _ =>
                return false

module R = Replay({calculus})

test "replay" =
    let word = {calculus}.hyp(Atom("n"))
    expect R.replay(word, Atom("n"), Atom("n"))
    expect not R.replay(word, Atom("n"), Atom("s"))
"""
    )
    assert _outcomes(text, {}) == {"replay": "passed"}
