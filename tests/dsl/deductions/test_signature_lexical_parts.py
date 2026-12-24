"""A deduction signature states every part of a deduction's body but the lexicon.

A signature's lexical rules, category sets, templates, semantics and
featured atoms are taken by each deduction extending it, as its atoms and
rules are: a part of one name declared by two origins is refused, a part
reached twice through one signature is one part, a lexical rule's
variables are renamed apart from the extending deduction's atoms, and the
``extends`` entry weighs a lexical rule as it weighs a rule. A ``refines``
line is refused, since a refinement takes its base's lexicon and a
signature has none.
"""

from __future__ import annotations

import pytest

from quivers.dsl import CompileError, loads, parse
from quivers.dsl.ast_nodes import DeductionDecl, DeductionSignatureDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.emit import _emit_object_expr, module_to_source
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.parser import ParseError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes
from tests.dsl.lexical._grammars import (
    HEADER,
    POLYMORPHIC_ENTRY,
    SEMANTICS,
    SETS,
)

RAISING = """import std.semiring

object Token : FinSet 3
object Score : Real 1

deduction signature Raising
    atoms S, NP, Fwd, Bwd, span, jo, likes, mo
    rule forward_application : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule backward_application : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    rule forward_harmonic : span(I, K, Fwd(X, Y)), span(K, J, Fwd(Y, Z)) |- span(I, J, Fwd(X, Z))
    lexical rule raise_subject : span(I, J, NP) |- span(I, J, Fwd(S, Bwd(S, NP))){options}

deduction Raised[W = std.semiring.Counting] : Token -> Token [start=S, depth=6]
    extends Raising{weights}
    atoms {atoms}
    lexicon
        "jo" : NP = jo
        "likes" : Fwd(Bwd(S, NP), NP) = likes
        "mo" : NP = mo

program derivations : Token -> Score
    let chart = parse(Raised, sentence)
    score count = chart.goal_weight()
    return count

test "the raised subject gives three derivations" [numbers=float64] =
    expect derivations(sentence=["jo", "likes", "mo"]) == 3 within 1e-9
"""

COORDINATION = """import std.semiring

object Token : FinSet 3
object Score : Real 1

deduction signature Coord
    atoms S, NP, Fwd, Bwd, span, jo, mo, and
    rule forward_application : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule backward_application : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    categories Conj = S, NP

deduction Coordinated[W = std.semiring.Counting] : Token -> Token [start=NP, depth=4]
    extends Coord
    lexicon
        "jo" : NP = jo
        "mo" : NP = mo
        "and" : ∀ X in Conj. Fwd(Bwd(X, X), X) = and

program derivations : Token -> Score
    let chart = parse(Coordinated, sentence)
    score count = chart.goal_weight()
    return count

test "the signature's set gives the coordinator its instance" [numbers=float64] =
    expect derivations(sentence=["jo", "and", "mo"]) == 1 within 1e-9
"""

AGREEMENT = """import std.semiring

object Token : FinSet 2
object Score : Real 1

deduction signature Agreeing
    atoms S, NP[num : Num], Fwd, Bwd, span, sg, pl, dog, barks
    categories Num = sg, pl
    rule backward_application : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)

deduction Agree[W = std.semiring.Counting] : Token -> Token [start=S, depth=4]
    extends Agreeing
    lexicon
        "dog" : NP[sg] = dog
        "barks" : Bwd(S, NP[{number}]) = barks

program derivations : Token -> Score
    let chart = parse(Agree, sentence)
    score count = chart.goal_weight()
    return count

test "agreement licenses the sentence" [numbers=float64] =
    expect derivations(sentence=["dog", "barks"]) == {count} within 1e-9
"""


def _raising(options: str = "", weights: str = "", atoms: str = "kim") -> str:
    """The raising grammar, its lexical rule declared by the signature.

    Parameters
    ----------
    options : str
        The lexical rule's pragma.
    weights : str
        The weight mode on the ``extends`` line.
    atoms : str
        The atoms the extending deduction declares of its own.

    Returns
    -------
    str
        The module.
    """
    return RAISING.format(options=options, weights=weights, atoms=atoms)


def _outcomes(source: str) -> dict[str, str]:
    """Each QVR test's outcome in a source, by title.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    dict of str to str
        The status of each test.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _composed(source: str, name: str) -> DeductionDecl:
    """One deduction of a source, composed with the signatures it extends.

    Parameters
    ----------
    source : str
        The module.
    name : str
        The deduction.

    Returns
    -------
    DeductionDecl
        The composed deduction.
    """
    module = compose_deductions(parse(source))
    (deduction,) = (
        statement
        for statement in module.statements
        if isinstance(statement, DeductionDecl) and statement.name == name
    )
    return deduction


TAKEN = {
    "lexical-rule": _raising(),
    "category-set": COORDINATION,
    "featured-atoms": AGREEMENT.format(number="sg", count=1),
    "featured-atoms-disagreeing": AGREEMENT.format(number="pl", count=0),
}


@pytest.mark.parametrize("source", TAKEN.values(), ids=list(TAKEN))
def test_a_deduction_takes_its_signatures_lexical_parts(source: str):
    assert set(_outcomes(source).values()) == {"passed"}


def test_a_signatures_lexical_rule_is_renamed_apart_from_the_deductions_atoms():
    # The extending deduction declares atoms spelled like the lexical
    # rule's variables; they stay variables, so the rule still applies.
    assert set(_outcomes(_raising(atoms="I, J")).values()) == {"passed"}
    (rule,) = _composed(_raising(atoms="I, J"), "Raised").lexical_rules
    assert _emit_object_expr(rule.premise) == "span(I1, J1, NP)"
    assert _emit_object_expr(rule.conclusion) == "span(I1, J1, Fwd(S, Bwd(S, NP)))"


RAISING_LIBRARY = """\
export deduction signature Raising
    atoms S, NP, Fwd, Bwd, span, jo, likes, mo
    rule forward_application : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule backward_application : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    rule forward_harmonic : span(I, K, Fwd(X, Y)), span(K, J, Fwd(Y, Z)) |- span(I, J, Fwd(X, Z))
    lexical rule raise_subject : span(I, J, NP) |- span(I, J, Fwd(S, Bwd(S, NP)))
"""

RAISING_ROOT = """\
import std.semiring
import grammar.raising as R

object Token : FinSet 3
object Score : Real 1

deduction Raised[W = std.semiring.Counting] : Token -> Token [start=S, depth=6]
    extends R.Raising
    lexicon
        "jo" : NP = jo
        "likes" : Fwd(Bwd(S, NP), NP) = likes
        "mo" : NP = mo

program derivations : Token -> Score
    let chart = parse(Raised, sentence)
    score count = chart.goal_weight()
    return count

test "the imported raised subject gives three derivations" [numbers=float64] =
    expect derivations(sentence=["jo", "likes", "mo"]) == 3 within 1e-9
"""


def test_an_imported_signatures_lexical_rule_applies():
    flat = interpret_source(
        RAISING_ROOT, loader=MappingLoader({"grammar.raising": RAISING_LIBRARY})
    )
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    assert set(qvr_outcomes(checked, expansion.module.tests).values()) == {"passed"}


def _as_signature(header: str) -> str:
    """The coordination grammar's body moved into a signature it extends.

    Parameters
    ----------
    header : str
        The grammar's deduction, up to its lexicon block.

    Returns
    -------
    str
        A signature holding the body, and the deduction extending it.
    """
    first, body = header.split("\n", 1)
    rules, lexicon = body.split("    lexicon\n", 1)
    return (
        "deduction signature CoordCore\n"
        + rules
        + f"{first}\n    extends CoordCore\n    lexicon\n"
        + lexicon
    )


def _coordination(semantics: str) -> str:
    """The polymorphic coordination grammar with its semantics in a signature.

    Parameters
    ----------
    semantics : str
        The module's object language and meta computations.

    Returns
    -------
    str
        The module.
    """
    header = HEADER.replace("    semantics Ty\n", SETS + "    semantics Ty\n")
    return semantics + "\n" + _as_signature(header) + POLYMORPHIC_ENTRY


def test_a_signatures_semantics_types_every_meaning():
    loads(_coordination(SEMANTICS))
    wrong = SEMANTICS.replace(
        'return ValueCall("And", SeqCons(m, SeqCons(n, SeqNil)))',
        'return ValueCall("App", SeqCons(m, SeqCons(n, SeqNil)))',
    )
    with pytest.raises(
        CompileError, match="lexicon entry 'and': its meaning has no derivation of Ty"
    ):
        loads(_coordination(wrong))


TEMPLATE = """import std.semiring

object Token : FinSet 2
object Score : Real 1

{signature}deduction Barking[W = std.semiring.Counting] : Token -> Token [start=S, depth=4]
{body}    lexicon
        "dog" : noun = dog
        "barks" : Bwd(S, N) = barks

program derivations : Token -> Score
    let chart = parse(Barking, sentence)
    score count = chart.goal_weight()
    return count

test "the template gives the noun its category" [numbers=float64] =
    expect derivations(sentence=["dog", "barks"]) == 1 within 1e-9
"""

VOCABULARY = """    atoms S, N, Fwd, Bwd, span, dog, barks
    rule backward_application : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    template noun(p) : N = p
"""

TEMPLATES = {
    "in-the-deduction": TEMPLATE.format(signature="", body=VOCABULARY),
    "in-a-signature": TEMPLATE.format(
        signature="deduction signature Nouny\n" + VOCABULARY + "\n",
        body="    extends Nouny\n",
    ),
}


@pytest.mark.parametrize("source", TEMPLATES.values(), ids=list(TEMPLATES))
def test_an_entry_naming_a_template_takes_its_category(source: str):
    assert set(_outcomes(source).values()) == {"passed"}


DIAMOND = """object Token : FinSet 3

deduction signature Base
    atoms S, NP, Fwd, Bwd, span
    rule backward_application : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    lexical rule raise_subject : span(I, J, NP) |- span(I, J, Fwd(S, Bwd(S, NP)))
    categories Conj = S, NP

deduction signature Left
    extends Base

deduction signature Right
    extends Base

deduction D : Token -> Token [start=S]
    extends Left, Right
    lexicon
        "jo" : NP = jo
"""


def test_a_part_reached_twice_through_one_signature_is_one_part():
    deduction = _composed(DIAMOND.replace("    atoms S,", "    atoms jo, S,"), "D")
    assert [rule.name for rule in deduction.lexical_rules] == ["raise_subject"]
    assert [item.name for item in deduction.category_sets] == ["Conj"]


TWO_ORIGINS = """object Token : FinSet 3

deduction signature A
    atoms S, NP, Fwd, Bwd, span, jo
{a}

deduction signature B
    extends A
{b}

deduction D : Token -> Token [start=S]
    extends A, B
{own}    lexicon
        "jo" : NP = jo
"""

LEXICAL_RULE = (
    "    lexical rule raise_subject : span(I, J, NP) |- span(I, J, Fwd(S, Bwd(S, NP)))"
)
SEMANTIC_TYPES = "    semantics Ty\n        S => T"

CLASHES = {
    "lexical-rule": (
        LEXICAL_RULE,
        LEXICAL_RULE,
        "",
        "lexical rule 'raise_subject' is declared by deduction signature A",
    ),
    "lexical-rule-of-the-deduction": (
        LEXICAL_RULE,
        "    categories Other = S",
        LEXICAL_RULE + "\n",
        "lexical rule 'raise_subject' is declared by deduction signature A",
    ),
    "category-set": (
        "    categories Conj = S, NP",
        "    categories Conj = S",
        "",
        "category set 'Conj' is declared by deduction signature A",
    ),
    "template": (
        "    template noun(p) : NP = p",
        "    template noun(p) : S = p",
        "",
        "template 'noun' is declared by deduction signature A",
    ),
    "semantics": (
        SEMANTIC_TYPES,
        SEMANTIC_TYPES,
        "",
        "the semantic types of its categories are declared by deduction signature A",
    ),
}


@pytest.mark.parametrize(
    ("a", "b", "own", "message"), CLASHES.values(), ids=list(CLASHES)
)
def test_a_part_of_one_name_from_two_origins_is_refused(
    a: str, b: str, own: str, message: str
):
    with pytest.raises(CompositionError, match=message):
        compose_deductions(parse(TWO_ORIGINS.format(a=a, b=b, own=own)))


def test_two_parts_of_one_name_in_one_signature_are_refused():
    source = TWO_ORIGINS.format(a=LEXICAL_RULE + "\n" + LEXICAL_RULE, b="", own="")
    with pytest.raises(
        CompositionError,
        match=(
            "lexical rule 'raise_subject' is declared by deduction signature A "
            r"\(line 5\) and by deduction signature A \(line 6\)"
        ),
    ):
        compose_deductions(parse(source))


@pytest.mark.parametrize("mode", ["shared", "per instance"])
def test_the_extends_entry_weighs_a_signatures_lexical_rule(mode: str):
    (rule,) = _composed(_raising(weights=f" {mode}"), "Raised").lexical_rules
    assert [option.key for option in rule.options] == ["learnable"]
    (unweighed,) = _composed(_raising(), "Raised").lexical_rules
    assert unweighed.options == ()


def test_a_signature_may_not_weigh_a_lexical_rule_its_extender_weighs():
    with pytest.raises(
        CompositionError,
        match=(
            "`extends Raising shared` weighs lexical rule 'raise_subject', which "
            "Raising already weighs"
        ),
    ):
        compose_deductions(parse(_raising(options=" #[learnable]", weights=" shared")))


def test_a_signature_may_not_refine_a_deduction():
    source = """object Word : FinSet 2

deduction CCG : Word -> Word [start=S, depth=4]
    atoms S, NP, Bwd, span, dog, sleeps
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    lexicon
        "dog" : NP = dog
        "sleeps" : Bwd(S, NP) = sleeps

deduction signature Refined
    refines CCG
    atoms NP[num : Num], sg, pl
    categories Num = sg, pl
"""
    with pytest.raises(
        ParseError,
        match=(
            r"line 11, col 4: deduction signature 'Refined' refines 'CCG', and a "
            "refinement takes every entry of its base"
        ),
    ):
        parse(source)


def test_a_signatures_lexical_parts_survive_printing():
    source = _raising().replace(
        "    lexical rule",
        "    categories Arg = NP\n    template subject(p) : NP = p\n    lexical rule",
    )
    module = parse(source)
    (signature,) = (
        s for s in module.statements if isinstance(s, DeductionSignatureDecl)
    )
    assert [rule.name for rule in signature.lexical_rules] == ["raise_subject"]
    assert [item.name for item in signature.category_sets] == ["Arg"]
    assert [item.name for item in signature.templates] == ["subject"]
    printed = module_to_source(module)
    assert "    lexical rule raise_subject : span(I, J, NP) |- " in printed
    assert module_to_source(parse(printed)) == printed
