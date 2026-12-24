"""A fold's clause reads only the fields its constructor has.

A clause of a ``via`` morphism is a term over its constructor's fields,
``arg0`` onward. An atom of a deduction has the slots its rules and lexicon
apply it at, so an atom they never apply to arguments has none, and a
clause reading ``arg0`` for it is refused at the deriving, naming the clause,
the atom, and the declaration that would give it slots. A signature that
declares the atom's slots with a ``constructor`` line quotes it whether or
not the deduction applies it. A name that is no item field at all is a constant
of the module, such as a constructor without fields.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.meta import expand_meta
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

HEAD = """\
family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Over : Category, Category -> Category
    constructor Under : Category, Category -> Category


meta define quoting : Morph !{} =
    let s = MorphClause("Reified.S", ValueCall("Atom", SeqCons(ValueString("S"), SeqNil)))
    let fwd = MorphClause("Reified.Fwd", ValueCall("Over", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let bwd = MorphClause("Reified.Bwd", ValueCall("Under", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let span = MorphClause("Reified.span", ValueVar("arg2"))
    return Morph(SeqCons(s, SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqNil)))))

"""

UNDECLARED = """\
deduction signature Reified deriving (Quote[Category via quoting])
    atoms S, Fwd, Bwd, span
"""

DECLARED = """\
deduction signature Reified deriving (Quote[Category via quoting])
    atoms S, Bwd, span
    constructor Fwd : Item, Item -> Item
"""

TAIL = """
object Word : FinSet 2

meta define words : Morph !{} =
    let np = MorphClause("G.NP", ValueCall("Atom", SeqCons(ValueString("NP"), SeqNil)))
    let kim = MorphClause("G.kim", ValueCall("Atom", SeqCons(ValueString("kim"), SeqNil)))
    let sleeps = MorphClause("G.sleeps", ValueCall("Atom", SeqCons(ValueString("sleeps"), SeqNil)))
    return Morph(SeqCons(np, SeqCons(kim, SeqCons(sleeps, SeqNil))))

deduction G : Word -> Word [start=S, depth=3] deriving (Quote[Category via words])
    extends Reified
    atoms NP, kim, sleeps
    rule backward : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
RULES    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = sleeps

test "chart items quote as syntax categories" =
    expect Category.eq(G.Item.quote(G.Bwd(G.S, G.NP)), Under(Atom("S"), Atom("NP")))
    expect Category.eq(G.Item.quote(G.Fwd(G.S, G.NP)), Over(Atom("S"), Atom("NP")))
"""

FORWARD = "    rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)\n"

TEST = "chart items quote as syntax categories"


def _source(signature: str, rules: str = "") -> str:
    """The grammar over a signature, with extra rules for ``G``."""
    return HEAD + signature + TAIL.replace("RULES", rules)


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome, generated laws included, by title."""
    expansion = expand_meta(parse(source), module_name="law", file_path="law.qvr")
    checked = check_module(expansion.module, "law.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _refusal(source: str) -> str:
    """The message of the refusal expanding a source raises."""
    with pytest.raises(QiecDiagnosticError) as caught:
        expand_meta(parse(source), module_name="law", file_path="law.qvr")
    return str(caught.value)


def test_a_clause_over_an_atom_no_rule_applies_is_refused_naming_the_cause() -> None:
    message = _refusal(_source(UNDECLARED))
    assert (
        "the clause Reified.Fwd of the fold Quote[Category] over G.Item reads "
        "arg0, which is not a field of G.Fwd, which deduction signature Reified "
        "introduces: no rule or lexicon entry of G applies the atom 'Fwd' to "
        "arguments, so it has no fields; a line 'constructor Fwd : ... -> Item' "
        "in deduction signature Reified declares its slots"
    ) in message
    assert "unbound local" not in message


def test_a_rule_applying_the_atom_gives_the_clause_its_fields() -> None:
    assert _outcomes(_source(UNDECLARED, FORWARD))[TEST] == "passed"


def test_a_declared_constructor_quotes_though_no_rule_applies_it() -> None:
    outcomes = _outcomes(_source(DECLARED))
    assert outcomes[TEST] == "passed"
    assert set(outcomes.values()) == {"passed"}


def test_a_clause_reading_past_an_applied_atom_s_slots_lists_its_fields() -> None:
    source = _source(UNDECLARED, FORWARD).replace(
        'ValueCall("Over", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil)))',
        'ValueCall("Over", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg2"), SeqNil)))',
    )
    message = _refusal(source)
    assert "the clause Reified.Fwd of the fold Quote[Category]" in message
    assert "reads arg2, which is not a field of" in message
    assert "its fields are arg0 and arg1" in message


def test_a_later_clause_for_the_same_constructor_is_not_read() -> None:
    """The first clause for ``G.Fwd`` wins, so the second is never checked."""
    first = 'MorphClause("G.Fwd", ValueCall("Over", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))'
    second = 'MorphClause("G.Fwd", ValueCall("Over", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg5"), SeqNil))))'
    source = (
        _source(UNDECLARED, FORWARD)
        .replace(
            '    let sleeps = MorphClause("G.sleeps"',
            f"    let fwd = {first}\n    let again = {second}\n"
            '    let sleeps = MorphClause("G.sleeps"',
        )
        .replace(
            "SeqCons(sleeps, SeqNil))))",
            "SeqCons(sleeps, SeqCons(fwd, SeqCons(again, SeqNil))))))",
        )
    )
    assert _outcomes(source)[TEST] == "passed"


def test_a_clause_may_name_a_constant_that_is_no_field() -> None:
    """A template's name that is no item field is a constant of the module."""
    source = _source(UNDECLARED, FORWARD).replace(
        'ValueCall("Atom", SeqCons(ValueString("NP"), SeqNil))',
        'ValueVar("Bare")',
    )
    source = source.replace(
        "    constructor Atom : String -> Category\n",
        "    constructor Atom : String -> Category\n    constructor Bare : Category\n",
    ).replace('Atom("NP")', "Bare")
    assert _outcomes(source)[TEST] == "passed"
