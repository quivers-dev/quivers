"""Reification of an extension restricts to the reification of its core.

The core signature of `_reification.SOURCE` derives ``Quote[Category]``
through a morphism for its own constructors; the extension derives it
through a morphism for its lexicon's. The extension's fold is the copair
of the two, its inclusion of the core is generated, and so is the law that
the fold is natural along the inclusion, which `qvr test` runs.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import (
    DeductionDecl,
    DerivingDecl,
    QiecComputationDecl,
    QiecFamilyDecl,
)
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.meta import expand_meta
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module

from tests.dsl.deductions._reification import SOURCE
from tests._qvr_outcomes import qvr_outcomes

LAW = "quote of CCGCore.Item is natural along its inclusion into Grammar.Item"


def _laws(source: str) -> list[tuple[str, str]]:
    """Each generated law's title and outcome."""
    expansion = expand_meta(parse(source), module_name="law", file_path="law.qvr")
    laws = [test for test in expansion.module.tests if test.kind == "property"]
    checked = check_module(expansion.module, "law.qvr")
    return list(qvr_outcomes(checked, laws).items())


def test_the_core_family_and_the_inclusion_are_generated() -> None:
    module = compose_deductions(parse(SOURCE))
    (family,) = [
        statement
        for statement in module.statements
        if isinstance(statement, QiecFamilyDecl)
        and statement.name == "CCGCore.at_int.Item"
    ]
    assert [constructor.name for constructor in family.constructors] == [
        "CCGCore.at_int.S",
        "CCGCore.at_int.NP",
        "CCGCore.at_int.N",
        "CCGCore.at_int.Fwd",
        "CCGCore.at_int.Bwd",
        "CCGCore.at_int.span",
    ]
    names = {
        statement.name
        for statement in module.statements
        if isinstance(statement, QiecComputationDecl)
    }
    assert "Grammar.include.CCGCore" in names
    (deriving,) = [
        statement
        for statement in module.statements
        if isinstance(statement, DerivingDecl)
    ]
    assert deriving.family == "CCGCore.at_int.Item"
    (grammar,) = [
        statement
        for statement in module.statements
        if isinstance(statement, DeductionDecl)
    ]
    assert [item.morphisms for item in grammar.deriving] == [("Grammar.algebra0",)]
    assert all(not core.deriving for core in grammar.cores)


def test_composing_twice_generates_nothing_more() -> None:
    once = compose_deductions(parse(SOURCE))
    assert compose_deductions(once) is once


def test_the_generated_naturality_law_holds() -> None:
    assert _laws(SOURCE) == [(LAW, "passed")]


def test_the_law_fails_when_the_extension_reifies_a_core_constructor_otherwise() -> (
    None
):
    override = SOURCE.replace(
        '    let barks <- lexeme("Words.barks", "barks")\n',
        '    let barks <- lexeme("Words.barks", "barks")\n'
        '    let np <- atom("Grammar.NP", "N")\n',
    ).replace("SeqCons(barks, SeqNil))))", "SeqCons(barks, SeqCons(np, SeqNil)))))")
    assert _laws(override) == [(LAW, "failed")]


def test_a_fold_missing_an_extension_constructor_is_refused() -> None:
    missing = SOURCE.replace(
        '    let barks <- lexeme("Words.barks", "barks")\n'
        "    return Morph(SeqCons(the, SeqCons(dog, SeqCons(barks, SeqNil))))",
        "    return Morph(SeqCons(the, SeqCons(dog, SeqNil)))",
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        expand_meta(parse(missing), module_name="law", file_path="law.qvr")
    message = str(caught.value)
    assert "has no algebra for constructor Grammar.barks" in message
    assert "which lexicon module Words introduces" in message


def test_a_fold_missing_a_core_constructor_is_refused() -> None:
    missing = SOURCE.replace(
        '    let bwd <- pair("CCGCore.Bwd", "Under")\n', ""
    ).replace(
        "SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqNil)))",
        "SeqCons(fwd, SeqCons(span, SeqNil))",
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        expand_meta(parse(missing), module_name="law", file_path="law.qvr")
    message = str(caught.value)
    assert "has no algebra for constructor Grammar.Bwd" in message
    assert "which deduction signature CCGCore introduces" in message


def test_an_extension_without_its_own_morphism_inherits_the_core_fold() -> None:
    inherited = SOURCE.replace(" deriving (Quote[Category via words_quote])", "")
    with pytest.raises(QiecDiagnosticError, match="constructor Grammar.the"):
        expand_meta(parse(inherited), module_name="law", file_path="law.qvr")


def test_extension_first_inhabits_a_core_sort() -> None:
    """Only the extension can form a forward category with a mark."""
    source = """
object Token : FinSet 1

family Mode : Type deriving (Eq)
    constructor Named : Mode

family Category : Type deriving (Eq)
    constructor Atom : Category
    constructor Forward : Mode, Category -> Category

meta define base : Morph !{} =
    let s = MorphClause("Marked.S", ValueCall("Atom", SeqNil))
    let f = MorphClause("Marked.Fwd", ValueCall("Forward", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    return Morph(SeqCons(s, SeqCons(f, SeqNil)))

deduction signature Marked deriving (Quote[Category, Mode via base])
    sorts
        Mark : object
    atoms S
    constructor Fwd : Mark, Item -> Item

meta define names : Morph !{} =
    return Morph(SeqCons(MorphClause("Concrete.Star", ValueCall("Named", SeqNil)), SeqNil))

deduction Concrete : Token -> Token deriving (Quote[Category, Mode via names])
    extends Marked
    atoms Star : Mark
"""
    assert _laws(source) == [
        (
            "quote of Marked.Item is natural along its inclusion into Concrete.Item",
            "passed",
        )
    ]
