"""Reification along an extension of a signature with binders.

The core of `_binding.SOURCE` declares the binder ``Lam`` and a rule that
matches an abstraction; the extension adds the binder ``Ex``. Items carry
bound variables numbered canonically by binding order, so the core's item
family has a bound-variable constructor, the inclusion keeps every number
and so preserves binding, the copaired fold receives each abstraction with
its bound variable, and the naturality law holds, and fails for an
unnatural override, as for first-order items.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads, parse
from quivers.dsl.ast_nodes import QiecComputationDecl, QiecFamilyDecl
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.meta import expand_meta
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module

from tests.dsl.deductions._binding import SOURCE
from tests._qvr_outcomes import qvr_outcomes

LAW = "quote of Core.Item is natural along its inclusion into Grammar.Item"


def _laws(source: str) -> list[tuple[str, str]]:
    """Each generated law's title and outcome."""
    expansion = expand_meta(parse(source), module_name="law", file_path="law.qvr")
    laws = [test for test in expansion.module.tests if test.kind == "property"]
    checked = check_module(expansion.module, "law.qvr")
    return list(qvr_outcomes(checked, laws).items())


def test_the_core_family_has_its_binder_and_bound_variables() -> None:
    module = compose_deductions(parse(SOURCE))
    (family,) = [
        statement
        for statement in module.statements
        if isinstance(statement, QiecFamilyDecl)
        and statement.name == "Core.at_int_Var_item.Item"
    ]
    constructors = {
        constructor.name: len(constructor.arguments)
        for constructor in family.constructors
    }
    assert constructors["Core.at_int_Var_item.Lam"] == 2
    assert constructors["Core.at_int_Var_item.bound"] == 1
    assert "Core.at_int_Var_item.Every" not in constructors
    names = {
        statement.name
        for statement in module.statements
        if isinstance(statement, QiecComputationDecl)
    }
    assert "Grammar.include.Core" in names


def test_the_naturality_law_holds_for_binding_items() -> None:
    assert _laws(SOURCE) == [(LAW, "passed")]


def test_the_law_fails_when_the_extension_reifies_an_abstraction_otherwise() -> None:
    override = SOURCE.replace(
        "    return Morph(SeqCons(every, SeqCons(ex, SeqCons(bark, SeqCons(someone, SeqNil)))))",
        '    let lam <- node("Grammar.Lam", "abs")\n'
        "    return Morph(SeqCons(lam, SeqCons(every, SeqCons(ex, SeqCons(bark, SeqCons(someone, SeqNil))))))",
    )
    assert _laws(override) == [(LAW, "failed")]


def test_a_fold_missing_the_extensions_binder_is_refused() -> None:
    missing = SOURCE.replace(
        "    return Morph(SeqCons(every, SeqCons(ex, SeqCons(bark, SeqCons(someone, SeqNil)))))",
        "    return Morph(SeqCons(every, SeqCons(bark, SeqCons(someone, SeqNil))))",
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        expand_meta(parse(missing), module_name="law", file_path="law.qvr")
    message = str(caught.value)
    assert "has no algebra for constructor Grammar.Ex" in message
    assert "which deduction signature Quantifiers introduces" in message


def test_a_fold_missing_the_bound_variable_is_refused() -> None:
    missing = SOURCE.replace(
        "SeqCons(lam, SeqCons(bound, SeqNil))", "SeqCons(lam, SeqNil)"
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        expand_meta(parse(missing), module_name="law", file_path="law.qvr")
    assert "has no algebra for constructor Grammar.bound" in str(caught.value)


def test_the_binding_grammar_derives_through_its_binding_rule() -> None:
    deductions = getattr(loads(SOURCE), "deductions")
    assert isinstance(deductions, dict)
    view = deductions["Grammar"](["someone", "barks"])
    items = {repr(item) for item, _ in view.chart.items()}
    # Two derivations of S: the application, and its contraction.
    assert float(view.goal_weight().detach()) == pytest.approx(0.6931471805599453)
    assert any(
        "('App', ('atom', 'bark')" in item and "('atom', 'S')" in item for item in items
    )
