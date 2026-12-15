"""Binder-aware invariants for the shared let-expression traversal."""

from __future__ import annotations

from typing import cast

from quivers.dsl.ast_nodes.axes import (
    LetAxisBinder,
    LetExprReduction,
    LetExprTabulation,
)
from quivers.dsl.ast_nodes import (
    LetExprBinOp,
    LetExprBool,
    LetExprCall,
    LetExprCaseBranch,
    LetExprCaseValue,
    LetExprFactor,
    LetExprHole,
    LetExprIndex,
    LetExprInjection,
    LetExprLambda,
    LetExprList,
    LetExprLiteral,
    LetExprImaginary,
    LetExprMethodCall,
    LetExprNode,
    LetExprProjection,
    LetExprRecord,
    LetExprRecordField,
    LetExprString,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprUnit,
    LetExprVar,
    LetFactorBinder,
    QiecAnnotatedValue,
    QiecConstructorValue,
    QiecQuotation,
    QiecTypeName,
    TypeName,
)
import pytest

from quivers.dsl.let_expr_traversal import (
    free_let_callees,
    free_let_names,
    let_expr_children,
    map_let_expr,
    substitute_let_expr,
)


def _var(name: str) -> LetExprVar:
    return LetExprVar(name=name)


def test_call_callee_respects_the_current_binder_scope() -> None:
    expression = LetExprLambda(
        param="f",
        body=LetExprCall(func="f", args=(_var("x"),)),
    )
    assert free_let_names(expression, include_callees=True) == ("x",)


def test_lambda_substitution_renames_a_capturing_binder() -> None:
    expression = LetExprLambda(param="y", body=_var("x"))
    replaced = substitute_let_expr(expression, {"x": _var("y")})

    assert isinstance(replaced, LetExprLambda)
    assert replaced.param == "y_1"
    assert replaced.body == _var("y")
    assert free_let_names(replaced) == ("y",)


def test_factor_substitution_renames_a_capturing_binder() -> None:
    expression = LetExprFactor(
        binders=(LetFactorBinder(var="i", index=TypeName(name="Items")),),
        body=_var("x"),
    )
    replaced = substitute_let_expr(expression, {"x": _var("i")})

    assert isinstance(replaced, LetExprFactor)
    assert replaced.binders[0].var == "i_1"
    assert replaced.body == _var("i")
    assert free_let_names(replaced) == ("i",)


def test_every_expanded_surface_variant_has_an_explicit_traversal_case() -> None:
    leaf = _var("x")
    samples: tuple[LetExprNode, ...] = (
        LetExprLiteral(value=1, integral=True),
        LetExprImaginary(value=2.5),
        LetExprBool(value=True),
        LetExprUnit(),
        leaf,
        LetExprString(value="x"),
        LetExprBinOp(op="+", left=leaf, right=leaf),
        LetExprUnaryOp(op="-", operand=leaf),
        LetExprCall(func="f", args=(leaf,)),
        LetExprIndex(array=leaf, indices=(leaf,)),
        LetExprList(items=(leaf,)),
        LetExprTuple(items=(leaf, leaf)),
        LetExprLambda(param="x", body=leaf),
        LetExprFactor(
            binders=(LetFactorBinder(var="i", index=TypeName(name="Items")),),
            body=leaf,
        ),
        LetExprMethodCall(receiver=leaf, method="value", args=(leaf,)),
        LetExprHole(name="goal"),
        LetExprRecord(fields=(LetExprRecordField(label="field", value=leaf),)),
        LetExprProjection(record=leaf, label="field"),
        LetExprInjection(label="chosen", payload=leaf),
        LetExprCaseValue(
            branches=(LetExprCaseBranch(label="chosen", binder="payload", body=leaf),)
        ),
        QiecAnnotatedValue(value=leaf, type_expr=QiecTypeName(name="Box")),
        LetExprTabulation(
            binders=(LetAxisBinder(name="w", axis=QiecTypeName(name="World")),),
            body=leaf,
        ),
        LetExprReduction(
            operator="sum",
            binders=(LetAxisBinder(name="w", axis=QiecTypeName(name="World")),),
            body=leaf,
        ),
        QiecConstructorValue(
            constructor="Box",
            fields=(leaf,),
            static_arguments=(QiecTypeName(name="Box"),),
        ),
    )
    surface_variants = {
        variant
        for variant in LetExprNode.__subclasses__()
        if variant.__module__.startswith("quivers.dsl.ast_nodes")
    }

    # Notation elaboration resolves the host expressions in a quotation
    # before the generic let-expression traversal reads its result.
    with pytest.raises(TypeError, match="QiecQuotation"):
        let_expr_children(QiecQuotation())
    assert {type(sample) for sample in samples} == surface_variants - {QiecQuotation}
    for sample in samples:
        let_expr_children(sample)
        substitute_let_expr(sample, {"unused": leaf}, callees={"unused": "g"})
        free_let_callees(sample)
        assert map_let_expr(sample, lambda node: node) == sample
        renamed = map_let_expr(
            sample,
            lambda node: node.with_(name="y") if isinstance(node, LetExprVar) else node,
        )
        assert "x" not in free_let_names(renamed)


@pytest.mark.parametrize(
    "operation",
    [
        let_expr_children,
        lambda node: map_let_expr(node, lambda inner: inner),
        free_let_callees,
        lambda node: substitute_let_expr(node, {}),
    ],
)
def test_a_node_outside_the_let_expression_union_raises_by_name(operation) -> None:
    stray = cast(LetExprNode, LetFactorBinder(var="i", index=TypeName(name="I")))
    with pytest.raises(TypeError, match="LetFactorBinder"):
        operation(stray)


def test_a_field_path_is_free_exactly_when_its_head_is() -> None:
    # a lambda's parameter binds the paths of fields read through it, as
    # substitution reads them; a path through a free head stays free
    expression = LetExprLambda(
        param="w",
        body=LetExprCall(func="f", args=(_var("w.copy.x"), _var("p.stop"))),
    )
    assert free_let_names(expression) == ("p.stop",)
    assert free_let_names(_var("w.copy"), bound=frozenset({"w"})) == ()


def test_callee_substitution_renames_free_callees_only() -> None:
    expression = LetExprList(
        items=(
            LetExprCall(func="f", args=(_var("f"),)),
            LetExprLambda(param="f", body=LetExprCall(func="f", args=())),
        )
    )
    replaced = substitute_let_expr(expression, {}, callees={"f": "g"})

    assert isinstance(replaced, LetExprList)
    outer, inner = replaced.items
    assert isinstance(outer, LetExprCall) and outer.func == "g"
    assert outer.args == (_var("f"),)
    assert isinstance(inner, LetExprLambda)
    assert isinstance(inner.body, LetExprCall) and inner.body.func == "f"
    assert free_let_callees(replaced) == ("g",)


def test_callee_substitution_renames_a_capturing_binder() -> None:
    expression = LetExprLambda(param="g", body=LetExprCall(func="f", args=(_var("g"),)))
    replaced = substitute_let_expr(expression, {}, callees={"f": "g"})

    assert isinstance(replaced, LetExprLambda)
    assert replaced.param == "g_1"
    assert replaced.body == LetExprCall(func="g", args=(_var("g_1"),))


def test_a_replacement_expression_callee_stays_free_under_a_lambda() -> None:
    expression = LetExprLambda(param="f", body=_var("x"))
    replacement = LetExprCall(func="f", args=())
    replaced = substitute_let_expr(expression, {"x": replacement})
    assert replaced.param == "f_1"
    assert replaced.body == replacement
    assert free_let_names(replaced, include_callees=True) == ("f",)
