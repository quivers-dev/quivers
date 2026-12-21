"""Exercise the numerical plan independently of backend selection."""

from dataclasses import replace
import json

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec import _tensor_compile, _tensor_torch
from quivers.qiec._tensor_plan import (
    POINTWISE,
    TensorCompileError,
    _Expr,
    build_plan,
)
from tests.qiec.tensor_example import SOURCE, case


EMBEDDINGS = """
define embed(ids : Int[Fin 3], table : Real[Fin 5, Fin 2]) : Real[Fin 3, Fin 2] !{} =
    return for i : Fin 3. table[ids[i]]

define prefix(ids : Int[Fin 3, Fin 2], table : Real[Fin 5, Fin 2]) : Real[Fin 3, Fin 2] !{} =
    let first <- embed(for i : Fin 3. ids[i, 0], table)
    let second <- embed(for i : Fin 3. ids[i, 1], table)
    return second + first + first

define column(x : Real[Fin 3, Fin 2]) : Real[Fin 3] !{} =
    return for i : Fin 3. x[i, 1]
"""


@pytest.fixture(scope="module")
def program():
    return loads(EMBEDDINGS)


@pytest.fixture
def plans(monkeypatch):
    captured = []

    def emit(plan, **kwargs):
        captured.append(plan)
        return _tensor_torch.emit(plan, **kwargs)

    monkeypatch.setattr(_tensor_compile, "_emit", emit)
    return captured


def test_bindings_precede_uses_in_source_order(program, plans):
    run = program.compile_tensor("prefix")
    (plan,) = plans
    assert [(x.op, x.args) for x in plan.nodes] == [
        ("parameter", ()),
        ("parameter", ()),
        ("fixed_column", (0,)),
        ("select_rows", (1, 2)),
        ("fixed_column", (0,)),
        ("select_rows", (1, 4)),
        ("add_real", (5, 3)),
        ("add_real", (6, 3)),
    ]
    assert [plan.nodes[i].number for i in (2, 4)] == [0, 1]
    assert json.loads(plan.dump())["result"] == 7
    for ids in (torch.tensor([[0, 4, 4], [1, 4, 0]]).T, torch.full((3, 2), 1)):
        table = torch.randn(2, 5, dtype=torch.float64).T.requires_grad_()
        first, second = table[ids[:, 0]], table[ids[:, 1]]
        expected = second + first + first
        actual = run(ids, table)
        torch.testing.assert_close(actual, expected)
        seed = torch.arange(6, dtype=actual.dtype).reshape_as(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, table, seed),
            torch.autograd.grad(expected, table, seed),
        )
    assert len(plans) == 1


@pytest.mark.parametrize("bad", [-1, 5, 2**32, 2**63 - 1])
def test_lookup_checks_full_width_indices(program, bad):
    ids = torch.zeros((3, 2), dtype=torch.long)
    ids[1, 0] = bad
    with pytest.raises((IndexError, RuntimeError)):
        program.compile_tensor("prefix")(ids, torch.randn(5, 2))


def test_column_owns_its_storage(program):
    x = torch.arange(6.0).reshape(2, 3).T.requires_grad_()
    y = program.compile_tensor("column")(x)
    torch.testing.assert_close(y, x[:, 1])
    assert y.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), x)[0], torch.tensor([[0.0, 1.0]] * 3)
    )


@pytest.mark.parametrize("rows,col", [(2, 1), (3, 2), (3, -1)])
def test_no_rewrite_for_prefix_or_invalid_column(rows, col):
    from quivers.qiec._tensor_lower import _gather, _lift, _literal

    x = _Expr("parameter", (3, 2))
    i = _Expr("axis", (), number=rows)
    with pytest.raises(TensorCompileError):
        _lift(i, _gather(_gather(x, i), _literal(col)))


def test_independent_strict_root_and_product_fields():
    x = _Expr("parameter", (2, 2))
    ids = _Expr("parameter", (2,), kind="integer")
    lookup = _Expr("select_rows", (2, 2), (x, ids))
    product = _Expr("record", (), (x, x), labels=("left", "right"))
    plan = build_plan((x, ids), product, (lookup,))
    assert plan.strict == (2,)
    assert plan.schedule(False) == ((2, (0, 1)), (3, (0, 0)))
    run = _tensor_torch.emit(plan, reference=False, real_input=0)
    with pytest.raises((IndexError, RuntimeError)):
        run(torch.randn(2, 2), torch.tensor([0, 2]))
    with pytest.raises(TensorCompileError):
        replace(
            plan, nodes=(*plan.nodes[:-1], replace(plan.nodes[-1], labels=("x", "x")))
        )


@pytest.mark.parametrize(
    "change",
    [
        dict(args=(1,)),
        dict(args=(-1,)),
        dict(args=(False,)),
        dict(args=()),
        dict(kind="truth"),
        dict(host=True),
        dict(shape=(1,)),
        dict(shape=(0,)),
        dict(number=2),
        dict(number=True),
        dict(op="axis"),
        dict(labels=("x",)),
    ],
)
def test_reject_malformed_instruction(change):
    x = _Expr("parameter", (3, 2))
    plan = build_plan((x,), _Expr("fixed_column", (3,), (x,), 1))
    with pytest.raises(TensorCompileError):
        replace(plan, nodes=(plan.nodes[0], replace(plan.nodes[1], **change)))


def test_reject_malformed_region():
    x = _Expr("parameter", (3, 2))
    plan = build_plan((x,), x)
    for change in (dict(input_count=2), dict(strict=(1,)), dict(result=-1)):
        with pytest.raises(TensorCompileError):
            replace(plan, **change)
    with pytest.raises(TensorCompileError):
        build_plan((), x)
    with pytest.raises(TensorCompileError):
        build_plan((x, x), x)


def test_both_normalization_policies_in_one_plan(plans):
    loads(SOURCE).compile_tensor("probabilities", static_arguments=("a=3", "b=5"))
    (plan,) = plans
    assert plan.nodes[plan.result].op == "masked_softmax"
    assert plan.schedule(False) == ((plan.result, (0, 1)),)
    assert "exp" in {plan.nodes[i].op for i, _ in plan.schedule(True)}
    x = torch.randn(3, 5, dtype=torch.float64)
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[0] = False
    expected = x.softmax(-1).masked_fill(~mask, 0)
    for reference in (True, False):
        run = _tensor_torch.emit(plan, reference=reference, real_input=0)
        torch.testing.assert_close(run(x, mask), expected)


def test_fused_decoder_plan(plans):
    assert POINTWISE == _tensor_torch._POINTWISE.keys()
    spec, _ = case(16, 64, 4, 2, 16, 128)
    model = loads(SOURCE)
    model.compile_tensor("transform", static_arguments=spec)
    (plan,) = plans
    ops = [x.op for x in plan.nodes]
    assert ops.count("attention") == 1
    assert ops.count("rms") == 2
    assert ops.count("select_rows") == 2
    assert "exp" not in ops


def test_literal_and_metadata_are_distinct_from_scalar_tensors():
    x = _Expr("parameter", (3,))
    flag = _Expr("metadata", (), kind="truth")
    test = _Expr("host:not", (), (flag,))
    mask = _Expr("structure:mask", (), (x, test))
    plan = build_plan(
        (x, flag), _Expr("record", (), (test, mask), labels=("flag", "mask"))
    )
    assert [(a.kind, a.shape, a.host) for a in plan.nodes[1:4]] == [
        ("truth", (), True),
        ("truth", (), True),
        ("truth", (), False),
    ]
    run = _tensor_torch.emit(plan, reference=False, real_input=0)
    for value in (True, False):
        result = run(torch.ones(3), value)
        assert result.field("flag") is (not value)
        torch.testing.assert_close(result.field("mask"), torch.tensor(not value))


@pytest.mark.parametrize(
    "op,shape",
    [
        ("matmul", (3, 3)),
        ("add_real", (3, 2)),
        ("select_rows", (2, 2)),
        ("masked_softmax", (3, 2)),
        ("attention", (3, 2)),
    ],
)
def test_bad_signatures_fail_before_emission(op, shape):
    x = _Expr("parameter", (3, 2))
    y = _Expr("parameter", (4, 3))
    with pytest.raises(TensorCompileError):
        build_plan((x, y), _Expr(op, shape, (x, y)))


def test_equal_expressions_are_not_merged_across_bindings():
    x = _Expr("parameter", (4,))
    a = _Expr("copy", x.shape, (x,))
    b = _Expr("copy", x.shape, (x,))
    plan = build_plan((x,), _Expr("record", (), (a, b, a), labels=("a", "b", "c")))
    assert plan.nodes[plan.result].args == (1, 2, 1)
    run = _tensor_torch.emit(plan, reference=False, real_input=0)
    result = run(torch.ones(4))
    assert result.field("a") is result.field("c")
    assert result.field("a").data_ptr() != result.field("b").data_ptr()


def test_single_row_projections_preserve_gradients():
    x = _Expr("parameter", (1, 7))
    w = _Expr("parameter", (7, 5))
    dot = _Expr("matmul", (1, 5), (x, w))
    plan = build_plan((x, w), _Expr("relu", dot.shape, (dot,)))
    inputs = (
        torch.randn(1, 14, dtype=torch.float64)[:, ::2].requires_grad_(),
        torch.randn(5, 7, dtype=torch.float64).T.requires_grad_(),
    )
    expected = (inputs[0] @ inputs[1]).relu()
    cotangent = torch.randn_like(expected)
    vjp = torch.autograd.grad(expected, inputs, cotangent)
    for reference in (True, False):
        run = _tensor_torch.emit(plan, reference=reference, real_input=0)
        ops = [n.target for n in run.__self__.graph.nodes]
        assert (torch.mm in ops) == (not reference)
        assert ("relu" in ops) == (not reference)
        y = run(*inputs)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(y, inputs, cotangent), vjp, rtol=0, atol=0
        )
