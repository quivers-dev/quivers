"""Prepared tensor entries used by the language model packages."""

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec._tensor_compile import TensorCompileError
from quivers.qiec.evaluator import RuntimeRecord


GUARDS = """
define sum_reduction(positions : Real[Fin 3], position : Real[Fin 1]) : Real[Fin 1] !{} =
    return for j : Fin 1. sum(positions)

define comparison_guard(positions : Real[Fin 3], position : Real[Fin 1]) : Real[Fin 3] !{} =
    return select(positions[0] < 2.0, positions, positions * 2.0)

define amax_guard(positions : Real[Fin 3], position : Real[Fin 1]) : Real[Fin 3] !{} =
    let latest = amax(for i : Fin 3. positions[i])
    return select(latest < 2.0, positions, positions * 2.0)

define unguarded(positions : Real[Fin 3], position : Real[Fin 1]) : Real[Fin 3] !{} =
    return positions * 2.0

define append(positions : Real[Fin 3], position : Real[Fin 1]) : Real[Fin 3] !{} =
    return select(amax(positions) < position[0], positions + position[0], positions)
"""


@pytest.mark.parametrize("value", [0.0, 1.0, 2.0, 3.0])
def test_prepared_guards_agree_at_and_around_ties(value):
    p = loads(GUARDS)
    x = torch.tensor([value, 1.0, 1.0], dtype=torch.float64, requires_grad=True)
    pos = x.new_tensor([2.0])
    for name in (
        "sum_reduction",
        "comparison_guard",
        "amax_guard",
        "unguarded",
        "append",
    ):
        y = p.compile_tensor(name)(x, pos)
        torch.testing.assert_close(y, p.run(name, x, pos).value)
    if value >= 2:
        torch.testing.assert_close(y, x)


@pytest.mark.parametrize("op", ["sum", "prod", "amax", "amin"])
@pytest.mark.parametrize("body", ["x", "for i : Fin 3. x[i]"])
def test_static_reductions_preserve_reverse_mode(op, body):
    p = loads(f"""
define reduce(x : Real[Fin 3]) : Real[Fin 2] !{{}} =
    return for j : Fin 2. {op}({body})
""")
    x = torch.tensor([0.0, 2.0, 2.0], dtype=torch.float64, requires_grad=True)
    y = p.compile_tensor("reduce")(x)
    reference = p.run("reduce", x).value
    assert isinstance(y, torch.Tensor) and isinstance(reference, torch.Tensor)
    torch.testing.assert_close(y, reference)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), x), torch.autograd.grad(reference.sum(), x)
    )


RECORDS = """
family A : Type = {gain : Real[Fin 2], up : Real[Fin 2, Fin 2]}
family B : Type = {left : A, right : A}

define f(p : B, x : Real[Fin 1, Fin 2]) : Real[Fin 1, Fin 2] !{} =
    return matmul(x, p.left.up) + matmul(x, p.right.up)

define h(p : A, x : Real[Fin 1, Fin 2]) : Real[Fin 1, Fin 2] !{} =
    return matmul(x, p.up)

define g(a : Real[Fin 2, Fin 2], gain : Real[Fin 2], x : Real[Fin 1, Fin 2]) : Real[Fin 1, Fin 2] !{} =
    let q : A = {gain = gain, up = a}
    h(q, x)

define n(a : Real[Fin 2, Fin 2], gain : Real[Fin 2], x : Real[Fin 1, Fin 2]) : Real[Fin 1, Fin 2] !{} =
    let q : A = {gain = gain, up = a}
    let p : B = {left = q, right = q}
    f(p, x)
"""


def test_nested_record_inputs_and_intermediates():
    p = loads(RECORDS)
    a = torch.eye(2, dtype=torch.float64, requires_grad=True)
    x = torch.tensor([[2.0, -3.0]], dtype=a.dtype, requires_grad=True)
    gain = x[0].detach()
    q = {"up": a, "gain": gain}
    record = RuntimeRecord(labels=("gain", "up"), values=(gain, a))
    pair = RuntimeRecord(labels=("left", "right"), values=(record, record))
    for name, inputs, machine in (
        ("f", ({"right": q, "left": q}, x), (pair, x)),
        ("h", (q, x), (record, x)),
        ("g", (a, gain, x), (a, gain, x)),
        ("n", (a, gain, x), (a, gain, x)),
    ):
        y = p.compile_tensor(name)(*inputs)
        reference = p.run(name, *machine).value
        assert isinstance(y, torch.Tensor) and isinstance(reference, torch.Tensor)
        torch.testing.assert_close(y, reference)
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), (a, x)),
            torch.autograd.grad(reference.sum(), (a, x)),
        )
    f = p.compile_tensor("f")
    for bad, field in (({"up": a}, "gain"), ({**q, "bias": a}, "bias")):
        with pytest.raises(TypeError, match=rf"<source>:\d+: f.*p.right.*{field}"):
            f({"left": q, "right": bad}, x)


FUNCTIONS = """
family Rows : Type = Real[Fin 1, Fin 2]

define branch(w : Real[Fin 2, Fin 2], x : Rows) : Rows !{} =
    return relu(matmul(x, w))

define sum_rows(x : Rows, u : Rows) : Rows !{} =
    return x + u

define residual[P : Type, X : Type](inner : P * X -> X !{}, combine : X * X -> X !{}, p : P, x : X) : X !{} =
    let u <- inner(p, x)
    combine(x, u)

define top_functions(w : Real[Fin 2, Fin 2], x : Rows) : Rows !{} =
    residual[Real[Fin 2, Fin 2], Rows](branch, sum_rows, w, x)

define local_functions(w : Real[Fin 2, Fin 2], x : Rows) : Rows !{} =
    residual[Real[Fin 2, Fin 2], Rows](inner, plus, w, x)
where
    define inner(q : Real[Fin 2, Fin 2], r : Rows) : Rows !{} =
        branch(q, r)
    define plus(r : Rows, u : Rows) : Rows !{} =
        sum_rows(r, u)

define first_order(w : Real[Fin 2, Fin 2], x : Rows) : Rows !{} =
    let u <- branch(w, x)
    sum_rows(x, u)
"""


def test_statically_known_functions_use_the_checked_specialization():
    p = loads(FUNCTIONS)
    w = torch.tensor([[1.0, 2.0], [0.0, 3.0]], dtype=torch.float64, requires_grad=True)
    x = torch.tensor([[-1.0, 2.0]], dtype=w.dtype, requires_grad=True)
    for name in ("first_order", "local_functions", "top_functions"):
        reference = p.run(name, w, x).value
        y = p.compile_tensor(name)(w, x)
        assert isinstance(y, torch.Tensor) and isinstance(reference, torch.Tensor)
        torch.testing.assert_close(y, reference)
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), (w, x)),
            torch.autograd.grad(reference.sum(), (w, x)),
        )


def test_dynamic_function_selection_is_located():
    p = loads("""
family Row : Type = Real[Fin 2]

define choose(x : Row) : (Row -> Row !{}) !{} =
    if x[0] > 0.0 then
        return a -> a + a
    else
        return a -> a * a

define dispatch(x : Row) : Row !{} =
    let f <- choose(x)
    f(x)
""")
    with pytest.raises(TensorCompileError, match=r"<source>:\d+: dispatch") as reason:
        p.compile_tensor("dispatch")
    assert "Lambda" not in str(reason.value)
    assert "LetRec" not in str(reason.value)


def test_nontensor_record_leaf_is_located():
    p = loads("""
family Row : Type = Real[Fin 2]
family Params : Type = {gain : Row, transform : Row -> Row !{}}

define use(p : Params, x : Row) : Row !{} =
    return x * p.gain
""")
    with pytest.raises(TensorCompileError, match=r"<source>:\d+: use.*p.transform"):
        p.compile_tensor("use")
