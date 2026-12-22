"""Compare shared reverse plans on both targets with native autograd."""

import pytest
import torch

pytest.importorskip("wasmtime")
from quivers.qiec._tensor_plan import TensorCompileError, _Expr, build_plan
from quivers.qiec._tensor_torch import emit
from quivers.targets._prepare import Prepared
from quivers.targets._pullback import pullback
from quivers.targets.wasm._module import link
from tests.qiec.test_wasm import Engine
from tests.qiec.test_bernoulli_authored_handlers import _checked, _entry


@pytest.fixture(scope="module")
def module():
    return _checked()


def compare(module, roots, output, fn, values):
    args = tuple(roots.values())
    program = Prepared(
        "subject",
        (),
        _entry(module).origin,
        tuple(roots.items()),
        args,
        build_plan(args, output),
    )
    compiled = pullback(program)
    engine = Engine(link({"vjp": compiled}, module, 8 * 1024**2))
    args = tuple(values.values())
    expected = fn(*args)
    seed = torch.linspace(-1.0, 1.0, expected.numel(), dtype=torch.float64).reshape_as(
        expected
    )
    expected.backward(seed)
    result = engine.call(
        "vjp",
        {k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in values.items()}
        | {"cotangent": seed},
    )
    assert isinstance(result, dict)
    torch.testing.assert_close(result["value"], expected)
    native = emit(compiled.tree, reference=False, real_input=0)(*args, seed)
    for name, v in values.items():
        if isinstance(v, torch.Tensor) and v.requires_grad:
            torch.testing.assert_close(result["gradient"][name], v.grad)
            grad = native.values[native.labels.index("gradient")]
            torch.testing.assert_close(grad.values[grad.labels.index(name)], v.grad)


def data(x):
    return (
        torch.arange(1, 1 + torch.Size(x.shape).numel(), dtype=torch.float64)
        .reshape(x.shape)
        .requires_grad_()
    )


def test_broadcast_interior(module):
    x = _Expr("parameter", (2, 1, 3, 1))
    y = _Expr("parameter", (4, 3, 5))
    z = _Expr("mul_real", (2, 4, 3, 5), (x, y))
    compare(module, dict(x=x, y=y), z, torch.mul, dict(x=data(x), y=data(y)))


@pytest.mark.parametrize(
    "op", ["amin", "amax", "mean", "softmax_axis", "log_softmax_axis", "mapped_sum"]
)
def test_rows(module, op):
    x = _Expr("parameter", (3, 4, 5))
    axis = 1 if op == "mapped_sum" else -1
    fn = {
        "amin": torch.amin,
        "amax": torch.amax,
        "mean": torch.mean,
        "softmax_axis": torch.softmax,
        "log_softmax_axis": torch.log_softmax,
        "mapped_sum": torch.sum,
    }[op]
    shape = x.shape if "softmax" in op else (3, 5) if axis == 1 else (3, 4)
    z = _Expr(op, shape, (x,))
    values = data(x).detach().remainder(3).requires_grad_()
    compare(module, dict(x=x), z, lambda a: fn(a, dim=axis), dict(x=values))


def test_repeated_per_batch_index(module):
    x = _Expr("parameter", (2, 3, 4, 5))
    i = _Expr("parameter", (4,), kind="integer")
    z = _Expr("mapped_select", (2, 4, 4, 5), (x, i))
    compare(
        module,
        dict(x=x, i=i),
        z,
        lambda a, b: a.index_select(1, b),
        dict(x=data(x), i=torch.tensor([1, 0, 1, 1])),
    )


def test_split_column(module):
    x = _Expr("parameter", (4, 3))
    y = _Expr("parameter", (3, 3))
    z = _Expr("concat_first", (7, 3), (x, y))
    cut = _Expr("slice_first", (5, 3), (z,), 1)
    col = _Expr("fixed_column", (5,), (cut,), 1)
    compare(
        module,
        dict(x=x, y=y),
        col,
        lambda a, b: torch.cat([a, b])[1:6, 1],
        dict(x=data(x), y=data(y)),
    )


@pytest.mark.parametrize("slot", [0, 1, 4, -1])
def test_cache_update(module, slot):
    x = _Expr("parameter", (2, 4, 3))
    update = _Expr("parameter", (2, 1, 3))
    index = _Expr("metadata", (), kind="integer")
    z = _Expr("structure:write", x.shape, (x, index, update), 1)

    def write(a, b, i):
        if not 0 <= i < 4:
            return a + 0 * b
        new = a.clone()
        new[:, i : i + 1] = b
        return new

    compare(
        module,
        dict(x=x, update=update, index=index),
        z,
        write,
        dict(x=data(x), update=data(update), index=slot),
    )


def test_reshape_preserves_element_count():
    x = _Expr("parameter", (3, 4))
    with pytest.raises(TensorCompileError):
        build_plan((x,), _Expr("reshape", (2, 5), (x,)))


@pytest.mark.parametrize(
    "op",
    """
expm1 log2 log10 sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh
relu6 silu mish softsign logsigmoid elu selu gelu
floor ceil round trunc square sign erf erfc abs_real reciprocal rsqrt
""".split(),
)
def test_math(module, op):
    values = [-16.0, -6.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 6.0, 10.0, 20.0, 40.0]
    if op in ("atanh", "asin", "acos"):
        values = [-0.9, -0.1, 0.0, 0.5, 0.95]
    if op in ("rsqrt", "log2", "log10", "acosh"):
        values = [1.01, 1.3, 2.0, 5.0, 50.0]
    if op == "reciprocal":
        values.remove(0.0)
    f = getattr(torch.nn.functional, op, None) or getattr(
        torch, "abs" if op == "abs_real" else op
    )
    x = _Expr("parameter", (len(values),))
    compare(
        module,
        {"x": x},
        _Expr(op, x.shape, (x,)),
        f,
        {"x": torch.tensor(values, dtype=torch.float64, requires_grad=True)},
    )


@pytest.mark.parametrize("op", ["min_real", "max_real"])
def test_ties(module, op):
    x, y = _Expr("parameter", (2, 1)), _Expr("parameter", (2,))
    cmp = torch.le if op == "min_real" else torch.ge
    compare(
        module,
        {"x": x, "y": y},
        _Expr(op, (2, 2), (x, y)),
        lambda a, b: torch.where(cmp(a, b), a, b),
        {"x": data(x), "y": data(y)},
    )


def test_gate_from_checked_source():
    from quivers.dsl import loads
    from quivers.targets.wasm import Export

    p = loads("""
define gate(x : Real[Fin 9]) : Real[Fin 9] !{} =
    return for i : Fin 9. silu(x[i]) * gelu(x[i]) + tanh(x[i])
""")
    e = Engine(
        p.compile_wasm(
            [Export("gate", mode="vjp"), Export("gate", mode="runtime", alias="direct")]
        )
    )
    x = torch.linspace(-5.0, 5.0, 9, dtype=torch.float64, requires_grad=True)
    target = torch.nn.functional.silu(x) * torch.nn.functional.gelu(x) + torch.tanh(x)
    seed = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)
    target.backward(seed)
    result = e.call("gate", dict(x=x.detach(), cotangent=seed))
    torch.testing.assert_close(result["value"], target)
    torch.testing.assert_close(e.call("direct", dict(x=x.detach())), target)
    torch.testing.assert_close(result["gradient"]["x"], x.grad)


@pytest.mark.parametrize(
    "op,status,x",
    [
        ("acos", 22, 2.0),
        ("log10", 22, -1.0),
        ("atanh", 22, -2.0),
        ("rsqrt", 5, -1.0),
        ("reciprocal", 4, 0.0),
    ],
)
def test_math_domain(module, op, status, x):
    arg = _Expr("parameter", (2,))
    tree = build_plan((arg,), _Expr(op, (2,), (arg,)))
    program = Prepared(
        "subject", (), _entry(module).origin, (("x", arg),), (arg,), tree
    )
    engine = Engine(link({"check": program}, module, 8 * 1024**2))
    engine.call("check", dict(x=[0.5, x]), failure=status)
    with pytest.raises((ValueError, ZeroDivisionError)):
        emit(tree, reference=False, real_input=0)(torch.tensor([0.5, x]))


@pytest.mark.parametrize("op", ["lgamma", "digamma"])
def test_gamma(module, op):
    values = torch.tensor(
        [
            -42.5,
            -6.001,
            -5.9,
            -1.5,
            -0.25,
            -0.01,
            0.001,
            0.1,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            8.0,
            10.0,
            14.0,
            1e4,
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    arg = _Expr("parameter", tuple(values.shape))
    compare(
        module,
        dict(x=arg),
        _Expr(op, arg.shape, (arg,)),
        getattr(torch, op),
        dict(x=values),
    )


@pytest.mark.parametrize("name", ["prefix_exclusive", "suffix_exclusive"])
@pytest.mark.parametrize("shape", [(1,), (2, 3, 4)])
def test_exclusive_sum(module, name, shape):
    arg = _Expr("parameter", shape)

    def reference(x):
        if name == "prefix_exclusive":
            return x.cumsum(-1) - x
        return x.flip(-1).cumsum(-1).flip(-1) - x

    compare(
        module, dict(x=arg), _Expr(name, shape, (arg,)), reference, dict(x=data(arg))
    )
