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
