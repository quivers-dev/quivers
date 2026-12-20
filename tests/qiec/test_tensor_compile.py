"""Numerical and refusal tests for the prepared tensor entry point."""

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec._tensor_compile import TensorCompileError
from tests.qiec.tensor_example import SOURCE, case, reference


@pytest.fixture(scope="module")
def model():
    return loads(SOURCE)


def compare(f, g, args):
    values = tuple(x.detach().requires_grad_(x.is_floating_point()) for x in args)
    leaves = [x for x in values if x.requires_grad]
    actual = f(*values)
    expected = g(*values)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    vector = torch.linspace(-1, 1, actual.numel(), dtype=actual.dtype).reshape_as(
        actual
    )

    def grad(result):
        return torch.autograd.grad(result, leaves, vector)

    torch.testing.assert_close(grad(actual), grad(expected), rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("banks", [1, 2, 4])
@pytest.mark.parametrize("width", [3, 5, 6])
def test_compiled_reuse_and_vjps(model, banks, width):
    spec, t = case(5, 7, 4, banks, width, 9)
    f = model.compile_tensor("transform", static_arguments=spec)

    def run(*xs):
        return model.run("transform", *xs, static_arguments=spec).value

    compare(f, run, t.values())
    # Same callable, changed assignment, non-contiguous weights and an empty row.
    t["ix"][1:] = 0
    t["mask"][2] = False
    t["mask"][3, 0] = False
    t["key"] = t["key"].mT.contiguous().mT
    t["x"] = t["x"].flip(0)
    compare(f, run, t.values())
    compare(f, lambda *xs: reference(dict(zip(t, xs, strict=True))), t.values())


def test_dynamic_indices_and_shapes(model):
    spec, t = case(4, 7, 4, 2, 3, 8)
    f = model.compile_tensor("transform", static_arguments=spec)
    for label in (-1, 2):
        t["ix"][1] = label
        with pytest.raises((IndexError, RuntimeError)):
            f(*t.values())
    t["ix"][1] = 0
    with pytest.raises(ValueError):
        f(t["x"][:2], *list(t.values())[1:])
    t["mask"] = t["mask"].double()
    with pytest.raises(ValueError):
        f(*t.values())


def test_fully_masked_normalization(model):
    f = model.compile_tensor("probabilities", static_arguments=("a=2", "b=3"))
    x = torch.tensor(
        [[1e280, -1e280, -1e280], [0.0, 3.0, -2.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    keep = torch.tensor([[False, True, True], [False, False, False]])
    y = f(x, keep)
    torch.testing.assert_close(y, x.new_tensor([[0.0, 0.5, 0.5], [0.0, 0.0, 0.0]]))
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], torch.zeros_like(x))


def test_plain_softmax_and_nonstandard_scale():
    source = """
define attend(u:Real[Fin 5,Fin 4], w:Real[Fin 3,Fin 4], z:Real[Fin 3,Fin 6]) : Real[Fin 5,Fin 6] !{} =
    let logits = matmul(u,transpose(w)) / 2.0
    let prob = softmax(logits, axis=1)
    return matmul(prob,z)
"""
    args = [
        torch.randn(*shape, dtype=torch.float64) for shape in [(5, 4), (3, 4), (3, 6)]
    ]
    for scale in ("2.0", "3.0"):
        p = loads(source.replace("2.0", scale))
        compare(
            p.compile_tensor("attend"), lambda *xs: p.run("attend", *xs).value, args
        )


def test_prefix_gather_and_effects_are_not_elided():
    p = loads("""
instance source : Param
define partial(x:Real[Fin 4]) : Real[Fin 3] !{} =
    return for i : Fin 3. x[i]
define request(x:Real[Fin 4]) : Real[Fin 4] !{source} =
    let w <- perform source.get[Real[Fin 4]]("weight")
    return x * w
""")
    for name in ("partial", "request", "absent"):
        with pytest.raises(TensorCompileError):
            p.compile_tensor(name)
    x = torch.randn(4, dtype=torch.float64)
    torch.testing.assert_close(p.run("partial", x).value, x[:3])


def test_different_denominator_is_preserved():
    # A changed threshold affects rows with two equal visible scores.
    p = loads(SOURCE.replace("s[r] > 0.0", "s[r] > 2.0"))
    spec = ("a=2", "b=3")
    f = p.compile_tensor("probabilities", static_arguments=spec)
    z = torch.zeros(2, 3, dtype=torch.float64)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    compare(
        f,
        lambda *xs: p.run("probabilities", *xs, static_arguments=spec).value,
        (z, mask),
    )
    torch.testing.assert_close(f(z, mask)[0], z.new_tensor([1.0, 1.0, 0.0]))
    with pytest.raises(TensorCompileError):
        p.compile_tensor("transform", static_arguments=case(5, 7, 4, 2, 3, 9)[0])


def test_real_argument_contract(model):
    spec, data = case(5, 7, 4, 2, 3, 9)
    f = model.compile_tensor("transform", static_arguments=spec)
    with pytest.raises(TypeError):
        f(data["x"])
    data["q"] = data["q"].float()
    with pytest.raises(ValueError):
        f(*data.values())
    data["x"] = data["x"].long()
    with pytest.raises(TypeError):
        f(*data.values())


def test_factor_projection_across_a_call():
    p = loads("""
family Matrix : Type = Real[Fin 5, Fin 5]
family Pair : Type = {left : Matrix, right : Matrix}

define combine(pair : Pair) : Matrix !{} =
    return matmul(pair.left, pair.right)

define factored(x : Matrix, u : Matrix, v : Matrix) : Matrix !{} =
    let w <- combine({right=v, left=u})
    return matmul(x, w)
""")
    f = p.compile_tensor("factored")
    xs = [torch.randn(5, 5, dtype=torch.float64) for _ in range(3)]
    compare(f, lambda *args: p.run("factored", *args).value, xs)
    compare(f, lambda x, u, v: x @ (u @ v), xs)


def test_unfused_domain_checks():
    p = loads("""
define ratio(x : Real[Fin 3], d : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. sqrt(x[i]) / d[i]
""")
    ratio = p.compile_tensor("ratio")
    one = torch.ones(3, dtype=torch.float64)
    compare(ratio, lambda *xs: p.run("ratio", *xs).value, (one, one))
    with pytest.raises(ZeroDivisionError):
        ratio(one, torch.zeros_like(one))
    with pytest.raises(ValueError, match="outside its domain"):
        ratio(-one, one)
    with pytest.raises(TypeError):
        ratio(one, None)
    with pytest.raises(TypeError):
        ratio(one.to_sparse(), one)
    with pytest.raises(ValueError, match="same device"):
        ratio(one, one.to("meta"))
