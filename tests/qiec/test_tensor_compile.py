"""Numerical and refusal tests for the prepared tensor entry point."""

import gc
import weakref

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec import _tensor_compile, run_named, ExecutionFailure
from quivers.qiec._tensor_compile import TensorCompileError
from quivers.qiec.numbers import NumberDomain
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
        return model.run("transform", *xs, static_arguments=spec, fuel=100000).value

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


@pytest.mark.parametrize("fails", [False, True])
def test_saved_tensor_hooks_observe_only_the_machine(fails):
    p = loads("""
define ratio(x : Real[Fin 3], d : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. sqrt(x[i]) / d[i]
""")
    x = torch.ones(3, dtype=torch.float64, requires_grad=True)
    p.run("ratio", x, x)
    d = x * 0 if fails else x

    def recorded(fuel):
        saved = []

        def pack(value):
            saved.append(value.shape)
            return value

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda v: v):
            if fails:
                with pytest.raises(ExecutionFailure):
                    p.run("ratio", x, d, fuel=fuel)
            else:
                p.run("ratio", x, d, fuel=fuel)
        return saved

    expected = recorded(10000)
    assert expected
    assert recorded(None) == expected


def test_literal_rounding_precedes_operations():
    p = loads("""
define root(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. x[i] / sqrt(1.00000014)
define tiny(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. x[i] / 1e-50
""")
    x = torch.tensor([-1.0, 3.0, 6.0], dtype=torch.float32)
    numbers = NumberDomain(real="float32")
    expected = run_named(p.qiec, "root", (x,), numbers=numbers, fuel=10000)
    actual = run_named(p.qiec, "root", (x,), numbers=numbers)
    assert torch.equal(actual.value, expected.value)
    assert torch.equal(p.compile_tensor("root")(x), expected.value)
    for fuel in (None, 10000):
        with pytest.raises(ExecutionFailure, match="divides by zero"):
            run_named(p.qiec, "tiny", (x,), numbers=numbers, fuel=fuel)
    tiny = p.compile_tensor("tiny")
    with pytest.raises(ZeroDivisionError):
        tiny(x)
    torch.testing.assert_close(tiny(x.double()), x.double() / 1e-50)


def test_identity_traversal_materializes_independent_rows():
    p = loads("""
define identity(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return x
define copy[n : Nat](x : Real[Fin n, Fin 3]) : Real[Fin n,Fin 3] !{} =
    let ids = for i : Fin n. i
    traverse(ids, i -> identity(x[i]))
""")
    x = torch.randn(3, 4, dtype=torch.float64).mT.requires_grad_()
    spec = ("n=4",)
    expected = p.run("copy", x, static_arguments=spec, fuel=10000).value
    actual = p.run("copy", x, static_arguments=spec).value
    for y in (actual, p.compile_tensor("copy", static_arguments=spec)(x)):
        torch.testing.assert_close(y, expected, check_stride=True)
        assert not y.is_leaf
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), x)[0], torch.ones_like(x)
        )
        with torch.no_grad():
            y.zero_()
        torch.testing.assert_close(x, expected)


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


# The handler resumes the two reads with distinct states. The call between
# requests contains a head traversal and a nested normalization call.
STATE = """
effect Cell[T : Type]
    get : Unit -> T
    put : T -> Unit

handler state[T : Type, A : Type] for Cell[T] : A -> A with (s : T) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    get resumes 1 =>
        resume(s) with (s)
    put(v : T) resumes 1 =>
        resume(unit) with (v)

family X : Type = Real[Fin 5,Fin 7]
define outer(x : X, q : Real[Fin 4,Fin 7,Fin 3], key : Real[Fin 2,Fin 7,Fin 3], val : Real[Fin 2,Fin 7,Fin 3], out : Real[Fin 4,Fin 3,Fin 7], ix : Int[Fin 4], mask : Bool[Fin 5,Fin 5], a : Real[Fin 7], b : Real[Fin 7], up : Real[Fin 7,Fin 9], down : Real[Fin 9,Fin 7]) : X !{} =
    with instance c : Cell[X] in
        handle c with state[X, X](x) in
            let before <- perform c.get()
            let result <- transform[5,7,4,2,3,9](before,q,key,val,out,ix,mask,a,b,up,down)
            perform c.put(result)
            let after <- perform c.get()
            return after
"""


def trace(run):
    return [event.to_data() for event in run.result.trace]


def test_automatic_region_inside_resuming_handler(monkeypatch):
    model = loads(SOURCE + STATE)
    _, data = case(5, 7, 4, 2, 3, 9)
    calls = []
    execute = _tensor_compile.try_region

    def record(*args):
        value = execute(*args)
        if value is not None:
            calls.append(value.shape)
        return value

    monkeypatch.setattr(_tensor_compile, "try_region", record)
    for row in (0, 3):
        data["mask"][row] = False
        data["ix"][1] = row % 2
        args = [x.detach().requires_grad_(x.is_floating_point()) for x in data.values()]
        leaves = [x for x in args if x.requires_grad]
        # A step budget forces the independent small-step machine.
        control = model.run("outer", *args, fuel=100000)
        assert not calls
        actual = model.run("outer", *args)
        assert calls == [(5, 7)]
        calls.clear()
        assert trace(actual) == trace(control)
        torch.testing.assert_close(actual.value, control.value, rtol=0, atol=0)
        vector = torch.randn_like(actual.value)

        def vjp(run):
            return torch.autograd.grad(run.value, leaves, vector)

        torch.testing.assert_close(vjp(actual), vjp(control), rtol=1e-9, atol=1e-10)


def test_automatic_cache_releases_checked_module():
    model = loads("""
define twice(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. x[i] + x[i]
""")
    ref = weakref.ref(model.qiec)
    x = torch.arange(3, dtype=torch.float64, requires_grad=True)
    result = model.run("twice", x).value
    del model
    gc.collect()
    assert ref() is None
    torch.testing.assert_close(result, 2 * x)
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), x)[0], torch.full_like(x, 2)
    )


def test_automatic_cache_reuses_code_only(monkeypatch):
    model = loads("""
define batch[n : Nat](x : Real[Fin n,Fin 4]) : Real[Fin n,Fin 4] !{} =
    let row = rms_norm(x)
    return row + x
""")
    emitted = []
    emit = _tensor_compile._emit

    def record(*args, **kwargs):
        emitted.append(kwargs["reference"])
        return emit(*args, **kwargs)

    monkeypatch.setattr(_tensor_compile, "_emit", record)
    _tensor_compile._region.cache_clear()
    for n in (2, 2, 3):
        x = torch.randn(n, 4, dtype=torch.float64, requires_grad=True)
        y = model.run("batch", x, static_arguments=(f"n={n}",)).value
        expected = x + x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), x), torch.autograd.grad(expected.sum(), x)
        )
    assert emitted == [True, True]


def test_observer_budget_and_evaluation_failures(monkeypatch):
    model = loads("""
define ratio(x : Real[Fin 3], d : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. sqrt(x[i]) / d[i]
""")
    x = torch.ones(3, dtype=torch.float64)
    with pytest.raises(ExecutionFailure) as fast:
        model.run("ratio", x, x * 0)
    with pytest.raises(ExecutionFailure) as slow:
        model.run("ratio", x, x * 0, fuel=10000)
    assert str(fast.value) == str(slow.value)

    def forbidden(*_):
        pytest.fail("entered the tensor compiler under a live observer or fuel budget")

    monkeypatch.setattr(_tensor_compile, "try_region", forbidden)
    seen = []
    run_named(model.qiec, "ratio", (x, x), observer=seen.append)
    assert seen
    with pytest.raises(ExecutionFailure, match="steps"):
        model.run("ratio", x, x, fuel=0)
