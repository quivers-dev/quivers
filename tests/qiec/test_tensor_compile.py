"""Numerical and refusal tests for the prepared tensor entry point."""

import gc
from types import MethodType
import weakref

import didactic.api as dx
import pytest
import torch

from quivers.dsl import loads
from quivers.qiec import _tensor_compile, run_named, ExecutionFailure
from quivers.qiec._tensor_compile import TensorCompileError
from quivers.qiec.evaluator import EvaluationError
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rows, columns", [(16, 16), (7, 32), (8, 12), (1, 512)])
def test_masked_heads_keep_separate_products(rows, columns, dtype):
    rng = torch.Generator().manual_seed(7789)
    q, k, v = [
        torch.randn(4, n, 13, dtype=dtype, generator=rng, requires_grad=True)
        for n in (rows, columns, columns)
    ]
    keep = torch.rand(rows, columns, generator=rng) > 0.3
    if rows > 1:
        keep[0] = False
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        actual = _tensor_compile._attention(q, k, v, keep)
        expected = torch.stack(
            [
                _tensor_compile._attention(a, b, c, keep)
                for a, b, c in zip(q, k, v, strict=True)
            ]
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        def derivatives(y):
            first = torch.autograd.grad(y.square().sum(), (q, k, v), create_graph=True)
            second = torch.autograd.grad(sum(x.sum() for x in first), (q, k, v))
            return first, second

        torch.testing.assert_close(
            derivatives(actual), derivatives(expected), rtol=0, atol=0
        )
    finally:
        torch.set_num_threads(original)


@pytest.mark.parametrize("extents", [(5, 7, 4, 2, 3, 9), (3, 3, 3, 3, 3, 3)])
def test_mapped_block_keeps_batch_distinct_from_banks(extents):
    program = loads(
        SOURCE
        + """
define many[m : Nat, n : Nat, d : Nat, h : Nat, g : Nat, k : Nat, f : Nat](x : Real[Fin m,Fin n,Fin d], q : Real[Fin h,Fin d,Fin k], key : Real[Fin g,Fin d,Fin k], val : Real[Fin g,Fin d,Fin k], out : Real[Fin h,Fin k,Fin d], ix : Int[Fin h], mask : Bool[Fin n,Fin n], a : Real[Fin d], b : Real[Fin d], up : Real[Fin d,Fin f], down : Real[Fin f,Fin d]) : Real[Fin m,Fin n,Fin d] !{} =
    let ids = for i : Fin m. int(i)
    traverse(ids, i -> transform(x[i],q,key,val,out,ix,mask,a,b,up,down))
"""
    )
    spec, t = case(*extents)
    t["x"] = torch.stack([t["x"], t["x"].flip(0), -t["x"]])
    t["mask"][1] = False
    f = program.compile_tensor("many", static_arguments=("m=3", *spec))

    def direct(x, *rest):
        return torch.stack(
            [reference(dict(zip(t, (row, *rest), strict=True))) for row in x]
        )

    compare(f, direct, t.values())
    t["ix"][2:] = 0
    compare(f, direct, t.values())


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_regularizer_preserves_the_quotient(dtype, monkeypatch):
    x = torch.tensor(
        [[0.0, 0.0], [3.0, 4.0], [torch.inf, 1.0], [torch.nan, 2.0]], dtype=dtype
    )
    gain = torch.tensor([2.0, 3.0], dtype=dtype)
    expected = x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6) * gain

    def redundant(*args):
        raise AssertionError("regularized scale cannot vanish")

    monkeypatch.setattr(_tensor_compile, "_divide", redundant)
    actual = _tensor_compile._rms(x, 1e-6, gain)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_reference_regularizer_can_round_to_zero():
    with pytest.raises(ZeroDivisionError):
        _tensor_compile._rms(torch.zeros((1, 3), dtype=torch.float32), 1e-60)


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


@pytest.mark.parametrize("anomaly", [False, True])
def test_smallest_finite_visible_logit_and_empty_gradient(model, anomaly):
    f = model.compile_tensor("probabilities", static_arguments=("a=2", "b=3"))
    x = torch.full((2, 3), torch.finfo(torch.float64).min, dtype=torch.float64)
    x.requires_grad_()
    keep = torch.tensor([[True, False, True], [False, False, False]])
    with torch.autograd.set_detect_anomaly(anomaly):
        y = f(x, keep)
        torch.testing.assert_close(y, x.new_tensor([[0.5, 0, 0.5], [0, 0, 0]]))
        grad = torch.autograd.grad(y[:, 0].sum(), x)[0]
        torch.testing.assert_close(grad, x.new_tensor([[0.25, 0, -0.25], [0, 0, 0]]))


def test_revalidate_after_warmup():
    program = loads("""
define add(x : Real[Fin 4], y : Real[Fin 4]) : Real[Fin 4] !{} =
    return x + y
""")
    f = program.compile_tensor("add")
    x, y = torch.ones(4), torch.zeros(4)
    for _ in range(2):
        torch.testing.assert_close(f(x, y), x)
    y.add_(3)
    torch.testing.assert_close(f(x, y), x + 3)
    with pytest.raises(ValueError):
        f(x, y[:1])  # broadcastable but outside the specialized type
    with pytest.raises(ValueError):
        f(x, y.double())
    with pytest.raises(TypeError):
        f(x, None)
    with pytest.raises(TypeError):
        f(x, y.to_sparse())
    with pytest.raises(ValueError):
        f(x, y.to("meta"))
    torch.testing.assert_close(f(y, y), 2 * y)
    x.requires_grad_()
    torch.testing.assert_close(torch.autograd.grad(f(x, x).sum(), x)[0], 2 * x)
    torch.testing.assert_close(f(y.double(), x.double()), (x + y).double())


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
    return for i : Fin 3. x[int(i)]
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


def test_aligned_token_scores():
    p = loads("""
define aligned(x : Real[Fin 4, Fin 5], target : Int[Fin 4]) : Real[Fin 4] !{} =
    let logp = log_softmax(x, axis=1)
    return for i : Fin 4. logp[i,target[i]]
""")
    f = p.compile_tensor("aligned")
    x = torch.randn(5, 4, dtype=torch.float64).mT
    target = torch.tensor([0, 4, 2, 2])
    compare(f, lambda *xs: p.run("aligned", *xs).value, (x, target))
    for bad in (-1, 5):
        target[2] = bad
        with pytest.raises((IndexError, RuntimeError)):
            f(x, target)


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
    let ids = for i : Fin n. int(i)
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
    get : T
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


@pytest.mark.parametrize("fused", [False, True])
def test_automatic_cache_releases_checked_module(fused):
    model = loads("""
define twice(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. x[i] + x[i]
""")
    ref = weakref.ref(model.qiec)
    x = torch.arange(3, dtype=torch.float64, requires_grad=True)
    numbers = NumberDomain(fused=fused)
    model.run("twice", x, numbers=numbers)
    result = model.run("twice", x, numbers=numbers).value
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


def test_fused_numeric_domain_inside_handler(monkeypatch):
    model = loads(SOURCE + STATE)
    _, data = case(5, 7, 4, 2, 3, 9)
    data["mask"][3] = False
    inputs = [x.detach().requires_grad_(x.is_floating_point()) for x in data.values()]
    leaves = tuple(x for x in inputs if x.requires_grad)
    calls = []
    emit = _tensor_compile._emit

    def record(*args, **kwargs):
        calls.append(kwargs["reference"])
        return emit(*args, **kwargs)

    _tensor_compile._region.cache_clear()
    monkeypatch.setattr(_tensor_compile, "_emit", record)
    ordinary = model.run("outer", *inputs, fuel=100000)
    assert not calls
    fast = model.run("outer", *inputs, numbers=NumberDomain(fused=True))
    assert False in calls
    standard = model.run("outer", *inputs)
    assert True in calls
    assert trace(ordinary) == trace(fast) == trace(standard)
    torch.testing.assert_close(standard.value, ordinary.value, rtol=0, atol=0)
    torch.testing.assert_close(fast.value, ordinary.value, rtol=1e-9, atol=1e-10)
    vector = torch.randn_like(fast.value)
    torch.testing.assert_close(
        torch.autograd.grad(fast.value, leaves, vector),
        torch.autograd.grad(ordinary.value, leaves, vector),
        rtol=1e-9,
        atol=1e-10,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("size", [1, 4])
def test_reference_products_with_equal_explicit_batch_axes(dtype, size):
    expr = _tensor_compile._Expr
    x = expr("parameter", (size, 7, 13))
    w = expr("parameter", (size, 13, 5))
    dot = expr("matmul", (size, 7, 5), (x, w))
    run = _tensor_compile._emit((x, w), dot, reference=True, real_input=0)
    assert isinstance(run, MethodType)
    assert any(n.target == torch.bmm for n in run.__self__.graph.nodes)
    rng = torch.Generator().manual_seed(112)
    a = torch.randn(size, 13, 7, dtype=dtype, generator=rng).mT.requires_grad_()
    b = (
        torch.randn(1, 13, 5, dtype=dtype, generator=rng)
        .expand(size, -1, -1)
        .requires_grad_()
    )
    actual, expected = run(a, b), a @ b
    seed = torch.randn(size, 7, 5, dtype=dtype, generator=rng)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (a, b), seed),
        torch.autograd.grad(expected, (a, b), seed),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("reference_mode", [True, False])
@pytest.mark.parametrize("rows", [1, 3])
def test_bank_sum_folds_only_a_single_row_in_fused_arithmetic(reference_mode, rows):
    expr = _tensor_compile._Expr
    x = expr("parameter", (4, rows, 13))
    w = expr("parameter", (4, 13, 5))
    dot = expr("matmul", (4, rows, 5), (x, w))
    total = expr("sum_first", (rows, 5), (dot,))
    run = _tensor_compile._emit(
        (x, w), total, reference=reference_mode, real_input=0, strict=(dot,)
    )
    fused = rows == 1 and not reference_mode
    assert isinstance(run, MethodType)
    assert (
        any(
            n.target is _tensor_compile._sum_row_products
            for n in run.__self__.graph.nodes
        )
        is fused
    )
    rng = torch.Generator().manual_seed(173)
    a = torch.randn(x.shape, dtype=torch.double, generator=rng)
    b = torch.randn(w.shape, dtype=torch.double, generator=rng)
    for weights in (b, b.mT.contiguous().mT, b[:1].expand_as(b)):
        compare(run, lambda y, z: torch.bmm(y, z).sum(0), (a, weights))
        if not fused or not weights.is_contiguous():
            torch.testing.assert_close(
                run(a, weights), torch.bmm(a, weights).sum(0), rtol=0, atol=0
            )


def test_bank_sum_preserves_a_second_use_of_the_product():
    expr = _tensor_compile._Expr
    x = expr("parameter", (3, 1, 5))
    w = expr("parameter", (3, 5, 7))
    dot = expr("matmul", (3, 1, 7), (x, w))
    total = expr("sum_first", (1, 7), (dot,))
    both = expr("record", (), (total, dot), labels=("a", "b"))
    run = _tensor_compile._emit((x, w), both, reference=False, real_input=0)
    a, b = torch.randn(x.shape), torch.randn(w.shape)
    result = run(a, b)
    expected = torch.bmm(a, b)
    torch.testing.assert_close(result.field("a"), expected.sum(0), rtol=0, atol=0)
    torch.testing.assert_close(result.field("b"), expected, rtol=0, atol=0)


def test_folded_projection_respects_autocast_and_noncontiguous_rows():
    rng = torch.Generator().manual_seed(713)
    a = torch.randn(4, 1, 13, generator=rng)
    b = torch.randn(4, 13, 5, generator=rng)
    for rows in (a, a[:1].expand_as(a)):
        with torch.autocast("cpu"):
            actual = _tensor_compile._sum_row_products(rows, b)
            expected = torch.bmm(rows, b).sum(0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    x = a[:1].expand_as(a)
    torch.testing.assert_close(
        _tensor_compile._sum_row_products(x, b), torch.bmm(x, b).sum(0), rtol=0, atol=0
    )


def test_grouped_attention_rechecks_assignments_and_preserves_strides():
    expr = _tensor_compile._Expr
    q = expr("parameter", (4, 1, 7))
    k = expr("parameter", (2, 13, 7))
    v = expr("parameter", k.shape)
    ix = expr("parameter", (4,))
    mask = expr("parameter", (1, 13))
    keys = expr("select_rows", (4, 13, 7), (k, ix))
    values = expr("select_rows", keys.shape, (v, ix))
    output = expr("attention", q.shape, (q, keys, values, mask))
    args = (q, k, v, ix, mask)
    run = _tensor_compile._emit(args, output, reference=False, real_input=0)
    assert isinstance(run, MethodType)
    assert any(
        n.target is _tensor_compile._indexed_attention for n in run.__self__.graph.nodes
    )
    strict = _tensor_compile._emit(args, output, reference=True, real_input=0)
    assert isinstance(strict, MethodType)
    assert not any(
        n.target is _tensor_compile._indexed_attention
        for n in strict.__self__.graph.nodes
    )

    def expected(query, bank, val, index, keep):
        return torch.nn.functional.scaled_dot_product_attention(
            query,
            bank.index_select(0, index),
            val.index_select(0, index),
            attn_mask=keep,
        )

    rng = torch.Generator().manual_seed(870)
    a, b, c = [
        torch.randn(item.shape, dtype=torch.double, generator=rng) for item in (q, k, v)
    ]
    indices = torch.empty(8, dtype=torch.long)[::2]
    keep = torch.arange(13).reshape(1, -1) < 10
    for mapping in ([0, 1, 0, 1], [0, 0, 1, 1], [1, 0, 1, 1]):
        indices.copy_(torch.tensor(mapping))
        compare(run, expected, (a, b, c, indices, keep))
        compare(run, expected, (a, b.mT.contiguous().mT, c, indices, keep))
        compare(run, expected, (a, b, c, indices, ~torch.ones_like(keep)))
    indices[0] = 2
    with pytest.raises(IndexError):
        run(a, b, c, indices, keep)


def test_no_floating_fusion_for_rationals():
    with pytest.raises(dx.ValidationError, match="floating point"):
        NumberDomain(real="rational", fused=True)


def test_ignore_only_bound_variable_returns():
    p = loads("""
define root(x : Real[Fin 2]) : Real[Fin 2] !{} =
    return for i : Fin 2. sqrt(x[i])
define used(x : Real[Fin 2]) : Real[Fin 2] !{} =
    let unused = x
    return x + x
define checked(x : Real[Fin 2]) : Real[Fin 2] !{} =
    let unused <- root(x)
    return x + x
""")
    x = torch.ones(2)
    torch.testing.assert_close(p.compile_tensor("used")(x), x + x)
    with pytest.raises(TensorCompileError, match="unused strict binding"):
        p.compile_tensor("checked")


@pytest.mark.parametrize(
    ("rows", "width", "block", "expand"),
    [
        (1, 512, 64, False),
        (2, 512, 64, True),
        (16, 64, 16, True),
        (64, 256, 64, False),
        (65, 8, 64, False),
    ],
)
def test_materialized_input_adjoint_bound(rows, width, block, expand):
    expr = _tensor_compile._Expr
    x = expr("parameter", (rows, width))
    w = expr("parameter", (4, width, block))
    product = expr("matmul", (4, rows, block), (x, w))
    kernel = _tensor_compile._emit((x, w), product, reference=False, real_input=0)
    assert isinstance(kernel, MethodType)
    assert any(n.target == "expand" for n in kernel.__self__.graph.nodes) is expand
    compare(
        kernel,
        lambda a, b: a @ b,
        (
            torch.randn(rows, width, dtype=torch.float64),
            torch.randn(4, width, block, dtype=torch.float64),
        ),
    )


POSITIONS = """
define gather(x:Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. x[from_int[Fin 3](int(i))]
define wider(x:Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. x[int(from_int[Fin 3](int(i)))]
define pick(x:Real[Fin 3], ks:Int[Fin 2]) : Real[Fin 2] !{} =
    return for j : Fin 2. x[from_int[Fin 3](ks[j])]
"""


def test_a_position_projection_checks_what_its_axis_does_not_prove():
    """A projection within its extent needs no check; any other keeps its own.

    Outside the extent the compiled call raises the error the reference
    machine raises at that term. ``Program.run`` reports the same error as an
    ``ExecutionFailure`` that names the computation, which a direct call of a
    prepared function does not have.
    """
    p = loads(POSITIONS)
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    torch.testing.assert_close(p.compile_tensor("gather")(x), x)
    pick = p.compile_tensor("pick")
    ks = torch.tensor([2, 0])
    assert pick(x, ks).tolist() == [3.0, 1.0]
    assert p.run("pick", x, ks, fuel=1000).value.tolist() == [3.0, 1.0]
    y = torch.zeros(4, dtype=torch.float64)
    for name, args in (
        ("wider", (y,)),
        ("pick", (x, torch.tensor([3, 0]))),
        ("pick", (x, torch.tensor([0, -1]))),
    ):
        with pytest.raises(ExecutionFailure) as machine:
            p.run(name, *args, fuel=1000)
        with pytest.raises(EvaluationError) as compiled:
            p.compile_tensor(name)(*args)
        cause = machine.value.__context__
        assert type(compiled.value) is type(cause) is EvaluationError
        assert str(compiled.value) == str(cause)
        assert str(cause) == "a position is outside Fin 3, whose positions are 0 to 2"
