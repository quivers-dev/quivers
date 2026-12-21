"""Exercise residual control and inference through the public Wasm ABI."""

import pytest
import torch

pytest.importorskip("wasmtime")
from quivers.dsl import loads
from quivers.targets.wasm import Export
from tests.qiec.test_wasm import HANDLER, Engine

READER = """
effect Read
    ask : Real
instance rd : Read

handler post_reader for Read : Real -> Real with (r : Real)
    return x =>
        return x
    ask resumes 1 =>
        let answer <- resume(r)
        return answer + r

define loop(n : Int, x : Real) : Real !{rd} =
    if n <= 0 then
        return x
    else
        let r <- perform rd.ask()
        loop(n - 1, x + r)

export define subject(n : Int,a : Real) : Real !{} =
    handle rd with post_reader(a) in
        loop(n,a)
"""


def test_residual_fork():
    engine = Engine(
        loads(HANDLER).compile_wasm(
            ["mix", Export("mix", alias="dynamic", mode="runtime")]
        )
    )
    assert engine.entries["mix"]["mode"] == "numerical"
    assert engine.entries["dynamic"]["mode"] == "runtime"
    for p in (0.0, 0.5, 0.8):
        data = dict(x=[-1.0, 2.0, 3.0], y=[1.0, 2.0, 5.0], p=p)
        torch.testing.assert_close(
            engine.call("mix", data), engine.call("dynamic", data)
        )


def test_recursive_reader():
    e = Engine(
        loads(READER).compile_wasm(
            [
                "subject",
                Export("subject", alias="limited", fuel=3),
                Export("subject", alias="small", stack_bytes=32),
            ]
        )
    )
    for n in [0, 1, 5, 40]:
        assert e.call("subject", dict(n=n, a=3.0)) == 3 * (2 * n + 1)
    e.call("limited", dict(n=2, a=1.0), failure=6)
    e.call("small", dict(n=2, a=1.0), failure=7)


def test_loops():
    from tests.qiec.test_compiled_loops import SOURCE, STEPS

    e = Engine(loads(SOURCE).compile_wasm(["affine", "affine_path"]))
    data = dict(a=1.0, us=torch.arange(STEPS, dtype=torch.float64))
    expected = data["us"].cumsum(0)
    torch.testing.assert_close(e.call("affine", data), expected[-1])
    torch.testing.assert_close(e.call("affine_path", data), expected)


REGRESSION = """object Row : FinSet 2
object Out : Real 1
program p(x:Real[Fin Row], y:Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b*x
    observe y:Row <- Normal(loc=mu, scale=1.0)
    return b
export p
"""


def test_fit_and_chain():
    import math

    p = loads(REGRESSION)
    e = Engine(
        p.compile_wasm(
            [
                Export("p", alias=k, mode=k, steps=n)
                for k, n in (
                    ("joint", 1),
                    ("gradient", 1),
                    ("sample", 1),
                    ("transition", 1),
                    ("chain", 10000),
                    ("fit", 20),
                )
            ]
            + [Export("p", alias="half", mode="chain", steps=5000)]
        )
    )
    d = dict(x=[1.0, 2.0], y=[1.0, 2.0])
    zero = dict(b=0.0)
    one = dict(b=1.0)
    for b in [0.0, 1.0, 0.5]:
        args = dict(d, position=dict(b=b))
        out = e.call("gradient", args)
        assert out["value"] == b
        assert out["gradient"]["b"] == 5 - 6 * b
        assert e.call("joint", args)["log_joint"].item() == pytest.approx(
            -0.5 * (b * b + 5 * (1 - b) ** 2 + 3 * math.log(2 * math.pi))
        )
    for u, expected in [(0.1, 0.0), (0.2, 1.0)]:
        step = e.call("transition", dict(d, position=one, proposal=zero, uniform=u))
        assert step["position"]["b"] == expected
    fit = e.call("fit", dict(d, position=zero, rate=0.1))
    assert fit["position"]["b"].item() == pytest.approx(5 / 6)
    sample = e.call("sample", dict(d, seed=5))
    assert sample["value"] == sample["position"]["b"]
    args = dict(d, position=one, seed=17, scale=0.7)
    full = e.call("chain", args)
    a = e.call("half", args)
    b = e.call("half", dict(args, seed=a["seed"], position=a["position"]))
    draws = full["draws"]["b"]
    assert torch.equal(draws, torch.cat([a["draws"]["b"], b["draws"]["b"]]))
    assert torch.equal(full["accepted"], torch.cat([a["accepted"], b["accepted"]]))
    assert full["seed"] == b["seed"]
    assert draws.mean().item() == pytest.approx(5 / 6, abs=0.04)
    assert draws.var().item() == pytest.approx(1 / 6, abs=0.02)


def test_state_and_tunneling():
    from tests.qiec.test_shared_state_discharge import _source
    from tests.qiec.test_tunneling import _GENERIC
    from quivers.qiec import run_named

    for src, entries, inputs in [
        (_source(2), ["subject"], dict(s=2.0)),
        (_GENERIC, ["caller", "caller_nested", "caller_pure", "caller_multishot"], {}),
    ]:
        p = loads(src)
        e = Engine(p.compile_wasm([Export(k, mode="runtime") for k in entries]))
        for k in entries:
            expected = run_named(p._checked_module(), k, tuple(inputs.values())).value
            assert float(e.call(k, inputs)) == pytest.approx(float(expected))


def test_prediction():
    p = loads("""object D : FinSet 1
object Out : Real 1
program response(b:Real,x:Real) : D -> Out
    let mu = b * x
    let y <- sample Normal(loc=mu, scale=1.0)
    return y
export response
""")
    e = Engine(p.compile_wasm(Export("response", mode="sample")))

    def predict(b):
        return e.call("response", dict(seed=17, x=3.0, b=b))

    assert (predict(2.0)["value"] - predict(1.0)["value"]).item() == pytest.approx(3.0)
    assert predict(2.0)["seed"] == predict(1.0)["seed"]
    e.call("response", dict(seed=0, x=4.0, b=2.0), failure=13)


def test_attention_vjp():
    from tests.qiec.tensor_example import SOURCE, case, reference

    static, data = case(5, 8, 4, 2, 2, 12)
    e = Engine(
        loads(SOURCE).compile_wasm(Export("transform", tuple(static), mode="vjp"))
    )
    seed = torch.linspace(-0.7, 1.2, 40, dtype=torch.float64).reshape(5, 8)
    for empty in (False, True):
        if empty:
            data["mask"][0] = False
        result = e.call("transform", dict(data, cotangent=seed))
        real = {
            k: x.clone().requires_grad_()
            for k, x in data.items()
            if x.is_floating_point()
        }
        native = reference(data | real)
        torch.testing.assert_close(result["value"], native)
        gradients = torch.autograd.grad(native, tuple(real.values()), seed)
        for key, grad in zip(real, gradients, strict=True):
            torch.testing.assert_close(
                result["gradient"][key], grad, atol=1e-10, rtol=1e-9
            )


def test_vector_sites_and_conditioning():
    p = loads("""object D : FinSet 3
program sim(a:Real) : D -> D
    let b : D <- sample Normal(loc=a, scale=1.0)
    let y : D <- sample Normal(loc=b, scale=1.0)
    return y
export sim
""")
    engine = Engine(
        p.compile_wasm(
            [
                Export("sim", mode="sample", alias="predict", condition=("b",)),
                Export("sim", mode="sample", alias="both"),
                Export("sim", mode="gradient", alias="gradient"),
                Export("sim", mode="chain", alias="chain", steps=4),
                Export("sim", mode="fit", alias="fit"),
            ]
        )
    )
    both = engine.call("both", dict(a=0.0, seed=1))
    a = engine.call("predict", dict(a=0.0, position=dict(b=[0.0, 0.0, 0.0]), seed=1))
    torch.testing.assert_close(a["value"], both["position"]["b"])
    data = dict(a=0.0, position=dict(b=[1.0, 2.0, 3.0], y=[2.0, 3.0, 4.0]))
    g = engine.call("gradient", data)["gradient"]
    assert g["b"].tolist() == [0.0, -1.0, -2.0]
    assert g["y"].tolist() == [-1.0] * 3
    fit = engine.call("fit", dict(data, rate=0.25))
    assert fit["position"]["b"].tolist() == [1.0, 1.75, 2.5]
    chain = engine.call("chain", dict(data, seed=23, scale=0.2))
    assert chain["draws"]["y"].shape == (4, 3)
    assert torch.equal(chain["draws"]["b"][-1], chain["position"]["b"])


def test_heap_and_tail_calls():
    from tests.qiec.test_machine_execution import _LIST, _STATE

    p = loads(
        _LIST
        + _STATE
        + """
define build(n : Int, xs : List[Int]) : List[Int] !{} =
    if n <= 0 then
        return xs
    else
        build(n - 1, Cons[Int](n, xs))
define total(xs : List[Int], acc : Int) : Int !{} =
    case xs motive => Int
        Nil =>
            return acc
        Cons(head, tail) =>
            total(tail, head + acc)
define sum_list(n : Int) : Int !{} =
    let xs <- build(n, Nil[Int]())
    total(xs, 0)
define counted(seed : Int) : Int !{} =
    with instance cell : State[Int] in
        handle cell with run_state in
            perform cell.put(seed)
            let current <- perform cell.get()
            return current
"""
    )
    e = Engine(
        p.compile_wasm(
            [Export("sum_list", stack_bytes=2**21), Export("counted", mode="runtime")]
        )
    )
    assert e.call("sum_list", dict(n=50000)) == 1250025000
    assert e.call("counted", dict(seed=12)) == 0


def test_reparameterized_objective():
    p = loads("""object D : FinSet 1
object Out : Real 1
program objective(a:Real) : D -> Out
    let z <- sample Normal(loc=a, scale=2.0)
    let payoff = z * z
    return payoff
export objective
""")
    engine = Engine(p.compile_wasm(Export("objective", mode="pathwise")))
    for noise in [-1.0, 0.0, 1.0]:
        out = engine.call("objective", dict(a=3.0, noise=dict(z=noise)))
        assert out["value"] == (3 + 2 * noise) ** 2
        assert out["gradient"]["a"] == 2 * (3 + 2 * noise)


def test_shots_contribute_to_same_gradient():
    e = Engine(loads(HANDLER).compile_wasm(Export("mix", mode="vjp")))
    result = e.call(
        "mix",
        dict(x=[1.0, 2.0, 3.0], y=[2.0, 3.0, 4.0], p=0.25, cotangent=[1.0, 1.0, 1.0]),
    )
    assert result["gradient"]["x"].tolist() == [1.5, 3.0, 4.5]
    assert result["gradient"]["y"].tolist() == [1.0, 1.5, 2.0]
    assert result["gradient"]["p"] == 15.0


def test_failure_in_second_resumption_and_recovery():
    source = HANDLER.replace("return z * z", "return z / z")
    e = Engine(loads(source).compile_wasm(Export("mix", mode="runtime")))
    args = dict(x=[1.0, 2.0, 3.0], y=[1.0, 0.0, 3.0], p=0.5)
    assert e.call("mix", args, failure=4) == "div_real"
    assert e.call("mix", dict(args, y=args["x"])).tolist() == [1.0] * 3


def test_authored_state_inside_program():
    import math
    from tests.qiec.test_shared_state_discharge import _source, _PROGRAM

    p = loads(_source(2) + _PROGRAM)
    engine = Engine(
        p.compile_wasm(
            [
                Export("measured", alias="score", mode="joint"),
                Export("measured", alias="derivative", mode="pathwise"),
            ]
        )
    )
    scored = engine.call("score", dict(s=2.0, position=dict(output=20.0)))
    assert scored["log_joint"].item() == pytest.approx(-0.5 * math.log(2 * math.pi))
    path = engine.call("derivative", dict(s=2.0, noise=dict(output=0.0)))
    assert path["value"] == 20.0
    assert path["gradient"]["s"] == 5.0


def test_driver_options():
    from quivers.cli.compile import _export

    assert _export("trace=p:chain=10") == Export(
        "p", alias="trace", mode="chain", steps=10
    )
    for text in ("p:", "p:fit=", "p:sample=1", "p:=10"):
        with pytest.raises(ValueError):
            _export(text)
    p = loads(REGRESSION)
    for spec in (
        Export("p", mode="chain", condition=("b",)),
        Export("p", mode="sample", condition=("b", "b")),
        Export("p", mode="sample", condition=("missing",)),
    ):
        with pytest.raises(ValueError, match="condition"):
            p.compile_wasm(spec)


def test_logistic_regression():
    source = REGRESSION.replace("y:Real[Fin Row]", "y:Bool[Fin Row]").replace(
        "Normal(loc=mu, scale=1.0)", "Bernoulli(logits=mu)"
    )
    engine = Engine(loads(source).compile_wasm(Export("p", mode="gradient")))
    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    y = torch.tensor([True, False])
    for b in (-500.0, 0.0, 0.25, 500.0):
        result = engine.call("p", dict(x=x, y=y, position=dict(b=b)))
        beta = torch.tensor(b, dtype=torch.float64, requires_grad=True)
        prior = torch.distributions.Normal(0.0, 1.0).log_prob(beta)
        likelihood = torch.distributions.Bernoulli(logits=x * beta).log_prob(y.double())
        expected = prior + likelihood.sum()
        expected.backward()
        torch.testing.assert_close(result["log_joint"], expected.detach())
        torch.testing.assert_close(result["gradient"]["b"], beta.grad)


def test_large_residual_dispatch():
    statements = [f"    let x{i + 1} = x{i} + 1.0" for i in range(70)]
    source = "\n".join(
        [
            "export define many(x0 : Real) : Real !{} =",
            *statements,
            "    return x70",
        ]
    )
    engine = Engine(loads(source).compile_wasm(Export("many", mode="runtime")))
    assert engine.call("many", dict(x0=-10.0)) == 60.0
