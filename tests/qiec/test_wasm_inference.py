"""Compare browser inference with the analytic posterior and checked QVR programs."""

import math
import shutil
import subprocess

import pytest
import torch

pytest.importorskip("wasmtime")
from quivers.cli import main
from quivers.qiec._tensor_plan import TensorCompileError
from quivers.dsl import loads
from quivers.targets.wasm import Export
from tests.qiec.test_wasm import Engine
from tests.qiec.test_wasm_runtime import REGRESSION

SCORE = """
export define density(position : {b : Real}, location : Real) : Real !{} =
    let d = position.b - location
    return -3.0 * d * d
"""

RECURSIVE = """
define recur(n : Int, b : Real) : Real !{} =
    if n <= 0 then
        return b
    else
        recur(n - 1, b - 1.0)

export define density(position : {b : Real}, n : Int) : Real !{} =
    let d <- recur(n, position.b)
    return -3.0 * d * d
"""


def test_recursive_potential():
    engine = Engine(
        loads(RECURSIVE).compile_wasm(
            [
                Export("density", alias=k, mode=k, steps=n)
                for k, n in [("joint", 1), ("search", 500), ("chain", 10000)]
            ]
        )
    )
    d = dict(position=dict(b=0.0), n=2)
    assert engine.call("joint", d)["log_joint"] == -12.0
    d.update(scale=0.5, seed=17)
    assert engine.call("search", d)["position"]["b"].item() == pytest.approx(
        2.0, abs=0.03
    )
    assert engine.call("chain", d)["draws"]["b"].mean().item() == pytest.approx(
        2.0, abs=0.04
    )


@pytest.mark.parametrize(
    "source,name,data",
    [
        (REGRESSION, "p", dict(x=[1.0, 2.0], y=[1.0, 2.0])),
        (SCORE, "density", dict(location=5 / 6)),
    ],
)
def test_inference(source, name, data):
    engine = Engine(
        loads(source).compile_wasm(
            [
                Export(name, alias=k, mode=mode, steps=n)
                for k, mode, n in [
                    ("score", "gradient", 1),
                    ("fit", "fit", 20),
                    ("hmc", "hmc", 10000),
                    ("half", "hmc", 5000),
                    ("svi", "svi", 8000),
                ]
            ]
        )
    )
    d = dict(data, position=dict(b=0.0))
    assert engine.call("score", d)["gradient"]["b"] == 5.0
    assert engine.call("fit", dict(d, rate=0.1))["position"][
        "b"
    ].item() == pytest.approx(5 / 6)
    args = dict(d, rate=0.18, seed=123)
    full = engine.call("hmc", args)
    first = engine.call("half", args)
    second = engine.call(
        "half", dict(args, seed=first["seed"], position=first["position"])
    )
    draws = full["draws"]["b"]
    assert torch.equal(draws, torch.cat([first["draws"]["b"], second["draws"]["b"]]))
    assert full["accepted"].any() and not full["accepted"].all()
    assert full["seed"] == second["seed"]
    assert draws.mean().item() == pytest.approx(5 / 6, abs=0.03)
    assert draws.var().item() == pytest.approx(1 / 6, abs=0.015)
    vi = engine.call("svi", dict(args, rate=0.001, log_scale=dict(b=0.0)))
    assert vi["position"]["b"].item() == pytest.approx(5 / 6, abs=0.07)
    assert math.exp(2 * vi["log_scale"]["b"].item()) == pytest.approx(1 / 6, abs=0.035)


@pytest.mark.parametrize("family", ["Gumbel", "Cauchy", "Laplace"])
def test_existing_densities(family):
    source = REGRESSION.replace("Normal(", family + "(")
    e = Engine(loads(source).compile_wasm(Export("p", mode="gradient")))
    b = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    y = torch.tensor([1.0, 0.2], dtype=torch.float64)
    dist = getattr(torch.distributions, family)
    expected = (
        dist(torch.zeros_like(b), 1.0).log_prob(b) + dist(x * b, 1.0).log_prob(y).sum()
    )
    expected.backward()
    r = e.call("p", dict(position=dict(b=0.25), x=x, y=y))
    torch.testing.assert_close(r["log_joint"], expected.detach())
    torch.testing.assert_close(r["gradient"]["b"], b.grad)


def test_declared_distribution():
    from tests.dsl.test_declared_families import FAMILY, PROGRAMS

    e = Engine(
        loads(FAMILY + PROGRAMS).compile_wasm(
            [Export("score", mode="gradient"), Export("draw", mode="gradient")]
        )
    )
    r = e.call("score", dict(position=dict(mu=0.3), y=[1.5, -0.25, 4.0]))
    assert r["gradient"]["mu"].item() == pytest.approx(
        -0.3 + (1.5 - 0.25 + 4.0 - 0.9) / 4
    )
    assert e.call("draw", dict(position=dict(w=2.0)))["gradient"]["w"] == 4.0


def test_dynamic_traces():
    from tests.qiec.test_mixed_affine_control import _SOURCE

    p = loads(_SOURCE)
    engine = Engine(
        p.compile_wasm(
            [
                Export("subject", mode="trace", trace_capacity=3),
                Export("subject", alias="short", mode="trace", trace_capacity=1),
                Export("subject", alias="many", mode="importance", steps=500),
            ]
        )
    )
    d = dict(p=0.5, q=0.5, c=0.0, s=1.0, seed=1)
    r = engine.call("many", d)
    assert set(r["counts"].tolist()) == {1, 2, 3}
    for i in (0, 4, 45):
        x = engine.call("subject", dict(d, seed=r["seeds"][i]))
        assert x["value"] == r["draws"][i]
        assert x["count"] == r["counts"][i]
        assert x["seed"] == r["seeds"][i + 1]
        names = [
            engine.entries["subject"]["events"][k - 1]["label"]
            for k in x["sites"][: int(x["count"])]
        ]
        assert names == ["outer", "inner", "normal"][: int(x["count"])]
    engine.call("short", dict(d, p=1.0), failure=16)
    assert engine.call("short", dict(d, p=0.0))["value"] == 2.0
    engine.call("subject", dict(d, p=-0.5), failure=15)


def test_importance_posterior():
    engine = Engine(
        loads(REGRESSION).compile_wasm(
            [
                Export("p", mode="importance", steps=20000),
                Export("p", mode="trace", alias="trace"),
            ]
        )
    )
    d = dict(x=[1.0, 2.0], y=[1.0, 2.0], seed=7)
    r = engine.call("p", d)
    x = r["draws"]
    weights = torch.softmax(-2.5 * (1 - x) ** 2, dim=0)
    torch.testing.assert_close(r["weights"], weights)
    assert (weights * x).sum().item() == pytest.approx(5 / 6, abs=0.025)
    trace = engine.call("trace", d)
    assert trace["count"] == 2
    assert trace["events"][0] == x[0]
    assert trace["events"][1] == r["log_weights"][0]


def test_hidden_draws():
    from tests.dsl.test_declared_families import FAMILY, PROGRAMS

    e = Engine(
        loads(FAMILY + PROGRAMS).compile_wasm(
            [
                Export("draw", mode="trace", trace_capacity=1),
                Export("draw", mode="importance", alias="prior", steps=10000),
            ]
        )
    )
    r = e.call("draw", dict(seed=723))
    assert r["count"] == 1
    assert e.entries["draw"]["events"][r["sites"][0] - 1]["label"] == "w"
    draws = e.call("prior", dict(seed=723))["draws"]
    assert r["events"][0] == draws[0]
    assert draws.mean().item() == pytest.approx(3.0, abs=0.02)
    assert draws.std().item() == pytest.approx(0.5, abs=0.02)


def test_bernoulli_scoring():
    source = (
        REGRESSION.replace("y:Real", "y:Bool")
        .replace("b*x", "sigmoid(b*x)")
        .replace("Normal(loc=mu, scale=1.0)", "Bernoulli(probs=mu)")
    )
    e = Engine(loads(source).compile_wasm(Export("p", mode="gradient")))
    r = e.call("p", dict(x=[1.0, 2.0], y=[True, False], position=dict(b=0.0)))
    assert r["gradient"]["b"] == -0.5


@pytest.mark.parametrize(
    "arg,t", [("probs", [1.0, 3.0]), ("logits", [0.0, math.log(3)])]
)
def test_categorical(arg, t):
    p = loads(f"""object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1
program p(t : Real[Fin Class], y : Int[Fin Row]) : Row -> Out
    let z : Row <- sample Categorical({arg}=t)
    observe y : Row <- Categorical({arg}=t)
    return z
export p
""")
    engine = Engine(p.compile_wasm(Export("p", mode="importance", steps=5000)))
    result = engine.call("p", dict(t=t, y=[0, 1, 1], seed=14))
    assert result["draws"].double().mean().item() == pytest.approx(0.75, abs=0.02)
    assert result["log_weights"][0].item() == pytest.approx(math.log(0.25 * 0.75**2))

    if arg == "probs":
        for bad in [[0.0, 0.0], [-1.0, 2.0]]:
            engine.call("p", dict(t=bad, y=[0, 1, 1], seed=14), failure=15)
        engine.call("p", dict(t=[0.0, 1.0], y=[0, 1, 1], seed=14), failure=17)
        assert (
            engine.call("p", dict(t=[0.0, 1.0], y=[1, 1, 1], seed=14))["log_weights"][0]
            == 0.0
        )


def test_classifier():
    p = loads("""object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1
program p(x: Real[Fin Row, Fin Class], y: Int[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let logits = b*x
    observe y : Row <- Categorical(logits=logits)
    return b
export p
""")
    engine = Engine(p.compile_wasm(Export("p", mode="gradient")))
    x = torch.tensor([[2.0, 1.0], [0.0, 1.0], [-1.0, 2.0]], dtype=torch.float64)
    y = torch.tensor([0, 1, 0])
    r = engine.call("p", dict(x=x, y=y, position=dict(b=0.3)))
    b = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    score = torch.distributions.Categorical(logits=b * x).log_prob(y).sum() - b * b / 2
    score.backward()
    torch.testing.assert_close(r["gradient"]["b"], b.grad)


def test_nested_parameters():
    p = loads("""
export define objective(
    position : {first : {bias : Real}, last : {bias : Real}},
    target : Real,
) : Real !{} =
    let x = position.first.bias - target
    let y = position.last.bias + target
    return -0.5 * x * x - y * y
""")
    e = Engine(
        p.compile_wasm(
            [
                Export("objective", mode=k, alias=k, steps=n)
                for k, n in [("gradient", 1), ("fit", 20), ("svi", 10), ("hmc", 100)]
            ]
        )
    )
    pos = dict(first=dict(bias=0.0), last=dict(bias=0.0))
    d = dict(position=pos, target=2.0)
    assert e.call("gradient", d)["gradient"] == dict(
        first=dict(bias=2.0), last=dict(bias=-4.0)
    )
    assert e.call("fit", dict(d, rate=0.5))["position"]["last"]["bias"] == -2.0
    args = dict(d, rate=0.1, seed=47)
    assert e.call("hmc", args)["draws"]["first"]["bias"].numel() == 100
    assert e.call("svi", dict(args, log_scale=pos))["log_scale"]["last"][
        "bias"
    ].isfinite()


def test_recursive_gradient():
    p = loads(
        RECURSIVE.replace(
            "n : Int) : Real", "n : Int) : {log_joint : Real, gradient : {b : Real}}"
        ).replace(
            "return -3.0 * d * d",
            "return {log_joint=-3.0 * d * d, gradient={b=-6.0*d}}",
        )
    )
    e = Engine(p.compile_wasm(Export("density", mode="fit", steps=20)))
    assert e.call("density", dict(position=dict(b=0.0), n=2, rate=0.1))["position"][
        "b"
    ].item() == pytest.approx(2.0)


def test_likelihood():
    p = loads("""
export define objective(position : {p : Real}) : Real !{} =
    return log(position.p) + log1p(-position.p)
""")
    engine = Engine(
        p.compile_wasm(
            [
                Export("objective", mode="gradient"),
                Export("objective", alias="logp", mode="joint"),
            ]
        )
    )
    assert engine.call("objective", dict(position=dict(p=0.25)))["gradient"][
        "p"
    ].item() == pytest.approx(4 - 4 / 3)
    assert engine.call("logp", dict(position=dict(p=0.0)))["log_joint"] == -math.inf
    engine.call("logp", dict(position=dict(p=1.25)), failure=18)
    engine.call("logp", dict(position=dict(p=-0.25)), failure=18)


def test_scalar_gather():
    p = loads("""
export define objective(position : {w : Real[Fin 2]}, i : Int) : Real !{} =
    return position.w[i]
""")
    engine = Engine(p.compile_wasm(Export("objective", mode="gradient")))
    g = engine.call("objective", dict(position=dict(w=[3.0, 4.0]), i=1))["gradient"][
        "w"
    ]
    assert g.tolist() == [0.0, 1.0]


def test_wrong_derivative():
    p = loads(
        SCORE.replace(
            " : Real !{}", " : {log_joint : Real, gradient : {wrong : Real}} !{}"
        ).replace("return -3.0 * d * d", "return {log_joint=d, gradient={wrong=d}}")
    )
    with pytest.raises(TensorCompileError, match="matching position"):
        p.compile_wasm(Export("density", mode="fit"))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_particle_loader(tmp_path):
    path = tmp_path / "trial.qvr"
    path.write_text("""
instance random : Random
instance score : Score
export define trial(p : Real) : Real !{random,score} =
    let keep <- perform random.sample[Bool](site("keep"), Bernoulli(probs=p))
    if keep then
        perform score.add(weight(-1.0))
        perform random.sample[Real](site("z"), Normal(loc=1.0,scale=1.0))
    else
        return 0.0
""")
    assert (
        main(
            [
                "compile",
                str(path),
                "--target",
                "wasm",
                "--out",
                str(path.with_suffix(".wasm")),
                "--export",
                "paths=trial:importance=1024",
                "--export",
                "event=trial:trace",
            ]
        )
        == 0
    )
    subprocess.run(
        ["node", "--input-type=module"],
        cwd=tmp_path,
        check=True,
        text=True,
        input="""
import {instantiate} from './trial.mjs'
import assert from 'node:assert/strict'
import fs from 'node:fs'
const trial=await instantiate(fs.readFileSync('trial.wasm'))
const paths=trial.bind("paths")({p:0.5,seed:1n})
const event=trial.bind("event",{p:0.5})
const sites=JSON.parse(fs.readFileSync('trial.json')).exports.event.events
let mass = 0
for (const [i, seed] of paths.seeds.data.entries()) {
  const t=event({seed})
  assert.equal(t.seed, paths.seeds.data[i+1] ?? paths.seed)
  assert.equal(t.value, paths.draws.data[i])
  assert.equal(t.count, paths.counts.data[i])
  assert.equal(t.log_weight, paths.log_weights.data[i])
  const labels=Array.from(t.sites.data.slice(0,Number(t.count)), k=>sites[Number(k)-1].label)
  if (t.count===3n) {
    mass+=paths.weights.data[i]
    assert.deepEqual(labels,['keep','score','z'])
    assert.equal(t.events.data[1],-1)
  } else {
    assert.deepEqual(labels,['keep'])
    assert.equal(t.log_weight,0)
  }
}
assert.ok(Math.abs(mass - 1/(1+Math.E))<0.04)
""",
    )


def test_closure_conversion():
    from tests.qiec.test_elimination import DRAWING

    source = "instance random : Random\n" + DRAWING.split("object Trial")[0]
    engine = Engine(loads(source).compile_wasm(Export("width", mode="trace")))
    for base in [0.7, 1.4]:
        r = engine.call("width", dict(base=base, seed=12))
        assert r["count"] == 1
        z = r["events"][0]
        assert r["value"] == (z + 1 if base > 1 else z * 2)


@pytest.mark.parametrize("family", ["HalfNormal", "HalfCauchy"])
def test_positive_scale_draws(family):
    source = REGRESSION.replace("Normal(loc=0.0, scale=1.0)", family + "(scale=1.0)")
    engine = Engine(
        loads(source).compile_wasm(Export("p", mode="importance", steps=2000))
    )
    r = engine.call("p", dict(x=[1.0, 2.0], y=[1.0, 2.0], seed=23))
    assert torch.all(r["draws"] >= 0)
    expected = 1.0 if family == "HalfCauchy" else 0.67449
    assert r["draws"].median().item() == pytest.approx(expected, abs=0.08)
