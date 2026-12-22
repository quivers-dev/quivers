"""Check reverse traversal across the residual machine's control boundaries."""

import shutil
import subprocess

import pytest
import torch

pytest.importorskip("wasmtime")
from quivers.dsl import loads
from quivers.targets.wasm import Export
from tests.qiec.test_compiled_loops import SOURCE, STEPS
from tests.qiec.test_wasm import Engine, HANDLER
from tests.qiec.test_wasm_runtime import READER
from tests.qiec.test_wasm_inference import RECURSIVE


def test_recursive_reader_vjp():
    engine = Engine(
        loads(READER).compile_wasm(
            [
                Export("subject", mode="vjp"),
                Export("subject", alias="small", mode="vjp", tape_bytes=8),
            ]
        )
    )
    for n in [2, 0, 10, 1]:
        data = dict(n=n, a=2.0, cotangent=-0.5)
        if n:
            engine.call("small", data, failure=19)
        else:
            assert engine.call("small", data)["gradient"]["a"] == -0.5
        output = engine.call("subject", data)
        assert output["value"] == 2 * (2 * n + 1)
        assert output["gradient"]["a"] == -0.5 * (2 * n + 1)


def test_recursive_fit():
    engine = Engine(
        loads(RECURSIVE).compile_wasm(
            [
                Export("density", mode="gradient"),
                Export("density", alias="fit", mode="fit", steps=20),
            ]
        )
    )
    data = dict(position=dict(b=0.0), n=2)
    assert engine.call("density", data)["gradient"]["b"] == 12.0
    assert engine.call("fit", dict(data, rate=0.1))["position"][
        "b"
    ].item() == pytest.approx(2.0)


def test_scan_vjp():
    engine = Engine(loads(SOURCE).compile_wasm(Export("affine_path", mode="vjp")))
    us = torch.arange(STEPS, dtype=torch.float64, requires_grad=True)
    a = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
    seed = torch.linspace(-1, 1, STEPS, dtype=torch.float64)
    actual = engine.call(
        "affine_path", dict(a=a.detach(), us=us.detach(), cotangent=seed)
    )
    x = 0.0
    states = []
    for u in us:
        x = a * x + u
        states.append(x)
    expected = torch.stack(states)
    expected.backward(seed)
    torch.testing.assert_close(actual["value"], expected)
    torch.testing.assert_close(actual["gradient"]["us"], us.grad)
    torch.testing.assert_close(actual["gradient"]["a"], a.grad)


def test_repeated_resumption():
    source = (
        HANDLER.replace("define plan(x", "define plan(n : Int, x")
        .replace(
            "    let z <- perform route.extra(x)\n    return z * z",
            """    if n <= 0 then
        let z <- perform route.extra(x)
        return z * z + x
    else
        plan(n - 1, x)""",
        )
        .replace("define mix(x", "define mix(n : Int, x")
        .replace("plan(x)", "plan(n,x)")
    )
    engine = Engine(loads(source).compile_wasm(Export("mix", mode="vjp")))
    x, y, s = torch.arange(1.0, 10.0, dtype=torch.float64).reshape(3, 3)
    p = 0.25
    result = engine.call("mix", dict(n=2, x=x, y=y, p=p, cotangent=s))
    g = result["gradient"]
    torch.testing.assert_close(
        result["value"], (1 - p) * x.square() + p * y.square() + x
    )
    torch.testing.assert_close(g["p"], s @ (y.square() - x.square()))
    torch.testing.assert_close(g["x"], s * (1 + 2 * (1 - p) * x))
    torch.testing.assert_close(g["y"], s * 2 * p * y)


def test_recursive_regression():
    from tests.qiec.test_wasm_runtime import REGRESSION

    src = RECURSIVE.split("export")[0] + REGRESSION.replace(
        "p(x:", "p(n:Int, x:"
    ).replace("let mu = b*x", "let r <- recur(n,b)\n    let mu = r*x")
    engine = Engine(
        loads(src).compile_wasm(
            [
                Export("p", alias=k, mode=k, steps=n)
                for k, n in [
                    ("joint", 1),
                    ("gradient", 1),
                    ("fit", 24),
                    ("hmc", 5000),
                    ("svi", 4000),
                ]
            ]
        )
    )
    for n in (0, 2, 4):
        data = dict(n=n, x=[1.0, 2.0], y=[1.0, 2.0], position=dict(b=0.0))
        target = 5 * (1 + n) / 6
        joint = engine.call("joint", data)
        grad = engine.call("gradient", data)
        assert joint["value"] == grad["value"] == 0
        assert joint["log_joint"] == grad["log_joint"]
        assert grad["gradient"]["b"] == 6 * target
        out = engine.call("fit", dict(data, rate=0.1))
        assert out["position"]["b"].item() == pytest.approx(target)
    draws = engine.call("hmc", dict(data, seed=17, rate=0.15))
    assert draws["draws"]["b"].mean().item() == pytest.approx(target, abs=0.06)
    svi = engine.call("svi", dict(data, seed=17, rate=0.002, log_scale=dict(b=0.0)))
    assert svi["position"]["b"].item() == pytest.approx(target, abs=0.12)


def test_recursive_pathwise():
    source = (
        RECURSIVE.split("export")[0]
        + """
object D : FinSet 1
object Out : Real 1
program objective(n:Int, a:Real) : D -> Out
    let z <- sample Normal(loc=a, scale=2.0)
    let r <- recur(n,z)
    let payoff = r * r
    return payoff
export objective
"""
    )
    engine = Engine(
        loads(source).compile_wasm(
            [
                Export("objective", alias="path", mode="pathwise"),
                Export("objective", alias="sample", mode="sample"),
                Export("objective", alias="given", mode="sample", condition=("z",)),
            ]
        )
    )
    data = dict(n=2, a=3.0)
    for noise in (-2.0, 0.0, 1.0):
        out = engine.call("path", dict(data, noise=dict(z=noise)))
        assert out["value"] == (1 + 2 * noise) ** 2
        assert out["position"]["z"] == 3 + 2 * noise
        assert out["gradient"]["a"] == 2 * (1 + 2 * noise)
    out = engine.call("sample", dict(data, seed=17))
    assert out["value"] == (out["position"]["z"] - 2) ** 2
    conditioned = engine.call("given", dict(data, seed=17, position=dict(z=5.0)))
    assert conditioned["value"] == 9.0


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_loader_reuses_tape(tmp_path):
    source = (
        RECURSIVE.split("export")[0]
        + """
object D : FinSet 1
object Out : Real 1
program model(n:Int) : D -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let r <- recur(n,b)
    let y <- sample Normal(loc=r, scale=1.0)
    return y
export model
"""
    )
    loads(source).compile_wasm(
        [
            Export("model", alias="evaluate", mode="gradient", tape_bytes=512),
            Export("model", alias="predict", mode="sample", condition=("b",)),
        ]
    ).write(tmp_path / "replay.wasm")
    subprocess.run(
        ["node", "--input-type=module"],
        cwd=tmp_path,
        check=True,
        text=True,
        input="""
import {instantiate} from './replay.mjs'
import assert from 'node:assert/strict'
import fs from 'node:fs'
const model=await instantiate(fs.readFileSync('replay.wasm'))
const evaluate=model.bind("evaluate")
const predict=model.bind("predict")
for (const n of [0n,1n,2n,1n]) {
  const position={b:3,y:5}
  const args={position,n}
  const {gradient,value}=evaluate(args)
  assert.equal(value,5)
  assert.equal(gradient.b,Number(n)-1)
  assert.equal(gradient.y,-Number(n)-2)
  assert.throws(()=>evaluate({...args,n:100n}),/reverse tape exhausted/)
  const a=predict({n,position:{b:3},seed:17n})
  const b=predict({n:0n,position:{b:3},seed:17n})
  assert.ok(Math.abs(a.value+Number(n)-b.value)<1e-12)
}
""",
    )


def test_repeated_tensor_slices():
    program = loads("""
export define pairs(x : Real, y : Real) : Real[Fin 2, Fin 2] !{} =
    return [[x, y], [x, x]]

export define flags(x : Bool, y : Bool) : Bool[Fin 2, Fin 3] !{} =
    return [[x,y,x], [y,y,x]]
""")
    e = Engine(
        program.compile_wasm(
            [Export("pairs", mode="vjp"), Export("flags", mode="runtime")]
        )
    )
    out = e.call("pairs", dict(x=3.0, y=4.0, cotangent=[[1.0, 2.0], [3.0, 4.0]]))
    assert isinstance(out, dict)
    assert out["value"].tolist() == [[3.0, 4.0], [3.0, 3.0]]
    assert out["gradient"]["x"] == 8
    assert out["gradient"]["y"] == 2
    flags = e.call("flags", dict(x=True, y=False))
    assert isinstance(flags, torch.Tensor)
    assert flags.tolist() == [[True, False, True], [False, False, True]]


@pytest.mark.parametrize("recursive", [False, True])
def test_record_cotangent_on_shared_result(recursive):
    source = """

export define subject(x : Real, n : Int) : {first : Real, pair : {again : Real, last : Real}, tag : Int} !{} =
    let y = x * x
    return {first=y, pair={again=y, last=y*x}, tag=n}
"""
    if recursive:
        source = source.replace(
            "    let y = x * x",
            "    if n > 0 then\n        subject(x + 1.0, n - 1)\n    else\n        let y = x * x",
        ).replace("    return {", "        return {")
    e = Engine(loads(source).compile_wasm(Export("subject", mode="vjp")))
    result = e.call(
        "subject",
        dict(x=2.0, n=3, cotangent=dict(first=2.0, pair=dict(again=3.0, last=-1.0))),
    )
    assert isinstance(result, dict)
    x = 5.0 if recursive else 2.0
    assert result["value"]["tag"] == (0 if recursive else 3)
    assert result["value"]["pair"]["last"] == x**3
    assert result["gradient"]["x"] == 10 * x - 3 * x**2
    assert set(result["gradient"]) == {"x"}
