"""Check reverse traversal across the residual machine's control boundaries."""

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
