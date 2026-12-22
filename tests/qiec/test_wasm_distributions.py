"""Compare trace, replay, prediction and reparameterization under the same law."""

import json
import math

import pytest
import torch

pytest.importorskip("wasmtime")
from quivers.dsl import loads
from quivers.targets.wasm import Export
from tests.qiec.test_wasm import Engine

FAMILIES = {
    "Normal": "loc=a, scale=2.0",
    "Gumbel": "loc=a, scale=2.0",
    "Laplace": "loc=a, scale=2.0",
    "Cauchy": "loc=a, scale=2.0",
    "Logistic": "loc=a, scale=2.0",
    "Exponential": "rate=a",
    "Uniform": "low=0.0, high=a",
    "HalfNormal": "scale=a",
    "HalfCauchy": "scale=a",
}


def model(family):
    return loads(f"""object D : FinSet 1
object Out : Real 1
program law(a:Real) : D -> Out
    let z <- sample {family}({FAMILIES[family]})
    return z
export law
""")


@pytest.mark.parametrize("family", FAMILIES)
def test_continuous_laws(family):
    engine = Engine(
        model(family).compile_wasm(
            [
                Export("law", alias=k, mode=k)
                for k in ("trace", "sample", "gradient", "pathwise")
            ]
        )
    )
    a = 1.5
    for seed in (1, 23861, 452669):
        trace = engine.call("trace", dict(a=a, seed=seed))
        draw = engine.call("sample", dict(a=a, seed=seed))
        assert trace["seed"] == draw["seed"]
        assert trace["value"] == draw["value"] == draw["position"]["z"]
        joint = engine.call("gradient", dict(a=a, position=draw["position"]))
        assert joint["log_joint"] == draw["log_joint"]
    z = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    out = engine.call("gradient", dict(a=a, position=dict(z=0.25)))
    if family == "Logistic":
        v = (z - a) / 2
        expected = (
            torch.nn.functional.logsigmoid(v)
            + torch.nn.functional.logsigmoid(-v)
            - math.log(2)
        )
    else:
        dist = getattr(torch.distributions, family)
        params = (
            (a, 2.0)
            if "loc" in FAMILIES[family]
            else ((0.0, a) if family == "Uniform" else (a,))
        )
        law = dist(*(torch.tensor(x, dtype=z.dtype) for x in params))
        expected = law.log_prob(z) + 0 * z
    expected.backward()
    torch.testing.assert_close(out["log_joint"], expected.detach())
    torch.testing.assert_close(out["gradient"]["z"], z.grad)
    if family in ("Uniform", "Exponential", "HalfCauchy", "HalfNormal"):
        outside = engine.call("gradient", dict(a=a, position=dict(z=-0.1)))
        assert outside["log_joint"] == -math.inf
        if family == "Uniform":
            assert (
                engine.call("gradient", dict(a=a, position=dict(z=a)))["log_joint"]
                == -math.inf
            )
    path = engine.call("pathwise", dict(a=a, noise=dict(z=0.25)))
    if family == "Exponential":
        value, slope = 0.25 / a, -0.25 / a**2
    elif "loc" in FAMILIES[family]:
        value, slope = a + 0.5, 1.0
    else:
        value, slope = a * 0.25, 0.25
    assert path["value"].item() == pytest.approx(value)
    assert path["gradient"]["a"].item() == pytest.approx(slope)


@pytest.mark.parametrize(
    "family", ["HalfNormal", "HalfCauchy", "Exponential", "Uniform"]
)
def test_registry_coordinates(family):
    from quivers.inference.registry import _site_bijector

    engine = Engine(
        model(family).compile_wasm(
            [
                Export("law", mode="gradient", alias="raw"),
                Export("law", mode="gradient", alias="free", unconstrained=True),
                Export("law", mode="hmc", alias="draw", unconstrained=True, steps=2000),
                Export("law", mode="svi", alias="guide", steps=2500),
            ]
        )
    )
    a = torch.tensor(1.5, dtype=torch.float64)
    assert engine.entries["free"]["coordinates"] == "unconstrained"
    assert "coordinates" not in engine.entries["raw"]
    law = getattr(torch.distributions, family)
    dist = law(torch.zeros_like(a), a) if family == "Uniform" else law(a)
    transform = _site_bijector(dist.support, 1)
    for v in (-2.0, 0.0, 1.25):
        z = torch.tensor(v, dtype=a.dtype, requires_grad=True)
        value = transform(z)
        expected = dist.log_prob(value) + transform.log_abs_det_jacobian(z, value)
        expected.backward()
        out = engine.call("free", dict(a=a, position=dict(z=v)))
        torch.testing.assert_close(out["value"], value.detach())
        torch.testing.assert_close(out["log_joint"], expected.detach())
        torch.testing.assert_close(out["gradient"]["z"], z.grad)
        raw = engine.call("raw", dict(a=a, position=dict(z=value.detach())))
        torch.testing.assert_close(raw["log_joint"], dist.log_prob(value.detach()))
    data = dict(a=a, position=dict(z=0.0), seed=123)
    hmc = engine.call("draw", dict(data, rate=0.12))
    draws = transform(hmc["draws"]["z"])
    assert dist.support.check(draws).all()
    guide = engine.call("guide", dict(data, log_scale=dict(z=-0.4), rate=0.003))
    assert guide["log_joint"].isfinite()
    assert guide["position"]["z"].isfinite()
    if family == "Uniform":
        assert draws.mean().item() == pytest.approx(0.75, abs=0.12)
        assert abs(guide["position"]["z"]) < 0.25


def test_transform_through_recursion():
    from tests.qiec.test_wasm_inference import RECURSIVE

    source = (
        RECURSIVE.split("export")[0]
        + """
object D : FinSet 1
object Out : Real 1
program interval(n:Int) : D -> Out
    let b <- sample Exponential(rate=1.0)
    let r <- recur(n,b)
    let z <- sample Uniform(low=r, high=b)
    return z
export interval
"""
    )
    engine = Engine(
        loads(source).compile_wasm(
            Export("interval", mode="gradient", unconstrained=True)
        )
    )
    out = engine.call("interval", dict(n=2, position=dict(b=math.log(3), z=0.0)))
    assert out["value"].item() == pytest.approx(2.0)
    assert out["log_joint"].item() == pytest.approx(math.log(3) - 3 - math.log(4))
    assert out["gradient"]["b"].item() == pytest.approx(-2.0)
    assert out["gradient"]["z"].item() == pytest.approx(0.0)
    engine.call("interval", dict(n=0, position=dict(b=0.0, z=0.0)), failure=11)


def test_cli_coordinate_selection(tmp_path):
    from quivers.cli import main
    from tests.qiec.test_wasm_runtime import REGRESSION

    path = tmp_path / "input.qvr"
    path.write_text(
        REGRESSION.replace("Normal(loc=0.0, scale=1.0)", "Exponential(rate=1.0)")
    )
    out = tmp_path / "model.wasm"
    args = [
        "compile",
        str(path),
        "--out",
        str(out),
        "--target",
        "wasm",
        "--export",
        "raw=p:gradient",
        "--export",
        "free=p:gradient",
        "--unconstrained",
    ]
    assert main([*args, "p"]) == 1
    assert not out.exists()
    assert main([*args, "free"]) == 0
    info = json.loads(out.with_suffix(".json").read_text())["exports"]
    assert "coordinates" not in info["raw"]
    assert info["free"]["coordinates"] == "unconstrained"
