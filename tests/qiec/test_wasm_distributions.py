"""Compare trace, replay, prediction and reparameterization under the same law."""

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
