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


TRANSFORMED = {
    "LogNormal": "loc=a, scale=2.0",
    "LogitNormal": "mu=a, sigma=2.0",
    "Weibull": "scale=a, concentration=2.0",
    "Frechet": "scale=a, concentration=2.0",
    "Kumaraswamy": "concentration1=a, concentration0=2.0",
}


@pytest.mark.parametrize("name", TRANSFORMED)
def test_transformed_law(name):
    from quivers.continuous.inline import _LogitNormal
    from quivers.continuous._shape_families import Frechet
    from quivers.inference.registry import _site_bijector

    prog = loads(f"""object D : FinSet 1
object Out : Real 1
program law(a:Real) : D -> Out
    let z <- sample {name}({TRANSFORMED[name]})
    return z
export law
""")
    e = Engine(
        prog.compile_wasm(
            [
                Export("law", mode=m, alias=m)
                for m in ("gradient", "pathwise", "sample", "trace", "replay")
            ]
            + [Export("law", mode="gradient", alias="free", unconstrained=True)]
        )
    )
    a = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    cls = {"LogitNormal": _LogitNormal, "Frechet": Frechet}.get(
        name, getattr(torch.distributions, name, None)
    )
    law = cls(a, torch.tensor(2.0, dtype=a.dtype))
    transform = _site_bijector(law.support, 1)
    for seed in (1, 23861, 452669):
        sample = e.call("sample", dict(seed=seed, a=1.5))
        trace = e.call("trace", dict(seed=seed, a=1.5))
        assert trace["seed"] == sample["seed"]
        assert trace["value"] == sample["value"]
        torch.testing.assert_close(law.log_prob(trace["value"]), sample["log_joint"])
        assert e.call("replay", dict(a=1.5, trace=trace))["value"] == trace["value"]
        trace["events"][0] = -1.0
        e.call("replay", dict(a=1.5, trace=trace), failure=25)
    for v in (-2.0, 0.0, 1.25):
        x = torch.tensor(v, dtype=a.dtype, requires_grad=True)
        val = transform(x)
        score = law.log_prob(val) + transform.log_abs_det_jacobian(x, val)
        out = e.call("free", dict(a=1.5, position=dict(z=v)))
        torch.testing.assert_close(out["log_joint"], score)
        torch.testing.assert_close(
            out["gradient"]["z"], torch.autograd.grad(score, x)[0]
        )
        raw = val.detach().requires_grad_()
        expected = law.log_prob(raw)
        out = e.call("gradient", dict(a=1.5, position=dict(z=raw.detach())))
        torch.testing.assert_close(out["log_joint"], expected)
        torch.testing.assert_close(
            out["gradient"]["z"], torch.autograd.grad(expected, raw)[0]
        )
    assert (
        e.call("gradient", dict(a=1.5, position=dict(z=-0.5)))["log_joint"] == -math.inf
    )
    out = e.call("pathwise", dict(a=1.5, noise=dict(z=0.25)))
    expected = {
        "LogNormal": (a + 0.5).exp(),
        "LogitNormal": (a + 0.5).sigmoid(),
        "Weibull": a * 0.5,
        "Frechet": a * 2,
        "Kumaraswamy": 0.5 ** (1 / a),
    }[name]
    torch.testing.assert_close(out["value"], expected)
    torch.testing.assert_close(
        out["gradient"]["a"], torch.autograd.grad(expected, a)[0]
    )


SHAPES = {
    "Gamma": "concentration=a, rate=2.0",
    "Chi2": "df=a",
    "InverseGamma": "concentration=a, rate=2.0",
    "Beta": "concentration1=a, concentration0=2.0",
    "FisherSnedecor": "df1=a, df2=2.0",
    "StudentT": "df=a, loc=0.0, scale=2.0",
    "HalfStudentT": "df=a, scale=2.0",
    "LogGamma": "concentration=a, rate=2.0",
    "LogitBeta": "concentration1=a, concentration0=2.0",
}


@pytest.mark.parametrize("name", SHAPES)
def test_density_and_registry(name):
    from quivers.continuous.inline import _HalfStudentT
    from quivers.continuous.log_space import LogGamma, LogitBeta
    from quivers.inference.registry import _site_bijector

    prog = loads(f"""object D : FinSet 1
object Out : Real 1
program law(a:Real) : D -> Out
    let z <- sample {name}({SHAPES[name]})
    return z
export law
""")
    e = Engine(
        prog.compile_wasm(
            [
                *(
                    Export("law", mode=m, alias=m)
                    for m in ("sample", "trace", "replay")
                ),
                Export("law", mode="gradient", alias="raw"),
                Export("law", mode="gradient", alias="free", unconstrained=True),
            ]
        )
    )
    cls = {
        "LogGamma": LogGamma,
        "LogitBeta": LogitBeta,
        "HalfStudentT": _HalfStudentT,
    }.get(name, getattr(torch.distributions, name, None))
    for alpha in (0.2, 1.0, 4.75, 50.0):
        a = torch.tensor(alpha, dtype=torch.float64)
        two = a.new_tensor(2.0)
        dist = (
            cls(a)
            if name == "Chi2"
            else cls(a, 0.0, two)
            if name == "StudentT"
            else cls(a, two)
        )
        for seed in (1, 18271, 444472):
            draw = e.call("sample", dict(a=alpha, seed=seed))
            trace = e.call("trace", dict(a=alpha, seed=seed))
            assert draw["seed"] == trace["seed"]
            assert draw["value"] == trace["value"] == draw["position"]["z"]
            torch.testing.assert_close(draw["log_joint"], dist.log_prob(draw["value"]))
            assert (
                e.call("replay", dict(a=alpha, trace=trace))["value"] == trace["value"]
            )
        transform = _site_bijector(dist.support, 1)
        for v in (-3.0, 0.0, 2.25):
            x = torch.tensor(v, dtype=a.dtype, requires_grad=True)
            val = transform(x)
            score = dist.log_prob(val) + transform.log_abs_det_jacobian(x, val)
            out = e.call("free", dict(a=alpha, position=dict(z=v)))
            torch.testing.assert_close(out["log_joint"], score)
            torch.testing.assert_close(
                out["gradient"]["z"], torch.autograd.grad(score, x)[0]
            )
            raw = val.detach().requires_grad_()
            expected = dist.log_prob(raw)
            out = e.call("raw", dict(a=alpha, position=dict(z=raw.detach())))
            torch.testing.assert_close(out["log_joint"], expected)
            torch.testing.assert_close(
                out["gradient"]["z"], torch.autograd.grad(expected, raw)[0]
            )
        if name in ("Beta", "Gamma", "Chi2"):
            for bound in (0.0, 1.0) if name == "Beta" else (0.0,):
                out = e.call("raw", dict(a=alpha, position=dict(z=bound)))
                torch.testing.assert_close(
                    out["log_joint"], dist.log_prob(a.new_tensor(bound))
                )
        e.call("raw", dict(a=-0.1, position=dict(z=0.5)), failure=11)


def test_dependent_shapes():
    """A latent concentration contributes through both normalizers."""
    p = loads("""object D : FinSet 1
object Out : Real 1
program dependent() : D -> Out
    let a <- sample Gamma(concentration=2.0, rate=1.0)
    let b <- sample Beta(concentration1=a, concentration0=1.5)
    return b
export dependent
""")
    engine = Engine(
        p.compile_wasm(Export("dependent", mode="gradient", unconstrained=True))
    )
    for x, y in [(-1.0, 2.0), (0.2, -3.0), (4.0, 0.3)]:
        a = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        b = torch.tensor(y, dtype=torch.float64, requires_grad=True)
        prior = torch.distributions.Gamma(a.new_tensor(2.0), a.new_tensor(1.0))
        cond = torch.distributions.Beta(a.exp(), a.new_tensor(1.5))
        expected = (
            prior.log_prob(a.exp())
            + a
            + cond.log_prob(b.sigmoid())
            + torch.nn.functional.logsigmoid(b)
            + torch.nn.functional.logsigmoid(-b)
        )
        expected.backward()
        res = engine.call("dependent", dict(position=dict(a=x, b=y)))
        torch.testing.assert_close(res["log_joint"], expected)
        torch.testing.assert_close(res["gradient"]["a"], a.grad)
        torch.testing.assert_close(res["gradient"]["b"], b.grad)


@pytest.mark.parametrize("name", SHAPES)
def test_prior_moments(name):
    from quivers.continuous.log_space import LogGamma, LogitBeta

    # Finite second and fourth moments, including for the F distribution.
    expr = SHAPES[name].replace("df2=2.0", "df2=20.0")
    p = loads(f"""object D : FinSet 1
object Out : Real 1
program law(a:Real) : D -> Out
    let z <- sample {name}({expr})
    return z
export law
""")
    e = Engine(p.compile_wasm(Export("law", mode="importance", steps=30000)))
    a = torch.tensor(12.0, dtype=torch.float64)
    draws = e.call("law", dict(a=a, seed=10077))["draws"]
    d = torch.distributions
    dist = {
        "Gamma": d.Gamma(a, 2.0),
        "InverseGamma": d.InverseGamma(a, 2.0),
        "Chi2": d.Chi2(a),
        "Beta": d.Beta(a, 2.0),
        "FisherSnedecor": d.FisherSnedecor(a, 20.0),
        "LogGamma": LogGamma(a, a.new_tensor(2.0)),
        "LogitBeta": LogitBeta(a, a.new_tensor(2.0)),
        "StudentT": d.StudentT(a, 0.0, 2.0),
        "HalfStudentT": d.StudentT(a, 0.0, 2.0),
    }[name]
    if name == "HalfStudentT":
        assert draws.min() >= 0
        assert draws.square().mean().item() == pytest.approx(
            dist.variance.item(), rel=0.05
        )
    else:
        assert abs(draws.mean() - dist.mean) < 0.03 * dist.stddev
        assert draws.var().item() == pytest.approx(dist.variance.item(), rel=0.08)


def test_mixed_shapes_stream():
    p = loads("""object D : FinSet 1
object Out : Real 1
program joint() : D -> Out
    let b <- sample Normal(loc=0.0,scale=1.0)
    let a <- sample Gamma(concentration=exp(b),rate=1.0)
    let p <- sample Beta(concentration1=a,concentration0=1.0)
    let y <- sample Normal(loc=p,scale=2.0)
    return y
export joint
""")
    e = Engine(
        p.compile_wasm(
            [Export("joint", mode=k, alias=k) for k in ("trace", "sample")]
            + [
                Export("joint", mode="sample", alias="given", condition=("a",)),
                Export("joint", mode="sample", alias="short", fuel=2),
            ]
        )
    )
    for seed in (1234, 78901, 9999999):
        tr = e.call("trace", dict(seed=seed))
        draw = e.call("sample", dict(seed=seed))
        assert tr["seed"] == draw["seed"]
        assert tr["value"] == draw["value"]
        for i, k in enumerate(("b", "a", "p", "y")):
            assert draw["position"][k] == tr["events"][i]
        conditioned = e.call("given", dict(seed=seed, position=dict(a=2.0)))
        assert conditioned["position"]["a"] == 2.0
        assert conditioned["position"]["b"] == draw["position"]["b"]
        assert conditioned["seed"] != draw["seed"]
        e.call("short", dict(seed=seed), failure=6)
