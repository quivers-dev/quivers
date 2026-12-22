"""Check the simplex coordinate system against native QVR and Torch."""

import pytest
import torch

pytest.importorskip("wasmtime")
from quivers.dsl import loads
from quivers.inference.registry import _site_bijector
from quivers.targets.wasm import Export
from tests.qiec.test_wasm import Engine

SOURCE = """object D : FinSet 1
object K : FinSet 3
object G : FinSet 2
object Out : Real 1
program p(a:Real[Fin K]) : D -> Out
    let w <- sample Dirichlet(concentration=a) [over=K]
    return w
export p
"""


@pytest.mark.parametrize("plated", [False, True])
def test_simplex(plated):
    source = SOURCE.replace("let w <-", "let w : G <-") if plated else SOURCE
    e = Engine(
        loads(source).compile_wasm(
            [
                Export("p", mode="gradient", unconstrained=True, alias="free"),
                Export("p", mode="gradient", alias="raw"),
                *(Export("p", mode=m, alias=m) for m in ("trace", "sample", "replay")),
            ]
        )
    )
    a = torch.tensor([0.5, 2.0, 3.0], dtype=torch.float64)
    d = torch.distributions.Dirichlet(a)
    transform = _site_bijector(d.support, 3)
    for values in ([0.0, 0.0], [-2.0, 1.0], [2.0, -3.0]):
        x = a.new_tensor(
            [values, values[::-1]] if plated else values, requires_grad=True
        )
        v = transform(x)
        score = (d.log_prob(v) + transform.log_abs_det_jacobian(x, v)).sum()
        score.backward()
        out = e.call("free", dict(a=a, position=dict(w=x.detach())))
        torch.testing.assert_close(out["value"], v)
        torch.testing.assert_close(out["log_joint"], score)
        torch.testing.assert_close(out["gradient"]["w"], x.grad)
        raw = v.detach().requires_grad_()
        density = d.log_prob(raw).sum()
        density.backward()
        out = e.call("raw", dict(a=a, position=dict(w=raw.detach())))
        torch.testing.assert_close(out["log_joint"], density)
        torch.testing.assert_close(out["gradient"]["w"], raw.grad)
    for seed in (1, 18271, 444472):
        sample = e.call("sample", dict(a=a, seed=seed))
        trace = e.call("trace", dict(a=a, seed=seed))
        assert trace["seed"] == sample["seed"]
        torch.testing.assert_close(trace["value"], sample["value"])
        torch.testing.assert_close(
            d.log_prob(trace["value"]).sum(), sample["log_joint"]
        )
        replay = e.call("replay", dict(a=a, trace=trace))
        torch.testing.assert_close(trace["value"], replay["value"])
        trace["events"][0] *= 0.5
        e.call("replay", dict(a=a, trace=trace), failure=25)


def test_nuts_simplex():
    e = Engine(
        loads(SOURCE).compile_wasm(
            Export(
                "p",
                mode="nuts",
                warmup=500,
                steps=6000,
                adaptation="windowed",
                mass_matrix="dense",
            )
        )
    )
    a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    out = e.call("p", dict(a=a, position=dict(w=[0.0, 0.0]), rate=0.2, seed=17))
    assert out["draws"]["w"].shape == (6000, 2)
    d = torch.distributions.Dirichlet(a)
    values = _site_bijector(d.support, 3)(out["draws"]["w"])
    torch.testing.assert_close(values.mean(0), d.mean, rtol=0.0, atol=0.02)
    torch.testing.assert_close(values.var(0), d.variance, rtol=0.0, atol=0.006)


def test_categorical_posterior():
    model = loads("""object Rows : FinSet 6
object K : FinSet 3
object Out : Real 1
program estimate(y:Int[Fin Rows]) : Rows -> Out
    let w <- sample Dirichlet(concentration=1.0) [over=K]
    observe y : Rows <- Categorical(probs=w)
    return w
export estimate
""")
    e = Engine(
        model.compile_wasm(Export("estimate", mode="nuts", warmup=500, steps=5000))
    )
    out = e.call(
        "estimate",
        dict(position=dict(w=[0.0, 0.0]), y=[0, 0, 1, 1, 1, 1], rate=0.15, seed=321),
    )
    d = torch.distributions.Dirichlet(
        torch.tensor([3.0, 5.0, 1.0], dtype=torch.float64)
    )
    draws = _site_bijector(d.support, 3)(out["draws"]["w"])
    torch.testing.assert_close(draws.mean(0), d.mean, rtol=0.0, atol=0.02)
