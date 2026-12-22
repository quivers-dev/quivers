"""Exercise exact conditional enumeration, replay and mixed-site updates."""

import math
import pytest
import torch

pytest.importorskip("wasmtime")
from quivers.dsl import loads
from quivers.targets.wasm import Export
from tests.qiec.test_wasm import Engine

CAT = """object Row : FinSet 3
object Class : FinSet 3
object Out : Real 1
program p(t : Real[Fin Class]) : Row -> Out
    let z : Row <- sample Categorical(probs=t)
    return z
export p
"""

COIN = """object Row : FinSet 1
object Out : Real 1
program p(y : Bool) : Row -> Out
    let z <- sample Bernoulli(probs=0.25)
    let chance = select(z, 0.9, 0.1)
    observe y <- Bernoulli(probs=chance)
    return z
export p
"""


def test_plate_and_resume():
    engine = Engine(
        loads(CAT).compile_wasm(
            [
                Export("p", mode="gibbs", steps=n, alias=k)
                for k, n in [("chain", 6000), ("half", 3000)]
            ]
        )
    )
    args = dict(t=[1.0, 2.0, 7.0], seed=14, position=dict(z=[0, 1, 0]))
    result = engine.call("chain", args)
    first = engine.call("half", args)
    second = engine.call(
        "half", dict(args, seed=first["seed"], position=first["position"])
    )
    draws = result["draws"]["z"]
    assert torch.equal(draws, torch.cat([first["draws"]["z"], second["draws"]["z"]]))
    assert torch.equal(draws[-1], result["position"]["z"])
    assert second["seed"] == result["seed"]
    assert draws.shape == (6000, 3)
    probs = torch.tensor([0.1, 0.2, 0.7], dtype=torch.float64)
    for i, p in enumerate(probs):
        assert ((draws == i).double().mean(0) - p).abs().max() < 0.025
    assert result["log_joint"].item() == pytest.approx(
        probs[draws[-1]].log().sum().item()
    )
    engine.call("half", dict(args, position=dict(z=[0, 3, 0])), failure=3)


def test_coin_posterior():
    engine = Engine(
        loads(COIN).compile_wasm(
            [
                Export("p", mode="joint", alias="joint"),
                Export("p", mode="gibbs", steps=10000),
                Export("p", mode="sample", alias="predict", condition=("z",)),
            ]
        )
    )
    args = dict(y=True, position=dict(z=False))
    score = engine.call("joint", args)
    assert score["log_joint"].item() == pytest.approx(math.log(0.075))
    pred = engine.call("predict", dict(args, seed=7))
    assert not pred["position"]["z"] and not pred["value"]
    result = engine.call("p", dict(args, seed=19))
    assert result["draws"]["z"].double().mean().item() == pytest.approx(0.75, abs=0.018)


def test_mixed():
    source = (
        COIN.replace(
            "    let z <-",
            "    let b <- sample Normal(loc=0.0, scale=1.0)\n    let z <-",
        )
        .replace("select(z, 0.9, 0.1)", "select(z, b, -1.0 * b)")
        .replace("probs=chance", "logits=chance")
    )
    engine = Engine(
        loads(source).compile_wasm(
            [
                Export("p", mode="gradient", alias="diff"),
                Export("p", mode="gibbs", steps=8000),
                Export("p", mode="hmc", alias="cont", steps=10),
            ]
        )
    )
    args = dict(y=True, position=dict(z=True, b=math.log(9)))
    score = engine.call("diff", args)
    assert set(score["gradient"]) == {"b"}
    assert score["gradient"]["b"].item() == pytest.approx(0.1 - math.log(9))
    discrete = engine.call("p", dict(args, seed=111))
    assert discrete["draws"]["z"].double().mean().item() == pytest.approx(
        0.75, abs=0.02
    )
    assert discrete["position"]["b"].item() == args["position"]["b"]
    step = engine.call(
        "cont",
        dict(args, seed=discrete["seed"], rate=0.15, position=discrete["position"]),
    )
    assert step["draws"]["b"].shape == (10,)
    assert step["position"]["z"] == discrete["position"]["z"]


def test_dead_conditional():
    engine = Engine(
        loads(COIN.replace("0.9, 0.1", "0.0, 0.0")).compile_wasm(
            Export("p", mode="gibbs")
        )
    )
    engine.call("p", dict(y=True, position=dict(z=True), seed=71), failure=23)
    with pytest.raises(ValueError, match="fuel"):
        loads(CAT).compile_wasm(Export("p", mode="gibbs", steps=2, fuel=17))


@pytest.mark.parametrize(
    "source, inputs",
    [
        (CAT, {"t": [1.0, 2.0, 4.0]}),
        (COIN, {"y": True}),
        (COIN.replace("probs=0.25", "logits=0.5"), {"y": False}),
    ],
)
def test_discrete_sample_matches_trace(source, inputs):
    engine = Engine(
        loads(source).compile_wasm(
            [Export("p", mode=k, alias=k) for k in ("sample", "trace", "joint")]
        )
    )
    for seed in (13, 190050, 123450, 1828, 12345678):
        draw = engine.call("sample", dict(inputs, seed=seed))
        trace = engine.call("trace", dict(inputs, seed=seed))
        joint = engine.call("joint", dict(inputs, position=draw["position"]))
        assert torch.equal(draw["value"], trace["value"])
        assert draw["seed"] == trace["seed"]
        assert draw["log_joint"] == joint["log_joint"]
