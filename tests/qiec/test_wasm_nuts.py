"""Differential checks against the native NUTS kernel, with a common random stream."""

import math


import pytest
import torch

pytest.importorskip("wasmtime")
from quivers.inference.mcmc import NUTSKernel, PotentialFn
from quivers.inference.registry import LatentRegistry
from tests.test_inference_mcmc import _standard_normal_program
from quivers.qiec._tensor_plan import TensorCompileError
from quivers.dsl import loads
from quivers.targets.wasm import Export
from tests.qiec.test_wasm import Engine
from tests.qiec.test_wasm_inference import SCORE, RECURSIVE

ARGS = dict(position=dict(b=0.0), location=1.0, seed=17, rate=0.1)


class Quadratic(PotentialFn):
    def value_and_grad(self, z):
        d = z - 1.0
        return -3 * (d @ d), -6 * d


@pytest.mark.parametrize(
    "rate,warmup,depth,adaptation",
    [
        (0.1, 0, 6, "single"),
        (0.25, 0, 2, "single"),
        (20.0, 0, 5, "single"),
        (0.15, 12, 5, "single"),
        (0.1, 12, 5, "windowed"),
        (0.2, 25, 5, "windowed"),
    ],
)
def test_native_decisions(monkeypatch, rate, warmup, depth, adaptation):
    steps = 25
    engine = Engine(
        loads(SCORE).compile_wasm(
            Export(
                "density",
                mode="nuts",
                warmup=warmup,
                steps=steps,
                max_tree_depth=depth,
                adaptation=adaptation,
            )
        )
    )
    actual = engine.call("density", dict(ARGS, rate=rate))
    assert isinstance(actual, dict)
    seed = 17

    def u():
        nonlocal seed
        seed = seed * 48271 % 2147483647
        return seed / 2147483647

    def noise(dim, **kwargs):
        return torch.tensor(
            [
                math.sqrt(-2 * math.log(u())) * math.cos(math.tau * u())
                for _ in range(dim)
            ],
            dtype=torch.float64,
        )

    monkeypatch.setattr(
        torch, "rand", lambda *a, **kw: torch.tensor(u(), dtype=torch.float64)
    )
    monkeypatch.setattr(torch, "randn", noise)
    kernel = NUTSKernel(step_size=rate, max_tree_depth=depth, adaptation=adaptation)
    model = _standard_normal_program(1)
    registry = LatentRegistry.from_model(model, set())
    z = torch.zeros(1, dtype=torch.float64)
    state = kernel.init(registry, model, z, {}, z)
    potential = Quadratic(model, registry, z, {})
    if warmup:
        kernel.start_adaptation(warmup)
        for _ in range(warmup):
            state = kernel.step(state, potential)
        kernel.stop_adaptation()
    assert actual["step_size"].item() == pytest.approx(kernel.step_size)
    for i in range(steps):
        state = kernel.step(state, potential)
        for field, stat in (
            ("tree_depth", "tree_depth"),
            ("leapfrogs", "num_steps"),
            ("accepted", "accepted"),
            ("diverged", "diverged"),
            ("accept_prob", "accept_prob"),
        ):
            assert actual[field][i].item() == pytest.approx(state.stats[stat], abs=1e-6)
        assert actual["draws"]["b"][i].item() == pytest.approx(
            state.position.item(), abs=1e-6
        )
    assert actual["seed"].item() == seed


@pytest.mark.parametrize("adaptation", ["single", "windowed"])
def test_recursive_nuts(adaptation):
    engine = Engine(
        loads(RECURSIVE).compile_wasm(
            Export(
                "density", mode="nuts", warmup=500, steps=10000, adaptation=adaptation
            )
        )
    )
    args = dict(position=dict(b=0.0), n=1, seed=17, rate=0.1)
    out = engine.call("density", args)
    assert isinstance(out, dict)
    draws = out["draws"]["b"]
    assert draws.mean().item() == pytest.approx(1, abs=0.04)
    assert draws.var().item() == pytest.approx(1 / 6, abs=0.02)
    assert out["inverse_mass"]["b"].item() == pytest.approx(1 / 6, abs=0.05)
    assert not out["diverged"].any()
    assert out["log_joint"].item() == pytest.approx(-3 * (draws[-1].item() - 1) ** 2)
    again = engine.call("density", args)
    assert isinstance(again, dict)
    assert torch.equal(draws, again["draws"]["b"])


def test_budget():
    engine = Engine(loads(SCORE).compile_wasm(Export("density", mode="nuts", fuel=1)))
    engine.call("density", ARGS, failure=6)
    for request in [
        Export("density", mode="nuts", adaptation="windowed"),
        Export("density", mode="nuts", adaptation="bad", warmup=100),
        Export("density", mode="nuts", max_tree_depth=0),
        Export("density", mode="nuts", warmup=-1),
        Export("density", mode="nuts", warmup=2, fuel=2),
        Export("density", mode="nuts", max_tree_depth=31),
        Export("density", mode="nuts", target_accept=1),
    ]:
        with pytest.raises(TensorCompileError, match="NUTS"):
            loads(SCORE).compile_wasm(request)


def test_cli_warmup(tmp_path):
    import json
    from quivers.cli import main

    path = tmp_path / "model.qvr"
    path.write_text(SCORE)
    out = path.with_suffix(".wasm")
    args = [
        "compile",
        str(path),
        "--target",
        "wasm",
        "--out",
        str(out),
        "--export",
        "posterior=density:nuts=25",
        "--export",
        "density:gradient",
    ]
    for bad in ["density=12", "posterior=-1", "posterior"]:
        assert main([*args, "--warmup", bad]) == 1
        assert not out.exists()
    assert main([*args, "--warmup", "posterior=12"]) == 0
    entry = json.loads(out.with_suffix(".json").read_text())["exports"]["posterior"]
    assert entry["warmup"] == 12
    assert entry["adaptation"] == "single"
    assert main([*args, "--windowed", "posterior"]) == 1
    assert main([*args, "--warmup", "posterior=50", "--windowed", "posterior"]) == 0
    entry = json.loads(out.with_suffix(".json").read_text())["exports"]["posterior"]
    assert entry["adaptation"] == "windowed"
