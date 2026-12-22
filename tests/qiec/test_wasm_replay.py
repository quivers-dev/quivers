"""Replay a recorded execution, checking the entire dynamic address sequence."""

import pytest
import torch
from quivers.dsl import loads
from quivers.targets.wasm import Export
from tests.qiec.test_mixed_affine_control import _SOURCE
from tests.qiec.test_wasm import Engine
from tests.qiec.test_wasm_gibbs import CAT
from tests.qiec.test_wasm_runtime import REGRESSION

pytest.importorskip("wasmtime")


def build(source, name):
    return Engine(
        loads(source).compile_wasm(
            [
                Export(name, alias=k, mode=k, trace_capacity=12, address_capacity=256)
                for k in ("trace", "replay")
            ]
        )
    )


def test_affine_trace():
    e = build(_SOURCE, "subject")
    d = dict(p=0.5, q=0.5, c=1.0, s=1.0)
    counts = set()
    for seed in [1, 2, 7, 57777, 65555, 80000, 1234567]:
        trace = e.call("trace", dict(d, seed=seed))
        counts.add(int(trace["count"]))
        replay = e.call("replay", dict(d, trace=trace))
        for name, val in trace.items():
            assert torch.equal(val, replay[name]), name
    assert counts == {1, 2, 3}
    trace = e.call("trace", dict(d, seed=1))
    for key in ("sites", "addresses", "shots", "paths", "address_ends", "count"):
        changed = trace[key].clone()
        changed.reshape(-1)[0] += 1
        e.call("replay", dict(d, trace={**trace, key: changed}), failure=24)
    trace["events"][0] = 0.5
    e.call("replay", dict(d, trace=trace), failure=25)
    trace["events"][0] = 0.0
    e.call("replay", dict(d, trace=trace), failure=24)


def test_replay_recomputes_scores():
    e = build(REGRESSION, "p")
    d = dict(x=[1.0, 2.0], y=[1.0, 2.0])
    tr = e.call("trace", dict(d, seed=1345))
    tr["events"][0] = 1.0
    a = e.call("replay", dict(d, trace=tr))
    b = e.call("replay", dict(d, y=[0.0, 0.0], trace=a))
    assert a["value"] == b["value"] == 1.0
    assert (a["log_weight"] - b["log_weight"]).item() == pytest.approx(2.5)
    assert a["seed"] == tr["seed"] == b["seed"]


def test_replay_plate():
    e = build(CAT, "p")
    tr = e.call("trace", dict(t=[1.0, 2.0, 3.0], seed=913))
    tr["events"][:3] = torch.tensor([1.0, 0.0, 2.0])
    d = dict(t=[2.0, 3.0, 4.0], trace=tr)
    assert e.call("replay", d)["value"].tolist() == [1, 0, 2]
    for bad in (-1, 3, 0.1, float("nan")):
        tr["events"][1] = bad
        e.call("replay", d, failure=25)
