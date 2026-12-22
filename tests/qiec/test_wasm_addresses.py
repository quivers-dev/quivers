"""Compare native and Wasm provenance for stochastic resumptions."""

import shutil
import subprocess

import pytest

pytest.importorskip("wasmtime")
from quivers.targets.wasm import Export, compile_wasm
from tests.qiec.test_bernoulli_authored_handlers import (
    _checked,
    _entry,
    _SOURCE,
    _oracle,
)
from tests.qiec.test_wasm import Engine


def addresses(engine, trace):
    events = engine.entries["subject"]["events"]
    for i in range(int(trace["count"])):
        event = events[int(trace["sites"][i]) - 1]["provenance"]
        shot = int(trace["shots"][i])
        path = []
        while shot:
            parent, ordinal = trace["paths"][shot - 1].tolist()
            assert parent < shot
            path.append(ordinal)
            shot = parent
        yield event["static_site"], (*reversed(path), *event["resumption_path"])


def test_shots_match_finite_oracle():
    module = _checked()
    site = str(_entry(module).body.computation.then.first.request.origin.static_site)
    engine = Engine(compile_wasm(module, [Export("subject", mode="trace")]))
    expected = next(iter(_oracle(site)))
    keys = [(address[0], address[2]) for address, _ in expected]
    for seed in (1, 48, 8599):
        trace = engine.call("subject", dict(p=2 / 7, q=3 / 5, seed=seed))
        assert list(addresses(engine, trace)) == keys


def test_nested_shots_restore_parent():
    source = (
        _SOURCE.split("define subject")[0]
        + """
define leaf(p : Real) : Real !{random} =
    handle branch with combine in
        let v <- perform branch.split(p)
        let coin <- perform random.sample[Bool](site("coin"), Bernoulli(probs=v))
        if coin then
            return 1.0
        else
            return 0.0

define both(p : Real) : Real !{random} =
    handle branch with combine in
        let v <- perform branch.split(p)
        let inner <- leaf(v)
        let more <- perform random.sample[Real](site("next"), Normal(loc=inner,scale=1.0))
        return more

define subject(p : Real) : Real !{random} =
    let joined <- both(p)
    perform random.sample[Real](site("last"), Normal(loc=joined,scale=1.0))
"""
    )
    engine = Engine(
        compile_wasm(
            _checked(source),
            [
                Export("subject", mode="trace", trace_capacity=7),
                Export("subject", mode="trace", alias="small", trace_capacity=5),
            ],
        )
    )
    data = dict(p=0.5, seed=19)
    engine.call("small", data, failure=16)
    trace = engine.call("subject", data)
    assert [p for _, p in addresses(engine, trace)] == [
        (0, 0),
        (0, 1),
        (0,),
        (1, 0),
        (1, 1),
        (1,),
        (),
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_browser_shots(tmp_path):
    from quivers.qiec.discharge import discharge_module

    original = _checked()
    discharged = discharge_module(original).module
    for module in (original, discharged):
        art = compile_wasm(module, [Export("subject", mode="trace")])
        art.write(tmp_path / "trace.wasm")
        assert 'traceEvent(name: "subject"' in art.declarations
        subprocess.run(
            ["node", "--input-type=module"],
            cwd=tmp_path,
            check=True,
            text=True,
            input="""
import {instantiate} from "./trace.mjs"
import fs from "node:fs"
import assert from "node:assert/strict"
const api=await instantiate(fs.readFileSync("trace.wasm"))
const trace=api.bind("subject")({p:0.3,q:0.6,seed:17n})
const event=i=>api.traceEvent("subject",trace,i)
assert.deepEqual(event(0).resumptionPath,[0])
assert.deepEqual(event(1).resumptionPath,[1])
assert.equal(event(0).staticSite,event(1).staticSite)
assert.throws(()=>event(2),RangeError)
trace.shots.data[0]=1n
trace.paths.data[0]=1n
assert.throws(()=>event(0),/Cyclic/)
""",
        )
