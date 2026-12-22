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
        art = compile_wasm(
            module,
            [
                Export("subject", mode="trace"),
                Export("subject", alias="again", mode="replay"),
            ],
        )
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
const again=api.bind("again",{p:0.3,q:0.6})
const replay=again({trace})
assert.deepEqual(replay,trace)
assert.deepEqual(api.traceEvent("again",replay,1),event(1))
trace.shots.data[0]=1n
trace.paths.data[0]=1n
assert.throws(()=>event(0),/Cyclic/)
assert.throws(()=>again({trace}),/replay address/)
""",
        )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_dynamic_paths_match_native_before_and_after_discharge(tmp_path):
    import json
    from quivers.qiec import discharge_module
    from tests.qiec.test_discharge import (
        _module,
        _ADDRESS_SOURCE,
        _CLAUSE_SOURCE,
        _INLINED_ADDRESS_SOURCE,
        _RETURN_ADDRESS_SOURCE,
        _CAPTURED_CALL_SOURCE,
        _request_addresses,
    )

    src = (
        _ADDRESS_SOURCE
        + _CLAUSE_SOURCE
        + _INLINED_ADDRESS_SOURCE
        + _RETURN_ADDRESS_SOURCE
        + _CAPTURED_CALL_SOURCE
    )
    names = (
        "report_twice",
        "report_nested",
        "report_through_call",
        "return_subject",
        "return_shots_subject",
        "local_subject",
        "scoped_shots",
        "scoped_bound_parent",
        "scoped_tail_parent",
        "mixed_local_parent",
        "retained_local_parent",
        "report_captured",
        "report_tail",
        "report_cycle",
        "report_lexical_cycle",
        "capture_within",
    )
    for name in names:
        effect, handler, ty = (
            ("random", "draw", "Real")
            if name == "scoped_shots"
            else ("score", "accumulate", "Real * LogWeight")
        )
        src += f"""
define browser_{name}(x : Real) : Real !{{{effect}}} =
    {name}(x)

define native_{name}(x : Real) : {ty} !{{}} =
    handle {effect} with {handler} in
        {name}(x)
"""
    module = _module(src)
    expected = {
        name: _request_addresses(module, "native_" + name, 1.0) for name in names
    }
    (tmp_path / "native.json").write_text(json.dumps(expected))
    for target in (module, discharge_module(module).module):
        artifact = compile_wasm(
            target,
            [Export("browser_" + name, alias=name, mode="trace") for name in names],
        )
        artifact.write(tmp_path / "model.wasm")
        subprocess.run(
            ["node", "--input-type=module"],
            cwd=tmp_path,
            check=True,
            text=True,
            input="""
import {instantiate} from "./model.mjs"
import fs from "node:fs"
import assert from "node:assert/strict"
const api=await instantiate(fs.readFileSync("model.wasm"))
const expected=JSON.parse(fs.readFileSync("native.json"))
for (const [name,addresses] of Object.entries(expected)) {
  const trace=api.bind(name)({x:1,seed:17n})
  const actual=Array.from({length:Number(trace.count)},(_,i)=>{
    const e=api.traceEvent(name,trace,i)
    return [e.staticSite,e.dynamicPath.map(f=>[f.scope,f.key]),e.resumptionPath]
  })
  console.log(name)
  assert.deepEqual(actual,addresses)
  trace.address_ends.data[0]=-1n
  assert.throws(()=>api.traceEvent(name,trace,0),RangeError)
}
""",
        )


def test_nested_iteration_path_and_capacity():
    from tests.qiec.test_stacked_occurrences import _GRID

    engine = Engine(
        compile_wasm(
            _checked(_GRID),
            [
                Export("grid", mode="trace", address_capacity=24),
                Export("grid", alias="short", mode="trace", address_capacity=23),
            ],
        )
    )
    args = dict(uss=[[0.0] * 3] * 2, seed=17)
    engine.call("short", args, failure=16)
    result = engine.call("grid", args)
    assert isinstance(result, dict)
    assert result["address_ends"][:7].tolist() == [4, 8, 12, 16, 20, 24, 24]
    origins = engine.entries["grid"]["instructions"]
    for i in range(6):
        outer, inner = divmod(i, 3)
        call, loop, row, top = result["addresses"][4 * i : 4 * i + 4].tolist()
        assert top == [-5, outer] and loop == [-5, inner]
        assert (origins[row[0]], row[1]) == ("row", 1 + 4 * outer)
        assert (origins[call[0]], call[1]) == ("inner_step", 2 + 4 * outer + inner)
