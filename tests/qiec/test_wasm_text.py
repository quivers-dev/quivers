"""Check text and discrete computations at both Wasm entry points."""

import json
import shutil
import subprocess

import pytest

from quivers.dsl import loads
from quivers.qiec.primitives import string_hash_value
from quivers.targets.wasm import Export
from tests.qiec.test_wasm import Engine

pytest.importorskip("wasmtime")

SOURCE = """
instance random : Random

define tag(s : String) : String !{random} =
    let z <- perform random.sample[Real](site("z"), Normal(loc=0.0,scale=1.0))
    if z > 0.0 then
        return s + "+"
    else
        return s + "-"

define code(s : String, t : String, n : Int) : {same: Bool, h: Int, cmp: Int, label: String} !{} =
    return {same=s == t, h=string_hash(s), cmp=string_compare(s,t), label=s + "→" + t + string(n)}

define item(a : {label: String, x: Real}) : Real !{} =
    return a.x * real(string_hash(a.label) % 7 + 1)

define copy(s : String) : String !{} =
    return s
"""


def test_raw_utf8():
    e = Engine(loads(SOURCE).compile_wasm(Export("copy", string_bytes=5)))
    e.mem.grow(e.store, 1)
    for data in [b"", b"abc", "🙂!".encode(), bytes.fromhex("f48fbfbf")]:
        raw = len(data).to_bytes(4, "little") + data
        e.mem.write(e.store, raw, 0)
        assert e.exports["copy"](e.store, 0, 16, 32) == 0
        assert e.mem.read(e.store, 16, 16 + len(raw)) == raw
    before = e.mem.read(e.store, 16, 32)
    for data in [
        "80",
        "c181",
        "df",
        "eda080",
        "e08080",
        "f0808080",
        "f4908080",
        "f5",
        "ffffff",
        "616263646566",
    ]:
        payload = bytes.fromhex(data)
        e.mem.write(e.store, len(payload).to_bytes(4, "little") + payload, 0)
        assert e.exports["copy"](e.store, 0, 16, 32) == 20
        assert e.mem.read(e.store, 16, 32) == before


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_js_text(tmp_path):
    art = loads(SOURCE).compile_wasm(
        [Export(name, string_bytes=65) for name in ("code", "item", "copy")]
        + [
            Export("item", alias="grad", mode="vjp", string_bytes=65),
            Export("tag", alias="trace", mode="trace", string_bytes=65),
            Export("tag", alias="many", mode="importance", steps=25, string_bytes=65),
        ]
    )
    art.write(tmp_path / "text.wasm")
    cases = [
        (s, t, string_hash_value(s), (s > t) - (s < t))
        for s, t in [
            ("", ""),
            ("é", "é"),
            ("🙂", "\ue001"),
            ("a", "aa"),
            ("ab", "ab"),
            ("\ufeff\x00!", "?"),
        ]
    ]
    subprocess.run(
        ["node", "--input-type=module"],
        cwd=tmp_path,
        check=True,
        text=True,
        input="""import {instantiate} from './text.mjs'
import assert from 'node:assert/strict'
import fs from 'node:fs'
const m=await instantiate(fs.readFileSync('text.wasm'))
const trace=m.bind('trace',{})
const many=m.bind('many',{})
const params={s:"λ",seed:73n}
const draws=many(params).draws.data
assert.equal(draws.length,25)
assert.equal(draws[0],trace(params).value)
assert.deepEqual(new Set(draws),new Set(["λ+","λ-"]))
const run=m.bind('code',{})
const score=m.bind('item',{})
const grad=m.bind('grad',{})
const copy=m.bind('copy',{})
for (const [s,t,h,cmp] of CASES) {
  assert.equal(copy({s}),s)
  const a={label:s,x:3}
  assert.equal(score({a}),3*(h%7+1))
  assert.equal(grad({a,cotangent:2}).gradient.a.x,2*(h%7+1))
  for(const n of [-(2n**63n),0n,2n**63n-1n]){
    assert.deepEqual({...run({s,t,n})},{same:s===t,h:BigInt(h),cmp:BigInt(cmp),label:s+'→'+t+String(n)})
  }
}
assert.throws(()=>copy({s:'\\ud800'}),/surrogate/)
assert.throws(()=>copy({s:'é'.repeat(33)}),/string_bytes/)
assert.throws(()=>run({s:'é'.repeat(31),t:'',n:0n}),/capacity/)
""".replace("CASES", json.dumps(cases)),
    )


def test_signed_arithmetic():
    source = """
define f(a : Int, b : Int) : Int !{} =
    return (a * b) % 7
"""
    engine = Engine(loads(source).compile_wasm("f"))
    assert engine.call("f", dict(a=-13, b=3)) == -4


def test_quote_string():
    """Exercise the generated instruction independently of the QVR surface."""
    import wasmtime
    from quivers.targets.wasm import _text

    store = wasmtime.Store()
    body = _text.emit("quote_string", ["(i32.const 0)"], "(i32.const 96)", 64)
    module = wasmtime.Module(
        store.engine,
        f"""(module
       (memory (export "m") 1)
       (func (export "quote") (result i32) (local $i i32) (local $j i32)
         {body} (i32.const 0)))""",
    )
    e = wasmtime.Instance(store, module, []).exports(store)
    m = e["m"]
    for s in (
        "",
        "a",
        "\n\t\x00",
        'say "hi"',
        "héllo語🙂",
        chr(92),
        chr(92) + '"',
        "x" * 62,
        '"' * 31,
    ):
        raw = s.encode()
        m.write(store, len(raw).to_bytes(4, "little") + raw, 0)
        assert e["quote"](store) == 0
        data = m.read(store, 96, 164)
        expected = (
            '"' + s.replace(chr(92), chr(92) * 2).replace('"', chr(92) + '"') + '"'
        ).encode()
        assert int.from_bytes(data[:4], "little") == len(expected)
        assert data[4:] == expected.ljust(64, b"\0")
    before = m.read(store, 96, 165)
    m.write(store, (32).to_bytes(4, "little") + b'"' * 32, 0)
    assert e["quote"](store) == 20
    assert m.read(store, 96, 165) == before
