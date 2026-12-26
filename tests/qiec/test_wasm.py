"""Execute compiled programs through the frame ABI and the generated loader."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from quivers.cli import main
from quivers.dsl import load, loads
from quivers.targets.wasm import Export
from tests.qiec.tensor_example import SOURCE, case, reference
from tests.qiec.test_tensor_plan import EMBEDDINGS
from tests.qiec.test_tensor_records import SOURCE as RECORDS

if sys.platform == "emscripten":
    import js
    from pyjs import to_js
else:
    wasmtime = pytest.importorskip("wasmtime")

HANDLER = """
family Row : Type = Real[Fin 3]
effect Route
    extra : Row -> Row
instance route : Route
define plan(x : Row) : Row !{route} =
    let z <- perform route.extra(x)
    return z * z

handler fork for Route : Row -> Row with (
    second : Row,
    p : Real,
)
    return y =>
        return y
    extra(first : Row) resumes omega =>
        let a <- resume(first)
        let b <- resume(second)
        return (1.0 - p) * a + p * b

export define mix(x : Row, y : Row, p : Real) : Row !{} =
    handle route with fork(y, p) in
        plan(x)
"""

ARITHMETIC = """
export define scale[n : Nat](x : Real[Fin n], p : Real) : Real[Fin n] !{} =
    return x * p

export define ratio(x : Real[Fin 3], d : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. sqrt(x[i]) / d[i]

export define positive(x : Real) : Bool !{} =
    return x > 0.0

export define invert(flag : Bool) : Bool !{} =
    return not flag
"""

DTYPES = {"integer": torch.int64, "real": torch.float64, "truth": torch.bool}


class Instance:
    """Exercise the same raw ABI through the local WebAssembly engine."""

    def __init__(self, binary, imports, memory="memory"):
        if sys.platform == "emscripten":
            module = js.WebAssembly.Module.new(to_js(binary))
            actual = js.WebAssembly.Module.imports(module)
            assert [(i.module, i.name) for i in actual] == imports
            env = js.Object.new()
            env.math = js.Math
            exports = js.WebAssembly.Instance.new(module, env).exports
            self.exports = {
                key: js.Reflect.get(exports, key) for key in js.Object.keys(exports)
            }
        else:
            self.store = wasmtime.Store()
            module = wasmtime.Module(self.store.engine, binary)
            assert [(i.module, i.name) for i in module.imports] == imports
            functions = [
                wasmtime.Func(self.store, i.type, getattr(math, i.name))
                for i in module.imports
            ]
            self.exports = wasmtime.Instance(self.store, module, functions).exports(
                self.store
            )
        self.mem = self.exports[memory]

    def grow(self):
        if sys.platform == "emscripten":
            self.mem.grow(1)
        else:
            self.mem.grow(self.store, 1)

    def write(self, data, offset):
        if sys.platform == "emscripten":
            js.Uint8Array.new(self.mem.buffer).set(to_js(data), offset)
        else:
            self.mem.write(self.store, data, offset)

    def read(self, start, end):
        if sys.platform == "emscripten":
            return bytearray(
                js.Uint8Array.new(self.mem.buffer, start, end - start).to_py()
            )
        return self.mem.read(self.store, start, end)

    def invoke(self, name, *args):
        if sys.platform == "emscripten":
            return self.exports[name](*args)
        return self.exports[name](self.store, *args)


class Engine(Instance):
    def __init__(self, artifact):
        interface = json.loads(artifact.manifest)
        assert sha256(artifact.binary).hexdigest() == interface["sha256"]
        self.entries = interface["exports"]
        super().__init__(artifact.binary, [("math", k) for k in interface["imports"]])

    def call(self, name, inputs, *, failure=0):
        info = self.entries[name]
        # Use a nonzero arena. Leave space for the caller's own state.
        self.grow()
        start = 64
        end = start + info["inputs"]["size"]
        tmp = end + info["outputs"]["size"]
        for leaf in info["inputs"]["leaves"]:
            v = inputs
            for field in leaf["path"]:
                v = v[field]
            t = torch.as_tensor(v, dtype=DTYPES[leaf["kind"]])
            assert list(t.shape) == leaf["shape"]
            self.write(t.contiguous().numpy().tobytes(), start + leaf["offset"])
        before = self.read(0, tmp)
        status = self.invoke(name, start, end, tmp)
        assert status & 255 == failure, status
        assert self.read(0, end) == before[:end]
        if failure:
            assert self.read(0, tmp) == before
            return info["instructions"][(status >> 8) - 1]
        result = {}
        for leaf in info["outputs"]["leaves"]:
            addr = end + leaf["offset"]
            raw = self.read(addr, addr + leaf["size"])
            value = torch.frombuffer(raw, dtype=DTYPES[leaf["kind"]]).reshape(
                leaf["shape"]
            )
            if not leaf["path"]:
                return value
            dest = result
            for k in leaf["path"][:-1]:
                dest = dest.setdefault(k, {})
            dest[leaf["path"][-1]] = value
        return result


def test_realized_functor_preserves_written_axes():
    fixture = Path(__file__).parents[1] / "fixtures/axes/functor_axis_order/single.qvr"
    program = load(fixture)
    (name,) = [
        item.name
        for item in program.qiec.computations
        if item.name.endswith("Reader(single.Small):apply")
    ]
    engine = Engine(program.compile_wasm(Export(name, alias="first_column")))
    matrix = torch.arange(1, 7, dtype=torch.float64).reshape(3, 2)
    for x in (matrix, matrix.flip(0)):
        result = engine.call("first_column", dict(m=x))
        torch.testing.assert_close(result, x[:, 0])
        torch.testing.assert_close(result, program.compile_tensor(name)(x))


def test_checked_axis_round_trip():
    from tests.qiec.test_tensor_compile import POSITIONS

    program = loads(POSITIONS)
    engine = Engine(program.compile_wasm("gather"))
    x = torch.tensor([2.0, 5.0, 7.0], dtype=torch.float64)
    torch.testing.assert_close(engine.call("gather", dict(x=x)), x)


def test_grouped_attention_and_dynamic_indices():
    static, t = case(5, 7, 4, 2, 3, 9)
    p = loads(SOURCE)
    art = p.compile_wasm(Export("transform", static))
    engine = Engine(art)
    assert "attention" in engine.entries["transform"]["instructions"]
    t["mask"][2] = False
    for ids in ([1, 1, 0, 1], [0, 1, 0, 1]):
        t["ix"] = torch.tensor(ids)
        expected = reference(t)
        actual = engine.call("transform", t)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    t["ix"][1] = 2**32
    assert engine.call("transform", t, failure=3) == "select_rows"


def test_masked_softmax_and_independent_banks():
    p = loads(
        SOURCE
        + """
define many[m : Nat](x : Real[Fin m,Fin 5,Fin 7], q : Real[Fin 4,Fin 7,Fin 3], key : Real[Fin 2,Fin 7,Fin 3], val : Real[Fin 2,Fin 7,Fin 3], out : Real[Fin 4,Fin 3,Fin 7], ix : Int[Fin 4], mask : Bool[Fin 5,Fin 5], a : Real[Fin 7], b : Real[Fin 7], up : Real[Fin 7,Fin 9], down : Real[Fin 9,Fin 7]) : Real[Fin m,Fin 5,Fin 7] !{} =
    let ids = for i : Fin m. i
    traverse(ids, i -> transform(x[i],q,key,val,out,ix,mask,a,b,up,down))
"""
    )
    a = Engine(
        p.compile_wasm(
            [Export("many", ("m=3",)), Export("probabilities", ("a=2", "b=3"))]
        )
    )
    _, t = case(5, 7, 4, 2, 3, 9)
    t["x"] = torch.stack([t["x"], -t["x"], t["x"].flip(0)])
    t["mask"][1] = False
    y = a.call("many", t)
    torch.testing.assert_close(
        y,
        torch.stack([reference(dict(t, x=x)) for x in t["x"]]),
        atol=1e-12,
        rtol=1e-12,
    )
    z = torch.tensor([[1.0, -900.0, 100.0], [9.0, 1.0, 0.0]], dtype=torch.float64)
    keep = torch.tensor([[False, True, False], [False] * 3])
    expected = p.compile_tensor("probabilities", static_arguments=("a=2", "b=3"))(
        z, keep
    )
    torch.testing.assert_close(a.call("probabilities", dict(z=z, keep=keep)), expected)


def test_handled_two_shots():
    p = loads(HANDLER)
    a = p.compile_wasm("mix")
    assert not json.loads(a.manifest)["imports"]
    e = Engine(a)
    for weight in (0.0, 0.125, 0.5, 1.0):
        x = torch.tensor([-1.0, 2.0, 3.0], dtype=torch.float64)
        y = torch.tensor([1.0, 7.0, 5.0], dtype=torch.float64)
        actual = e.call("mix", dict(x=x, y=y, p=weight))
        torch.testing.assert_close(
            actual, (1 - weight) * x.square() + weight * y.square()
        )
    with pytest.raises(ValueError, match="residual effect"):
        p.compile_wasm("plan")


def test_embeddings_check_full_width_before_addressing():
    p = loads(EMBEDDINGS)
    e = Engine(p.compile_wasm(["prefix", "column"]))
    ids = torch.tensor([[1, 1], [0, 4], [2, 4]])
    table = torch.arange(10, dtype=torch.float64).reshape(5, 2)
    torch.testing.assert_close(
        e.call("prefix", dict(ids=ids, table=table)),
        p.compile_tensor("prefix")(ids, table),
    )
    for bad in (-1, 5, 2**32, 2**63 - 1, -(2**63)):
        ids[2, 1] = bad
        assert e.call("prefix", dict(ids=ids, table=table), failure=3) == "select_rows"


def test_record_updates_branch_scope_and_strictness():
    e = Engine(loads(RECORDS).compile_wasm(["write", "lookup", "branch", "start"]))
    x = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4)
    history = e.call("start", dict(x=x, mask=[True, False, False], i=1))
    row = x[:, :1] + 20
    result = e.call("write", dict(history=history, row=row, active=True))
    assert result["accepted"]
    updated = result["updated"]
    assert updated["slot"] == 2 and updated["valid"].tolist() == [True, True, False]
    torch.testing.assert_close(updated["bank"][:, 1:2], row)
    history["slot"] = 2**32 + 1
    result = e.call("write", dict(history=history, row=row, active=True))
    assert not result["accepted"]
    torch.testing.assert_close(result["updated"]["bank"], x)
    bad = dict(x=x[0].reshape(4, 3)[:, :2], ids=[4, 0], flag=False)
    assert not e.call("branch", bad)["output"].any()
    assert e.call("lookup", bad, failure=3) == "select_rows"
    assert e.call("branch", dict(bad, flag=True), failure=3) == "select_rows"


def test_scalar_domains_abi_and_specialization():
    p = loads(ARITHMETIC)
    requests = [
        "ratio",
        "positive",
        "invert",
        Export("scale", ("n=3",), "triple"),
        Export("scale", ("n=5",), "five"),
    ]
    art = p.compile_wasm(requests)
    assert p.compile_wasm(requests).binary == art.binary
    e = Engine(art)
    assert e.call("positive", dict(x=1.0))
    assert e.call("invert", dict(flag=False))
    assert e.call("five", dict(x=range(5), p=-2.0)).tolist() == [0, -2, -4, -6, -8]
    args = dict(x=[4, 1, 9], d=[2, 1, 1])
    assert e.call("ratio", args).tolist() == [1, 1, 3]
    assert e.call("ratio", dict(args, d=[2, 1, -0.0]), failure=4) == "div_real"
    assert e.call("ratio", dict(args, x=[4, 1, -1]), failure=5) == "sqrt"
    for bases in ((0, 0, 0), (0, 48, 48), (1, 48, 72), (-8, 48, 72), (0, 48, -8)):
        assert e.invoke("ratio", *bases) == 1
    e.write(b"\x02", 0)
    assert e.invoke("invert", 0, 8, 16) & 255 == 2


def test_refusals_before_publication(tmp_path):
    p = loads(ARITHMETIC)
    for spec in (
        [],
        ["ratio", "ratio"],
        ["memory"],
        ["absent"],
        [Export("scale", ("n=8192",))],
    ):
        with pytest.raises(ValueError):
            p.compile_wasm(spec, max_memory=65536)
    source = tmp_path / "source.qvr"
    source.write_text(
        ARITHMETIC + "\ndefine hidden(x : Real) : Real !{} =\n    return x\n"
    )
    target = tmp_path / "arith.wasm"
    args = [
        "compile",
        str(source),
        "--target",
        "wasm",
        "--out",
        str(target),
        "--export",
        "small=scale[n=4]",
    ]
    assert main([*args, "--export", "hidden"]) == 1
    assert not target.exists()
    assert main(args) == 0
    assert target.read_bytes().startswith(b"\0asm")
    for ext in (".json", ".mjs", ".d.mts"):
        assert target.with_suffix(ext).is_file()


def run_loader(
    directory: Path, stem: str, body: str, *, sidecar: str | None = None
) -> None:
    """Run the identical loader assertions inside the browser or under Node."""
    sidecar = sidecar or stem
    if sys.platform == "emscripten":
        from pyjs import run_sync

        run_sync(
            js.checkLoader(
                (directory / f"{stem}.mjs").read_text(),
                body,
                to_js((directory / f"{stem}.wasm").read_bytes()),
                (directory / f"{sidecar}.json").read_text(),
            )
        )
        return
    if shutil.which("node") is None:
        pytest.skip("Node is unavailable")
    subprocess.run(
        ["node", "--input-type=module"],
        cwd=directory,
        check=True,
        text=True,
        input=f"""
import {{instantiate}} from './{stem}.mjs'
import assert from 'node:assert/strict'
import fs from 'node:fs'
const bytes=fs.readFileSync('{stem}.wasm')
const fixture=fs.readFileSync('{sidecar}.json','utf8')
{body}
""",
    )


def test_browser_loader(tmp_path: Path):
    art = loads(EMBEDDINGS).compile_wasm("prefix")
    art.write(tmp_path / "test.wasm")
    run_loader(
        tmp_path,
        "test",
        """
const module=await instantiate(bytes)
const table={data:Float64Array.from({length:10},(_,i)=>i),shape:[5,2]}
const ids={data:new BigInt64Array([1n,1n,0n,4n,2n,4n]),shape:[3,2]}
const run=module.bind('prefix',{table})
table.data.fill(100)
const first=run({ids})
assert.deepEqual([...first.data],[6,9,8,11,16,19])
ids.data[0]=2n**32n
assert.throws(()=>run({ids}),/index outside axis/)
ids.data.fill(0n)
assert.deepEqual([...run({ids}).data],[0,3,0,3,0,3])
assert.equal(first.data[0],6)
assert.throws(()=>run({ids,table}),/Unexpected input/)
assert.throws(()=>run({ids:{...ids,shape:[2,3]}}),/shape/)
assert.throws(()=>run({ids:{...ids,data:new Float64Array(6)}}),/type/)
bytes[12]^=1
await assert.rejects(instantiate(bytes),/disagree/)
""",
    )


def test_prefix_axes_slices_and_product_gradients():
    p = loads("""
define prepare(ids : Int[Fin 3,Fin 2], x : Real[Fin 3,Fin 2]) : {mask : Bool[Fin 3,Fin 3], rows : Real[Fin 2 + Fin 1,Fin 2], indices : Int[Fin 3]} !{} =
    let all = for i : Fin 3. true
    let segment = for i : Fin 3. 0
    let index = for i : Fin 3. int(i)
    let valid = for j : Fin 3. ids[j,0] != 0
    let mask = for i : Fin 3, j : Fin 3. all[i] && valid[j] && segment[i] == segment[j] && index[j] <= index[i]
    let first = slice(x, 0, 1, axis=0)
    let rest = slice(x, 1, 2, axis=0)
    return {mask=mask,rows=concat(rest,first,axis=0),indices=index}
""")
    ids = torch.tensor([[1, 2], [0, 2], [3, 3]])
    x = torch.arange(6, dtype=torch.float64).reshape(3, 2).requires_grad_()
    output = Engine(p.compile_wasm("prepare")).call(
        "prepare", dict(ids=ids, x=x.detach())
    )
    native = p.compile_tensor("prepare")(ids, x)
    assert output["indices"].tolist() == [0, 1, 2]
    assert output["mask"].tolist() == [
        [True, False, False],
        [True, False, False],
        [True, False, True],
    ]
    for field, item in output.items():
        torch.testing.assert_close(item, native.field(field))
    torch.testing.assert_close(output["rows"], x.roll(-1, 0))
    (grad,) = torch.autograd.grad(native.field("rows")[0].sum(), x)
    assert grad.tolist() == [[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]]


def test_host_arithmetic_and_memory_liveness():
    p = loads("""
define inc(i : Int) : Int !{} =
    return i+1

define chain(x : Real[Fin 12]) : {before : Real[Fin 12], after : Real[Fin 12]} !{} =
    let a = x+x
    let b = a*a
    let c = b+b
    let d = c*c
    return {before=a,after=d+d}
""")
    engine = Engine(p.compile_wasm(["inc", "chain"]))
    assert engine.call("inc", {"i": 2**63 - 1}).item() == -(2**63)
    layout = engine.entries["chain"]
    assert layout["scratch"] == 3 * 12 * 8
    out = engine.call("chain", dict(x=torch.ones(12)))
    assert (out["before"] == 2).all() and (out["after"] == 128).all()


def test_math_imports_reduction_and_transpose():
    p = loads("""
define row(x : Real[Fin 3,Fin 2]) : Real[Fin 2,Fin 3] !{} =
    let y = transpose(x)
    return log_softmax(y,axis=1)
define curve(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return sigmoid(x) * softplus(x)
""")
    a = p.compile_wasm(["row", "curve"])
    assert json.loads(a.manifest)["imports"] == ["exp", "log", "log1p"]
    e = Engine(a)
    x = torch.tensor([[-1000.0, 3.0], [-1.0, 0.0], [5.0, 40.0]], dtype=torch.float64)
    torch.testing.assert_close(e.call("row", dict(x=x)), x.T.log_softmax(-1))
    for v in x.T:
        torch.testing.assert_close(
            e.call("curve", dict(x=v)), v.sigmoid() * torch.nn.functional.softplus(v)
        )
