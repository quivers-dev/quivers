# Compiling QVR to WebAssembly

Suppose we want to vary the weight a model assigns to a second prediction without sending
either prediction back to a server. We can compile the computation that combines them once,
copy both predictions into the browser's WebAssembly (Wasm) instance, and pass in a new
weight each time we run it.

Save the following definition in `mixture.qvr`.

```qvr
export define mix[n : Nat](
    x : Real[Fin n],
    y : Real[Fin n],
    p : Real,
) : Real[Fin n] !{} =
    return (1.0 - p) * x + p * y
```

Install the compiler with `pip install 'quivers[wasm]'`. Wasmtime assembles and validates
the binary at compile time. The browser uses its own WebAssembly engine.

```bash
qvr compile mixture.qvr --target wasm --export 'pair=mix[n=2]' --out mixture.wasm
```

Here `n` is fixed at compile time. To expose several lengths in the same module, repeat
`--export` with a different name for each length. The CLI resolves files and dotted
module names through the ordinary package loader and accepts public entries of the root
module. The Python equivalent for a checked program is

```python
from pathlib import Path
from quivers.dsl import load
from quivers.targets.wasm import Export

program = load("mixture.qvr")
artifact = program.compile_wasm(Export("mix", ("n=2",), alias="pair"))
artifact.write(Path("mixture.wasm"))
```

Serve the four files together. On an HTTPS page or localhost, load `mixture.mjs` and
`mixture.wasm` from a module script. The loader checks the binary digest against its
embedded interface. Use a trusted loader. The digest detects a mismatched pair of files.

```javascript
import {instantiate} from "./mixture.mjs"

const bytes = await (await fetch("./mixture.wasm")).arrayBuffer()
const module = await instantiate(bytes)
const mix = module.bind("pair", {
  x: {shape: [2], data: new Float64Array([0.8, 0.2])},
  y: {shape: [2], data: new Float64Array([0.4, 0.6])}
})
const first = mix({p: 0.25})
const second = mix({p: 0.75})
```

The first result assigns approximately 0.7 to the first outcome. The second assigns 0.5.
Each result owns its data. A binding copies any fixed arguments once and owns a separate
instance. To change a weight tensor on each call, pass it to the returned function instead.
The generated `mixture.d.mts` describes the argument and result types.

## The numerical profile

The compiler specializes a checked computation, discharges handlers where possible and
lowers the remaining operations to the shared numerical plan. A value export requires
a closed effect row. A discharged handler can, for instance, cause the plan to compute two
predictions and mix the results. Unresolved requests, provider callbacks, recursion and
general control flow require further implementation. The compiler refuses the entire set
of exports if any entry falls outside the profile. The module has no Python fallback.

The profile covers positive static tensor extents, scalar arithmetic, closed records and
up to two successive decisions on scalar Boolean or integer metadata. Numerical operations
include broadcast arithmetic, checked embedding lookups, projections, reductions,
RMS normalization, masked attention and immutable cache updates. Eligibility depends on
the *lowered* plan. A tabulation needs a recognized axis transformation. A pure signature
alone gives no guarantee that the computation will compile. The profile exports values
and checked failures. It provides neither a trace nor automatic derivatives.

Use finite inputs and intermediate scores. Wasm reductions add terms in index order.
Thus native PyTorch and Wasm may differ in rounding. The only possible function imports
are the unary double-precision functions `math.exp`, `math.log` and `math.log1p`. The
loader binds exactly the functions listed in the manifest.

## Calling a kernel from another runtime

The `mixture.json` manifest records the module digest, checked source fingerprint,
specializations, instruction names and the `qvr.wasm32.f64.v1` calling convention.
Each exported function accepts three byte offsets in the exported linear memory, in
the order *input*, *output*, *scratch*. Each frame starts on an eight-byte boundary.
Use disjoint ranges of the indicated sizes. The caller owns the frames and may reuse
scratch immediately after a call. The module never grows memory during execution.
The default maximum is 256 MiB. Set `--max-memory` in bytes to choose a different
limit, rounded down to 64 KiB pages.

Every leaf has a field path, shape, kind, relative byte offset and byte length.
A scalar has shape `[]`. The input path starts with the formal parameter name.
A single numerical result has an empty path. Use contiguous, row-major, little-endian
storage. The browser binding accepts a scalar directly or a tensor as `{shape, data}`.

| QVR | Storage | JavaScript scalar | Tensor data |
|---|---|---|---|
| Real | f64 | number | Float64Array |
| Int | signed i64 | bigint | BigInt64Array |
| Bool | byte, 0 or 1 | boolean | Uint8Array |

A zero return commits all results. For a nonzero status, look up the low byte in
`status`. The upper bits give the instruction number plus one, or zero for a frame
error. Bounds checks precede index narrowing. On a checked failure the output frame
retains its previous contents. The loader throws a range error carrying the status,
instruction number and entry location. If the engine traps, discard that invocation.

## Python interface

::: quivers.targets.artifact
    options:
      members:
        - Export
        - WasmArtifact

::: quivers.targets.wasm.compile_wasm
