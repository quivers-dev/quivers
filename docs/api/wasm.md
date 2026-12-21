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

## What runs in the browser?

The compiler specializes each checked computation. When it can resolve a handler at
compile time, it can often express the entire computation as one numerical plan. For
instance, a handler that resumes twice can produce a plan that computes two predictions
and averages them. The manifest labels this entry `numerical`.

When the number of calls or resumptions depends on an input, the compiler can instead
emit a Wasm program that keeps track of calls, handlers and suspended computations.
This *residual* program calls the same numerical kernels. It can execute recursive
calls, scrutinize constructors and variants, run loops, and handle requests under masks.
A handler can update its state when it resumes. If it resumes twice, each resumption
reinstalls the captured computation. Use `Export("f", mode="runtime")` to request this
execution strategy explicitly.

Each residual invocation has a budget of `fuel=1_000_000` control transfers and
`stack_bytes=1048576` bytes for frames, captured continuations and allocated values.
Set these limits on the Python `Export` object. A call that exceeds either limit
fails without committing any results. The storage becomes available again on return.

## Fitting a model

Save this regression in `regression.qvr`. The prior and observation noise both have
unit variance.

```qvr
object Row : FinSet 2
object Out : Real 1
program p(x:Real[Fin Row], y:Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b*x
    observe y:Row <- Normal(loc=mu, scale=1.0)
    return b
export p
```

We can use the same declaration to evaluate the derivative of the log joint, find
a posterior mode and sample from the posterior. Each export selects a computation
to run inside the module.

```bash
qvr compile regression.qvr --target wasm --out regression.wasm \
    --export 'score=p:gradient' --export 'fit=p:fit=20' \
    --export 'chain=p:chain=10000'
```

```javascript
import {instantiate} from "./regression.mjs"

const api = await instantiate(await (await fetch("./regression.wasm")).arrayBuffer())
const data = {
  x: {shape: [2], data: Float64Array.of(1, 2)},
  y: {shape: [2], data: Float64Array.of(1, 2)}
}
const position = {b: 0}
const score = api.bind("score", data)({position})
const fit = api.bind("fit", data)({position, rate: 0.1})
const sample = api.bind("chain", data)
const first = sample({position, seed: 17n, scale: 0.7})
const next = sample({position: first.position, seed: first.seed, scale: 0.7})
```

For these data the derivative is `5 - 6*b`. Thus `score.gradient.b` is 5, and
`fit.position.b` approaches 5/6. Each call to `sample` returns 10,000 successive
positions in `draws.b.data`, including repetitions on rejection. Passing both the
last position and the returned seed continues the chain.

### Choosing an entry point

A `position` record has one field per sample label, with the shape of that site.
Use `Export("p", alias="fit", mode="fit", steps=20)` in Python for the second
export above. The step count defaults to one and cannot exceed `fuel`.

| Mode | Additional inputs | Result |
|---|---|---|
| `joint` | `position` for the sampled sites | Program `value` and `log_joint` at that position |
| `gradient` | `position` | Same, plus `gradient` of the log joint with respect to the sites |
| `fit` | `position`, positive `rate` | Final position and log joint after fixed-rate gradient ascent |
| `transition` | `position`, symmetric `proposal`, `uniform` strictly between 0 and 1 | Metropolis decision `accepted`, resulting position and log joint |
| `chain` | `position`, positive proposal `scale`, `seed` | Gaussian random-walk Metropolis draws, decisions, final position, log joint and seed |
| `sample` | `seed`, any conditioned sites | Program value, realized position, log joint and final seed |
| `pathwise` | `noise` with a standard Normal variate per site component | Program value, position, log joint and gradient of the scalar return value with respect to real program arguments |

For posterior prediction, use `Export("p", mode="sample", condition=("b",))`
and pass `position.b` from a posterior draw. The program reuses that value and
samples the remaining sites. In this particular regression, conditioning on `b`
leaves no sites to draw. To generate a new outcome, include a sample site for it.

Seeds are integers from 1 through 2,147,483,646. Each uniform advances the state by
multiplying by 48,271 modulo 2,147,483,647 and dividing the new state by the modulus.
Each Normal variate uses two uniforms in the Box–Muller transform. Conditioned sites
consume none. A chain consumes one additional uniform per decision. For comparisons
across engines, replay positions or pass noise explicitly. Math libraries may differ
in rounding, and native PyTorch uses its own random number generator.

### Differentiating a numerical computation

For a computation with a single real scalar or tensor result, `mode="vjp"` adds
an input `cotangent` with the result's shape. The export returns the primal `value`
and the vector–Jacobian product in `gradient`, indexed by the real input fields.
For instance, compile `mix` above with `--export 'back=mix[n=2]:vjp'`. Passing
`cotangent: {shape: [2], data: Float64Array.of(1, 0)}` along with the original
arguments gives `gradient.p` of approximately −0.4. The reverse pass is itself
a checked numerical plan.

### Limits

The public interface accepts numerical scalars, positive static tensor extents
and closed records. Recursive data can be internal to a residual computation.
Numerical operations include checked embedding lookups, projections, reductions,
RMS normalization, masked attention and immutable cache updates. A tabulation
needs a recognized axis transformation. Reverse differentiation requires a
numerical plan with supported derivatives, including after handler discharge.

Program drivers specialize fixed sequences of Normal sample sites with static
plates. They score Normal observations and Boolean observations from
`Bernoulli(logits=...)`. Dynamic stochastic addresses, arbitrary foreign providers, general
trace inspection, NUTS and variational inference drivers remain outside this interface.
Compilation fails if any requested entry cannot be implemented. There is no Python
fallback in the browser.

Use finite inputs and intermediate scores. Wasm reductions add terms in index order.
The loader binds only the unary double-precision functions the module imports from
`math`, drawn from `exp`, `log`, `log1p` and `cos`.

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
or runtime error without a numerical instruction. Bounds checks precede index narrowing. On a checked failure the output frame
retains its previous contents. The loader throws a range error carrying the status,
instruction number and entry location. If the engine traps, discard that invocation.

## Python interface

::: quivers.targets.artifact
    options:
      members:
        - Export
        - WasmArtifact

::: quivers.targets.wasm.compile_wasm
