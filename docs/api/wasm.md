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

For native compilation, install `pip install 'quivers[wasm]'`. Wasmtime assembles and
validates the binary. The browser build includes Wasmtime's `wat` assembler and
uses the browser's WebAssembly engine for validation and execution.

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

For a vector–Jacobian product (`mode="vjp"`), pass a `cotangent` with the shape
of the real-valued part of the result. For instance, if a function returns
`{mean : Real, variance : Real, count : Int}`, the cotangent
`{mean: 1, variance: 0}` selects the derivative of the mean. Both real fields
can contribute to a single reverse pass. The runtime records the numerical calls it makes on a *tape*.
It then visits these calls in reverse order, applying the derivative of each
call to the accumulated cotangent. If a handler resumes twice, for instance,
each resumption contributes to the gradient of any input they share.

The tape holds up to `tape_bytes=1048576` bytes by default. Choose a positive
multiple of eight. Status 19 indicates that a call exhausted this budget.
Each evaluation of a density starts with an empty tape. A program compiled
to a single numerical plan needs no runtime tape.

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
    --export 'chain=p:chain=10000' \
    --export 'hamiltonian=p:hmc=10000' --export 'variational=p:svi=8000'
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

Suppose we want to approximate the posterior with a Normal distribution. We can
estimate its mean and variance from Hamiltonian Monte Carlo (HMC) draws. Or we can
fit them directly by stochastic variational inference (SVI).

```javascript
const draws = api.bind("hamiltonian", data)({position, rate: 0.18, seed: 123n})
const q = api.bind("variational", data)({
  position, log_scale: {b: 0}, rate: 0.001, seed: 123n
})
const mean = q.position.b
const variance = Math.exp(2 * q.log_scale.b)
```

The exact mean and variance are 5/6 and 1/6. HMC uses unit mass, fresh momentum
and five leapfrog steps per proposal. Use `leapfrog_steps` on `Export` to change
the trajectory length. The product of the two step counts must fit within `fuel`.
The caller sets the step size and decides how many initial draws to discard.

The No-U-Turn Sampler (NUTS) chooses the trajectory length on each transition.
For instance, `Export("p", mode="nuts", warmup=500, steps=2000)` adapts the
step size by dual averaging and estimates a diagonal inverse mass from the first
500 positions. The sampler fixes both quantities before retaining 2,000 draws.
This is the native single warmup schedule. For the native windowed schedule,
use `adaptation="windowed"` or `--warmup posterior=500 --windowed posterior`
for an export named `posterior`. An initial search brackets a step size by
drawing fresh momenta. At the end of each slow window the sampler installs a
regularized metric, repeats the search and restarts dual averaging.
Warmups shorter than 20 transitions have one fast window and retain unit mass.
With the default of zero warmup iterations, the sampler uses unit mass and keeps the given step size.
Use `max_tree_depth` to limit doubling (default 10) and `target_accept` to set
the adaptation target (default 0.8). Every leapfrog step, including those
during warmup, counts against the call's `fuel` budget.

For correlated coordinates, use `mass_matrix="dense"` or
`--mass-matrix posterior=dense`. The sampler estimates the full covariance
during warmup. The returned `inverse_mass` matrix indexes the real fields in
position order, flattening each tensor in row-major order. The diagonal
default returns a record with the same real fields as the position.
With `mass_matrix="identity"`, the sampler keeps unit mass throughout.

SVI fits a diagonal Normal by drawing one standard Normal vector per update,
transforming it by the current means and standard deviations, and differentiating
the log joint at the resulting point. Each log standard deviation also receives
a contribution of one from the entropy term. To continue fitting, pass the returned
`position`, `log_scale` and `seed` into the next call. The reported `log_joint`
is evaluated at the final mean.

### Coordinates of a position

Suppose $b$ has an Exponential prior with rate one. A Normal guide for $b$
would assign positive probability to negative values. We can instead put the
Normal guide on $u = \log b$. The log density at $u$ is $-\exp u + u$.
The last term accounts for the change of variables.

For a QVR program, `svi` and `nuts` use unconstrained coordinates. To use the same coordinates
for a second export, set `unconstrained=True` on its `Export` or pass
`--export 'score=p:gradient' --unconstrained score`. The compiler consults the
native inference registry. It leaves real sites unchanged, exponentiates the
coordinate of a positive or nonnegative site, and uses a sigmoid for a unit interval.
For a Uniform site it scales the sigmoid to the specified bounds. Each bound may depend on values at earlier sites.

For a Dirichlet variable with $K$ categories, the raw position contains
$K$ probabilities. The unconstrained position has $K-1$ entries on its last
axis. The registry's stick-breaking transform converts each coordinate to
a fraction of the remaining mass. At a position of all zeros, the resulting
probabilities are all $1/K$. The compiler adds the log probabilities to get
the log Jacobian determinant. This calculation uses log fractions throughout,
so a small probability can contribute to the score even when it rounds to
zero on the probability scale. The `value` field retains all $K$ entries
when the program returns the probability vector.

An export marked `coordinates: "unconstrained"` in the manifest takes and returns
positions, proposals, draws and gradients in these coordinates. The reported
`log_joint` includes the log absolute Jacobian determinant. The program's `value`
is computed with the transformed sites. A mode in one coordinate system may map
to a different point from the mode in the other. For posterior prediction, convert
the draws back to the program's coordinates before conditioning on them.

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
| `gibbs` | `position`, `seed` | Finite-site draws, final position, log joint and seed |
| `chain` | `position`, positive proposal `scale`, `seed` | Gaussian random-walk Metropolis draws, decisions, final position, log joint and seed |
| `hmc` | `position`, positive `rate`, `seed` | Hamiltonian proposals with the same return fields as `chain` |
| `nuts` | `position`, positive initial `rate`, `seed` | As for `chain`, plus `step_size`, `inverse_mass` and per-draw `accept_prob`, `tree_depth`, `leapfrogs` and `diverged` |
| `svi` | `position`, `log_scale`, positive `rate`, `seed` | Fitted mean in `position`, `log_scale`, log joint and seed |
| `search` | `position`, positive `scale`, `seed` | Best position, log joint and seed after greedy Gaussian proposals |
| `replay` | `trace` from the same specialization | Recomputed value, scores and addresses with the recorded draws and unchanged seed |
| `trace` | `seed` | One program value, log weight, event count, site indices, event values and final seed |
| `importance` | `seed` | Program draws, log weights, normalized weights, event counts, starting seeds and final seed |
| `sample` | `seed`, any conditioned sites | Program value, realized position, log joint and final seed |
| `pathwise` | `noise` with one base draw per site component | Program value, position, log joint and gradient of the scalar return value with respect to real program arguments |

A program may have both continuous and discrete latent variables. Suppose
`z` is a Bernoulli draw and `b` is a Normal draw. Export the same program twice
with `--export 'switches=p:gibbs=1'` and `--export 'coefficients=p:hmc=1'`.
With both exports bound to the same observations, one sweep is

```javascript
const z = switches({position: {z: false, b: 0}, seed: 123n})
const b = coefficients({position: z.position, seed: z.seed, rate: 0.1})
```

The first call enumerates both values of `z` at the current `b`, scores the
observations under each and draws from the normalized conditional. The second
updates `b` at that `z`. Both return the whole position. Each records draws for
the sites it updates. For plates, Gibbs visits sites in declaration order and
elements in row-major order. Each Bernoulli element costs two evaluations and
each Categorical element costs one per category. The total across sweeps must
fit within `fuel`. Status 23 indicates an undefined conditional. Keep both
exports in the same coordinates when alternating updates.

For posterior prediction, use `Export("p", mode="sample", condition=("b",))`
and pass `position.b` from a posterior draw. The program reuses that value and
samples the remaining sites. In this particular regression, conditioning on `b`
leaves no sites to draw. To generate a new outcome, include a sample site for it.

Seeds are integers from 1 through 2,147,483,646. Each uniform advances the state by
multiplying by 48,271 modulo 2,147,483,647 and dividing the new state by the modulus.
Normal, HalfNormal, LogNormal and LogitNormal use two uniforms per variate in the Box–Muller transform.
The other base draws in the table below use one. Conditioned sites
consume none. A chain consumes one additional uniform per decision. For comparisons
across engines, replay positions or pass noise explicitly. Math libraries may differ
in rounding, and native PyTorch uses its own random number generator.

### Providing a log density

We can also fit a computation that takes a `position` record and returns a scalar
log density. For instance, the following computation gives the same posterior as
the regression when `location` is 5/6. It omits a constant that cancels in a
Metropolis ratio.

```qvr
export define density(position : {b : Real}, location : Real) : Real !{} =
    let d = position.b - location
    return -3.0 * d * d
```

Use `--export 'fit=density:fit=20'` and pass `{position: {b: 0}, location: 5/6, rate: 0.1}`.
The compiler differentiates only the real scalars and tensors in `position`.
The gradient, proposals and draws preserve its nested fields. A density has no
separate program value, so `joint` returns just `log_joint`.

For a recursive scalar density, `gradient`, `fit`, `hmc` and `svi` differentiate
the path taken at the current position. A computation can also return a record
with a scalar `log_joint` and a `gradient` matching `position`. The compiler
checks the fields and shapes. The author is responsible for that derivative.

### When a draw changes the rest of the program

In `trial.qvr`, a draw of `false` ends the computation. A draw of `true` incurs
a log weight of −1 and leads to a second draw.

```qvr
instance random : Random
instance score : Score
export define trial(p : Real) : Real !{random,score} =
    let keep <- perform random.sample[Bool](site("keep"), Bernoulli(probs=p))
    if keep then
        perform score.add(weight(-1.0))
        perform random.sample[Real](site("z"), Normal(loc=1.0,scale=1.0))
    else
        return 0.0
```

```bash
qvr compile trial.qvr --target wasm --out trial.wasm \
    --export 'paths=trial:importance=1024' --export 'event=trial:trace'
```

```javascript
import {instantiate} from "./trial.mjs"
const trial = await instantiate(await (await fetch("./trial.wasm")).arrayBuffer())
const paths = trial.bind("paths")({p: 0.5, seed: 1n})
const event = trial.bind("event")({p: 0.5, seed: paths.seeds.data[0]})
```

Each importance sample proposes a path from the prior. Thus only observations and
explicit scores enter `log_weights`. The module normalizes them across the batch,
refusing a batch in which every weight is zero. At `p = 0.5`, the fraction of total
weight on the longer paths should approach `1 / (1 + Math.E)`. Each such path has
three events, counting the score.

For path `i`, replay `paths.seeds.data[i]` with the same inputs. For instance,
to inspect the first occurrence of a draw or score, call
`trial.traceEvent("event", event, 0)`. Each event has a label, a value, a
source location, a static site identifier, a dynamic path and a resumption path.
The last three fields identify a request in the native evaluator. For instance,
if a fold calls `step` once per iteration, a draw in the second iteration may have
`dynamicPath` equal to `[{scope:"loop", key:1}, {scope:"call", key:"step#2"}]`.
The loop index starts at zero. The call ordinal starts at one and counts all
ordinary calls in the run. The path can also contain a traversal index,
a local instance, a handler return or an operation clause.

Suppose a handler resumes twice and each resumption reaches the same draw.
The two events have the same `staticSite`. Their `resumptionPath` fields are
`[0]` and `[1]`. Under a second such handler the path `[1, 0]` identifies the
first inner resumption of the second outer resumption. Scalar entries of a single
plated draw share the request address. Their order within the draw is row-major.

To replay the recorded draws under different inputs, add
`--export 'again=trial:replay'` alongside `event=trial:trace`. Use the same
specialization and capacities for both exports. Pass the returned trace as
`trace` to the second call. The program reads the recorded draw at each random
request and recomputes each score. It checks the number of events, their site
indices, dynamic addresses and resumption paths before returning. Changing a
branch may invalidate the trace. Status 24 indicates a mismatch and status 25
an invalid draw. This operation returns the observation and explicit score
weight, which excludes the log densities of the draws. Replay currently
requires built-in sample families.

At the frame boundary, `sites` indexes the manifest's event table from one,
`events` holds the scalar values and `shots` indexes the rows of `paths` from
one. Zero denotes the empty path. Each row holds a parent index and the
zero-based ordinal of a resumption. The loader follows the parents and
appends any ordinals the compiler recorded when discharging handlers.
The first `count` events are valid. The default `trace_capacity` allows 256
scalar events and 256 resumption nodes. The cumulative ends in `address_ends`
delimit slices of `addresses`. In those slices, the innermost frame comes first.
The loader resolves names against the instruction table and combines the live
frames with the site's declared provenance. The default `address_capacity`
allows 4,096 pairs across all events, including the components of clause keys.
Exceeding any of these limits fails the call.

### Differentiating a numerical computation

For a computation returning a scalar, tensor or record, `mode="vjp"` adds
an input `cotangent` with one leaf per real output. Nested records keep their
field names and omit fields with no real leaves. The export returns the primal `value`
and the vector–Jacobian product in `gradient`, indexed by the real input fields.
For instance, compile `mix` above with `--export 'back=mix[n=2]:vjp'`. Passing
`cotangent: {shape: [2], data: Float64Array.of(1, 0)}` along with the original
arguments gives `gradient.p` of approximately −0.4. The reverse pass is itself
a checked numerical plan.

### Limits

The public interface accepts numerical scalars, bounded UTF-8 strings, positive static tensor extents and closed records. Recursive data can be internal to a residual computation.
Numerical operations include checked embedding lookups, projections, reductions,
RMS normalization, masked attention and immutable cache updates. A tabulation
needs a recognized axis transformation. Each numerical region on a differentiable path needs a supported pullback.
Derivatives treat branch decisions and loop counts as fixed.

Joint scoring requires a fixed sequence of sample sites with static plates. The computation between two sites can make recursive calls and handle
effects. For instance, changing the depth of a recursive predictor changes
the tape and the likelihood while leaving the fields of `position` fixed.
A program whose control flow changes which sites occur can use `trace` or
`importance`.

For `pathwise`, each field of `noise` holds draws from the corresponding
base distribution. The `sample` and `trace` drivers generate these draws from
the seed. The table gives the value at a single site for a base draw $z$.

| Family | Base | Value |
|---|---|---|
| Normal, Cauchy, Gumbel, Laplace, Logistic | Same family with location 0 and scale 1 | $\mu + \sigma z$ |
| HalfNormal, HalfCauchy | Standard Normal or Cauchy, respectively | $\sigma \lvert z\rvert$ |
| LogNormal | Standard Normal | $\exp(\mu + \sigma z)$ |
| LogitNormal | Standard Normal | $\operatorname{sigmoid}(\mu + \sigma z)$ |
| Weibull, Frechet | Exponential with rate 1 | $s z^{1/k}$ and $s z^{-1/k}$, respectively |
| Kumaraswamy | Uniform on $[0,1)$ | $(1-z^{1/b})^{1/a}$ |
| Exponential | Exponential with rate 1 | $z / \lambda$ |
| Uniform | Uniform on $[0,1)$ | $a + (b-a) z$ |

For Gamma, InverseGamma, Chi2, Beta, FisherSnedecor, StudentT, HalfStudentT,
LogGamma and LogitBeta we can evaluate the joint and differentiate it, including
when one sample determines the shape of another distribution. We can thus fit
these models from a given initial position. The `sample`, `trace` and
`importance` modes draw these variables in program order. Each proposal for a
Gamma variate consumes one unit of fuel. Rejection makes the number of uniforms
variable. These nine families have no `pathwise` export yet.
The module computes log gamma and its first two derivatives
using the Stirling coefficients in `quivers.special`.

The scoring and tracing paths also handle Bernoulli and Categorical, with
probabilities or logits. The `trace` and `importance` modes handle open Random
and Score instances under data-dependent control. A scalar real QVR distribution with
scalar real or positive parameters and no static binders can provide its own
`sample` and `log_density` members if their bodies compile.

The browser needs a precompiled module. Arbitrary Python providers
and custom warmup schedules are outside this interface. Compilation fails
if any requested entry cannot be implemented. There is no Python fallback in the browser.

Use finite inputs and intermediate scores. Wasm reductions add terms in index order.
The loader binds only the unary double-precision functions the module imports from
`math`, including exponential, logarithmic, trigonometric and hyperbolic functions.
The module evaluates the error function and its complement internally.
This allows a QVR model to use GELU and its derivative without a browser
extension. Other supported activations include SiLU, Mish, ReLU6, ELU,
SELU, log sigmoid and softsign. At a tie, binary minimum and maximum send
the gradient to the first argument. A reduction over an axis divides the
gradient among tied entries.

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
| String | u32 byte count followed by UTF-8 | string | string[] for importance draws |

Use `Export("f", string_bytes=4096)` to set the maximum number of UTF-8 bytes
in each string, including intermediate results. Each slot occupies four bytes
plus this capacity, with padding between frame leaves for alignment. The
loader preserves leading byte order marks and embedded zeros. It rejects
unpaired surrogates. The module checks the encoding and length of raw input
slots before running the program. A string that exceeds the limit returns
status 20. A record with both strings and reals has cotangents only for
its real fields.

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
