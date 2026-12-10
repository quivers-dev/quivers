# Experiments

An *experiment* records the program, data, fixed values, inference configuration, seed, and
sweeps for a run. The module checker verifies the declaration. A content hash identifies each
run described by the experiment, so its results can be traced to the program, inputs, and
configuration that produced them. [Experiments](../../semantics/experiments.md) defines the
hashing, caching, and provenance rules.

## Form

```qvr
object Obs : FinSet 4

export program regression(scale : Real) : Obs -> Obs
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

experiment fit_regression
    program regression
    data y <- "data/y.json"
    fix scale = 1.0
    infer nuts(warmup = 500, draws = 1000, chains = 4)
    seed 7
```

An experiment is an indented block of clauses after `experiment NAME`. `program`, `infer`, and
`seed` are required and occur once; `reference` occurs at most once; the other clauses may repeat.

| Clause | Meaning |
| --- | --- |
| `program E` | the entry the experiment runs: a `program` or a `define` of the module, or `M.e` of an imported module `M` |
| `data x <- "PATH"` | bind the file's value to `x` |
| `data x <- dependency "NAME"` | bind the value of the package's [data dependency](#package-data) `NAME` to `x` |
| `fix x = V` | `x` takes the literal value `V` |
| `let x = EXPR` | bind the value of an expression before running the entry |
| `let x <- E(...)` | bind the result of a computation before running the entry |
| `infer M(k = v, ...)` | the inference method `M` and its options |
| `seed N` | the seed every draw of the run starts from |
| `sweep x in [V1, ..., Vn]` | `x` ranges over the listed values; the experiment is one run per point |
| `reference "PATH"` | the stored reference results `qvr experiment check` compares against |
| `tolerance k = v, ...` | the pinned tolerances of that comparison |
| `link P = M` | the hole `P` of the program's package is filled with the module `M` for this experiment |
| `handle I with H` | the handler `H` is installed for the instance `I` around the entry |

The values in `fix`, `sweep`, inference options, and tolerances use literal syntax.
The right-hand side of `let x = EXPR` can be a value expression. Paths are relative to
the module's directory.

The clause words `program`, `data`, `fix`, `infer`, `seed`, `sweep`, `reference`, and `tolerance`
are keywords only at the start of a clause, and `dependency` only after `<-` in a `data` clause, so
`data`, `seed`, `dependency`, and the others remain ordinary names everywhere else:

```qvr
define data(seed : Int) : Int !{} =
    let fix = seed
    return fix
```

An experiment runs the code and is not part of it. Like a test, it is kept beside the module's
statements: compiling, transpiling, and hashing the module never read it.

## Data and lockfiles

Run `qvr experiment lock model.qvr:posterior` to write the BLAKE3 digests of the
experiment's data and reference files to `qvr.experiments.lock`. Use `--update` after changing
a pinned file. Quivers checks data pins even when it uses a cached run.

Pass `--locked` to `run`, `check`, `hash`, or `export` to require a pin for every declared file.
Otherwise, Quivers hashes an unpinned file when it needs the digest. If a file has both an
inline `@blake3:HEX` pin and a lockfile pin, they must agree.

A file is read by the reader its suffix selects. A `.json` file is its JSON value. A `.csv` file
with a header row is one list per column, keyed by the column's header, with numeric cells read as
numbers; a file with one column is that column's list. A program parameter of a type with
[named axes](finite-axes.md) is given its data by label, as `qvr run` gives it.
[`register_reader`][quivers.experiments.data.register_reader] adds a reader for another suffix.

### Package data

A `data` clause can read an entry of the `[data]` table of the module's package, the nearest
`qvr.toml` at or above the module, instead of a file beside it:

```toml
[data]
responses = { path = "data/y.json" }
```

```qvr
object Obs : FinSet 4

export program regression(scale : Real) : Obs -> Obs
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

experiment fit_responses
    program regression
    data y <- dependency "responses"
    fix scale = 1.0
    infer sample
    seed 7
```

`qvr lock` pins the entry's content (see [data dependencies](packages.md#data-dependencies)), so the
clause writes no pin of its own. The clause binds what a file binding of the same content binds: a
file entry is read by the reader its suffix selects, and a Layers collection is its portable
snapshot, bound as a `std.layers.Snapshot`. A point's hash is the one a file binding of the same
content gives it, so moving data into the package's `[data]` table keeps every cached run.

`qvr experiment lock` records the entry's name and the pin `qvr.lock` holds for it. Planning refuses
a clause whose entry the manifest does not declare, that `qvr.lock` does not pin as the manifest
declares it, or whose `qvr.lock` pin differs from the one `qvr.experiments.lock` records; after
`qvr lock` pins changed data, `qvr experiment lock --update` accepts the new pin. Running refuses
content that no longer has its pin. A run's record names the entry beside the data's location, its
portable inputs pin the files the content is read from, and an exported crate carries the content.

### Layers snapshots

Install `quivers[layers]` to bind a [portable Layers snapshot](../../api/layers.md).
A `data` clause with the `.layers.json` suffix binds a `std.layers.Snapshot`. The
reader checks the file against its content pin and validates its records with Lairs.
The installed Layers lexicon tree must match the hash in the snapshot.

```qvr
import std.layers as L

define report(digest : String) : String !{} =
    return digest

experiment report_snapshot
    program report
    data snapshot <- "data/corpus.layers.json"
    let digest <- L.digest(snapshot)
    infer sample
    seed 1
```

`L.record_at(snapshot, uri)` looks up a record by AT-URI and returns an option.
`L.field(value, name)` returns `Some(L.Null)` for a JSON null and `None` when
the field is absent. Use `L.at(value, index)` to look up an array element by
its zero-based position. The run record includes the content pin and the
versioned reader identity.

The annotation join fixture uses `let` to project a discontinuous entity span
through a declared alignment and read two ranked dependency analyses. Its
source and target coordinates have distinct types even though the two
tokenizations have the same size. It retains unmapped source tokens, target
tokens without annotations, missing confidence scores, and observed zeros as
distinct cases. [Annotation join fixture](https://github.com/quivers-dev/quivers/blob/main/tests/experiments/fixtures/annotation-join.qvr)

The projection checks the records and tokenizations named by the selected
alignment. A zero-resumption handler turns a missing required record into an
`Err` that contains its AT-URI. The snapshot can retain unresolved references
that the projection never uses.

A projection that returns typed model rows can also be called from Python,
where it provides the data for a `DatasetSchema`. Both callers run the same
checked computation and use its record and alignment selections.
[Layers snapshots in Python](../../guides/analysis-data-and-formulas.md#layers-snapshots-quiversdata)

On a pinned snapshot, `std.layers.token_alignment` resolves a token
alignment by its AT-URI. `alignment_source` and `alignment_target` give
the checked tokenization spaces. `token_matches` maps a source index to
target indices, and `region_matches` maps a target index to source indices.
Both return distinct indices in the order they first occur in the alignment.
An unaligned index returns an empty list. An unresolved endpoint, a
mismatched space, or an invalid index is an error value. The snapshot
and tokenization identities must match even when their extents agree.

<!-- compile: qiec -->
```qvr
import std.data as D
import std.layers as L

define parser_tokens(
    corpus : L.Snapshot,
    alignment : String,
    presentation : L.TokenSpace,
    region : Int,
) : D.Result[L.AlignmentProblem, D.List[Int]] !{} =
    let linked <- L.token_alignment(corpus, alignment)
    case linked
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(link) =>
            L.region_matches(link, presentation, region)
```

In the [reading-time example](../../guides/analysis-data-and-formulas.md#check-a-reading-time-projection),
the projection requires one parser token for each selected presentation
region and computes Tenure at that token.

## Let bindings

An experiment's `let` bindings can read its `data`, `fix`, and `sweep` inputs and
any earlier `let` bindings. Use `=` for a value expression and `<-` to bind the
result of a computation. A binding that names a parameter of the entry must
have that parameter's type. A computation in a binding must have an empty
residual effect row.

```qvr
define center(raw : Real) : {centered : Real} !{} =
    return {centered = raw - 4.0}

export define predict(x : Real) : Real !{} =
    return x + 2.0

experiment compare
    program predict
    data raw <- "data/raw.json"
    sweep include_predictor in [true, false]
    let inputs <- center(raw)
    let x = select(include_predictor, inputs.centered, 0.0)
    infer sample
    seed 7
```

The second sweep point reuses `center(raw)` because both points use the same `raw` value.
Each point evaluates the second binding with its own value of
`include_predictor`. The run record identifies each binding's dependencies and
cached artifact. A local can have a type annotation, as in
`let x : Real = raw - 4.0`.

## Inference methods

| Method | Runs | Options (defaults) |
| --- | --- | --- |
| `sample` | a program or a computation, once on the reference machine | `fuel` (unbounded) |
| `exact` | a computation on the reference machine, its reals computed as rationals | `fuel` (unbounded) |
| `nuts` | a program's posterior, by the No-U-Turn sampler | `warmup` (500), `draws` (1000), `chains` (4) |
| `svi` | a program's posterior, by a mean-field normal guide | `steps` (1000), `learning_rate` (0.01), `draws` (1000) |
| `pathfinder` | a program's posterior, by multi-path Pathfinder | `paths` (4), `draws` (1000) |

An option the method does not have, a value of the wrong type, and a value below the option's
minimum are refused at the option. An omitted option takes its default, and writing the default out
does not change the experiment's hash.
[`register_method`][quivers.experiments.methods.register_method] adds a method.

`sample` and `exact` run the entry as [`qvr run`](execution-and-tooling.md) does: a computation
needs a value for every parameter; a program's parameters are its data and a sample site given a
value is conditioned on. A fitting method fits a program from any module graph: the model is
compiled from the program's [`ProgramSource`][quivers.modeling.source.ProgramSource], the root
module with every module it imports and the holes the experiment fills, so a program spread over
modules fits exactly as the same program written in one file does.

## Sweeps

```qvr
object Obs : FinSet 4

export program regression(scale : Real) : Obs -> Obs
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

experiment prior_sensitivity
    program regression
    data y <- "data/y.json"
    infer sample
    seed 3
    sweep scale in [0.5, 1.0, 2.0]
```

A sweep is a finite index type whose elements are its values. An experiment with sweeps is the
family of runs indexed by the product of its sweeps, in clause order, and each point has its own
hash and its own stored record. Changing one value of a sweep runs that point alone again.

## Linking holes and installing handlers

An experiment is where a generic model meets its world model and its data. A `link` clause fills a
[hole](linking-and-sites.md) of the program's package for this experiment only; a different
filling is a different program, so it has a different hash. A `handle` clause installs a
[handler](effects-and-handlers.md) around a computation entry, the first clause outermost, exactly
as `handle I with H in` written around a call of the entry does:

```qvr
effect World
    holds : Int -> Bool

instance world : World

handler parity for World : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes 1 =>
        let half = n / 2
        resume(2 * half == n)

define score(n : Int) : Real !{world} =
    let b <- perform world.holds(n)
    if b then
        return 1.0
    else
        return 0.25

experiment parity_run
    program score
    fix n = 4
    infer sample
    seed 0
    handle world with parity
```

The experiment runs the computation `parity_run.entry`, whose body installs the handlers around the
entry; a program's run fixes its own handlers, so a `handle` clause on a program is refused.

## Running

```text
qvr experiment run model.qvr:prior_sensitivity
qvr experiment hash model.qvr:prior_sensitivity
qvr experiment check model.qvr:prior_sensitivity
qvr experiment export model.qvr:prior_sensitivity --to crate/
```

`run` runs every point and stores each record under its hash in the project's cache
(`.qvr/cache`, see [`qvr cache`](../../api/cli.md#qvr-cache)). Running again reads the stored
records; a point whose hash changed runs again. `--rerun` computes every point regardless. `hash`
prints the experiment's hash and its points' hashes without running anything. `export` (and `run
--export DIR`) writes a Workflow Run RO-Crate of the runs with a W3C PROV account of each
([Provenance](../../semantics/experiments.md#provenance)).

## Checking against reference results

```qvr
object Obs : FinSet 4

export program regression(scale : Real) : Obs -> Obs
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

experiment posterior
    program regression
    data y <- "data/y.json"
    fix scale = 1.0
    infer nuts(warmup = 500, draws = 1000, chains = 4)
    seed 7
    reference "reference/posterior.json"
    tolerance mean = 0.1, sd = 0.2
```

`qvr experiment check` compares each point's run with the reference's point of the same swept
values. For a fit it compares every site's posterior mean, which must lie within `mean` reference
standard deviations of the reference mean, and its posterior standard deviation, which must lie
within `sd` times the reference standard deviation of it. For a run it compares the value, which
must lie within the absolute tolerance `value`. Each compared statistic needs a pinned tolerance.
`qvr experiment check --write-reference PATH` writes the current results to `PATH`. If the
experiment declares that path without an inline pin, the command also updates the lockfile.
To attach a new reference, add `reference "PATH"` and run `qvr experiment lock`.

## Literate documents

An experiment of a [literate module](literate-modules.md) can be woven into its prose with an
`{experiment}` directive, which records the experiment's hash beside its result, so a woven
number is refused once the experiment it came from changes.

### Pinned results

A `{qvr-result}` fence selects one observable of one immutable run. A
request gives the experiment, all zero-based sweep coordinates (or `[]`
for a singleton), the `run.record` digest from `qvr experiment run --json`,
and a selector. Give the module path relative to the document when the
experiment lives in another file. In a `.qvr.md` module, an omitted path
selects the document’s own experiment.

~~~markdown
```{qvr-result} response-interval
{"module":"model.qvr","experiment":"fit","point":[],"run":"RUN_DIGEST","select":"quantile.rate.95","require":"estimate","digits":6}
```
~~~

Native selectors start at `result.value` or `result.log_joint`. Append
field names or zero-based coordinates for structured values. A fit offers
`summary.SITE.STATISTIC` and `quantile.SITE.PERCENTILE`, with event coordinates
after the statistic or percentile where needed. A learning run offers
`metrics.NAME`, `exact.NAME` when the provider has an exact result, and
`losses.INDEX`. A second line in the request fence is an optional frozen
display. The verifier compares it with the selected value and formatter.

Use `qvr weave --verify DOCUMENT` to check the current plan, input pins,
record and display. Use `qvr weave --export-evidence DOCUMENT` to copy the
nominated records into the document's `evidence/` directory for publishing.
`qvr weave --stage MANIFEST DOCUMENT` verifies that export and stages the
manifest. `--recompute-projection` regenerates the manifest from the same
pinned records. `qvr experiment run --refresh-fit` performs fresh
inference or training, reuses compatible preparation, and records a new
attempt. Existing document requests still select their original runs.

### Finite learning

A pure QVR computation returning `std.learning.TrainingPlan` can be the
target of `infer learn`. The equivalent Python entry points are
`quivers.learning.TrainingSpec`, `check_plan`, and `run_plan`. They share the
checked support, parameter layout, and execution semantics. The finite
provider supports meaning-label likelihoods, direct preferences over
marginal meanings, and group-relative updates over sampled joint actions.

Use `qvr experiment run` to start training or continue an exact
`--resume CHECKPOINT`. The digest refers to the optimizer state, parameters,
RNG, and retained update evidence. `--stop-after STEPS` limits the cumulative
number of updates and leaves partial checkpoints outside the completed
point cache. Verification and export use stored evidence. The repository’s
`demos/noisy-parser` directory contains the QVR module and Quarto publication.
