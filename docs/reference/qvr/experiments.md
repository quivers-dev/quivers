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
| `data x <- experiment E` | bind the value of the run experiment `E` to `x`; `E` is an experiment of the module, or `M.e` of an imported module `M` |
| `data x <- experiment E [select=S]` | bind the projection `S` of the fit experiment `E` to `x` |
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
A computation's static `Nat` extent is read off the data that fills the parameter it shapes, so
`define ones[n : Nat](messages : String[Fin n])` runs from `fix messages = ["a", "b", "c"]` alone.
An extent no parameter's axis shapes is given by `fix n = 3` or `sweep n in [2, 3]`, with a natural
number; a `data`, upstream, or `let` clause fills a parameter, never an extent.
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
experiment's data and reference files, and those of every experiment it
[reads](#reading-another-experiment), to `qvr.experiments.lock`. Use `--update` after changing
a pinned file. Quivers checks data pins even when it uses a cached run.

Pass `--locked` to `run`, `check`, `hash`, or `export` to require a pin for every declared file.
Otherwise, Quivers hashes an unpinned file when it needs the digest. If a file has both an
inline `@blake3:HEX` pin and a lockfile pin, they must agree.

The lockfile also pins the table of every [table-backed relation](relation-declarations.qvr.md#relations-read-from-tables)
in the experiment's module graph, under the module that declares the relation and the relation's
name, so the experiments of a project that reach one relation share its pin. A table pinned in
the lockfile must keep its locked content for every run, with or without `--locked`; under
`--locked`, a table with neither an inline pin nor a lockfile pin is refused.

A file is read by the reader its suffix selects. A `.json` file is its JSON value, read at the
type of the parameter it fills ([JSON arguments](execution-and-tooling.md#json-arguments)): a
record, a list, an option, and tensors of them bind as `qvr run` binds them, for a run and for every
fit method. A `.csv` file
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

## Reading another experiment

A `data` clause can read another experiment of the same module in place of a file. The
experiment it reads is its *upstream*.

```qvr
object Obs : FinSet 4

export define simulate(n : Int) : Real[Fin 4] !{} =
    let x = n * 0.1
    return [x, x + 0.1, x + 0.2, x + 0.3]

export program regression(scale : Real) : Obs -> Obs
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

export define shifted(a : Real) : Real !{} =
    return a + 1.0

experiment simulated
    program simulate
    sweep n in [1, 2]
    infer sample
    seed 11

experiment fitted
    program regression
    data y <- experiment simulated
    fix scale = 1.0
    sweep n in [1, 2]
    infer svi(steps = 400)
    seed 3

experiment shifted_mean
    program shifted
    data a <- experiment fitted [select=mean(a)]
    sweep n in [1, 2]
    infer sample
    seed 1
```

The upstream `simulated` is a run, and `data y <- experiment simulated` binds the value it
returned, read at its checked type as a data file's value is read at the parameter's type, so a
record, a list, an option, and tensors of them bind as they were returned. An extent the entry
leaves open, as the axis of a program's `object Row : FinSet _`, is read off the value, as it is
read off a data file, so a run returning `Real[Fin 48]` fills a parameter `ys : Real[Fin Row]`. A
value of another type than the parameter it fills is refused at the clause. A projection of a run is refused: project
a field with a `let` binding instead.

The upstream `fitted` is a fit, whose result is a posterior, so the clause chooses what to read
with `select`:

| Projection | Value |
| --- | --- |
| `select=mean(SITE)` | the posterior mean of the site `SITE` |
| `select=mean` | a record of the posterior mean of every site, labelled by site |
| `select=draws(K, SITE)` | `K` draws of the site `SITE`, stacked on a new leading axis |
| `select=draws(K)` | a record of `K` draws of every site, labelled by site |

Of the $N$ draws of the fit, chains first, `draws(K)` takes those at positions
$\lfloor iN/K \rfloor$ for $i = 0, \ldots, K - 1$, so the draws are spread over every chain. A
fit without a projection, a site the program does not have, and more draws than the fit kept are
refused. Reading a learning experiment is refused.

An upstream with sweeps is read point by point: the reading experiment sweeps the same names over
the same values, and each of its points reads the upstream point with the same values. A sweep
that the entry does not take, such as `n` in `fitted`, only indexes the upstream's points. An
upstream sweep the reading experiment does not repeat, or repeats over other values, is refused,
and so are experiments that read one another.

An upstream may be an experiment of another module. `data recordings <- experiment
Study.recordings` reads the experiment `recordings` of the module the reader imports as `Study`,
and with `import studies.example.study` and no alias, `studies.example.study.recordings` names
the same experiment. The upstream is planned at its own file, exactly as `qvr experiment run
studies/example/study.qvr:recordings` plans it: its points have the same hashes, so the reader
reads the records that run stored; its data clauses, including `dependency` clauses, resolve
against its own file and package; and `qvr experiment lock` writes its pins to its own module's
lockfile. An experiment is identified by its module and its name, so the reader may declare an
experiment `recordings` of its own. A qualifier that names no import, an import of a hole (whose
module a link chooses, and which declares no experiments), and a module without the experiment
are refused at the clause.

<!-- compile: file studies/example/study.qvr -->
```qvr
export define levels(k : Int) : Real[Fin 3] !{} =
    let v = k * 1.0
    return [v, v + 1.0, v + 2.0]

experiment recordings
    program levels
    fix k = 2
    infer sample
    seed 1
```

<!-- compile: file simulations/reader.qvr -->
```qvr
import studies.example.study as Study

export define echo(ys : Real[Fin 3]) : Real[Fin 3] !{} =
    return ys

experiment echoed
    program echo
    data ys <- experiment Study.recordings
    infer sample
    seed 4
```

Running an experiment reads its upstream's stored records, and runs the upstream first when a
record is absent; `qvr experiment run` prints each upstream point it reads, with whether it was
stored or computed. The upstream point's hash enters the reading point's hash, so a change
anywhere upstream runs the reading point again, and its record names each upstream point and
record it read, with the module that declares it.

## Inference methods

| Method | Runs | Options (defaults) |
| --- | --- | --- |
| `sample` | a program or a computation, once on the reference machine | `fuel` (unbounded) |
| `exact` | a computation on the reference machine, its reals computed as rationals | `fuel` (unbounded) |
| `nuts` | a program's posterior, by the No-U-Turn sampler | `warmup` (500), `draws` (1000), `chains` (4) |
| `svi` | a program's posterior, by a mean-field normal guide | `steps` (1000), `learning_rate` (0.01), `draws` (1000) |
| `pathfinder` | a program's posterior, by multi-path Pathfinder | `paths` (4), `draws` (1000) |
| `map` | a program's posterior mode, by L-BFGS | `iterations` (1000), `tolerance` (1e-6), `init_radius` (2.0), `jacobian` (false) |
| `laplace` | a program's posterior, by a Gaussian at the mode with the exact Hessian | `iterations` (1000), `tolerance` (1e-6), `init_radius` (2.0), `draws` (1000) |
| `smc` | a program's posterior, by likelihood-tempered sequential Monte Carlo | `particles` (1024), `steps` (5), `target_ess` (0.5), `pilot` (50) |
| `proximal_map` | a program's posterior mode with exact zeros, by accelerated proximal gradient | `iterations` (5000), `tolerance` (1e-10), `lipschitz` (the curvature along a first step), `restart` (true) |
| `abc` | a program's approximate posterior, by rejection ABC on report summaries | `summary`, `distance` (`"scaled"`), `simulations` (100000), `draws` (1000), `batch` (10000) |
| `abc_smc` | a program's approximate posterior, by adaptive sequential Monte Carlo ABC | `summary`, `distance` (`"scaled"`), `particles` (1000), `alpha` (0.5), `min_acceptance` (0.015), `epsilon` (0.0), `rounds` (100) |
| `synthetic_likelihood` | a program's posterior under the Gaussian synthetic likelihood of report summaries | `summary`, `simulations` (200), `chains` (4), `warmup` (1000), `draws` (1000) |

An option the method does not have, a value of the wrong type, and a value outside the option's
bounds are refused at the option. An omitted option takes its default, and writing the default out
does not change the experiment's hash.
[`register_method`][quivers.experiments.methods.register_method] adds a method.

`map`, `laplace`, and `smc` work in the unconstrained coordinates $z$ of the program's continuous
latents, $\theta = T(z)$, as `nuts` does. `map` maximizes the log joint
$f(z) = \log p(T(z), y)$ of the parameters as declared, so its mode does not depend on the
bijectors $T$; with `jacobian = true` it maximizes the density of $z$,
$\tilde f(z) = f(z) + \log\lvert\det J_T(z)\rvert$, instead. The search runs in float64 and is
accepted only when no entry of the gradient exceeds `tolerance`; a search that stops first is
refused rather than reported. Its record holds the mode as one draw, with the unconstrained
position, the objective there, the largest gradient entry, and the iteration count.

`laplace` is the [Laplace approximation](https://en.wikipedia.org/wiki/Laplace%27s_method)
([Tierney and Kadane, 1986](https://doi.org/10.1080/01621459.1986.10478240)) at the maximum
$\hat z$ of $\tilde f$:

$$
p(z \mid y) \approx \mathcal{N}\bigl(z;\ \hat z,\ \Lambda^{-1}\bigr), \qquad
\Lambda = -\nabla^2 \tilde f(\hat z), \qquad
\log p(y) \approx \tilde f(\hat z) + \tfrac{D}{2}\log 2\pi - \tfrac12 \log\det\Lambda .
$$

The Hessian is exact, and a $\Lambda$ that is not positive definite is refused with no jitter
added. The record holds `draws` independent draws of the Gaussian mapped through $T$, the
covariance $\Lambda^{-1}$, and the log evidence. `smc` runs
[`SMC`][quivers.inference.SMC] with NUTS rejuvenation; its draws are the final, equally weighted
particles, and its record holds the temperature ladder, the effective sample size and acceptance
at each step, and the estimated log evidence.

`proximal_map` runs [`ProximalMAP`][quivers.inference.proximal_map.ProximalMAP]. It handles
programs whose log joint has kinks, such as a lasso under a `Laplace` prior or a mixed-norm
estimate under a `GroupLaplace` prior, by applying the
[proximal operator](https://en.wikipedia.org/wiki/Proximal_operator) each non-smooth family
declares, so the zeros of its mode are exact. A program with a non-smooth term that declares no
operator is refused with a code. Its record holds the mode, the objective, the stopping reason,
the gradient-mapping norm, and the number of exact zeros of each site; the
[Proximal MAP page](../../api/inference/proximal.md) gives the algorithm.

`abc`, `abc_smc`, and `synthetic_likelihood` never evaluate the likelihood. They simulate the
program and compare simulated data with the data through *summaries*: `summary` names the
program's `report` bindings that compute them, separated by commas, as in
`summary = "ybar, spread"`, and an empty or missing `summary` is refused. `distance` is one of
`"euclidean"`, `"l1"`, `"scaled"`, and `"mahalanobis"`. The ABC records hold the tolerance,
acceptance rate, and effective sample size of each round; `synthetic_likelihood` returns chains,
as `nuts` does. The [simulation-based inference page](../../api/inference/simulation.md) gives
the algorithms.

```qvr
object Row : FinSet _
object Out : Real 1
program normal(y : Real[Fin Row]) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Normal(loc=mu, scale=1.0)
    report ybar = mean(y)
    return y
export normal

experiment simulated
    program normal
    data y <- "y.json"
    infer abc_smc(summary = "ybar", particles = 500)
    seed 1
```

`sample` and `exact` run the entry as [`qvr run`](execution-and-tooling.md) does: a computation
needs a value for every parameter; a program's parameters are its data and a sample site given a
value is conditioned on. A fitting method fits a program from any module graph: the model is
compiled from the program's [`ProgramSource`][quivers.modeling.source.ProgramSource], the root
module with every module it imports and the holes the experiment fills, so a program spread over
modules fits exactly as the same program written in one file does.

## Reports

A fit summarizes each sample site of the program, and also each value the program *reports*: the
value of each `report` step, and the program's returned value.

```qvr
object Obs : FinSet 4

export program regression(scale : Real) : Obs -> Obs
    let a <- sample Normal(loc=0.0, scale=scale)
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = a + b
    report gap = a - b
    observe y : Obs <- Normal(loc=mu, scale=0.5)
    return (effect: a, location: mu)

experiment fit_regression
    program regression
    data y <- "data/y.json"
    fix scale = 1.0
    infer svi(steps = 400)
    seed 7
```

The fit evaluates each reported value at each retained draw, running the program on the reference
machine with the draw's sites given, and stores its draws and summary beside the sites' under its
name: here `gap`, and the returned `effect` and `location`. An item of a labelled return is
reported under its label, an item of an unlabelled return under its name, and a returned site or
parameter under its own name is not reported again. Reports are selected as sites are: by
`select=mean(gap)` in an upstream clause, and by `summary.gap.mean` or `quantile.gap.95` in a
[literate document](#literate-documents). A reported value must be a number or a tensor of
numbers, and a return label that names a site is refused. The reported names enter the point
hash.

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
after the statistic or percentile where needed. A statistic is the posterior `mean` or `sd`, or
a convergence diagnostic of the retained draws: the rank-normalized split R-hat `r_hat` (null for
one chain), the bulk and tail effective sample sizes `ess_bulk` and `ess_tail`, or the Monte Carlo
standard errors of the mean and of the standard deviation, `mcse_mean` and `mcse_sd`. These are
the estimators of [`quivers.diagnostics.convergence`](../../api/diagnostics/convergence.md), computed on split chains. A learning run offers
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
