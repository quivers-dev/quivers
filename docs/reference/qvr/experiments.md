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
| `data x <- "PATH"` | the parameter (or sample site) `x` takes the value of the file `PATH` |
| `fix x = V` | `x` takes the literal value `V` |
| `prepare E(x, ...)` | call the computation `E` and bind each field of its result by name |
| `infer M(k = v, ...)` | the inference method `M` and its options |
| `seed N` | the seed every draw of the run starts from |
| `sweep x in [V1, ..., Vn]` | `x` ranges over the listed values; the experiment is one run per point |
| `reference "PATH"` | the stored reference results `qvr experiment check` compares against |
| `tolerance k = v, ...` | the pinned tolerances of that comparison |
| `link P = M` | the hole `P` of the program's package is filled with the module `M` for this experiment |
| `handle I with H` | the handler `H` is installed for the instance `I` around the entry |

A value written in an experiment (`V`, an option, a tolerance) is a literal: a number, a string,
`true`, `false`, or a list of them. A path is relative to the module's directory.

The clause words `program`, `data`, `fix`, `prepare`, `infer`, `seed`, `sweep`, `reference`, and `tolerance`
are keywords only at the start of a clause, so `data`, `seed`, and the others remain ordinary names
everywhere else:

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

## Preparation

A `prepare` clause runs a computation before the experiment's entry. Its arguments name
data, fixed values, sweep values, or fields returned by earlier preparation clauses.
The computation has a closed empty effect row, takes no static parameters, and returns a
closed record. The record's fields bind inputs of later clauses or parameters of the entry.

```qvr
define center(raw : Real) : {centered : Real} !{} =
    return {centered = raw - 4.0}

define predictors(centered : Real, include_predictor : Bool) : {x : Real} !{} =
    return {x = select(include_predictor, centered, 0.0)}

export define predict(x : Real) : Real !{} =
    return x + 2.0

experiment compare
    program predict
    data raw <- "data/raw.json"
    sweep include_predictor in [true, false]
    prepare center(raw)
    prepare predictors(centered, include_predictor)
    infer sample
    seed 7
```

Both points use the same `raw` value, so they share a cached result of `center`.
Each point calls `predictors` with its own value of `include_predictor`. Changing the
experiment's seed changes the runs and leaves these preparation results reusable.

Preparation fields must have the types expected by their consumers. A field cannot
overwrite a binding or remain unused. Arguments that name files are checked against
the computation's parameter types when Quivers reads the pinned data. The experiment
record gives the computation name and artifact key for each preparation clause.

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
