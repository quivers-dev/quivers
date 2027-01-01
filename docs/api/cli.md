# CLI: `qvr`

Use `qvr check` to
[validate a source file](../tutorials/qvr/13-release-workflow.md#1-check-the-source-and-one-target)
and `qvr run` to
[evaluate one of its entries](../reference/qvr/execution-and-tooling.md#run-an-entry). The
console script calls the package's parser, constraint solver, and compiler. Its `transpile`
command writes target source, while `repl` and `lsp` expose the interactive and editor
interfaces. Posterior fitting by stochastic variational inference (SVI) or Markov chain Monte
Carlo (MCMC) uses the [inference API](inference/svi.md).

## `qvr check FILES...`

Parse, run the constraint solver on, and compile each `.qvr` or `.qvr.md` file.
The command emits structured diagnostics and exits with 0 on full success
and 1 on any error.

Flags:

- `--json`: emit a single JSON document on stdout containing the
  full diagnostic list, as expected by CI and pre-commit hooks.
- `--target TARGET`: compare every checked [Quivers Indexed Effect Core](qiec/index.md) (QIEC) computation with the selected
  transpiler's advertised capabilities. Unsupported features are errors, so
  this mode serves as an early release gate for one target. It does not
  render the target program, so `qvr transpile --to TARGET FILE` remains the
  check of the whole lowering and rendering path.
- `--no-cache`: lower every program afresh. By default a program's checked lowering is read from
  the project cache when the program, every module it imports, and the tables it reads are
  unchanged ([Execution and tooling](../reference/qvr/execution-and-tooling.md)).

A diagnostic writes each name as the source at its line would write it: bare where the item is
declared, listed by an import, or opened, and otherwise through the shortest path the scope has to
its module (an import's alias or path, a module binding, or a module parameter). A refusal in a
functor's body that arises only at one application names that application.

Diagnostic codes:

- `parse`: tree-sitter rejected the source.
- `compile`: the compiler refused a declaration for a condition with no code of its own.
- `residuated_constraint`: a slash category appears outside a
  residuated context, that is, outside a schema parameterized by a
  declared `FreeResiduated` set of categories.
- `effect_constraint`: an applied effect has a name that neither starts
  with an uppercase letter nor contains an underscore.
- `bundle_unknown_member`: a `bundle` declaration names a member that is
  not a declared rule, schema, bundle, or built-in schema.
- `family-arg-shape`: a distribution call has the wrong number of
  arguments or incompatible argument shapes.
- `implicit-family-defaults`: a distribution call relies on deprecated
  implicit defaults. This diagnostic is a warning.
- `qiec-route`: the didactic lowering route from the QVR source protocol
  to the QIEC core ABI is unavailable or does not match.
- `qiec-kind`: a static argument or binder has the wrong kind.
- `qiec-type`: a value or computation has a type its position does not
  accept: another type than the one required, or a type outside those the
  position admits.
- `qiec-rule-assert`: the rules of a deduction fail a static assertion stated in
  its body or in a signature it extends, or the assertion is not shown total.
- `qiec-unbound`: a name or reference resolves to no declaration in scope.
- `qiec-duplicate`: a declaration, binder, label, or registration reuses a
  name already bound in its namespace.
- `qiec-call-arity`: an application of a computation, constructor, or operation
  supplies another number of static or value arguments than it takes.
- `qiec-value`: a literal's value is not one its type admits.
- `qiec-malformed`: an input the core accepts from outside the compiler (a
  QIEC module read as JSON, a trace address, a provenance record) is not a
  form the core defines.
- `qiec-erasure`: a checked module records that its axis names, or the elements of
  its finite types, are erased, and a declaration, a type or a term in it is not
  held in that form, or the module is a checking program, which is never erased.
- `qiec-foreign`: a foreign handler's semantics (a chart, witness, quotient,
  outcome adapter, linear goal, string graph, or text relation) does not
  match the families, constructors, or query signature of the handler it
  interprets.
- `qiec-forward-shape`: a computation or instance given to forward
  differentiation lies outside the fragment the transform accepts.
- `qiec-reverse-shape`: a computation or carrier given to single-shot reverse
  differentiation lies outside the fragment the transform accepts.
- `qiec-index`: an index expression has the wrong sort or constructor shape.
- `qiec-chain-entry`: a marginalized chain runs over a sequence whose entries are
  not of the type its cell reads.
- `qiec-row`: an effect row violates instance identity, unification, or a
  `lacks` constraint.
- `qiec-coverage`: indexed case branches are incomplete, duplicated, or not
  justified by refinement.
- `qiec-skolem-escape`: static evidence local to a branch escapes its scope.
- `qiec-handler`: a handler signature violates coverage, forwarding, or
  resumption requirements.
- `qiec-unhandled-effect`: a computation performs an instance absent from its
  declared row.
- `qiec-backend`: a requested backend boundary cannot preserve a QIEC form.
- `qiec:capability:FEATURE:COMPUTATION`: `--target` selected a backend that
  cannot preserve `FEATURE` in the named computation.
- `kernel:KERNEL:PART`: an application of the tensor kernel `KERNEL` breaks the
  rule `PART` of that kernel, such as `kernel:solve:axis`; `kernel:unknown`
  is a name no kernel has.
- `internal-error`: a term the compiler itself elaborated breaks an invariant
  every such term keeps. This is a defect of Quivers and not of the program; the
  message asks for a report. Another command that meets one prints it and exits
  with status 70.
- `io`: a file-system error, such as a missing or unreadable file.

A refusal that is reported again by an enclosing check keeps the code it was
raised with, so a code names the condition that failed and not the pass that met it.

## `qvr migrate PATHS...`

Lower `.qvr` source forward along the QVR grammar release chain.
The composer chains the migrators between adjacent grammar releases defined in
[`quivers.cli.migrations`](#quivers.cli.migrations), so the intermediate releases need not be
named. `--from` and `--to` select part of the chain.

Flags:

- `--from VERSION`: required source revision in the chain. QVR files do not
  encode an unambiguous grammar version.
- `--to VERSION`: target revision (defaults to `HEAD`).
- `--dry-run`: report which files would change without writing.
- `--output DIR`: write migrated copies under `DIR` instead
  of overwriting the originals.
- `--check`: compare each adjacent grammar pair with its migrator and
  fail if a removed rule has no converter. This mode does not migrate files.
- `--dependency PKG@OLD..NEW`: migrate the modules of the package containing the working
  directory (or `--package DIR`), and the run records given as paths, from the locked version of
  a dependency to the version its manifest now resolves to, along the dependency's interface lens
  ([migrating dependents of a package](../guides/migration.md#migrating-dependents-of-a-package)).
  Every place that names a removed symbol is listed with its location and its file is left
  unchanged; the exit status is then 1.
- `--derivation URI` (repeatable): migrate the modules of the package containing the working
  directory (or `--package DIR`), its `qvr.toml`, and the run records given as paths, across
  established derivations of its dependencies, composed in the order given
  ([migrating across a derivation](../guides/migration.md#migrating-across-a-derivation)). With
  `--derivation`, `--to PACKAGE` (repeatable) chooses a target package for a used symbol that was
  duplicated into several targets. `--dry-run` prints the manifest edit and the files that would
  change. A place with no lens (a dropped, unaccounted, or major-adapted symbol) is listed with the
  derivation's reason and its file is left unchanged; the exit status is then 1. Refusals exit 2:
  `migration-not-established`, `migration-ambiguous`, `migration-source-unlocked`,
  `migration-inconsistent`, `migration-target-unknown`, `migration-target-version`.

Directory arguments are walked recursively, and individual `.qvr`
files may also be given. Markdown files, including literate `.qvr.md`
modules, are migrated block by block: each fenced `qvr` block is rewritten
in place according to its `<!-- compile: ... -->` marker, and every
`compile: false` fragment is listed as `review PATH:LINE` for a reader to
check. The migration tooling is built on the
in-tree panproto VCS at `grammars/qvr/vcs/`. A new release adds a
migration without changing the earlier migration steps.

Projects that depend on the
[grammar packages](../reference/qvr/packages.md#bundled-and-packaged-grammar-modules)
can run `qvr migrate --grammar-packages --dry-run PATHS...` to inspect the files
that would change. Omit `--dry-run` to rewrite their imports of the bundled
`std.grammar` modules to the package imports. This library migration is opt-in,
and the bundled modules remain available.

`qvr migrate --manifests DIR... [--name WORKSPACE] [--from-workspace DIR]` writes the
[qualified name](../reference/qvr/packages.md#write-qualified-names) of every package that the manifests,
claims, READMEs, and literate prose of a workspace or package name, and locks it again.
`--dry-run` lists the files that would change.

## `qvr lock`, `qvr build`, `qvr bump`, `qvr publish`, `qvr grant`

The package commands ([packages, lockfiles, and versions](../reference/qvr/packages.md)) work on
the package containing the working directory, or the one `--package DIR` names.

- `qvr new DIR` and `qvr init [DIR]` create a package. Pass `--literate` to
  write a `.qvr.md` starter with a checked example. `init` retains an existing module.
- `qvr request-grant NAME [--index AT_URL]` asks an index to grant a standalone package of the
  signed-in account its name, and `qvr request-grant --workspace WORKSPACE` asks the same for a workspace.
- `qvr notify-grants --dry-run` lists pending requests. Use `--email ADDRESS`
  or `--mention HANDLE --bot AT_URL` for
  [maintainer notifications](../reference/qvr/packages.md#notify-index-maintainers).
- `qvr lock`: resolve `qvr.toml` by minimal version selection, check every module of the root
  package and every exposed module of each path or git dependency as `qvr test` and
  `quivers.dsl.load` check a module, and write `qvr.lock` with each module's content hashes, the atproto grants,
  workspace listings, and handles resolution read, the [successions](../reference/qvr/packages.md#moving-a-package) a
  build crosses with their evidence, and the
  [workspace releases](../reference/qvr/packages.md#depending-on-a-workspace) it selects. A
  resolution failure prints its derivation. `--check` also warns
  (`succession-revoked-since-lock`) when a recorded succession is no longer established.
- `qvr build`: resolve against `qvr.lock` (offline once its commits are cached, except that each
  atproto package's version record is read to check its CID), refuse a stale
  lockfile (`package-lock-stale`) or a module whose hashes differ from their pins
  (`package-pin-mismatch`), and check every module of the package.
- `qvr bump --against REF`: compare the package's interface with the version at `REF` (a
  directory, a published release `@<handle-or-did>/[<workspace>/]<name>@<version>`, a version the signed-in
  account published, or a git revision of its repository; see
  [versions from interface diffs](../reference/qvr/packages.md#versions-from-interface-diffs))
  and print every change with the version it requires. `--to VERSION` checks a version, `--write` writes the required one into `qvr.toml`,
  and `--json` prints the changes as data. A version that understates the change exits 1; a major
  change writes its dependency lens into `lenses/`.
- `qvr publish INDEX --git URL [--rev REV]`: check and pin the package at a commit of its
  repository and commit its entry into `INDEX`, a working tree of a package index, refusing a
  version that is already listed or that understates its change from the newest listed one.
  When `INDEX` is `at://<did-or-handle>`, the version becomes a record of its package in that
  atproto repository instead, signed in through `QVR_ATPROTO_IDENTIFIER` and
  `QVR_ATPROTO_APP_PASSWORD` or a saved `lairs login` session; the version is compared with the
  newest earlier version of its publication's lineage, and `--republish @<publisher>/[<workspace>/]<name>@<version>`
  publishes the successor's side of a within-version pair. `--cache DIR` names the git cache.
- `qvr grant [INDEX] (@PUBLISHER/NAME | --workspace @PUBLISHER/WORKSPACE) [--status STATUS]`: write
  the atproto index `INDEX`'s grant of a standalone package's name, or of a workspace's, which
  makes every package its releases list official. It replaces an earlier grant of that name of the
  same kind, signed in as for `qvr publish`.
  `STATUS` is `active` (the default), `deprecated`, or `transferred`; an unknown status exits 2.

Each exits with 0 on success and 1 on a refusal, printing `qvr: <message>`.

## `qvr records ACTION`

List, check, and change the `dev.quivers.*` records of accounts
([reference](../reference/qvr/packages.md#records-commands)). `ACTION` is one of `list`, `check`,
`rename`, `delete`, `apply`. The first four read public records. `rename` and `delete` write a plan
file with `--plan FILE` or print it with `--dry-run`, and `apply FILE` makes its writes, signed in as
the plan's account. `check` exits with 1 on any finding.

## `qvr ci MODE`

Check a package repository and publish its releases from its `.github/qvr-ci.toml`
([reference](../reference/qvr/packages.md#check-and-release-a-repository-from-ci)). `MODE` is one
of `layout`, `source`, `require-main-ci`, `plan`, `publish`, `verify`.

- `--root DIR`: the repository root (default: the nearest directory at or above the working
  directory holding `.github/qvr-ci.toml`).
- `--member NAME`: with `source`, run one source check; a name that is not a member or a further
  package of `[source].packages` (the root package of a workspace among them, listed as `.`) is
  refused.
- `--plan FILE`: with `plan` and `publish` (required by both, refused by the others), the
  publication plan to write or read.

`layout` prints the source checks as a JSON list. The command exits with 0 on success, 1 on a
refusal (printing `qvr ci: <message>`), and 2 on a misused option. The package commands a source
check runs are those of the running installation, invoked as `python -m quivers.cli`.

## `qvr provenance ACTION`

Claim, endorse, revoke, attest, verify, and show the provenance of packages
([reference](../reference/qvr/packages.md#provenance-commands)). `ACTION` is one of `move`,
`derive`, `publish`, `workspace`, `endorse`, `revoke`, `attest`, `verify`, `show`. Every action
takes `--json` and `--cache DIR`; the actions that write take `--dry-run`; the actions that read
establishment take `--trust at://INDEX` (repeatable).

The command exits with 0 on success, 1 on a refusal (printing `qvr provenance: <code>: <message>`
and each failed check) or an inconsistent claim, and 2 on a malformed invocation. `verify` exits
with 3 for a claim that is claimed, disputed, or revoked.

## `qvr repl [FILE] [--plain] [--target TARGET]`

Start the interactive REPL. Without a file, the REPL opens an empty
session. With a file, it loads and elaborates the file before showing
the prompt. `--plain` uses the plain front end that reads one line at a time instead of the
TUI, and `--target TARGET` makes every load report the capability
diagnostics of that transpile target beside the module's own, as
`qvr check --target` does
([Interactive tools](../guides/repl-and-lsp.md#the-repl)).

## `qvr run FILE [ENTRY [ARGUMENTS...]]`

Execute one entry point of a checked module: a `define` computation or a
`program`. The module is checked first as `quivers.dsl.load` and `qvr test` check it
([`check_flat_program`][quivers.dsl.check_flat_program]), on the data the run binds with
`--data`, so an object whose size the data give is checked at that size; a module the check
refuses does not run.
With no entry name, or with `--list`, the command prints every
entry point with its signature. A computation's signature gives its value
parameters, static parameters, performed effects, and result type. A program's
gives its [data inputs](../reference/qvr/probabilistic-programs.md#host-data), its result type, and the sample sites a run may
condition on.

Each positional argument is a JSON literal and corresponds to one value
parameter in declaration order. A computation runs under the configured
runtime providers, validating the arguments and result against the
specialized QIEC types with a fresh attachment table.

A program runs forward on the [reference machine](../developer/qiec.md#reference-evaluator), the
library's interpreter for QIEC. Its `random` instance replays the sites given with `--site` and
draws and scores every other site, and its `score` instance accumulates. The run reports the
program's value with the log joint density of the drawn and given sites, its observations, and
its scores. A program's parameters may also be given by name with `--data`. The entry infers
extents from the data. Use `--static` for an extent that remains unspecified, such as the object
parameter of a program template (`qvr run pooling.qvr school_effects 0.6 --static K=8`). The run
fixes a program's handlers, so `--runtime` applies to computations only.

Flags:

- `--list`: print the file's entry points and exit.
- `--static NAME=TERM`: specialize one static telescope binder with a closed
  type, index, or effect term. Repeat the flag once for every binder.
- `--data NAME=JSON`: give one program parameter by name (a data input, an
  observation, an [index map](../reference/qvr/probabilistic-programs.md#host-data) from rows to
  groups, or a scalar). Repeatable.
- `--site NAME=JSON`: condition one sample site of a program on a value,
  drawing every other site. Repeatable. A site the run never reaches is an
  error.
- `--seed N`: seed the reference generator a program run draws with, so two
  runs seeded alike draw alike. A `define` whose effects include the module's
  `random` instance (one that calls a relation's `sample` member, say) draws
  from the same generator when run directly, as it would when a program calls
  it; without `--seed` it continues the generator's current state.
- `--runtime FILE.json`: select runtime providers and their options through a
  non-executable JSON configuration.
- `--fuel STEPS`: bound the number of evaluation steps.
- `--exact`: compute a computation's reals exactly, as rationals
  ([`NumberDomain.exact`][quivers.qiec.numbers.NumberDomain.exact]); the result prints as `p/q`,
  a float argument is read as the decimal it spells, and an operation the rationals are not closed
  under (`exp`, `log`, `sqrt`, `sigmoid`, ...) stops the run with an error naming it. A program
  draws and scores in floating point, so it takes no `--exact`.
- `--trace`: write stable execution events to stderr in human-readable mode.
- `--json`: emit the result, runtime label, and complete trace as JSON, with
  the entry's kind and a program's log joint. A failure instead emits a JSON
  diagnostic and exits 1.

For instance, this command specializes `A` to `Int` and passes the value
argument `7`:

```bash
qvr run identity.qvr identity 7 --static A=Int --json
```

and this one runs a program on four observations with its site `a` fixed:

```bash
qvr run calls.qvr prog '[0.1, 0.2, 0.3, 0.4]' --site a=0.5 --seed 0
```

The same invocation is available from Python through
[`Program.run`][quivers.program.Program.run] on a loaded module, from
[`Compiler.entry`][quivers.dsl.compiler.Compiler.entry] and
[`invoke_entry`][quivers.qiec.entries.invoke_entry] on its checked module,
and from the REPL's `:run`, with the same validation, providers, trace, and
diagnostic codes.

The default runtime configuration selects the built-in `core` provider. A
configuration can select that provider with handler behavior or name an
installed `quivers.qiec_runtime` entry point:

```json
{
  "providers": [
    {
      "name": "core",
      "options": {
        "handlers": {
          "pass": {"kind": "passthrough"}
        }
      }
    }
  ]
}
```

The core provider accepts `passthrough`, `scripted`, and `state` handler
configurations, the prelude kinds `draw`, `draw-scoring`, `replay`, `score`,
and `param`, and the kind `declared`, which serves a
[foreign handler](qiec/foreign.md) by the semantics its declaration states: a
search, a collector, an enumeration, or a settlement, whose options
`on_failure` and `reports` give its
[`FailurePolicy`][quivers.qiec.contracts.FailurePolicy] and the list its
report goes to. These options give the clause behavior, which lives only in
the running Python process. The source
handler still fixes the checked effect, coverage, forwarding policy, clause
set, and resumption grades.
Runtime plugins are discoverable by name but are loaded only when the
configuration explicitly selects them.

Execution failures use stable codes including `qiec-run-computation`,
`qiec-run-config`, `qiec-run-arity`, `qiec-run-static`, `qiec-run-provider`,
`qiec-run-validator`, `qiec-run-argument`, `qiec-run-evaluation`,
`qiec-run-unhandled` (a request on an instance no handler of the run serves),
`qiec-run-fuel`, `qiec-run-result`, and `qiec-program-abort` (a run whose program
[aborts](../reference/qvr/probabilistic-programs.md#step-reference), which has density zero).

## `qvr test PATHS...`

Run the [`test`, `property` and `example` declarations](../reference/qvr/testing.md) of every
module named: a `.qvr` file is one module, and a directory is a package of every module under it.
Each module is first checked as `quivers.dsl.load`, `qvr check`, `qvr lock`, and `qvr build`
check it ([`check_flat_program`][quivers.dsl.check_flat_program]), whether or not it
declares tests. Tests run on the reference machine, exactly over the rationals unless a test
declares floating numbers. The command exits with 0 when every module loads and every test passes,
and 1 otherwise.

Flags:

- `--json`: print the machine-readable report of
  [`TestReport.to_data`][quivers.testing.runner.TestReport.to_data] on stdout.
- `--match TEXT`: run only the tests whose title contains `TEXT`.
- `--no-cache`: run every test and check and lower every program afresh; by default a test whose
  content, code, and options are unchanged since it passed is reported from the cache, and a
  program's checked lowering and the verdict of its check are read from the project cache.
- `--mutate`: run each module's tests against every mutant of its rules, lexical entries, and
  constants ([`mutate_module`][quivers.testing.mutation.mutate_module]), and report the mutants
  that survive; the exit status is 1 when any does.

No flag changes a test's tolerance, seed, case count, or number domain: those are pinned in the
declaration.

## `qvr hash FILES...`

Print the content identities of every `.qvr` file named
([Content identity](../semantics/content-identity.md)): the core hash of each checked declaration
(families, effects, handlers, computations, entries, custom distribution families, instances, and
index sorts), the module digest, the program digest a fit is keyed by, the hash of the exact bytes
with the panproto commit of the grammar, and the alpha-normalized source hash of each top-level
statement. Core hashes are invariant under renaming, reordering, comments, formatting, and every
syntactic migration hop, and change with any change of meaning. The command exits with 0 when
every file checks and 1 otherwise.

```console
$ qvr hash regression.qvr
regression.qvr
  module   79817211fa3ef17cac97f50aa0a2ef473c16b43aeffd0910e70e838b26880d80
  program  9f2bd056504fbf74f50ad8401116b87bfdb8072ea9096a1aa488b6027f5bf1fd
  source   3ee5e80d4d71...  (grammar cc279318096d...)
  computation  42a0e13b1ef8...  model
  entry        3168dc6f65dc...  model
  ...
```

Flags:

- `--json`: print one JSON record per file.
- `--normal-form KIND:NAME`: print the canonical core form the declaration's hash digests, for one
  file (for example `--normal-form computation:model`), to see why two declarations hash apart.
- `--check-migrations [PATHS...]`: instead of hashing, run the migration-invariance gate
  ([`check_migration_invariance`][quivers.incremental.migration_gate.check_migration_invariance])
  over the given files and directories, or over the corpus when none are given. Every hop of the
  migration chain, and every feature of the release hop on its own, is applied to each file that
  is valid source at the hop's revision, and the migrated file must have the file's own core
  hashes unless the hop declares itself semantic. The exit status is 1 on any failure.

## `qvr cache`

Inspect and manage the project's persistent cache
([`ArtifactStore`][quivers.incremental.store.ArtifactStore]): checked modules and query results,
fits ([`FitCache`][quivers.incremental.fits.FitCache]), and runs, each stored under the digest of
everything that determines it. The cache lives in `.qvr/cache` at the project root (the nearest
directory holding `qvr.toml`, `.qvr`, or `.git`), in `$QVR_CACHE_DIR` when that is set, or in the
directory `--dir PATH` names; it is never placed in a temporary directory. Writing past its size
limit (2 GiB unless set) evicts the least recently used entries, and every entry's payload is
checked against its recorded digest when read.

Actions:

- `info`: the directory, the limit, and the entries and bytes of each namespace.
- `list [--namespace NS]`: every entry, most recently used first.
- `clear [--namespace NS]`: delete entries.
- `prune [--max-size SIZE] [--older-than AGE]`: evict entries unused for `AGE`, then the least
  recently used until the cache fits `SIZE` (its limit by default).
- `limit [SIZE]`: show the limit, or set it and evict down to it.

Sizes take a `K`, `M`, or `G` suffix (powers of 1024) and ages an `s`, `m`, `h`, or `d` suffix.
`--json` prints `info` and `list` as JSON.

## `qvr experiment`

Select an [experiment](../reference/qvr/experiments.md) with `FILE:NAME`. Use a `.qvr` or
`.qvr.md` file, or a dotted module path below `--root`. Omit `:NAME` when the module declares
one experiment. The command exits with 0 on success and 1 on failure.

- `run TARGET [--rerun] [--json] [--export DIR]` runs or loads each point from the project's
  cache. Use `--rerun` to compute every point, and `--export DIR` to write a Workflow Run RO-Crate.
- `hash TARGET [--json]` prints the experiment's hash, its program's content hash, and each
  point's hash. [`plan_experiment`][quivers.experiments.plan.plan_experiment]
- `check TARGET [--json] [--write-reference PATH]` compares the runs with the reference within
  the declared tolerances. Use `--write-reference` to store the current results and update the
  lockfile when the declaration names that file without an inline pin.
  [`check_experiment`][quivers.experiments.check.check_experiment]
- `export TARGET --to DIR` writes a Workflow Run RO-Crate with a W3C PROV account of each run.
  [`write_crate`][quivers.experiments.provenance.write_crate]
- `lock TARGET [--update]` records data and reference digests in `qvr.experiments.lock`.
  Use `--update` to accept deliberate changes to existing entries.
- `list FILE` lists the experiments a module declares with their entries and methods.

Pass `--locked` to `run`, `hash`, `check`, or `export` to require an inline or lockfile
pin for every declared data and reference file.

## `qvr weave DOCUMENTS...`

Write the results of the experiments named by the `{experiment}` directives of each
[literate module](../reference/qvr/literate-modules.md), with their hashes
([`weave_document`][quivers.literate.weave.weave_document]). A directive whose woven result is
current is left as it is; for a missing or stale one, an experiment is run only when its records
are not stored. `--check` writes nothing: it refuses every stale or unwoven result, directive whose experiment
does not plan, and prose reference naming no declaration, each as
`FILE:LINE:COLUMN: error[CODE]: ...` ([`check_document`][quivers.literate.weave.check_document]).
Each directive is checked on its own, so one problem does not hide another, and a stale result's
diagnostic names its experiment and the hash inputs that changed
([`stale_inputs`][quivers.literate.weave.stale_inputs]): its program, a data file, an upstream
experiment whose result is stale, or otherwise its settings.
`--rerun` computes every run. The command exits with 0 when every document is woven or checks,
and 1 otherwise.

## `qvr lsp`

Run the Language Server over stdio, or pass `--tcp PORT` to bind a
TCP port. `--target TARGET` enables live `qiec:capability:*` diagnostics for
the selected transpiler. Editor extensions invoke this command over the
Language Server Protocol. The server accepts later target changes through
`workspace/didChangeConfiguration`, with either
`{"qvr": {"transpileTarget": "TARGET"}}` or
`{"transpileTarget": "TARGET"}`, and an empty target turns these diagnostics off
([Interactive tools](../guides/repl-and-lsp.md#the-language-server)).

## `qvr transpile FILE`

Transpile a `.qvr` file to a registered probabilistic programming
backend. Use `--to BACKEND` for one target, `--to-all` for every
registered target, or `--list-targets` to inspect the registry. The
`--output` flag selects the destination of a run for one target, and
`--out-dir` that of a run for several.

## `qvr kernel`

Install or run the quivers Jupyter kernel. `qvr kernel install`
registers the kernelspec. `--user` selects the user kernel directory,
and `--prefix PREFIX` selects an explicit Jupyter prefix.

## Module reference

The `quivers.cli` package exports the `qvr` entry point together with
the tooling its subcommands share: checking of each file, the REPL session
and its front ends, completion, and highlighting.
`quivers.cli.migrations` exports the grammar migration chain, the
language server is built by `quivers.lsp`, and the Jupyter kernel
lives in `quivers.kernel`.

::: quivers.cli

::: quivers.cli.migrations

The frozen 0.72.0 to 0.73.0 release hop is a package of feature modules.
It loads them in name order into `FEATURES` and applies them over one parse
of each file. Both the hop from `v0.73.0` to `v0.74.0` and the hop from
`v0.74.0` to `HEAD` preserve source bytes and use the same grammar
([changing the QVR language](../developer/language-changes.md#5-grammar-assets-and-the-migration-feature)).

::: quivers.cli.migrations.v0_72_0_to_v0_73_0

::: quivers.lsp

::: quivers.kernel
