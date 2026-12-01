# Migrating `.qvr` source between grammar revisions

QVR's grammar changes between releases. `qvr migrate` rewrites `.qvr` source written
for one grammar revision into source for a later one, such as moving a role keyword
into an option block. Each converted declaration is parsed with the target revision's
grammar, and so is the assembled file before it is written, so a migration either
produces source that the target grammar accepts or stops with a diagnostic. Parsing
checks the syntax only. Checking and running the migrated model, with `qvr check` and
a few representative runs, tests its types and behavior.

## Named distribution and measure values

In v0.71.0, an ordinary computation could construct a distribution with positional arguments.
For instance, the following computation constructs a Normal law and evaluates its log density at `x`.

```text
define density(x : Real) : LogWeight !{} =
    return log_prob(Normal(0.0, 1.0), x)
```

The migration labels the arguments with their resolved parameter names and keeps their order.

```qvr
define density(x : Real) : LogWeight !{} =
    return log_prob(Normal(loc=0.0, scale=1.0), x)
```

To preview the conversion, run `qvr migrate --from v0.71.0 --dry-run models/`.
Ordinary computation calls can still use positional arguments. If a call's meaning depends on
an external family catalog unavailable to the migrator, the diagnostic identifies the call's
location. See [built-in values and distributions](../reference/qvr/computations.md#built-in-values-and-distributions).

## Static and runtime parameter syntax

The parameter migration separates static substitution from runtime application.
Programs use bracketed static arguments and parenthesized runtime values,
following `define` computations. For instance, a program written in the
released 0.64.2 syntax:

```text
program random_intercepts(G : FinSet, prior_scale : Real) : G -> Out
    ...
sample effects <- random_intercepts(Subject, 1.0)
```

becomes:

```text
program random_intercepts[G : FinSet](prior_scale : Real) : G -> Out
    ...
let effects <- program random_intercepts[Subject](1.0)
```

Object and morphism parameters move to the static telescope with their call
arguments. Scalar hyperparameters remain runtime values in parentheses.
Static and runtime arguments retain their relative order within each list.

Rule and schema category variables also use brackets, since matching substitutes
types for them before applying the resulting rule instance:

| Released syntax | Current syntax |
| --- | --- |
| `schema app(X, Y : Cat) : (X / Y) * Y -> X` | `schema app[X, Y : Cat] : (X / Y) * Y -> X` |
| `rule app(X, Y) : X / Y, Y |- X` | `rule app[X, Y] : X / Y, Y |- X` |

Run `qvr migrate --from v0.64.2 --dry-run models/` to inspect the conversion
before writing it. The converter changes the released syntax; it does not
infer additional model inputs or invent type annotations.

An earlier, unreleased feature-branch draft used body declarations such as
`data x : Real[Fin Row]`. This form was not part of released 0.64.2.
For source written against that draft, move the annotation into the runtime
header:

```text
program regression(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    ...
    observe y : Row <- Normal(loc=mean, scale=1.0)
    ...
```

The parameter annotation checks the type of `y`; `observe` determines its
likelihood role. The [parameter reference](../reference/qvr/index.md#parameter-telescopes)
explains this separation across language constructs, including the deliberate
static family-index notation `Vec[A](n)`.

## Model bindings

To migrate a model written for 0.71.0, run `qvr migrate --from v0.71.0`.
The migration selects the model binding operation from its predecessor scope.
A direct distribution draw becomes `let z <- sample Normal(...)`. A program
instantiation becomes `let z <- program prior(...)`, and an application of a
static recipe becomes `let z <- apply recipe`.

The migration reports a source location if a draw or observation names
both a lexical `Mor[A, B]` parameter and a global recipe. The predecessor
could expand the global recipe at that step. Current syntax resolves a
direct application of the formal in its lexical scope, so migrating this
case requires disambiguating the predecessor source.

When a direct draw names a law known only to an external family catalog,
`qvr migrate` stops at that name. To migrate the draw by hand, write
`let z <- sample Family(...)` with the parameters named as in the catalog,
then check the result with the same catalog used to compile the model.

## Site estimator policies

An `effect_law for` block names the computation that owns the sample sites
in its estimator rows. The migration groups assignments that share an
owner while preserving their order, literal site labels, and comments.

```text
effect_law for toss
    estimator coin_gradient at "coin" = score
```

The [computation reference](../reference/qvr/computations.md#site-estimator-policies)
describes how the checker resolves each row to a sample request.

## What `qvr migrate` does {#what-qvr-migrate-does}

For each file, the migrator parses the source with the grammar of the source revision,
rewrites the constructs whose syntax changed, and parses the result with the grammar of
the target revision before writing it:

```mermaid
flowchart LR
    A["Source bytes<br/><small>revision X</small>"] -->|"parse with X"| B["Versioned tree-sitter grammar"]
    B --> C["Parse-tree schema"] -->|"collect rewrites"| D["X → Y hop"]
    D --> E{"Rewrites disjoint?"}
    E -->|"yes"| F["Apply the rewrites to the source bytes"]
    F -->|"parse + validate with Y"| G{"Whole file valid?"}
    G -->|"yes"| H["Source bytes<br/><small>revision Y</small>"]
    E -->|"no"| STOP1["Stop with the location of the conflict"]
    G -->|"no"| STOP2["Stop with file diagnostic"]
    class A qv-input
    class B,C,D,F qv-checked
    class E,G qv-decision
    class H qv-output
    class STOP1,STOP2 qv-foundation
```

A rewrite replaces only the bytes of the construct it changes, so comments, blank
lines, and formatting elsewhere in the file are kept byte for byte. A construct that
has no mechanical rewrite stops the migration with its line, its column, and what to
write instead; the migrator never approximates or drops it. A file in which nothing
changed is returned unchanged after both parses.

A migration across several revisions composes the conversions between adjacent
revisions. The installed package includes the grammar of every revision as a compiled
parser, so `qvr migrate` never compiles a parser at run time; a source checkout
compiles each revision's parser once, on first use.

## Markdown and literate modules

`qvr migrate` also migrates the fenced `qvr` blocks of Markdown files, including
literate `.qvr.md` modules, when they are named directly or found under a directory
argument. Each block is rewritten in place and keeps its indentation. The comment on
the line before a fence selects how the block is migrated:

| Marker | Migration |
| --- | --- |
| none, `<!-- compile: standalone -->`, `<!-- compile: qiec -->` | the block is a complete file |
| `<!-- compile: cumulative -->`, `<!-- compile: qiec-cumulative -->` | the block continues the earlier cumulative blocks of the file and is migrated together with them |
| `<!-- compile: false -->` | the block is a fragment: it is migrated on its own if it parses, and listed for review either way |
| a ```` ```qvr example ```` fence | the block is an example's steps: it is migrated as the `example` declaration it spells, and listed for review when the source revision cannot read that declaration |

In a `.qvr.md` module every unmarked block is part of one tangled module, so the
blocks are migrated cumulatively; prose, prose references, and `{experiment}`
directives are left byte for byte. A block whose body only includes a `.qvr` file is
left alone, since the included file is migrated itself. Every fragment is reported on
standard output as `review PATH:LINE: ...`, saying whether it migrated, so that no
fragment is passed over silently.

## Declaration options

The declaration-option migration renames three header options:

| Declaration | Source option | Target option |
| --- | --- | --- |
| Morphism | `role=latent` | `role=parameter` |
| Program | `over=model` | `posterior_of=model` |
| Composition | `level=bilinear_form` | `level=magmoid` |

The parameter role declares a learnable morphism. A posterior program reads the
named model's latent variables. The [magmoid level](../semantics/composition-rules.md#1-levels) selects a composition rule without
requiring associativity or identities. These meanings are preserved by the migration.
Comments, strings, user-defined names, `weights=latent`, and event-axis `over=` options
retain their original bytes. Both spellings fit the option grammar, so checking the
migrated source also tests whether its option names are accepted by the compiler.

## Common invocations

`--from` names the grammar revision the source was written for, as a release tag such
as `vX.Y.Z`. It is required, since a `.qvr` file does not record its revision and the
migrator does not guess. `--to` defaults to the grammar of the installed release.

Migrate one file in place:

```bash
qvr migrate --from vX.Y.Z model.qvr
```

Migrate every `.qvr` file under a directory:

```bash
qvr migrate --from vX.Y.Z models/
```

Migrate between two given revisions:

```bash
qvr migrate --from vX.Y.Z --to vA.B.C model.qvr
```

Migrate the QVR blocks of a documentation tree and report its fragments:

```bash
qvr migrate --from vX.Y.Z docs/
```

Report what would change and write nothing:

```bash
qvr migrate --from vX.Y.Z --dry-run models/
```

Write migrated copies to another directory:

```bash
qvr migrate --from vX.Y.Z --output migrated/ models/
```

Check the whole chain of conversions without migrating any file
([`--check`](#-check-mode-coverage-against-the-vcs)):

```bash
qvr migrate --check
```

## What survives migration

Kept:

- **Declarations with a converter.** Each becomes the equivalent declaration in the
  target syntax, as `latent f : A -> B` becomes `morphism f : A -> B [role=latent]`.
- **Top-level comments.** File headers and comments between declarations pass through
  unchanged.
- **Comments in bodies.** Comments inside `program`, `deduction`, `marginalize`,
  `signature`, `encoder`, `decoder`, `loss`, and the bodies of composition rules pass through
  as written, in document order among the converted entries.
- **Comments in lexicon blocks.**
- **Doc comments.** `#!` lines move with the declaration they document.
- **Comments in multi-line brackets.** Where the source revision allows a multi-line
  `[...]`, `(...)`, or `{...}`, comments inside it are kept.

Changed or dropped:

- **Comments inside single-line brackets.** A one-line bracketed list cannot contain
  a comment, so a comment there must move into a multi-line bracket, opened with a
  newline after the bracket, to be kept.
- **Body keywords that became options.** A `deduction` body that gave `semiring LogProb`,
  `start S`, and `depth 6` on their own lines becomes the header option block
  `[semiring=LogProb, start=S, depth=6]`. Program effects (`! Score, Sample` becomes
  `[effects=[Score, Sample]]`) and marginalize plates (`over G` becomes `[over=G]`) move
  the same way.

## The migration chain

The chain is the sequence of grammar revisions, one per release whose grammar
differs, declared as the tuple `CHAIN` in `quivers.cli.migrations`. Each adjacent pair
has one of three kinds of hop:

- a converter that rewrites the declarations whose syntax changed;
- an empty converter table, for a pair whose changes need no rewriting, with both
  endpoints still parsed;
- an identity hop, for grammars that are byte-identical or where the later grammar
  only adds forms, which checks the source against the next grammar and keeps its
  bytes.

A hop that only adds forms, such as the addition of indexed families and effects, does
not invent indices, [effect rows](../reference/qvr/effects-and-handlers.md#effect-rows),
or handlers in older source. `qvr migrate --check` lists every hop.

The v0.64.2 to v0.65.0 hop separates static binders from runtime arguments.
Versions v0.65.0–v0.67.0 share one parser, and versions v0.68.0–v0.70.0
share the parser that introduced handler parameters. The newest release
migrates to `HEAD`, the grammar of the source tree, through one hop that
collects the rewrites of every language feature changed since that release.

## `--check` mode: coverage against the VCS

The grammar's history is kept as a [panproto](https://github.com/panproto/panproto)
repository, one commit per distinct grammar revision, with each grammar stored as a
schema whose vertices are its rule names. `qvr migrate --check` compares the schemas of
every adjacent pair on the chain and reports:

- **added**: rules in the target grammar that the source grammar lacks;
- **removed**: rules in the source grammar that the target grammar lacks;
- **UNCOVERED removed rules**: removed rules for which the hop declares no converter
  in its `SOURCE_RULE_COVERAGE`. A source file that uses such a rule fails to migrate
  at that declaration.

The command exits with a nonzero code when any pair has an uncovered removal or an
identity hop whose grammars unexpectedly differ.

## Meaning preservation: the hash gate

Parse gates prove that a hop's output is valid source, not that it means what its input
meant. A *syntactic* hop must also preserve the [content hash](../semantics/content-identity.md)
of every checked declaration it rewrites, and `qvr hash --check-migrations` checks that it does:
every hop of the chain, and every feature of the release hop on its own, is applied to each
corpus file that is valid source at the hop's revision, the result is migrated on to `HEAD` and
checked, and its core hashes must equal the file's own. Renaming consistently, reformatting, and
moving comments pass; a hop that changes a constant, renames inconsistently, or rewrites a
construct it should have left alone fails, naming the hashes that appeared and disappeared.

```bash
qvr hash --check-migrations                       # the whole corpus
qvr hash --check-migrations docs/examples/source  # one directory
```

A hop that may change meaning says so: an entry in `SEMANTIC_HOPS` in
`quivers.cli.migrations`, or a `semantic` reason on a feature of the release hop. The gate does
not hold such a hop to the invariant, and still checks every other feature of the release hop.
CI runs the gate over the whole corpus.

## Migrating dependents of a package {#migrating-dependents-of-a-package}

A grammar hop moves source from one revision of the language to the next. A dependency's interface
change is the same problem one level up: when a [package](../reference/qvr/packages.md) renames a
family, an export, or a sample site, every module of a dependent package that names it, and every
run record of a program that draws it, must follow. `qvr migrate --dependency` does that with the
same machinery:

1. **Update the manifest.** Point the dependency at its new version (a new `rev`, `version`, or
   `path`) and leave `qvr.lock` as it is: the lockfile records the version migrated from.
2. **Migrate.** From inside the package:

   ```bash
   qvr migrate --dependency worlds@1.0.0..2.0.0 --dry-run runs/*.json
   qvr migrate --dependency worlds@1.0.0..2.0.0 runs/*.json
   ```

   The lens is the one the new version emitted with `qvr bump` (`lenses/` in its source), or is
   computed from the two versions' interfaces when it emitted none. Every module of the package is
   resolved against the old build, every name of a renamed symbol is respelled by a token-local
   edit, and the edits go through the same gates as a grammar hop: no two may overlap, none may
   leave trailing whitespace, and the result must parse. The migrated module is then resolved
   against the new build, and a module in which a new name would resolve to anything but the
   renamed symbol (another declaration in scope captures it) is refused. Run records given as
   paths get the migrated program's site table and site values, matched by
   [site identity](../reference/qvr/linking-and-sites.md#site-addresses-identities-and-run-records).
3. **Review what has no lens.** A place that names a symbol the new version removed is listed
   with its file, line, and column, its file is left unchanged, and the command exits 1. Rewrite
   those places by hand against the new interface.
4. **Lock.** `qvr lock` pins the new version; `qvr build` then checks everything against it.

A dependency lens only respells names, so it preserves meaning in the sense of the hash gate: each
migrated module's declarations have the content hashes against the new dependency that they had
against the old one, and a migrated run record replays to the same values.

## VCS blame on migration failure

When a hop has no converter for a declaration's kind, the migrator looks up the rule in
the grammar history and prints, for instance:

```text
qvr migrate [vP.Q.R -> vX.Y.Z]: no converter for 'continuous_decl'.
VCS blame: introduced at vM.N.O; last present at vM.N.O.
```

The declaration is then checked against the target grammar and stops the migration if
it does not parse there. The message names the release whose hop needs a converter.

## Limits

- **No backward migration.** Migration runs forward along the chain only.
- **Text-based emission.** The migrator writes each target declaration as text and
  then parses it, rather than building it as a panproto schema and printing that.

## Maintaining the migration chain

A grammar change is prepared on its feature branch:

1. Edit `grammars/qvr/grammar.js` and add a tree-sitter corpus case for every new
   form.
2. Run `python tools/grammar_assets.py regenerate`. It regenerates the parser, the
   packaged grammar data, the highlight queries, and the `HEAD` parser snapshot
   with its pinned hashes, and runs the corpus tests.
3. Add a feature module to the release hop package, the
   `v<released>_to_v<next>` package of `quivers.cli.migrations`. The module's
   `FEATURE` declares the rewrites, the old forms that keep their meaning, the
   refused constructs with their replacements, and the new keywords; the hop
   loads it automatically. A pure extension declares only its identity probes.
4. Run `python tools/grammar_assets.py ritual`. In addition it appends the working
   grammar to the schema history with
   `python grammars/qvr/vcs/build_schemas.py --revision HEAD`, pins the new commit
   in `SCHEMA_COMMITS`, rebuilds the `HEAD` parser library, repackages the VS Code
   extension, and runs the asset tests. Released schema identities are immutable:
   never rebuild the history with `--reset`, which assigns every release a new
   commit id.
5. Run `qvr migrate --check` to confirm that every removed rule is covered, then
   migrate the repository's `.qvr` files and documentation with
   `qvr migrate --from v<released> docs/ tests/ regression.qvr README.md`.

Commit the feature changes first, then make a separate version and changelog
preparation commit and open the pull request. Preparing the release freezes the
working grammar as the release's parser snapshot, pins the hop's target to the new
release, and adds an identity hop from the release to `HEAD`. The release tag comes
only after merging and successful main-branch CI, as part of the authorized release.
The [grammar asset procedure](../developer/grammar-assets.md) describes each step.

The migrators do not read the grammar history to perform a migration: they walk the
parsed source. The history serves `--check` and the blame message.
[`grammars/qvr/vcs/README.md`](https://github.com/quivers-dev/quivers/blob/main/grammars/qvr/vcs/README.md)
describes the workflow, and [The QVR DSL: Overview](dsl-overview.md) the syntax.
