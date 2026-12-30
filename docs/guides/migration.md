# Migrating `.qvr` source between grammar revisions

`qvr migrate` reads a file with its original grammar and rewrites constructs whose
syntax changed. It reports the source location if a construct has no mechanical
rewrite. Before writing the file, it parses the result with the target grammar.
When the target is the installed release, it also checks the result with the compiler
and [reports every file the compiler refuses](#files-the-compiler-refuses).

The [hash gate](#meaning-preservation-the-hash-gate) verifies that the repository's
migration hops preserve meaning. Compare representative runs of your model before and
after the migration.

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

## Files the compiler refuses {#files-the-compiler-refuses}

The exit status says whether the migrated files are ones the installed release reads:

| Status | Meaning |
| --- | --- |
| 0 | every file is written, and the compiler accepts each one |
| 1 | every file is written, and the compiler refuses at least one |
| 2 | nothing is written: the input is invalid, or a construct has no rewrite |

With status 1, standard error has one line for each refusal, with its file, line, column,
and the compiler's diagnostic, then the number of files refused. The place is in the migrated
text. There are three usual causes:

- **The source was not valid in its own release.** The migrator has the grammar of an earlier
  release and not its compiler, so it cannot tell such a file from a valid one before it
  migrates it.
- **The file imports a file that was not part of the run.** The compiler reads the import from
  disk, where it is still written for the source revision. The message names the import. Migrate
  both files in one run.

- **The file mixes the two surfaces.** A file that uses one construct of the installed release
  does not parse at the source revision, so no hop can read it, and the command leaves it as
  written. Older forms may remain beside the new construct. The message says that the file was
  not rewritten. Change those forms by hand.

A block marked `<!-- compile: false -->` is not checked. A migration to an earlier release checks
no file, since the compiler of that release is not installed.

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

Unmarked blocks in a `.qvr.md` file form one tangled module, so migration
processes them together. It leaves prose, prose references, and
`{experiment}` directives byte for byte. An include-only block stays intact
because the command migrates the included `.qvr` file directly. Standard output
records an outcome for every fragment as `review PATH:LINE: ...`.

## Common invocations

`--from` names the grammar revision the source was written for, as a release tag such
as `vX.Y.Z`. It is required, since a `.qvr` file does not record its revision and the
migrator does not guess. `--to` defaults to the grammar of the installed release.

Migrate one file in place:

```bash
qvr migrate --from vX.Y.Z model.qvr
```

Quivers 0.72.1 uses the `v0.72.0` grammar revision. To migrate a model written
for either 0.72 release into 0.73.0, run:

```bash
qvr migrate --from v0.72.0 --to v0.73.0 model.qvr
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

- **Everything outside a rewritten construct.** A rewrite replaces only the bytes of the
  tokens it changes, so the rest of the file, its layout included, is kept byte for byte.
- **Top-level comments.** File headers and comments between declarations pass through
  unchanged.
- **Comments in bodies.** Comments inside declaration bodies pass through as written, in
  document order among the rewritten entries.
- **Comments in lexicon blocks.**
- **Doc comments.** `#!` lines move with the declaration they document.
- **Comments in multi-line brackets.** Where the source revision allows a multi-line
  `[...]`, `(...)`, or `{...}`, comments inside it are kept.

Changed or dropped:

- **Comments inside single-line brackets.** A one-line bracketed list cannot contain
  a comment, so a comment there must move into a multi-line bracket, opened with a
  newline after the bracket, to be kept.

## The migration chain

The chain is the sequence of grammar revisions, one per release whose grammar
differs, declared as the tuple `CHAIN` in `quivers.cli.migrations`. Each adjacent pair
has one of three kinds of hop:

- a converter that rewrites the declarations whose syntax changed;
- an empty converter table, for a pair whose changes need no rewriting, with both
  endpoints still parsed;
- an identity hop, for revisions with identical parser assets and schema, which
  checks the source against the next revision and keeps its bytes.

A hop that only adds forms does not invent indices,
[effect rows](../reference/qvr/effects-and-handlers.md#effect-rows), or handlers in older
source. Several releases may share one grammar, and then one parser serves them all.
`qvr migrate --check` lists every hop.

The frozen 0.72.0 to 0.73.0 hop records the grammar changes between those
releases. Releases 0.74.0, 0.79.0 through 0.83.0, 0.85.0, and 0.87.0 each keep the
grammar of the preceding release. Their identity hops check the source and
preserve its bytes. Release 0.84.0 adds package data dependencies. Besides the
forms the 0.86.0 grammar adds, the `v0.85.0` to `v0.86.0` hop rewrites calls
of generated members whose signature changed: a text relation's `R.pair_weight(o..., w, states, work)` becomes
`R.weight(o..., {n0 = w[0], ...}, {states = states, work = work, closure = 0})`
over the relation's weight names. It also writes a space after a `.` that a string literal
follows directly, as in the binder pattern `C(x."a")`, since the 0.86.0 grammar reads
`x."a"` as one [quoted symbol name](../reference/qvr/finite-axes.md).

The hop also keeps the event of an annotated draw
whose arguments fix it: a released `let s : Dim <- sample Wishart(df=4.0,
covariance_matrix=[[1.0, 0.5], [0.5, 1.25]])` drew one matrix over `Dim`, which the
0.86.0 reading makes one matrix per element of `Dim`, so the hop writes
`[over=[Dim, Dim]]` on it (`[over=K]` for a vector family). A draw whose event
depends on a binding the hop cannot read is refused with the option to write.

Each feature of a developing hop proposes span edits over the same parse.
Overlapping edits are refused, so applying features in a different order
cannot change the result. A construct without a mechanical rewrite receives
a diagnostic with its line, column, and replacement form.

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

A parse gate checks the output of a hop for valid syntax. A *syntactic*
hop must also preserve the [content hash](../semantics/content-identity.md)
of every checked declaration it rewrites.

`qvr hash --check-migrations` applies every hop and each feature of the release
hop in isolation to the corpus files valid at that revision. It then migrates
the result to `HEAD` and checks that the core hashes match those of the corpus
file. Consistent renaming, reformatting, and moving comments preserve these
hashes. If a migration changes a constant, renames inconsistently, or changes
a declaration it should preserve, the check reports which hashes appeared
and disappeared.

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

### Symbols that moved to another module

A symbol that keeps its content hash but moves to another module of the dependency (or is renamed
there too) is a rename whose new path names another module. The migration then edits the import
statements the uses go through, not only the names:

- an import whose every use moved to one module names that module (`import shapes.core as C`
  becomes `import shapes.measure as C`);
- an import whose uses now live in several modules is split into one import per module. An aliased
  import keeps its alias for the module that receives the most uses, and each other module takes
  the alias `<alias>_<last module segment>`, made unique against every name in the module, with
  each qualified use respelled through its module's alias:

  ```text
  import shapes.core as S                  import shapes.core as S
                                           import shapes.edges as S_edges
                                           import shapes.measure as S_measure

  S.area(...)                       ->     S_measure.area(...)
  S.perimeter(...)                         S_edges.boundary(...)
  ```

- a selection import `import shapes.core (Shape, area)` becomes one selection import per module
  (`import shapes.core (Shape)` and `import shapes.measure (area)`), and a `hiding` list follows
  its names' new modules.

A use whose module changes but that is named through no import statement (through `open`, or
through a module another module re-exports) is listed as unmigratable with the import to add. The
result passes the same gates as any other migration: it must parse, and a module in which a moved
name would resolve to anything but its symbol (a declaration of the same name already in scope) is
refused.

A dependency lens only respells names, so it preserves meaning in the sense of the hash gate: each
migrated module's declarations have the content hashes against the new dependency that they had
against the old one, and a migrated run record replays to the same values.

## Migrating across a derivation {#migrating-across-a-derivation}

When a dependency is split, merged, or moved symbol by symbol into other packages, the publisher of
the new packages records a [derivation](../semantics/provenance.md#derivations): a relation
between the exported symbols of the source releases and those of the target releases, with a
reason for each source symbol it drops. Once the derivation is established (every account whose
releases it uses as sources has endorsed it, or a trusted index attests for that account), its
relation is a dependency lens
([`DependencyLens.from_relation`][quivers.packages.lenses.DependencyLens.from_relation]) from the
source packages to the target packages, and `qvr migrate --derivation` applies it to a dependent
([`DerivationMigrator`][quivers.packages.derivation_migration.DerivationMigrator]):

```bash
qvr migrate --derivation at://did:plc:lab/dev.quivers.package.derivation/3mbx4k2a --dry-run
qvr migrate --derivation at://did:plc:lab/dev.quivers.package.derivation/3mbx4k2a runs/*.json
```

1. **Sources.** The lockfile names the source releases the package is locked to: an atproto
   dependency by its version record's URI and CID, any other by its version and module pins, which
   must equal the release record's. A lockfile holding another release of a source package is
   refused (`migration-source-unlocked`): migrate to the source release and lock first.
2. **Lens.** Every place the package's modules name a symbol of those releases is a use. The target
   releases its uses may map to are built from their version records, and the derivation's
   relation is restricted to the uses. Each pair's label is recomputed from the two built symbols
   (a recorded symbol whose kind, identity, or body differs from the build is refused as
   `migration-inconsistent`), and the pairs a dependent follows are those labeled `same` or
   `renamed` (equal kind, identity, and body) or `adapted` with a patch or minor change, the change
   a compatible upgrade brings. A declaration whose content hash includes its name (a category, a
   morphism, an encoder, a decoder, a relation, a theory) is never `renamed`: under another name it
   is `adapted`. Each used symbol must have exactly one such image.
3. **Choosing targets.** A symbol duplicated into several targets is ambiguous. The image in a
   package the manifest already depends on, or in a package named with `--to PACKAGE` (repeatable),
   is taken when exactly one image is in such a package; otherwise the command is refused as
   `migration-ambiguous`, naming each symbol and its images. `--to` naming a package that is not a
   target is refused as `migration-target-unknown`.
4. **Manifest.** The command edits `qvr.toml`. It adds each target package some use maps to, at the
   target release's version: by name when an index in `[indexes]` grants that name to the target's
   publication, by publisher reference (`package = "@did:plc:.../name"`) otherwise; a target the
   manifest already names through an index or a publisher has its minimum raised. It removes each
   source package that no module left on it still names. The edited manifest is resolved before
   anything is written, and its build must select exactly the target releases
   (`migration-target-version` otherwise). Run `qvr lock` afterwards, as for any manifest edit.
5. **Modules and records.** Names, import paths, and split imports are rewritten exactly as for
   [symbols that moved to another module](#symbols-that-moved-to-another-module), and the result
   passes the same gates. Site identities do not depend on module paths, so a program moved `same`
   keeps every site, and the run records given as paths migrate with it.
6. **What has no lens.** A use of a symbol the derivation drops, does not account for, or adapts
   with a major change (or of a different kind) is listed as `unmigratable` with the derivation's
   reason, its file is left unchanged, and the command exits 1:

   ```text
   src/model.qvr:5:14: unmigratable: models.electromagnetic.mode: dropped in the derivation at://did:plc:lab/dev.quivers.package.derivation/3mbx4k2a: Each package fixes its modality.
   src/model.qvr:4:14: unmigratable: models.electromagnetic.predict: the derivation at://did:plc:lab/dev.quivers.package.derivation/3mbx4k2a relates it only to eeg.forward.predict (adapted with a major change); a dependent follows same, renamed, and adapted pairs of at most a minor change
   ```

A derivation whose parties have not all endorsed it is refused (`migration-not-established`), as is
one that is disputed by a trusted index or revoked.

**Successive derivations.** `qvr migrate --derivation URI1 --derivation URI2` migrates across both
at once. The relations compose in the order given
([relational composition](https://en.wikipedia.org/wiki/Composition_of_relations)): each step maps
the symbols of its own source releases and leaves every other symbol where it is, a symbol dropped
or unaccounted at any step reports that step's reason, and each composite pair's label is
recomputed from its endpoints, so only the first sources and the last targets are built. The result
equals migrating twice, with `qvr lock` in between, except for the fresh alias of an import split
by the first step, which migrating at once names after its final module.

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

A grammar change is prepared together with its migration: the change adds a feature module to the
release hop, regenerates the grammar's derived assets with `python tools/grammar_assets.py
ritual` (which appends the working grammar to the schema history with
`python grammars/qvr/vcs/build_schemas.py --revision HEAD` and pins the new commit), and migrates
the repository's own `.qvr` files and documentation. Released schema identities are immutable, so
`build_schemas.py` is never run bare, which re-commits every revision and stops at the first that
exists, or with `--reset`, which gives every released revision a new commit id and breaks every
pin. [Changing the QVR language](../developer/language-changes.md) gives the whole procedure, and
the [grammar asset procedure](../developer/grammar-assets.md) describes each asset and the release
preparation that freezes the working grammar under a release's name.

The migrators do not read the grammar history to perform a migration: they walk the parsed
source. The history serves `--check` and the blame message.
[`grammars/qvr/vcs/README.md`](https://github.com/quivers-dev/quivers/blob/main/grammars/qvr/vcs/README.md)
describes the workflow, and [The QVR DSL: Overview](dsl-overview.md) the syntax.
