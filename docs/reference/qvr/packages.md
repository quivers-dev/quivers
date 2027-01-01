# Packages, lockfiles, and versions

The `qvr.toml` manifest names a package and declares its dependencies. The package owns the
modules whose paths begin with that name. Dependencies can come from a directory, a git
repository, a package index, or a publisher's [atproto repository](#packages-on-atproto), and the
lockfile pins each module used in a build by
[content hash](../../semantics/content-identity.md).

The public interface determines the version increment. A breaking change includes a
*dependency lens* to migrate dependent packages and stored runs. See
[the semantics of packages](../../semantics/packages.md) for the rules and
[`quivers.packages`][quivers.packages] for the Python interface.

## Create a project and add dependencies

Run `qvr new discourse` to create a directory, or `qvr init` from a directory
you already have. Both write `qvr.toml` and start a package at version
`0.1.0`. The starter module lives under `src/`. `qvr new` also creates a
README and a git ignore entry for the local package cache. Pass `--name` to
choose a package name independently of its directory.

A package can consist entirely of [literate modules](literate-modules.md).
Use `qvr new discourse --literate` or `qvr init --literate` to start with
`src/discourse.qvr.md` and a checked example. When the module already exists,
`qvr init` keeps its spelling and contents. Each module has one source file.
The loader reports an ambiguity if both spellings exist.

Write `import discourse` in either case. A change to prose alone leaves the
module's content and interface hashes unchanged. A release still pins its
source commit, so readers get the documentation for the version they selected.
Run `qvr test src` to check the examples along with the module tests.

```bash
qvr new discourse
cd discourse
qvr add worlds
qvr build
```

`qvr add worlds` records the latest available `worlds` release as the
minimum in `qvr.toml`. Use `qvr add worlds@1.2.0` to choose the minimum,
`qvr add @alice.example/worlds` to use a publisher directly, or
`qvr add worlds --path ../worlds` for a local package. Add `--git URL` and
optionally `--rev REF` to depend on a git repository.

A package that belongs to a [workspace](#package-names) is added by its qualified name:

```bash
qvr add timeseries/observation
qvr add timeseries/observation@0.1.0
qvr add @alice.example/parser_tools/parser_observers
```

`qvr add --workspace timeseries` depends on every member of a published
workspace (see [depending on a workspace](#depending-on-a-workspace)), and
`qvr add --workspace @alice.example/parser_tools` on those of a workspace
named by its publisher. `--as LABEL` names the entry, and
`qvr remove --workspace LABEL` removes it.

`qvr add` and `qvr remove worlds` refresh `qvr.lock`, keeping compatible
selections from the existing lock. The commands check the edited package
before writing either file. `qvr remove` also removes the dependency from
any feature that enables it. Use `--no-lock` to edit the manifest alone,
then run `qvr lock` when ready to resolve the changes.

### Package names

A package belongs to one workspace, or to none. A member of a workspace has a
*qualified name*, `<workspace>/<member>`, as in `timeseries/observation`. A
package of no workspace, which we call a *standalone package*, has a *bare
name*, the member name alone, as in `lm`. Both parts of a qualified name are
lowercase identifiers of at most 128 characters. The
member name is the `name` in the package's `qvr.toml` and the first segment of
its module paths, so a module of `timeseries/observation` is imported as
`import observation`. The workspace's name is the one in its
[`qvr-workspace.toml`](#workspaces).

| Form | The package |
| --- | --- |
| `lm` | the standalone package an index names `lm` |
| `timeseries/observation` | the member `observation` of the workspace an index names `timeseries` |
| `@alice.example/worlds` | the standalone package `worlds` of a publisher, by handle or DID |
| `@alice.example/parser_tools/parser_observers` | a member of a publisher's workspace |

A version follows after `@`, as in `timeseries/observation@0.1.0`. A package is
*official* in an index when the index grants its name to it, or grants a name
to its workspace and a release of that workspace lists it. See
[packages on atproto](#packages-on-atproto).

Since the member name is the one modules are imported by, a build has one
package of each member name. Two packages of one member name are refused, and
the message names both:

```text
observation resolves to two packages, timeseries/observation
(at://did:plc:lab/dev.quivers.package.package/timeseries.observation) and observation
(at://did:plc:bob/dev.quivers.package.package/observation), and no established succession
joins them; a build has one package named observation
```

### Default registry

A version by itself uses the Quivers registry, whose account is
`at://did:plc:f5ikyd5ukm7tugfwrqb5mbpq` (`quivers.dev`). Accessing an atproto
registry needs `pip install 'quivers[layers]'`.

```toml
[dependencies]
lm = "0.3.0"
observation = { version = "0.1.0", package = "timeseries/observation" }
```

The key of a dependency is its member name. A standalone package needs its
version alone, and a member of a workspace gives its qualified name in `package`.

A sole entry in `[indexes]` makes that index the manifest's default.
With several indexes, put the default under the name `default` or choose
an index on each versioned dependency. An explicit `index = "default"`
uses the Quivers registry when the manifest leaves that name unbound.
Run `qvr search timeseries` to look for a name, or for the members of a
workspace, or pass `--index` with a
configured index name or registry URL.

## The manifest

```toml
[package]
name = "discourse"
version = "1.2.0"
description = "Discourse scoring over possible worlds."
modules = ["discourse.score", "discourse.sigs"]
source = "src"
examples = ["questions", "answers"]
quivers = ">=0.91"

[holes]
Worlds = { default = "worlds.boolean" }

[links]
Lexicon = "lexicon.core"

[dependencies]
worlds = { version = "1.0.0", index = "main" }
lexicon = { git = "https://example.org/lexicon.git", rev = "v2.0.0" }
grammar = { path = "../grammar" }
observation = { version = "0.1.0", index = "main", package = "timeseries/observation" }

[indexes]
main = "https://example.org/qvr-index.git"

[data]
norms = { path = "data/norms.csv" }
ewt = { layers = "at://did:plc:abc/pub.layers.corpus.corpus/ewt", path = "data/ewt" }
```

| Key | Meaning |
| --- | --- |
| `package.name` | a lowercase identifier, the first segment of every module path the package provides |
| `package.version` | `MAJOR.MINOR.PATCH` |
| `package.quivers` | optional version specifiers for the Quivers runtime, such as `>=0.86,<0.90` |
| `package.language` | optional name of the [QVR surface](#language-surface) the package's modules are written at, such as `v0.97.0` |
| `package.description` | optional single line of at most 640 bytes that the [package index](#describe-a-package-in-the-index) shows |
| `package.modules` | the modules other packages may import; every other module of the package is private to it |
| `package.source` | the directory below the package that module paths are relative to (`.` by default) |
| `package.examples` | optional list of the package's literate examples in reading order, each the name of `<source>/<name>/examples/<example>.qvr.md` |
| `holes` | the package's [holes](linking-and-sites.md#holes), each with the module that fills it when no link does |
| `links` | links this package's builds use, overriding every default |
| `dependencies` | each dependency, from a `path`, a `git` repository at `rev` (a commit, a tag, or a branch), or an indexed `version`; `package` gives the qualified name of an indexed member, `<workspace>/<name>`, or an atproto package by its publisher, `@<handle-or-did>/[<workspace>/]<name>`, which takes no `index` |
| `indexes` | the package indexes indexed dependencies are looked up in: git repositories, or atproto accounts `at://<handle-or-did>` that grant names to workspaces and standalone packages |
| `features` | named selections of [optional dependencies and modules](#optional-features) |
| `data` | the [data the package ships](#data-dependencies) beside its code: a file inside the package, or a Layers collection read from a Lairs dataset directory |

The optional `quivers` field in `[package]` constrains the runtime
that provides `std`. For instance, `quivers = ">=0.86"` accepts 0.86.0
and later releases. Use comma-separated version specifiers to impose
several conditions. Omitting the field allows any runtime. The resolver
checks the root and every selected package, including offline builds.
This condition is independent of the minimum versions in `[dependencies]`.

Both git index entries and atproto version records carry the constraint.
`qvr info` displays it. `qvr add NAME` chooses the latest compatible
release, and `qvr update NAME` stays on the package's compatibility line.
The lockfile already pins the version of `std`.

`description` and `examples` describe the package to readers of the
[package index](#describe-a-package-in-the-index) and leave its modules,
interface, and content hashes unchanged. The description is one nonempty
line without control characters. Each example name is an identifier
(letters, digits, and underscores, not starting with a digit) of at most
128 characters, a name appears once, and a list holds at most 64 names.
Quivers releases before 0.91.0 refuse both keys as unknown, including in
the manifest of a dependency they resolve, so a manifest that sets either
must also require Quivers 0.91.0 or later in `quivers`, for instance
`quivers = ">=0.91"`, and is refused otherwise. An older release that
resolves such a package from an index or a publisher then reports the
runtime it requires instead of an unknown key. The check accepts a
constraint one of whose specifiers excludes every earlier release by itself
(`>=`, `>`, `~=`, or `==` with 0.91.0 or later), so state that bound
directly.

A module of the package `discourse` is `discourse` or `discourse.*`, found below `source`:
`discourse.score` is `src/discourse/score.qvr` or `src/discourse/score.qvr.md`. An unknown key, a mistyped value, a module outside
the namespace, a dependency that gives two sources, and a version range are refused, each with
the key:

```text
qvr.toml: dependencies.worlds: '>=1.0.0' is a version range; a dependency names the minimum
version it was built against (e.g. 1.2.0), and any later version on that compatibility line
satisfies it
```

### Workspaces

Put `qvr-workspace.toml` at the root of a repository that groups multiple
packages. Each member directory contains its own `qvr.toml`.

```toml
[workspace]
name = "semantics_tools"
members = ["packages/grammar", "packages/discourse"]
```

`name` is the workspace's name and the first part of each member's qualified
name. The members here are `semantics_tools/grammar` and `semantics_tools/discourse`.
Publication and [`qvr ci`](#check-and-release-a-repository-from-ci) read the
name from this file. A member's own `qvr.toml` gives the member name alone.

At the workspace root, `qvr lock` and `qvr build` process every member.
From a member directory, use `--workspace` to process the whole workspace.
Use `--package packages/discourse` at the root to select one member. Members
share a git source cache and keep separate lockfiles. A dependency from one
member to another uses its relative path in `[dependencies]`.

### Depending on a workspace

A `[workspaces]` table depends on every member of a
[published workspace release](#publish-a-workspace-release). Each entry gives
the release the package was built against and the workspace, by the name an
index grants it or by its publisher and name:

```toml
[workspaces]
timeseries = { version = "0.1.0", workspace = "timeseries" }
parser_tools = { version = "0.1.0", workspace = "@alice.example/parser_tools" }
```

An entry that names no publisher is looked up in the manifest's default index,
or in the one its `index` names.

The release is a node of [minimal version selection](#resolution-and-the-lockfile)
like a package version: every requirement on one workspace gives a release on
one compatibility line, and the largest such release is selected. The
selected release requires each member at the version it pins, as a minimum,
so a member that another requirement needs at a later version on its line is
selected at that later version. The members count as dependencies of every
package that uses the workspace, which is what the package boundary checks at
each import. A conflict explains itself through the workspace:

```text
Because app depends on parser_tools/parser_observers 2.x from 2.0.0
  and workspace parser_tools 0.1.0 pins parser_tools/parser_observers 1.x from 1.1.0,
  app is incompatible with workspace parser_tools 0.1.0 (no version of parser_tools/parser_observers is on both 1.x and 2.x).
So, because app uses workspace parser_tools 0.1.x from 0.1.0, version solving failed.
```

A `[workspaces]` table in `qvr-workspace.toml` applies to every member it
lists. When a member's own manifest uses the same label, both must refer to one
workspace on one compatibility line, and the larger minimum stands.

A version published with a `[workspaces]` table records each workspace by its
AT-URI in its version record's `workspaces` field, and lists every member of
the release at its minimum among its `dependencies`, so a reader that ignores
the field resolves the same build. A version record whose dependencies omit
a member is refused when it is resolved. A version in a git index cannot
depend on a workspace.

### Optional features

A feature enables named dependencies and modules of the package. A dependency
or module listed in several features is enabled when any of them is enabled.
Dependencies and modules that appear in no feature are always enabled.

```toml
[package]
name = "discourse"
version = "0.1.0"
modules = ["discourse.score", "discourse.simulate"]

[dependencies]
worlds = "1.2.0"
sampling = { path = "../sampling" }

[features.simulation]
dependencies = ["sampling"]
modules = ["discourse.simulate"]
```

Run `qvr lock --features simulation` and then `qvr build`. A feature named
`default` is enabled by default. Use `--no-default-features` with `qvr lock`
to omit it, or pass a comma-separated list to `--features` to enable several
features. The lockfile records the root package's feature selection, which
`qvr build` and `qvr update` reuse. Dependencies and published versions use
their manifest's default selection.

### Data dependencies

A `[data]` entry names data the package depends on, by a lowercase name. An entry with only `path`
is a file inside the package. An entry with `layers` is a [Layers](https://github.com/layers-pub)
collection: `layers` is the AT-URI of its record (a corpus, for a pulled dataset) in DID form, and
`path` is a Lairs dataset directory inside the package that holds it, as `lairs pull` writes one.
The records are read at the directory's complete dataset pin, which Lairs verifies record by record
and which must name the same AT-URI, or at the full Lairs commit an optional `revision` gives:

```toml
[data]
ewt = { layers = "at://did:plc:abc/pub.layers.corpus.corpus/ewt", path = "data/ewt", revision = "4be1..." }
```

`qvr lock` pins every entry by the BLAKE3 digest experiments pin data with: a file's bytes, or the
portable Layers snapshot of the collection's records, which also fixes the commit they were read at
and the lexicon tree that validated them. Reading a Layers collection needs `quivers[layers]`.
`Workspace.data(name)` returns the bytes the lockfile pins, checked against the pin: a file's
content, or the collection's portable snapshot, which `LayersSnapshot.from_bytes` opens and an
experiment's `.layers.json` reader decodes.
[`Workspace.data_pin(name)`][quivers.packages.workspace.Workspace.data_pin] returns the manifest's
entry and its pin without reading the data. An experiment binds an entry by name with
`data x <- dependency "NAME"` (see [package data](experiments.md#package-data)).

A published version has its data pins in its [index entry](#package-indexes). They travel with
the version but never constrain a dependent: two packages may pin different contents of the same
collection, since data is keyed by content, not by name. On the package
page, open **Dependencies and source** to see the files and Layers
collections pinned by the selected version.

### Versions and compatibility

Two versions are *compatible* when they share a compatibility line, the components up to the
leftmost nonzero one: `1.4.2` is on line `1.x`, `0.3.7` on `0.3.x`, and `0.0.4` only on itself. An
indexed dependency gives the version it was built against, and any later version on that line
satisfies it.

### The standard library

The package `std` ships with quivers, and every package depends on it without naming it. Its
modules (`std.semiring`, ...) are found from any entry point, with or without a manifest; its
version is the release of quivers it ships with. Naming `std` as a dependency is refused.

### Grammar and language-model packages { #grammar-and-language-model-packages }

Grammar formalisms and language models are packages of the
[package index](../../packages/index.md). The grammar formalisms are the members
of the workspace [`grammars`](https://github.com/quivers-dev/grammars), and `lm`
is a standalone package. Each consists of [literate modules](literate-modules.md),
and `qvr add` records it in `qvr.toml` and pins it, with the packages it depends
on, in `qvr.lock`:

```bash
qvr add grammars/ccg
qvr add lm
```

| Package | Contents | Depends on |
| --- | --- | --- |
| [`grammars/grammar`](https://github.com/quivers-dev/grammars) | Chart items for constituents that occupy one or two intervals, signs that pair a category with a lambda term, feature bundles, feature structures over sort hierarchies, and derivation trees. | |
| [`grammars/categorial`](https://github.com/quivers-dev/grammars) | Categories with slash modes and their unification, the signatures for application, harmonic composition, the product, and unary modalities, and the CCG and Lambek notations for slash categories. | `grammars/grammar` |
| [`grammars/ccg`](https://github.com/quivers-dev/grammars) | The signatures of `grammars/categorial` together with crossed and generalized composition, substitution, type raising, coordination, and punctuation. Its modules add slash modes, the OpenCCG and Multiset-CCG rule inventories, normal forms, a proof checker, and meanings as lambda terms. | `grammars/categorial`, `grammars/grammar` |
| [`grammars/tlg`](https://github.com/quivers-dev/grammars) | Weighted application and composition fragments of the Lambek calculus, a sequent chart that reasons with hypotheses, multimodal structural control, structural postulates, and proof checkers, with charts and checkers for the Lambek–Grishin, displacement, and first-order calculi. | `grammars/categorial`, `grammars/grammar` |
| [`grammars/mg`](https://github.com/quivers-dev/grammars) | Merge and Move over feature sequences, charts that track one or two movers, a bounded recognizer, a derivation checker, and modules for adjunction, coordination, and agreement. | `grammars/grammar` |
| [`lm`](https://github.com/quivers-dev/lm) | Distributions on strings, latent-class and n-gram models, recurrent networks, hidden Markov models and probabilistic context-free grammars, mask diffusion, estimation objectives, checkpoints with fine-tuning, and corpus evaluation. The companion Python distribution `qvr-lm` provides its tensor and training interfaces. | |

### Bundled and packaged grammar modules { #bundled-and-packaged-grammar-modules }

The bundled module [`std.grammar`](../stdlib/grammar.qvr.md) declares `Chart`, the signature
of the sentence symbol `S` and the chart item `span`. A chart vocabulary of a package's own
extends `std.grammar.Chart`, so that a deduction can extend it together with the signatures
below, all of which extend `Chart` too. The modules
[`std.grammar.ccg`](../stdlib/grammar/ccg.qvr.md),
[`std.grammar.ccg.semantics`](../stdlib/grammar/ccg/semantics.qvr.md), and
[`std.grammar.lambek`](../stdlib/grammar/lambek.qvr.md) hold the categorial core: the
slash categories, application, harmonic and crossed composition of degree one to
three, the product of the Lambek calculus, and the meanings of application and
composition. A module imports them without a manifest entry. The packages declare
the same signatures under their own paths, together with the rest of each formalism.

| Bundled import | Package import |
| --- | --- |
| `std.grammar.ccg` | `ccg`, or `categorial` for a selection of shared names such as `(Application, Category)` |
| `std.grammar.ccg.semantics` | `ccg.semantics` |
| `std.grammar.lambek` | `tlg` |

In a project that depends on the packages, `qvr migrate --grammar-packages src`
rewrites each bundled import to its package import, and
`qvr migrate --grammar-packages --dry-run src` lists the files it would change.
The command rewrites the import paths and the unaliased qualified names that use
them. It keeps each alias and leaves `qvr.toml` alone, so the packages are added
with `qvr add`. It refuses an unaliased import whose package name the module
already binds. Check the result with `qvr lock`, `qvr build`, and `qvr test src`.

## Resolution and the lockfile

`qvr lock` resolves the manifest and writes the selected sources and their pins to
`qvr.lock` beside the manifest:

```bash
$ qvr lock
locked discourse 0.3.0 (https://example.org/discourse.git at 3f0c1d9e2a7b), 2 modules
locked worlds 1.0.0 (https://example.org/qvr-index.git), 1 module
wrote /work/experiments/qvr.lock
```

Every lock checks each module of the root package, and each exposed module of a path or git
dependency, by the check `quivers.dsl.load` and `qvr test` make
([`check_flat_program`][quivers.dsl.check_flat_program]), so a package locks only if its
own source loads. For registered releases, the lock takes module pins from the version record
and checks them against the source manifest's list of exposed modules. A build with hole links
also checks the modules of registered releases during locking, since the links may affect the
pins. `qvr build` checks the source against the lock and checks the root package the same way.

Use `qvr lock --check` to also check the modules of registered releases against their published
hashes before writing the lock. Independent module checks run in parallel with up
to four workers by default. Use `--jobs N` to set the limit or `--jobs 1` to
check serially. The same worker limit applies to the checks run by `qvr add`,
`qvr remove`, and `qvr update`.

Resolution is minimal version selection [@cox2018minimal]: it visits every version any
requirement names, with that version's own requirements, and selects for each package the largest
version any visited requirement names. When that selection is yanked, a fresh
lock tries the earliest available later version on the same compatibility line.
A package from a directory or a git commit is *pinned*. Its version is its
manifest's, every pinned requirement on it must name the same source, and
every indexed requirement on it must be satisfied by that version.

`qvr update worlds` refreshes one dependency in an existing lockfile. `qvr
update`, `qvr tree`, and `qvr why` take a package's qualified name
(`timeseries/observation`) or the member name its modules are imported by
(`observation`), and print a member of a workspace under its qualified name. For an
indexed package it tries later available releases within the compatibility line
the manifest requires. For a git dependency it refreshes the commit for its
declared revision. It retains unrelated locked versions when their requirements
fit alongside the update. Use `qvr update worlds --dry-run` to see which releases or commits an
update would change. Use `qvr build` to replay the resulting lockfile.

`qvr tree` displays the dependency graph from the lockfile. `qvr tree worlds`
starts the graph at `worlds`. `qvr why worlds` follows the same edges in
reverse to show which packages brought it into the build. `(*)` marks a
branch already expanded elsewhere in the display.

Requirements no single version satisfies are refused with a derivation in the style of PubGrub
[@pubgrub2018solver], from the two conflicting requirements up to the root:

```text
Because alpha 1.0.0 depends on core 1.x from 1.2.0
  and beta 3.0.0 depends on core 2.x from 2.0.0,
  alpha 1.0.0 is incompatible with beta 3.0.0 (no version of core is on both 1.x and 2.x).
And because app depends on alpha 1.x from 1.0.0, app is incompatible with beta 3.0.0.
So, because app depends on beta 3.x from 3.0.0, version solving failed.
```

The same form explains a version the index does not list, a pinned version older than a
requirement, and one package required from two sources.

The lockfile records the root's dependencies, the commit of each git index read, the
[grants, workspace listings, and handles](#packages-on-atproto) read on atproto, and for every other package its
version, its source (a directory relative to the root, a repository and commit with the revision
that named it, an index, an atproto package with the CID of its version record, or `builtin`), its
dependencies, and, per module it provides, two hashes:

```toml
[[package]]
name = "worlds"
version = "1.0.0"
source = "index"
location = "https://example.org/qvr-index.git"
commit = "9d2c4f0a7e5b13c86f2a0d1e4b7c9a3f5e8d2b6c"
dependencies = ["std"]

[[package.module]]
path = "worlds.boolean"
core = "1f9e..."
interface = "51c0..."
```

`core` hashes the module's checked declarations, which renaming, reformatting, and comments leave
unchanged; `interface` is the digest of its [public interface](modules.md#identity-and-the-flat-program).
Nothing about the machine (cache locations, absolute paths, times) enters the file. The standard
library is recorded by its version alone. A package is recorded under its member name. A member of
a workspace that a git index lists has the workspace's name in `workspace`, and for an atproto
package the AT-URI in `location` contains it.

Data dependencies are pinned too, the root's under `[[data]]` and a dependency's under
`[[package.data]]`. The lockfile also records the
[language surface](#language-surface) of each fetched package, the root's feature
selection, the [successions](#moving-a-package) a build crosses, and the
[workspace releases](#depending-on-a-workspace) it selects. Its first line,
`lock-version = 6`, gives its layout. A lockfile of another layout is refused, and
[`qvr migrate --manifests`](#write-qualified-names) writes it again.

```toml
[[workspace]]
uri = "at://did:plc:alice/dev.quivers.workspace.workspace/parser_tools"
version = "0.1.0"
record = "bafyrei..."
members = ["parser_observers", "state_measures"]
```

```toml
[[data]]
name = "ewt"
source = "layers"
location = "data/ewt"
uri = "at://did:plc:abc/pub.layers.corpus.corpus/ewt"
revision = "4be1..."
schema = "93d7..."
records = 16622
blake3 = "c05e..."
```

## The language surface of a dependency { #language-surface }

A Quivers release that changes the QVR grammar gives it a new *surface*, named by the release. A
dependency fetched from a git repository, a git index, or an atproto publisher is written at the
surface its author used, and a build reads it at the surface of the running compiler: its modules go
through the hops `qvr migrate` runs before they are checked. The fetched files are never
changed.

The surface a package is written at is read from what the package states:

1. the `language` of its version record or index entry, or else of its manifest;
2. otherwise the earliest surface its `quivers` constraint admits, so `quivers = ">=0.87"` is read
   at `v0.87.0`.

`qvr publish` writes `language` in every record and index entry, so the second rule serves records
without the field and git dependencies whose manifest leaves it out. A package that states neither a
`language` nor a constraint with a lower bound is refused, as is one written at a surface later than
the compiler's. A module that does not parse at the stated surface, or that a hop refuses, is
refused with the package, what it states, and the module's file:

```text
.qvr/packages/src/.../pairs/lib.qvr: pairs 1.0.0 (git https://example.org/pairs.git at 3f0c1d9e2a7b)
requires quivers = '>=0.97', whose earliest surface is v0.97.0, and this module does not parse there
```

The migrated copy holds the modules a dependent can read: those the package lists in `modules` or
gives a hole as its `default`, and the modules of its own they import. Its other modules, such as
its examples, are not migrated.

A path dependency is source under development beside the package, so it is read as written, and
`qvr migrate` moves its files. A module read by `qvr migrate` from a fetched dependency is already
at the running surface and is not migrated again.

The lockfile records the surface each fetched package is written at as `language`, and, when its
modules were migrated, the surface they were read at as `surface`:

```toml
[[package]]
name = "pairs"
version = "1.0.0"
source = "atproto"
location = "at://did:plc:alice/dev.quivers.package.package/pairs"
commit = "aacdf44d47e3fcdd75cd8c17239e1cf15a3ac61d"
record = "bafyreib2..."
language = "v0.97.0"
surface = "v0.98.0"
```

`commit` and `record` pin what was published, which migration does not alter. The module hashes of a
migrated package describe its modules as the build reads them, so they differ from the hashes its
record publishes, which describe the modules as written. A build with a compiler of another surface
refuses the lockfile as `package-lock-stale` and asks for `qvr lock`.

A migrated copy is stored in the directory `$QVR_SURFACE_DIR` names, else in
`$XDG_CACHE_HOME/quivers/surfaces` (`~/.cache/quivers/surfaces` by default), under the digest of
the package's modules, the two surfaces, the compiler, and its
dependencies, so each package is migrated once for every project on a machine. The compiler is the
source of Quivers and the distributions it requires
([`compiler_identity`][quivers.incremental.engine.compiler_identity]), so environments that differ
only in the packages of its extras share a copy. `qvr fetch` stores
the copies an offline build needs. The first read of a large package may take several minutes.

Publishing needs a released Quivers: a development compiler whose surface no release names refuses
`qvr publish`, apart from `--dry-run`, and a package whose manifest names another surface than the
compiler's is refused until its modules are migrated.

## Building

`qvr build` resolves the manifest against the lockfile (the index and git commits, grants, and
handles it records, so a build whose commits are cached needs no network beyond reading each
atproto package's version record), refuses a lockfile the manifest has moved away
from, recomputes every pinned module's hashes and refuses any that differ, reads every data
dependency again and refuses any whose digest differs from its pin (`package-data-mismatch`), and
checks every module of the package:

```text
qvr: error[package-pin-mismatch]: qvr.lock pins core hash 1f9e0c3a4b6d8e2f for module
worlds.boolean of worlds 1.0.0 (path ../worlds), but its source has 7a2b...: the content changed
under a pinned source
qvr: error[package-lock-stale]: the lockfile does not match the manifest: discourse is new to the
build; run `qvr lock` to resolve again
```

Within a package, `qvr check`, `qvr run`, `qvr doc`, and `qvr transpile` read a module of the
package (a file in its namespace, or a module path) in the package's build: the lockfile's, or the
one its manifest resolves to when it has none.

The Python functions `quivers.dsl.load` and `quivers.dsl.load_deduction`
use the same build for files in the package namespace, including
`.qvr.md` examples in subdirectories. Explicit `roots` override package
resolution. A file outside a package defaults to its own directory.

A build enforces the package boundary at every import, and a refusal reports the import:

| Code | Refuses |
| --- | --- |
| `package-module-private` | importing a module a dependency does not expose |
| `package-not-a-dependency` | importing a module of a package one's own package does not depend on |
| `package-hole-unlisted` | a hole a package's modules declare that its `[holes]` does not list |
| `package-hole-unknown` | an entry in `[holes]` without a corresponding module declaration |
| `package-link-conflict` | two packages giving one hole different defaults, unless the root links it |

A package with holes checks without a filling, against the holes' signatures. A build links each
hole some module imports: by the root's `[links]` and `link` statements first, else by the default
of the package that lists it.

### Offline builds

Run `qvr fetch` while online to cache the source commits and the atproto
release records needed to replay `qvr.lock`. From a workspace root it
fetches the members' locks. `qvr build --offline` uses those cached pins
and checks the manifest, module hashes, and data as usual. If a commit
or release record is missing, the diagnostic names it. Run `qvr fetch`
again after changing the lockfile. Once the atproto records have been
fetched, `qvr test .` and `qvr check` also read package modules against
the cached records. This lets a reader run a literate example without
contacting its dependencies’ publishers.

## Package indexes

An index is a git repository of package metadata; no service is needed. Each published version is
one file, `<name>/<version>.toml` for a standalone package and
`<workspace>/<member>/<version>.toml` for a member of a workspace:

```toml
[package]
name = "worlds"
workspace = "logics"
version = "1.0.0"
language = "v0.98.0"
git = "https://example.org/worlds.git"
commit = "3f0c1d9e2a7b5c4d6e8f0a1b2c3d4e5f6a7b8c9d"

[dependencies]
frames = { version = "1.0.0", package = "logics/frames" }
counts = "0.3.0"

[[module]]
path = "worlds.boolean"
core = "1f9e..."
interface = "51c0..."

[[data]]
name = "norms"
source = "file"
location = "data/norms.csv"
blake3 = "7c2e..."
```

`qvr publish INDEX --git URL --rev REV` reads the package at a commit of its repository (so what is
published is what dependents fetch), checks and pins its exposed modules and its
[data](#data-dependencies), compares its interface with the newest version the index lists and
refuses a version that understates the change, refuses a version already listed, and commits the
entry in `INDEX`, a working tree of the index; pushing it is left to the publisher. A version in a
git index depends only on packages of that index. `qvr build` and
`qvr lock --check` check the source modules against their published hashes.
Locking also refuses data whose pins disagree with the index
(`package-data-mismatch`).

## Packages on atproto

The [package index](../../packages/index.md) lists the packages that
`quivers.dev` makes official alongside publications that it does not. For
instance, two authors may both publish `worlds`. Search by the publisher's DID
to distinguish them.
The browser reads each release from its publisher and shows the source
commit, the declared dependencies and the versions the publisher has yanked.
Selecting a module opens its `.qvr.md` documentation or its `.qvr` source
at that commit on GitHub or Tangled.

Package records link to `https://quivers.dev/packages/` in the optional
`registry` field. The browser queries Constellation for records that link
there and queries the relay for repositories that contain the package
collection. The latter query also finds packages whose records have no such
link. Neither query grants a name. The browser checks
the official index independently, so reading the grants need not wait
for either query.

A package can also be published to atproto, where its identity is its publisher's DID and its
[name](#package-names), qualified or bare. The publisher's repository holds one `dev.quivers.package.package`
record per package and one `dev.quivers.package.version` record per version. The key of a
standalone package's record is its name, and that of a workspace's member is
`<workspace>.<member>`. A version's key adds `:<version>`:

```text
at://did:plc:alice/dev.quivers.package.package/worlds
at://did:plc:alice/dev.quivers.package.version/worlds:1.2.0
at://did:plc:lab/dev.quivers.package.package/timeseries.observation
at://did:plc:lab/dev.quivers.package.version/timeseries.observation:0.1.0
```

The package record of a member refers to the record of its workspace,
`dev.quivers.workspace.workspace`, in the same repository. A version record carries what a git
index file carries (the source repository and commit, the [language surface](#language-surface),
the module hashes, and the data pins), a strong reference (AT-URI and CID) to its package record,
and each dependency by the depended-on package's AT-URI in DID form, so a version resolves from its
publisher's repository alone. Only the publisher writes under its DID, and two publishers may each
publish a `worlds`.

An index is any atproto account that grants names. It grants a name to a workspace with a
`dev.quivers.index.workspaceEntry` record and to a standalone package with a
`dev.quivers.index.entry` record. Both are keyed by the name, and give the AT-URI of what the
name is granted to and a status. An index grants one name once, to a workspace or to a package.

A grant to a workspace covers its members. A package is official as `timeseries/observation` when
the index grants `timeseries` to a workspace and some release of that workspace lists the package,
at any version. A package the workspace's publisher publishes under the workspace's name is
thus official once a [workspace release](#publish-a-workspace-release) lists it, and needs no
grant of its own. The name an index grants is the name of the workspace or the package itself, so an
index cannot grant one under another name. Whether an index grants names on request or reviews each
one is the index's policy.

A manifest reaches an atproto package through an index, or names it directly by its publisher's
handle or DID:

```toml
[indexes]
main = "at://index.example"

[dependencies]
lm = { version = "0.3.0", index = "main" }
observation = { version = "0.1.0", index = "main", package = "timeseries/observation" }
worlds = { version = "1.2.0", package = "@alice.example/worlds" }
```

`qvr lock` reads each grant and resolves each handle once, and for a package reached through its
workspace's grant it reads the newest release of the workspace that lists it. It records all
three, and locks each atproto package by its AT-URI in DID form and the CID of its version record:

```toml
[[grant]]
index = "at://index.example"
name = "timeseries"
subject = "at://did:plc:lab/dev.quivers.workspace.workspace/timeseries"
status = "active"

[[listing]]
package = "at://did:plc:lab/dev.quivers.package.package/timeseries.observation"
release = "at://did:plc:lab/dev.quivers.workspace.release/timeseries:0.1.0"
record = "bafyreic7..."

[[handle]]
handle = "alice.example"
did = "did:plc:alice"

[[package]]
name = "worlds"
version = "1.2.0"
source = "atproto"
location = "at://did:plc:alice/dev.quivers.package.package/worlds"
commit = "aacdf44d47e3fcdd75cd8c17239e1cf15a3ac61d"
record = "bafyreib2..."
dependencies = ["std"]
```

`qvr build` resolves through the recorded grants, listings, and handles, so a name the index
repoints or a handle that moves to another account changes nothing until `qvr lock` runs again. A
locked build refuses a version record whose CID differs from its pin, since a published version
never changes, and every build checks module hashes and data as it does for a git index. Two
requirements on one member name that resolve to different packages are refused, naming both, as two
sources of one package are:

```text
Because app depends on worlds 1.x from 1.0.0
  and helper 0.1.0 depends on worlds 1.x from 1.0.0,
  app is incompatible with helper 0.1.0 (worlds resolves to two packages, worlds (at://did:plc:alice/dev.quivers.package.package/worlds) and worlds (at://did:plc:bob/dev.quivers.package.package/worlds), and no established succession joins them; a build has one package named worlds).
So, because app depends on helper from path /work/helper, version solving failed.
```

A grant's status is `active`; `deprecated`, which resolution follows and `qvr lock` reports; or
`transferred`, which marks a name granted before an established succession joined the package or
workspace to another publication.

### Moving a package

A package moves to another account or to another workspace by a *succession*:
the new publisher's `dev.quivers.package.succession` record claims that its
publication succeeds the old one, carrying the old publication's releases. The
two publications have one member name, and differ in their account, their
workspace, or both. The old publisher, when it is another account, endorses it (`dev.quivers.provenance.endorsement`), or a
trusted index attests for an account that is lost. Publications that
established successions join are one package, a
[lineage](../../semantics/provenance.md#lineages), whose versions are the
carried releases and every release of its newest publication, the *head*.
The trusted indexes are the atproto indexes in the root manifest's
`[indexes]`, and the Quivers registry when a dependency uses it.

A requirement on any publication of a lineage reaches its versions, whether
it refers to the publication directly, through a grant, or in a version record
published before the move, so two requirements through the old and the new
publication select one version. A version both publications publish is
*paired* when the succession records the new publisher's republished release
beside the carried one; the two must have the same content (module pins,
data pins, Quivers constraint, and dependencies by name, minimum, and
lineage). A fresh lock takes the head's release of a paired version, and a
lock that already pins the other release keeps it. Two refusals follow from
the lineage:

```text
worlds 0.2.0 was published by at://did:plc:alice/dev.quivers.package.package/worlds
after it endorsed the succession to at://did:plc:bob/dev.quivers.package.package/worlds;
it is not a version of the package
package-succession-collision: at://did:plc:alice/dev.quivers.package.version/worlds:0.1.0
and at://did:plc:bob/dev.quivers.package.version/worlds:0.1.0 both publish 0.1.0 of the
lineage of at://did:plc:bob/dev.quivers.package.package/worlds, and no succession pairs them
```

A move within one account, as when a standalone package joins a workspace of its
publisher, has no other party and is established once published. A claim that
needs an endorsement and has none joins nothing: two requirements through the
two publications are then refused as two packages of one name, "and no
established succession joins them". `qvr lock` records each succession the
build crosses (when its requirements or the release it selects span two
publications of a lineage), with the evidence that established it, and
prints it under the package:

```text
locked worlds 0.1.0 (at://did:plc:bob/dev.quivers.package.package/worlds at 3f0c1d9e2a7b), 3 modules
  succeeds at://did:plc:alice/dev.quivers.package.package/worlds (endorsed by did:plc:alice)
```

```toml
[[succession]]
claim = "at://did:plc:bob/dev.quivers.package.succession/3mbx2c7xkqk2a"
record = "bafyrei..."
predecessor = "at://did:plc:alice/dev.quivers.package.package/worlds"
successor = "at://did:plc:bob/dev.quivers.package.package/worlds"

[[succession.evidence]]
kind = "endorsement"
uri = "at://did:plc:alice/dev.quivers.provenance.endorsement/3mbx2dq4a5c2b"
record = "bafyrei..."
```

A strict replay (`qvr fetch`, `qvr build --offline`) reads lineages from these
entries alone, and refuses a claim whose CID differs from its pin; `qvr fetch`
caches the claim records with the version records. A lockfile written before
a move keeps building, and `qvr update NAME` may cross the succession to the
head's newer versions; it then prints the `succeeds` lines of each succession
it newly crosses, as `qvr lock` does. When a succession that `qvr.lock` records is no longer
established (its endorsement was revoked, or a trusted index disputes it),
`qvr lock --check` warns `succession-revoked-since-lock` and the new lock does
not cross it. `qvr info @<publisher>/[<workspace>/]<name>` prints the lineage's head and
each succession of the lineage as `moved from` or `moved to`, with its
evidence. `qvr search` lists a lineage once, under its head, with its newest
available version and the publications it moved from:

```text
worlds 0.1.1  @did:plc:bob/worlds (active), moved from @did:plc:alice/worlds
```

A grant to any publication of the lineage reaches that row, and a
publication no established succession joins is never counted in another
lineage's row.

`qvr publish` compares a version with the newest earlier version of the
lineage of the publisher's publication, so a successor's first version is
checked against the predecessor's, and refuses a version number the lineage
already has. Republish a carried version as the successor's side of a pair
with `qvr publish --republish @<old publisher>/[<workspace>/]<name>@<version>`, which
refuses a release whose content differs. A version record refers to a dependency
reached through a lineage by its head publication.

### Splitting and merging packages { #splits-and-merges }

A package split into several, several merged into one, or any reorganization
that moves exported symbols between packages is a *derivation*: the
publisher of the new releases claims, in a `dev.quivers.package.derivation`
record, how their exports relate to the exports of the source releases, and
each other account whose releases it names as sources endorses it.
Histories never join, so a derivation changes no resolution; once
established, it lets the sources' dependents
[migrate across it](../../guides/migration.md#migrating-across-a-derivation).

Each pair of a source and a target symbol carries a label that the checks
compute from the two symbols, so an author cannot choose it:

| Label | The two symbols have | For instance |
| --- | --- | --- |
| `same` | equal kind, identity, body, and local name | a family moved unchanged to another module or package |
| `renamed` | equal kind, identity, and body, and another local name | a computation moved and renamed |
| `adapted` | equal kind, and another identity or body | an edited declaration, with the change level (`patch`, `minor`, `major`) that [`qvr bump`](#versions-from-interface-diffs) assigns to it |

A source export no target keeps is *dropped* with a reason, and may name
the target symbols that supersede it (a record replaced by a family, for
instance, since a change of kind is never a pair). A target symbol that comes
from code that was never published may name a file at a commit as its
source. A symbol may go to several targets and a target may come from several
sources, so one record describes a split, a merge, or a mixture.

Identity is checked, not asserted: every content-identical pair of a source
and a target symbol must appear in the claim as `same` or `renamed`. A claim
declares a source `complete` when every export of that source is related or
dropped, counting every established claim about it, so a large split can be
published as several claims. The checks and their codes are defined in
[package provenance](../../semantics/provenance.md#consistency).
`qvr provenance derive` drafts a claim with every content-identical pair
already in it, and `qvr provenance publish` checks the completed draft
against the rebuilt interfaces of every release before writing it (see
[provenance commands](#provenance-commands)). [Moving, splitting, and merging
packages](../../guides/moving-and-splitting-packages.md) walks through each
case.

### Workspace provenance { #workspace-provenance }

A `dev.quivers.workspace.derivation` claim relates a workspace release to
the releases it came from:

| Kind | Sources | Every member of the target is |
| --- | --- | --- |
| `factored` | workspace releases | derived from a source member by a witnessed derivation (at least one), carried over through a lineage, or declared new |
| `gathered` | package releases | a release of a source's lineage, no earlier than the source; no witness is needed, since the packages' histories continue |
| `merged` | two or more workspace releases | derived, carried over, or declared new |

The claim names as witnesses the established successions and derivations it
rests on, and records the member map they induce. It is consistent only when
every source workspace shares a member edge with the target, so a workspace
relation exists only where its members' relations connect the two
memberships ([the workspace relation as an image](../../semantics/provenance.md#the-workspace-relation-as-an-image)).
Packages gathered into a workspace keep their versions and lineages. A
standalone package becomes a member of the workspace by a
[succession](#moving-a-package).

### Provenance commands

To include provenance in a package repository release, use [CI provenance
declarations](#declare-provenance). `qvr ci provenance-draft` drafts a
symbol map before its target releases exist. The commands below work
with published release records.

`qvr provenance` writes and reads the claims of
[provenance](../../semantics/provenance.md): successions, derivations,
workspace derivations, and the endorsements, revocations, and attestations
that establish or withdraw them. A release is written
`@<handle-or-did>/[<workspace>/]<name>@<version>` or as its version record's
AT-URI, and a workspace release `@<handle-or-did>/<workspace>@<version>`. Writes use the
session of `qvr login` or the `QVR_ATPROTO_*` variables. Each write creates
one record under a fresh TID key, and no command edits or deletes a record:
a correction is a new claim plus a revocation of the old one. Every command
takes `--json`; every command that writes takes `--dry-run`, which runs every
check and writes nothing; `--trust at://INDEX` (repeatable) lists the indexes
whose attestations count, the Quivers index by default; and `--cache DIR`
sets the git cache releases are built through.

| Command | What it does |
| --- | --- |
| `move NAME --from @PREDECESSOR [--republish VERSION]... [--note TEXT]` | Run as the successor. `NAME` is the package's qualified or bare name, or a workspace's name. Claims that the predecessor's publication of `NAME` (or `@PREDECESSOR/[WORKSPACE/]NAME`, when the workspace differs) continues as the signed-in account's, carrying every release; each `--republish` version is compared pin by pin with the successor's release of that version. Prints the command the predecessor runs. |
| `derive [--from REL]... [--from-file GIT@COMMIT:PATH]... --to REL... [--draft FILE]` | Builds every release at its recorded commit, infers every `same` and `renamed` pair, records the export digests, and prints each source's coverage with its unaccounted symbols. Each `--from-file` gives a file at a commit and is recorded under `fileSources` with its git blob id; with a single file source, every target export no pair uses is drafted under `fromFiles` as derived from it. A claim needs at least one `--from` or `--from-file`. `--draft` writes the claim as a JSON record, with an `unaccounted` section listing by path each source symbol no pair uses and each target symbol no pair uses. |
| `publish FILE` | Completes the draft's symbols from the built releases, checks it at source level (D1 to D8, against the established claims about the same sources), and publishes it. |
| `workspace --kind factored\|gathered\|merged --from REL... --to WSREL [--witness URI]... [--new REL]... [--note TEXT]` | Computes the member relation from the witnesses and the lineages, checks W1 to W5, and publishes the claim with its `members`. The sources are workspace releases, or package releases for `gathered`. |
| `endorse URI [--note TEXT] [--source]` | Run as a party (an account whose releases the claim uses as sources). Prints the claim's state, checks it at record level, or at source level with `--source`, and endorses it, pinning its CID. |
| `revoke URI --reason TEXT` | Withdraws a claim, endorsement, or attestation of the signed-in account. |
| `attest URI --verdict attests\|disputes [--for DID]... [--reason R] [--check-content] [--index at://INDEX]` | Run as an index account. Records an attestation standing for each `--for` party, or a dispute. `--check-content` checks the claim at source level first and records `content` among its checks, and `continuity` when every lineage edge across repositories that it checked continues its history. |
| `verify URI\|REL [--source]` | Prints a claim's state with its evidence and each failed check, or the state of every claim that refers to a release. `--source` builds the releases, reads the blob of each file source at its commit, compares within-version pairs, and reports continuity; without it, a claim with file sources prints a warning that they were not checked. |
| `show REL\|@PUBLISHER/[WORKSPACE/]NAME [--components] [--format text\|json\|prov-json]` | Prints a package's lineage (publications, carried and paired versions, orphans, and the successions joining them) and its derivations in both directions with coverage. `--components` adds the component table, composite relations included; `prov-json` prints a [PROV-JSON](https://www.w3.org/submissions/prov-json/) document. |

A move, run by the successor and endorsed by the predecessor:

```text
$ qvr provenance move worlds --from @alice.example --republish 0.1.0
checked worlds 0.1.0: 3 module pins, 0 data pins, dependencies, Quivers (any) equal
claimed at://did:plc:bob/dev.quivers.package.succession/3mbx2c7xkqk2a
  carried: worlds 0.1.0 (republished by bob.example)
the predecessor endorses it with:
  qvr provenance endorse at://did:plc:bob/dev.quivers.package.succession/3mbx2c7xkqk2a
$ qvr provenance show @bob.example/worlds
worlds (lineage of 2 publications)
  at://did:plc:alice/dev.quivers.package.package/worlds
    0.1.0  carried, republished by bob.example
  at://did:plc:bob/dev.quivers.package.package/worlds  (head)
    0.1.0  same content as the predecessor's 0.1.0
  succession established: claim 3mbx2c7xkqk2a, endorsed by alice.example
derived into: (none)
derived from: (none)
```

A derivation is drafted, completed by hand, and published:

```text
$ qvr provenance derive --from @alice.example/models@0.1.0 --to @bob.example/core@0.1.0 --draft split.json
models 0.1.0: 3 exports, 1 related (1 same or renamed), 2 unaccounted
  unaccounted: models.core.gone, models.core.tweak
wrote split.json; pair or drop each symbol it lists under unaccounted (by release and path), then run qvr provenance publish split.json
$ qvr provenance publish split.json
claimed at://did:plc:bob/dev.quivers.package.derivation/3mby4kq2ftc2c
alice.example endorses it with:
  qvr provenance endorse at://did:plc:bob/dev.quivers.package.derivation/3mby4kq2ftc2c
```

In the draft, a symbol in a pair, a drop, a drop's `supersededBy`, or a
`fromFiles` entry may be written as its release's index in `sources` or
`targets` and its path alone. `publish` reads the kind, identity, and body
from the built release, so the record keeps its full shape. A path that
several exports of one release share (a type and a constructor, for
instance) also takes its `kind`, and a symbol written in full is kept as
written for the checks to compare. The edited draft above reads:

```json
{
  "pairs": [
    {"source": {"release": 0, "path": "models.core.keep", "kind": "computation", "identity": "...", "body": "..."},
     "target": {"release": 0, "path": "core.main.keep", "kind": "computation", "identity": "...", "body": "..."},
     "relation": "same"},
    {"source": {"release": 0, "path": "models.core.tweak"},
     "target": {"release": 0, "path": "core.main.tweak"},
     "relation": "adapted", "change": "patch"}
  ],
  "dropped": [
    {"symbol": {"release": 0, "path": "models.core.gone"}, "reason": "Each package fixes its scale."}
  ],
  "complete": [0],
  "unaccounted": {"sources": [], "targets": []}
}
```

The `unaccounted` section records what is left to decide. `publish` refuses
the draft while the section lists a path, and removes the section from the
record. A target symbol with no source leaves the list once the author
judges it new; nothing in the record states that.

`verify` exits with 0 for an established claim, 1 for an inconsistent one,
and 3 for a claim that is claimed, disputed, or revoked, so a CI job can tell
"not yet endorsed" from "wrong". A refusal exits with 1 and prints
`qvr provenance: <code>: <message>`, then each failed check on its own line:

| Code | Refused because |
| --- | --- |
| `succession-name-mismatch` | the two publications are not of one collection and member name |
| `succession-same-publication` | the two publications have the same account, workspace, and name |
| `succession-not-identical` | a `--republish` release differs from the carried one; each differing pin is listed |
| `succession-exists` | an established, unrevoked succession already leaves the predecessor or enters the successor |
| `succession-collision` | the successor publishes a carried version without `--republish` |
| `provenance-unknown-symbol` | a recorded symbol is not an export of its release, as recorded (D3) |
| `provenance-label-false`, `provenance-change-false`, `provenance-kind-change` | a recorded label or change level is not the computed one, or a pair relates two kinds (D4) |
| `provenance-hidden-identity` | a content-identical source and target pair is unrelated (D5) |
| `provenance-drop-conflict` | a symbol is both dropped and related, in the claim or across established claims (D6) |
| `provenance-incomplete` | a source declared complete has unaccounted exports (D7) |
| `provenance-stale-ref` | a pinned record or file is not the one the claim pins (D1) |
| `provenance-not-author` | a target is not the author's (D2), or `revoke` names another account's record |
| `provenance-exports-mismatch` | a recorded export count or digest is not the release's (D8) |
| `provenance-endorse-inconsistent` | `endorse` was asked to endorse a claim that fails its checks |
| `provenance-not-a-party` | `endorse` was run by an account whose releases the claim does not use |
| `provenance-reference` | a release, record, or account named on the command line cannot be read |
| `provenance-draft-unaccounted` | the draft's `unaccounted` section still lists a path |
| `provenance-draft-unknown-path` | a draft symbol's release does not export its path, or of its kind |
| `provenance-draft-ambiguous-path` | several exports of one release share a draft symbol's path; add its `kind` |
| `provenance-no-sources` | `derive` was given neither `--from` nor `--from-file` |
| `provenance-file-unresolved` | a `--from-file` repository, commit, or path does not resolve |
| `provenance-file-unreachable` | `publish` or `verify --source` cannot fetch a file source's repository or commit |

A workspace claim refused by W1 to W5 reports `workspace-witness-unestablished`,
`workspace-witness-irrelevant`, `workspace-not-an-image`, `workspace-kind`, or
`workspace-members-mismatch`. Continuity is reported as `history continues`,
`history does not continue`, or `continuity unverifiable` beside the claim's
state, and never changes it.

### Publish and grant a name

Run `qvr login alice.example` and enter an atproto app password at the
prompt. This stores the renewable session in a permission-restricted
Lairs session file. `qvr whoami` prints the current handle, DID, PDS, and
whether the account came from a saved session or the environment.
`qvr logout` removes the saved session shared with Lairs. Credentials
provided in the environment apply until removed from that environment.

`qvr publish` publishes the current git commit from
`origin` to the signed-in account's atproto repository. Push the source
commit before publishing so dependents can fetch it. From a workspace member
`qvr publish` records that member's path within the git repository.
`qvr publish --dry-run` verifies that the remote advertises a ref containing
the commit, checks the release, and prints its destination, exact commit,
dependencies, and documentation link before any index entry would be written.

```bash
qvr publish
qvr search worlds
qvr docs @alice.example/worlds@1.2.0
```

A member of a workspace is published as `<workspace>/<member>`, with the
workspace's name from `qvr-workspace.toml`. Its first publication also writes
the workspace's record when the repository has none.

A publication to a publisher's repository creates the version record and,
for its first version, the package record. It checks the same interface and
content pins as publication to a git index. The package's active dependencies
must be atproto packages, through an index or by publisher reference. Each is
recorded by its package's AT-URI.

Registry operators run one of the following as the index account:

```bash
qvr grant at://index.example --workspace @alice.example/parser_tools
qvr grant at://index.example @alice.example/worlds
```

The first grants a workspace its name, which makes every package its releases
list official as `parser_tools/<member>`. The second grants a standalone
package its name. Omit `at://index.example` to grant the name in the Quivers
registry, and give `--status STATUS` to set the grant's status. The workspace
must have a release, and the package a version. A member of a workspace is
refused, since it takes no grant of its own. A name that the index grants to a
workspace is refused for a package, and the reverse. Without a grant, use the
publisher-qualified name to find or depend on the package.

Publication options include an explicit destination, `--git URL`,
`--rev REV`, `--subdir DIR`, and `--docs URL`. The environment variables
`QVR_ATPROTO_IDENTIFIER` and `QVR_ATPROTO_APP_PASSWORD` let CI sign in
with a secret from its runner. The session from `lairs login` also works.

### Describe a package in the index

The package index describes a release by its own `qvr.toml` first. A
release whose manifest sets `package.description` shows that line, on its
page and, for the newest available release, in the package list. Otherwise
the index uses the description in the publisher's metadata record, and
without one the list takes the first paragraph of the release's README. The
README still provides the documentation for the selected version.

Expand **Examples** below the public modules to see the release's examples
in reading order. The index lists public modules by import path and
links to each numbered example by title. To give either a short description,
set `description` in the [front matter](literate-modules.md#titles-and-descriptions)
of its `.qvr.md` file. The index never takes a description from the body
of a module or example.

The index follows the order in `package.examples` if the release's manifest
lists the examples. Otherwise it follows the `examples` list in the metadata
record, skipping any example that has no file in the release. When neither
lists them, the index asks the source host for the release's `examples`
directory and lists its pages by name. If the host refuses the listing
(GitHub allows 60 unauthenticated listings an hour from one address), the
index leaves the group out. Examples are private modules. Each keeps its
address `?module=examples/<name>.qvr.md` and stays out of the list of
importable modules.

After publishing a version, sign in as the publisher and choose
**Edit description, tags, and examples** on the package page, or use the
CLI. The editor works on the release selected on the page. A field that
release's `qvr.toml` sets appears read-only with a note that it comes from
the manifest, and saving leaves the record's value unchanged. Otherwise
the editor offers the release's example files to add, and orders them with
**Move up** and **Move down**, which keep the keyboard on the moved row.
When the source host cannot list the files, type a name instead; the editor
checks that the release has the file. Saving keeps every field of the
record that the editor does not change.

```bash
qvr metadata worlds --description "Operations on finite possible worlds."
qvr metadata worlds --example questions --example answers
```

`qvr metadata` checks against the newest available release, the one the
index shows first. It refuses `--description` when that release's manifest
sets `package.description`, refuses `--example` when the manifest lists
`package.examples`, and refuses an example the release has no file for.
`--clear-examples` removes the list from the record, so the index lists the
examples by name again.

A tag can have a label alone or refer to a concept in another knowledge
base. Use a concept's HTTPS URI or a DID-based AT URI for a concept stored
in an atproto repository. The index includes tag labels and URIs when
matching a package search. Select a tag to browse the packages that share
it. The tag page also links to the concept when the publisher provides an
HTTPS URI. In the editor, use **Find on Wikidata** to choose an item by
label, or enter its QID directly. The CLI replaces the
current set when you pass tags.

```bash
qvr metadata worlds --tag semantics \
    --grounded-tag Logic https://www.wikidata.org/entity/Q8078
```

Use an empty description or the option `--clear-tags` to clear the
corresponding field. The catalog record is in the publisher's
repository beside the package record. Editing it leaves the package
identity, version records, and lockfile pins intact.

The package record gives the repository the package was first published
from, and each version record gives its own. When the package's sources
move to another repository, record the current one in the metadata record:

```bash
qvr metadata worlds --source https://example.org/lab/worlds.git
```

The package record itself stays unedited, since every version record pins
it by CID. An empty `--source` clears the field.

### Link to another workspace member

Use a relative Markdown link to refer to a page in the same workspace.
For instance, `packages/timecourse/README.md` can link to the README of
`parser_observers`, a section of one of its public modules, and the
workspace itself.

```markdown
[Parser observers](../parser_observers/README.md)
[Reports](../parser_observers/parser_observers/runs.qvr.md#reports)
[Workspace](../../README.md)
```

The package index resolves each path from the file containing the link.
Thus a link from `packages/timecourse/timecourse/examples/words.qvr.md`
to the same README starts with `../../../parser_observers/`. A member can
also link to a sibling's example in
`<source>/<name>/examples/<example>.qvr.md`. The link to the workspace
README opens the workspace overview. Absolute URLs keep their original destinations.

When you open a package from a workspace release, the index follows the
versions that release pins, even if a member was published at an earlier
commit. For a direct visit, the index first looks for a workspace release
that published the selected package from the same repository, commit, and
directory. If none matches, it looks for a release that pins the package
version. If the choice is ambiguous, open the package from the workspace
release you want.

Use a version of `qvr ci` that accepts workspace links. Earlier versions
require all relative links in a member's documentation to stay inside
that member.

### Publish a workspace release

Publish the member packages before publishing their workspace. Use the member
paths in `qvr-workspace.toml` as the package subdirectories when you run
`qvr publish`. Each member retains the version in its own `qvr.toml`. The
workspace's name is the one `qvr-workspace.toml` gives in `[workspace] name`.

Run `qvr publish-workspace` from the workspace root, or specify the repository
and the revision that contains it. The positional version belongs to the
workspace release. The index groups its members and links to their exact
versions. It can find this record in the publisher's repository before the
index grants the workspace its name.

```bash
qvr publish-workspace 0.1.0 \
    --git https://github.com/example/parser-tools --rev v0.1.0 \
    --publisher at://alice.example --exact-members --dry-run --json
```

The dry run reads the public member records and verifies their source
directories against the workspace revision. When an earlier commit contains
the same member directory, its published version can be reused. A member
version published from another repository or directory is reused when its
content is what the member directory at the workspace revision would
publish: the same module pins, data pins, Quivers constraint, and
dependencies by name, minimum, and lineage; otherwise the refusal lists each
difference. [`qvr ci`](#check-and-release-a-repository-from-ci) reuses such a record by the same rule.
`--exact-members` requires the member records to use the workspace commit
itself. An explicit publisher allows a dry run without signing in.

A workspace version states its member changes from the newest earlier
release of the workspace. A member removed, or moved to another
compatibility line or to an earlier version, is a major change; a member
added, or moved by a minor version, is a minor change; a member moved by a
patch is a patch. The required version is the earlier release's version
raised by the largest change, by the leftmost-nonzero rule of
[versions](#versions-and-compatibility), and a version that understates it is
refused, with each member change listed:

```text
workspace parser_tools 0.1.1 understates the change from 0.1.0: it is a major change, so the version must be at least 0.2.0:
  major: parser_tools/state_measures removed (was 0.3.0)
```

Omit `--dry-run` to publish with the session from `qvr login`, or set
`QVR_ATPROTO_IDENTIFIER` and `QVR_ATPROTO_APP_PASSWORD` in CI. An identical
retry uses the existing version record. A different set of pins at the same
workspace version is refused. Use `--display-name` and `--description` to
edit the catalog entry and `--docs` to link separate release documentation.

Use `--check --json` with the same source and an explicit publisher to read
back the workspace release and verify its exact member records. The result
prints the workspace URI, release URI and CID, source commit, and member pins.

### Check and release a repository from CI

`qvr ci MODE` runs the checks and the release of a package repository from its
configuration, `.github/qvr-ci.toml`, alongside the repository's workflow and any provenance declarations. A repository holds one package at its root, or a workspace
(`qvr-workspace.toml`) whose members are directories directly under
`packages/`, each named after its package. Every mode finds the configuration
at or above the working directory, or takes `--root DIR`.

```toml
[release]
repository = "quivers-dev/grammars"     # a GitHub slug, or a git URL
branch = "main"                         # every release commit is on it
publisher = "did:plc:f5ikyd5ukm7tugfwrqb5mbpq"
index = "did:plc:f5ikyd5ukm7tugfwrqb5mbpq"  # grants names and can attest
version = "0.1.0"                       # the workspace release
exact_members = false
display_name = "Grammars"
description = "QVR packages for grammar formalisms."

[bootstrap.worlds]                      # a dependency checked from a reviewed commit
repository = "example/worlds"
commit = "<40 hexadecimal digits>"
path = "packages/worlds"                # where its qvr.toml is; "." by default

[bootstrap.timeseries]                  # a workspace checked from a reviewed commit
repository = "quivers-dev/timeseries"
commit = "<40 hexadecimal digits>"
workspace = true                        # every member; no path

[source]
packages = [".", "examples/proof_ports"]  # further packages checked, never published
environment = { HF_HUB_OFFLINE = "1" }  # set for every command a check runs

[checks]
workflow = "check.yml"
systems = ["ubuntu-latest"]              # the default; add "macos-15" to check on macOS

[provenance]
claims = [".github/provenance/gather-grammars.json"]
```

The workspace's name is the one in `[workspace] name` of `qvr-workspace.toml`.
With an empty `index`, a release requests no grant. A single package takes its
release version from its manifest and has no `version` key. `[layout]` may move the members' directory
(`directory`, `packages` by default) and the unpublished literate modules
(`private`, the `examples` directory under `<source>/<package>` by default).
`[checks]` may rename the jobs a release requires (`layout_job`, `layout_step`,
`source_job` with `{member}` and `{system}` fields, `source_step`).
`systems` lists the runners each source check runs on, `ubuntu-latest` alone
by default. Listing `macos-15` as well makes every release wait on a passing
source check on macOS runners, and the workflow's matrix must then name both.

A bootstrap pin provides either one package or a whole workspace. A package
pin's package is the directory `path` of the pinned checkout, and its manifest
must name the pin. A workspace pin (`workspace = true`, which takes no `path`)
provides every member of a workspace repository that `qvr ci` itself checks:
the checkout's root holds `qvr-workspace.toml`, and its `.github/qvr-ci.toml`
releases the workspace the pin names. A `[workspaces]` entry of a staged
manifest, or one its `qvr-workspace.toml` adds to a member, must name a pinned
workspace by the publisher that releases it (its DID, or its `handle`), and the
pinned `[release].version` must satisfy the entry's minimum. Each member then
becomes a dependency.

A pinned package is fetched source, so a source check reads it as a build reads
any [fetched package](#language-surface): its modules are migrated from the
surface its `language` or `quivers` constraint states to the running one, and
the lock records both. The staged manifest names it as a git dependency on a
commit of the staged checkout, whose tree is the package's directory at the
pinned commit with its dependencies relinked to other pins. The packages of the
repository itself are source under development and are read as written. A pinned
package that depends on a package of the repository, and pinned packages that
depend on each other in a cycle, are refused. A pin key outside `repository`, `commit`, `path`,
and `workspace` is refused, as is a `workspace` value that is not a boolean.

One member's source check can be divided among jobs. The first prepares it, and
each of the others tests a share of the member from what the first wrote:

```console
$ qvr ci source --member NAME --prepare DIR | tail -n 1
["1/3", "2/3", "3/3"]
$ qvr ci source --member NAME --prepared DIR --share 2/3
```

`--prepare` stages, locks, fetches, and builds the member into `DIR`, a
directory outside the repository that is absent or empty, and runs no test. It
prints, as its last line, the shares to divide the tests into, about twelve
declared tests to a share, and writes them as the `shares` output under GitHub Actions, for a job
matrix. The parts of the tests are the module files the member owns, whether or
not they declare a test, and its `checks` directory as one part. Each part is in
exactly one share. The parts with the most declared tests are placed first, each
in the share with the fewest so far, so the division is the same in every job,
and none of the printed shares is empty.

`--prepared` resolves and fetches nothing. It refuses a directory prepared for
another commit, member, or Quivers version, or whose preparation did not finish.
Both options refuse a repository whose tracked files have uncommitted changes.
`DIR` holds the lock, the fetched sources, and the migrated copies of the
dependencies, and it can be moved to another machine. Archive it with `tar`
first, since an artifact upload may leave out the hidden files it needs. The
checked modules the build stored are [signed with a key of the
account](execution-and-tooling.md), so a run under another account ignores them
and checks those modules again. `--share` without `--prepared` prepares in a
temporary directory and runs one share.

A release requires one job of the name `source_job` gives for each member, so a
divided check ends in a job of that name that fails unless every share passed.
A job of a called workflow has the name `<calling job> / <called job>`, which
`source_job` may state, as in `"Check {member} ({system}) / Result"`.

A workspace whose root directory is also a package lists `.` in
`[source].packages`. The root package is then a further package like any
other: it has its own source check, which the release requires, and it is never
published. A source check locks, fetches, and builds with `--package .`, so the
root package is locked as itself rather than as the workspace's members, and it
tests only the module files the package owns, those whose nearest `qvr.toml` is
its own. Since a package directory may hold other packages (the root holds every
member), each package whose module files lie below a checked package must be a
source check too; otherwise `layout` refuses the repository and reports the
package to add. A package that holds no module files, such as a data package,
needs no source check.

| Mode | What it checks or does |
| --- | --- |
| `layout` | Each further package: a manifest that a build accepts, a name no other source check has, and no module file below it that belongs to a package no source check runs. Each member: under the members' directory, named like its directory, a stable version, public modules equal to its literate files outside the private directory, no plain `.qvr` sources, relative links in its README, changelog, and literate files that resolve inside it or to a [workspace page](#link-to-another-workspace-member), and a manifest that a build accepts. A member that lists `package.examples` needs a file for each listed example and may leave no `<name>.qvr.md` of its `examples` directory unlisted, so that a page is never dropped from the index by accident; such a member also needs `private` to be `examples`. Each sibling dependency gives the workspace publisher (`{ version = "...", package = "@<publisher>/<workspace>/<name>" }`) with a minimum the sibling satisfies, and the dependencies have no cycle. The workspace version states the member changes since the newest earlier workspace release, by the rule of `qvr publish-workspace`. Checks declaration files, their release versions, target members, and witness names. Prints the source checks in dependency order as JSON, and writes them as the `members` output under GitHub Actions. |
| `source [--member NAME]` | Copies the repository (without `.git`, `.qvr`, `qvr.lock`, virtual environments, and caches), fetches each bootstrap pin once per repository and commit, checks that the manifest at each package pin's `path` declares the pinned package and that each workspace pin's configuration releases the pinned workspace, and rewrites every dependency of every member, further package, and pinned package: a sibling becomes a path dependency and a pinned package a git dependency on its staged commit, and either's version must satisfy the declared minimum. Each `[workspaces]` entry becomes a git dependency on every member of its pinned workspace and is removed, with those of the staged `qvr-workspace.toml` files, so no build resolves a workspace from the network. Checks the form of the declarations before staging. A dependency with neither a sibling nor a pin, a workspace dependency with no workspace pin or on another publisher, a package that two pins (or a pin and the repository) provide, a pinned package that depends on a package of the repository or on itself through other pins, and a pin nothing reaches are refused. Then, in the package's directory: `qvr lock --package .`, `qvr fetch --package .`, `qvr build --offline --package .`, `qvr test --no-cache` over the module files the package owns, and `python -m pytest -q checks` when `checks/` exists; the build and tests run with git transports disabled. Every command sees `QVR_CI_PACKAGES`, a JSON object from each staged package's name to its directory, through which a check finds a sibling or a pinned package (a sibling's directory has its source as written, and a pinned package's is the one the build reads it from, [at the running language surface](#language-surface), without the modules a dependent cannot import; a member of a pinned workspace that nothing in the repository depends on is left out), and `QVR_CI_SOURCE_ROOT`, the checkout whose manifests were staged. With `--prepare`, `--prepared`, and `--share`, the check of one member is divided among jobs. |
| `require-main-ci` | The repository is public, and one successful push run of the workflow at the release commit on the release branch has every required job with its named step successful: the layout job, and one source job per source check and system, computed from the manifests at the release commit. |
| `plan --plan FILE` | From a published, stable GitHub release tagged exactly `v<version>` (a member tag such as `grammar/v0.3.1`, or a tag of another version, is refused) whose commit is the checkout, the tag, and on the release branch: requires the main CI, reuses each member record already written at this source (at the release commit, or unless `exact_members` at a commit with the same member tree) and, unless `exact_members`, a record from another repository or directory whose content is what the member directory would publish, computes the version record of each member whose siblings are published, builds declared sources and local targets, checks package and workspace claims, includes the resolved bodies and evidence policies in the plan, and writes the plan with its SHA-256 as the `sha256` output. |
| `publish --plan FILE` | With the publisher's credentials and the approved plan's digest in `QVR_PUBLICATION_PLAN_SHA256`: refuses a plan of another release, other members, or published versions that changed since planning; writes each member in dependency order (reusing records an interrupted run wrote, computing each unplanned record against the public records just before writing it), reads each back, installs every member in a fresh consumer, publishes the workspace release, resolves and publishes the approved claims and their declared index attestations, then requests the workspace's grant from the index, or the package's for a single package, when `index` names one that has not granted it, and withdraws a request that has been granted. |
| `verify` | Every member record exists at this source; a fresh consumer without credentials locks exactly those records, fetches, and builds offline; the workspace release is public, and each declared claim passes its content and evidence checks. Reports pending endorsements with the endorser and command. |

```mermaid
flowchart LR
    layout["layout"] --> source["source (one job per member and system)"]
    source --> tag["release tag vX.Y.Z"]
    tag --> plan["plan: check release records and provenance"]
    plan --> approve["approval of the plan's digest"]
    approve --> publish["publish: members, consumer, workspace, claims, grants"]
    publish --> verify["verify: fresh consumer and public provenance"]
```

A rerun of a failed `publish` can use the same approved plan. It reuses
member and workspace releases at the approved source, looks for each
approved claim in the publisher's public records, and reuses a checked
attestation that pins the same claim. CI checks and attests to package
claims in declaration-name order, so a later claim's completeness check
can count an earlier claim once it is established. It then writes the
workspace claim and its evidence. GitHub Actions workflows should
serialize publishing runs for the same repository. Plan, verify, and
drafting use public records. Give publisher credentials only to the
publish job. When the declaration requests index attestation, this
account must also be the DID named in `[release].index`.

[`CiError`][quivers.packages.ci.CiError] reports the file, member, claim, or
record at fault. [`quivers.packages.ci`][quivers.packages.ci] holds each
mode as a function.

#### Declare provenance

List JSON files under `[provenance].claims`. Each file holds one claim,
so a symbol map can be reviewed separately from the CI settings. Its
`release` is the repository's workspace release version or, for a
single-package repository, the package's manifest version. Files for
earlier versions may stay in the repository. CI selects the files for
the release it is checking. Omit the section for an ordinary release.
A repository move under one publisher is recorded in the package's
source metadata.

A move between publishers, or between workspaces of one publisher, uses a
succession declaration. Give
`"kind": "package_move"` and list the predecessor releases to carry in
`sources`. The single `targets` entry gives the member and version
being released. List each overlapping version in `republish`. CI checks
its content against the existing or planned successor version record.
For a workspace ownership move use `"kind": "workspace_move"`. Its
sources are predecessor workspace releases, and its target is the
configured workspace at the new version. CI rejects an overlap with
the predecessor's workspace versions.

```json
{
  "name": "move_timecourse",
  "release": "0.2.0",
  "kind": "package_move",
  "sources": ["@did:plc:34mbm5v3umztwvvgnttvcz6e/parser_linking/timecourse@0.1.0"],
  "targets": ["timeseries/timecourse@0.2.0"],
  "evidence": "endorsement",
  "endorsements": ["did:plc:34mbm5v3umztwvvgnttvcz6e"]
}
```

A workspace declaration gives its kind and source releases. Its target
is the workspace that `qvr-workspace.toml` names. For instance, to gather three
packages under the same publisher, use the following file.

```json
{
  "name": "gather_grammars",
  "release": "0.1.0",
  "kind": "gathered",
  "sources": [
    "@did:plc:f5ikyd5ukm7tugfwrqb5mbpq/grammar@0.3.0",
    "@did:plc:f5ikyd5ukm7tugfwrqb5mbpq/categorial@0.3.0",
    "@did:plc:f5ikyd5ukm7tugfwrqb5mbpq/ccg@0.3.0"
  ]
}
```

For `factored` or `merged`, identify source workspace releases in
`sources`. In `witnesses`, give local names of package claims in this
release or AT-URIs of established package derivations or successions.
List targets with no source in `new` as `workspace/member@version`. A release can
publish a package derivation and then use it as an established workspace
witness if one account owns its sources or CI writes its index
attestation. A package succession declared in the same release can
also serve as a witness when CI writes its index attestation.

For a package claim use `"kind": "package"`. Give published packages in
`sources` as `@DID/workspace/member@version`, or `@DID/name@version` for a
standalone package, and the packages of the release in `targets` the same way
without the DID. Each pair in `pairs` has `source` and `target` objects
with a zero-based `release` index and a symbol `path`. Give the `kind`
when multiple exports share a path. Every pair states a `relation`
(`same`, `renamed`, or `adapted`). An adapted pair states its `change`
(`patch`, `minor`, or `major`). An entry in `dropped` gives a source
`symbol` and `reason`, plus any target symbols in `supersededBy`. List
complete source indexes in `complete`. A `fileSources` entry is
`GIT@COMMIT:PATH` with a full commit ID, and a `fromFiles` entry gives a
zero-based `file` index and a `target` symbol. Both kinds of claim may
include a `note`.

Draft a map from published sources and targets in the working tree.

```bash
qvr ci provenance-draft --claim split_models \
  --from '@did:plc:34mbm5v3umztwvvgnttvcz6e/parser_linking/response_models@0.1.0' \
  --to observation --to chronometry > .github/provenance/split-models.json
```

Repeat `--from` and `--to` for additional releases. The draft lists
every content-identical pair and the remaining symbols under
`unaccounted`. Pair or drop the source symbols that the claim covers and
review target symbols that have no source. Remove the reviewed entries
from `unaccounted`, then list the file in `[provenance].claims` and commit
it with the release. CI refuses a draft while its `unaccounted` section
still lists a path.

Check declarations before the release exists.

```bash
qvr ci provenance-check .github/provenance/split-models.json
```

`qvr ci provenance-check FILE...` checks each declaration as `qvr ci plan`
does, against the published sources and the members in the working tree.
It needs no tag and no credentials, and writes no record. A file need not
be listed in `[provenance].claims`, and must declare the release that
`qvr-ci.toml` configures. A pair may omit its `relation`, and an adapted
pair its `change`: the command computes both and prints the completed
declaration, one JSON object for each file. It refuses a stated value that
differs from the computed one, a path that a release does not export, and a
pair of different kinds. If a check fails, it prints the problems and exits
with status 1. For a workspace declaration, also give the files of the
package claims that its `witnesses` name. A move that republishes this
release's own version is refused, since that comparison needs the planned
package record.

For claims about sources from other accounts set `"evidence": "index"`
to record a content-checked attestation, or set `"evidence": "endorsement"`
and give the source publisher DIDs in `endorsements`. In the latter case
the release prints the `qvr provenance endorse` command for each party
whose endorsement is pending. If another claim in the same release needs
an established witness, use an index attestation or an already
established public witness.

### Request an official name

A publisher asks an index to grant a name to a workspace once the workspace
has a release, or to a standalone package once the package has a version:

```bash
qvr request-grant --workspace parser_tools
qvr request-grant worlds
```

For a different index, add `--index at://index.example`. The command writes a
public record to the signed-in publisher's repository,
`dev.quivers.workspace.grantRequest` for a workspace and
`dev.quivers.package.grantRequest` for a package. It identifies the index by DID
and what it asks for by AT-URI and CID. One request covers every release, and a
workspace's covers every member. Repeating the command reuses the record. The
index maintainer decides whether to grant the name.

### Notify index maintainers

Run `qvr notify-grants --dry-run` to list pending reviews. By default the
command queries the relay at `https://bsky.network` for repositories that
hold grant requests, then checks the records on each publisher's PDS.
Use `--relay URL` for another relay, or repeat `--publisher DID` to scan
specific repositories directly. An index sees requests addressed to its
DID for workspaces and standalone packages owned by the requesting publisher
with an available release and a current record CID. A name with any existing grant drops
out of the queue.

Schedule the command on a host with persistent storage, for instance
every ten minutes with cron. Run the following as the notification bot.
Replace `alerts.example` with the bot's account and configure its session
with `qvr login` or the atproto environment variables above.

```bash
qvr notify-grants --email grants@quivers.dev --mention quivers.dev --bot at://alerts.example
```

- For email, set `QVR_SMTP_HOST` and `QVR_SMTP_FROM`. Delivery uses SMTP
  over TLS on `QVR_SMTP_PORT` (465 by default). For authenticated SMTP,
  provide `QVR_SMTP_USERNAME` and `QVR_SMTP_PASSWORD` through the host's
  secret store. The email includes the publisher-qualified inspection
  and grant commands.
- For atproto, `--mention` sends a **public Bluesky post** with a mention
  facet targeting the maintainer's DID. Use a dedicated bot account
  distinct from the index and recipient. The recipient's notification
  settings control whether Bluesky shows the alert.
- Use either channel or both. Repeat each option for multiple maintainers.
  Use the same `--index` as the publisher. The default is the Quivers index.

Each run records receipts by index, publisher, name and recipient in
`~/.local/state/quivers/grants.sqlite3`. Set `--state FILE` to choose a
persistent location. A failed delivery returns a nonzero exit status.
The next run retries failed recipients and skips successful ones. A retry
uses the same post key or email Message-ID. A mail server that accepts
a message and drops the connection before acknowledging it may deliver
a duplicate. Dry runs leave the delivery history untouched.

Inspect a workspace with `qvr info --workspace @<did>/<name>`, or a package with
`qvr info @<did>/<name>`, and check the name
before running `qvr grant` as the index account. A grant can replace an
existing assignment.

### Browsing the package index

The [package index](../../packages/index.md) shows official packages first
by default, in one list ordered by workspace name. The members of a workspace
are adjacent, and a standalone package takes its place by its own name. Each
row names its publisher. An official package is listed under its name, qualified for a member of a
workspace as in `timeseries/observation`, and is marked Official, with the grant's status when
it is not active. A workspace's page shows `qvr add --workspace <name>`, and the install command of
each member of the selected release. The index also discovers other publishers’ packages as their records become
available. The dependent count uses the latest unyanked release of each
discovered package. Use the dependency graph to follow those declarations
or select a publisher to see their packages.

Publishers can sign in with an AT Protocol account and edit the name, bio,
and website on their profile. Signing in identifies the account. Editing
requires a separate grant to create or update the publisher’s
`dev.quivers.actor.profile` record. The profile is public and stored in the
publisher’s AT Protocol repository.

### Provenance in the package index { #provenance-in-the-package-index }

The package index reads every publisher's succession, derivation, and
workspace derivation claims, with the endorsements, revocations, and the
Quivers registry's attestations that bear on them, and applies the
[trust rule](../../semantics/provenance.md#trust) with the registry as its
trusted index. It checks each claim against the records alone, so a claim
whose releases an index rebuilt (an attestation that checks `content`) is
marked "verified by quivers.dev".

A lineage is one catalog row under its current publication. On a package
page, open **Dependencies and source** to see its publication history. Each
move lists the earlier and later publications, the versions carried, and the
claim's status. Open **Evidence** to see who claimed, endorsed, attested to,
or verified the move. A claimed move joins the publications only once the
trust rule establishes it.

The version menu lists every version of the lineage. Selecting a version
shows that release's source commit, documentation, and modules. **Source
and registry** identifies the original publisher and any republications of
the selected version, with each record's publication timestamp in UTC. **Developed in** gives the repository the publisher
names for new versions. On an earlier publication's page, the history links
to the current publication and lists any versions published after the
move, separate from the lineage. The install command uses the publisher's
verified handle for a community package when available, and its DID otherwise.

The **Provenance** tab of a package version (`?view=provenance`) draws the
release with three directions of edges: **Derived from** (source releases of
a derivation), **Derived into** (target releases), and **Same package** (the
other publications of its lineage). An established claim is drawn solid, a
claimed one dashed, and disputed or revoked claims appear only when
**Show withdrawn** is checked. Selecting an edge opens its claim: the author,
the state, each endorsement and attestation with its record and date, the
coverage of each source (for instance "63 of 63 exports accounted for
(complete)"), the component table grouped by target module with a label for
each pair (`same`, `renamed`, `adapted · minor`), dropped symbols with their
reasons and what supersedes them, and for a succession the carried versions.
"Open as module graph" switches to the module graph, where **Show sources**
adds the source modules of each module and marks an "identical module" whose
`core` pins are equal. The catalog's dependency graph offers the same three
directions beside **Requires** and **Required by**, and draws a dependency
on an earlier publication of a lineage to the lineage's head.

On a workspace page, **Dependencies and source** records its repository and
commit, and publication timestamp. The publication history includes the workspace moves, splits,
gatherings, and merges that involve the workspace or connect to it through
established claims. Each event lists the releases on both sides and links
to their pages. Open **Member history** on a split or merge to see which
packages were carried or derived. **Workspace graph** shows the selected
release's relationships and can include its pinned members.

### Version documentation and yanks

Run `qvr info timeseries/observation` to see the publisher, the grant the package
is official through, available and yanked releases, source commit,
dependencies, and documentation. Use `qvr info timeseries/observation@0.1.0` to
inspect that exact release, and `qvr info --workspace timeseries` to see a
workspace's releases and the members of its newest one.

Use `qvr docs worlds@1.2.0` to get the documentation link for the version.
Omit the version for the latest available release. A publication hosted on
GitHub or Tangled with a Markdown README records a link to that file at the release
commit. To host a separate manual or API reference, render each public module
with `qvr doc`, deploy the result under a version-specific HTTPS URL, and
pass that URL with `qvr publish --docs URL`.

Publishers run `qvr yank worlds@1.2.0` to withdraw a release from fresh
selection or add `--undo` to restore it. Search and automatic version lookup
skip yanked releases. Builds keep using the records and commits pinned in
their lockfiles. The separate yank record lets an exact `qvr docs` lookup keep
finding the release documentation.

The record schemas are [atproto lexicons](https://atproto.com/specs/lexicon)
defined in the repository's `lexicons/` directory, one file per NSID at the
path its segments name (`dev.quivers.package.version` is
`lexicons/dev/quivers/package/version.json`). The wheel does not ship them.
The repository tool `tools/lexicons/publish.py` writes each file as a
`com.atproto.lexicon.schema` record, keyed by its NSID, into the publishing
account's repository and prints the `_lexicon` TXT record each authority needs
for resolution by NSID; `tools/lexicons/check.py` compares the published
records and TXT records with the files.
[`Publisher`][quivers.packages.atindex.Publisher] and
[`AtprotoIndex`][quivers.packages.atindex.AtprotoIndex] read and write the
package and index records from Python.

The records of names and releases are the following:

| Record | Repository | Key | States |
| --- | --- | --- | --- |
| `dev.quivers.package.package` | the publisher | `[<workspace>.]<name>` | a package, and the workspace it belongs to |
| `dev.quivers.package.version` | the publisher | `[<workspace>.]<name>:<version>` | a version's source, pins, and dependencies |
| `dev.quivers.workspace.workspace` | the publisher | `<workspace>` | a workspace |
| `dev.quivers.workspace.release` | the publisher | `<workspace>:<version>` | the package versions a workspace release pins |
| `dev.quivers.index.workspaceEntry` | an index | `<workspace>` | the grant of a name to a workspace |
| `dev.quivers.index.entry` | an index | `<name>` | the grant of a name to a standalone package |
| `dev.quivers.workspace.grantRequest` | the publisher | a digest of the index and the workspace | that the publisher asks the index to grant a workspace its name |
| `dev.quivers.package.grantRequest` | the publisher | a digest of the index and the package | the same for a standalone package |

The provenance records are claims, and evidence about claims. Each record
is in the repository of the account that states it:

| Record | Repository | States |
| --- | --- | --- |
| `dev.quivers.package.succession` | the new publisher | that its package or workspace record and an earlier one of the same name, under another account or, for a package, in another workspace, are one package, listing the earlier releases it carries and any version it republished |
| `dev.quivers.package.derivation` | the author of the target releases | how the targets' exports came from the sources' exports (or from files at a commit), symbol by symbol, with what was dropped and why |
| `dev.quivers.workspace.derivation` | the author of the target workspace release | that a workspace release was factored, gathered, or merged from others, with the package-level claims it rests on |
| `dev.quivers.provenance.endorsement` | a party whose records a claim uses as sources | agreement with the claim, pinned by CID |
| `dev.quivers.index.attestation` | an index | that it attests to a claim (standing for parties that cannot endorse it) or disputes it |
| `dev.quivers.provenance.revocation` | the author of the revoked record | the withdrawal of a claim, endorsement, or attestation |

Claims are never edited: an endorsement or attestation pins its claim's CID,
so an edited claim loses its evidence. A correction is a new claim plus a
revocation of the old one. [Package provenance](../../semantics/provenance.md)
defines when a claim is consistent and when it is established.
[`ProvenanceView`][quivers.packages.atlineage.ProvenanceView] reads the
records, [`successions`][quivers.packages.atlineage.successions] returns the
established successions around a publication, and
[`derivation_establishment`][quivers.packages.atprovenance.derivation_establishment]
and
[`workspace_establishment`][quivers.packages.atprovenance.workspace_establishment]
evaluate the other claims under the indexes a manifest trusts
([`trust_set`][quivers.packages.atlineage.trust_set]).

### Check and change records { #records-commands }

`qvr records` reads every `dev.quivers.*` record of the accounts it is given,
and plans changes to them. Everything except `apply` reads public records, needs
no sign-in, and writes no record.

| Command | What it does |
| --- | --- |
| `list ACCOUNT...` | Lists each record and the records it names. |
| `check ACCOUNT... [--build] [--staged WORKSPACE]` | Checks that each record is well formed and is stored under the key its value spells, that the records it names exist at the CIDs it pins, and that it is of use: no granted name without a release, no package or workspace without one, no dependency that nothing satisfies, no claim that is not established, and no request that waits for nothing. Exits with 1 on any finding. `--build` also builds every version, and `--staged` permits a workspace that is being released to have no release yet. |
| `rename OLD NEW... --plan FILE` | Plans the writes that publish packages of one account again under other qualified or bare names, with their versions, availability, metadata, and the workspace releases that list them, and then delete the old records. The member name stays the same. Claims, grants, requests, and the records of other accounts that name the old records are listed and left alone. `--follow OLD NEW` gives a package of another account that was renamed. |
| `delete AT-URI... --plan FILE` | Plans the deletion of records of one account, and is refused while a record that stays names one that would go. |
| `apply FILE` | Makes the writes of a plan, signed in as its account. It first saves the account's Quivers records to a backup file, and writes nothing unless each record is as the plan found it. After an interruption, the same command makes the writes that are left. |

```bash
qvr records check quivers.dev alice.example
qvr records rename @alice.example/worlds @alice.example/logics/worlds --plan rename.json
qvr records apply rename.json --dry-run
qvr records apply rename.json
```

`rename` and `delete` take `--dry-run`, which prints the plan and writes no file,
and `--referrer ACCOUNT` (repeatable) for each other account whose records may
name the changed ones. A rename deletes the old records, so a lockfile that pins
one does not build until it is locked again. To keep the old records, publish
the package under its new name and claim a [succession](#moving-a-package).
[`quivers.packages.records`][quivers.packages.records] and
[`quivers.packages.record_plans`][quivers.packages.record_plans] hold the checks
and the plans as functions.

## Versions from interface diffs

`qvr bump --against REF` checks the package and the previous version, compares their
interfaces symbol by symbol, and prints every change with the version it requires
[@lam2020putting]. `REF` is read as the first of:

| `REF` | The previous version |
| --- | --- |
| a directory | the package in that directory |
| `@<handle-or-did>/[<workspace>/]<name>@<version>` | the published release, read through its version record's `git`, `commit`, and `subdir`, wherever it was published from |
| `<version>`, such as `0.3.0` | the package's own release of that version, published by the signed-in account (the one `qvr publish` writes to), read the same way |
| a git revision, such as `v1.2.0` or `grammar/v0.3.0` | the package at that revision of the repository holding it: at its current place when the manifest there names it, and otherwise in the one directory whose manifest names it |

The last rule lets a package that moved inside its repository (from the repository root into
`packages/grammar`, say) compare against tags made before the move. A reference that matches no
such version is refused with a code: `bump-reference-malformed` (not
`@<handle-or-did>/[<workspace>/]<name>@<version>`), `bump-version-unpublished` (the publisher has no release of
that version), `bump-package-absent` (no manifest of the revision declares the package), or
`bump-package-ambiguous` (several do, none at the package's place).

```text
$ qvr bump --against v1.0.0
major  lib.model.model.prior: the site:sample was renamed to lib.model.model.center; dependents migrate along the lens
lib: a major change from 1.0.0; the next version is 2.0.0
```

The interface of a package version lists every exported declaration, the exports of every exported
module, and every constructor, sample site of an exported program, and data parameter. Each change is classified:

| Change | Level |
| --- | --- |
| an export or a sample site removed or renamed | major |
| a computation's type, a family's shape, a site's support, an effect row, or a data parameter's index type changed | major |
| a symbol's kind changed | major |
| an observed site or a data parameter added (dependents must pass its data) | major |
| an export added, or a sample site added (it has a default, its prior) | minor |
| the body of an exported program fit to data changed (its fits change meaning) | minor |
| a body changed under an unchanged interface | patch |

Types are compared modulo renaming: references to other declarations are their content hashes, so
renaming a family changes the family's path but not the type of any computation over it. A rename
is recognized by identity: the new interface keeps the symbol's content hash (for a site, its
[identity](linking-and-sites.md#site-addresses-identities-and-run-records)) under a new path.

A declaration the checked core does not keep (a record, a signature, a nested module, a notation,
a pattern synonym, a deduction signature, a `meta` definition) is identified by its resolved
syntax: the syntax tree of its declaring statements with positions, layout, comments, and its own
name dropped, each local binder replaced by the ordinal of its first binding, and each reference
replaced by the identity of the declaration it resolves to. Neither its name, nor its module, nor
the import aliases it is written through enter, so a record moved to another module or package
keeps its identity, while a changed field type, or a change to a family it names, changes it.

An exported module's exports are symbols under its path, at any depth. A module defined by
applying a functor, as in `export module Classic = Scale(Fast)`, lists the declarations the
application produces: `Classic.rates` is identified by the content hash of the specialized
`rates`, in which the argument `Fast`'s declarations enter by their hashes. Applying one functor to
equal arguments in two packages thus gives equal identities, changing an argument's declaration
changes them, and a hand-written `rates` with the same content is `same` or `renamed` to the
applied one in a [derivation](#splits-and-merges). A member the core does not keep, such as a record, is
identified by its name and the content of the application: the functor's resolved syntax and its
arguments' contents. A functor lists no members, since they cannot be named until it is applied.

The leftmost nonzero component is the one a breaking change moves: on `1.x` a major change bumps
the major version, a minor change the minor one, and a patch the patch; on `0.3.x` a breaking
change bumps to `0.4.0` and any other change bumps the patch. `--to VERSION`, or a manifest whose
version already differs from the previous one, is checked, and a version that understates the
change is refused with every change it understates:

```text
qvr: lib 1.1.0 understates the change from 1.0.0: it is a major change, so the version must be at least 2.0.0:
  major  lib.model.model.prior: the site:sample was renamed to lib.model.model.center; dependents migrate along the lens
```

`--write` writes the required version into `qvr.toml` when it still has the previous one, and
`--json` prints the changes as data. A major change writes its dependency lens to
`lenses/<name>-<old>-to-<new>.json` in the package, which `qvr migrate --dependency` reads from the
new version's source.

## Write qualified names { #write-qualified-names }

`qvr migrate --manifests DIR` takes a workspace or a package whose sources name
a workspace's member by its member name alone, and writes the
[qualified name](#package-names) wherever a package is named: in the dependencies of
each `qvr.toml`, in the claim declarations, and in the references, commands,
manifest fragments, and record URIs of each README and literate module, outside
the QVR blocks. It also moves the workspace's name into `qvr-workspace.toml`, and
writes each lockfile again.

```bash
qvr migrate --manifests . --dry-run
qvr migrate --manifests . --from-workspace ../timeseries
```

It reads which workspace a package belongs to from the given sources, from each
checkout given with `--from-workspace`, and then from the workspace releases the
package's publisher has published. A package that no workspace lists keeps its
name when it is published, and is reported. One that is not published either, or
that two workspaces list, is refused, and no file is written. Give the
workspace's name with `--name` when its sources do not state it. The QVR code is
unchanged, since modules are imported by the member name.

## Migrating dependents

`qvr migrate --dependency [<workspace>/]<name>@<old>..<new> [RECORDS...]` moves the package's modules, and the run
records given, from the locked version of a dependency to the version its manifest now resolves
to. Edit the manifest (the `rev`, the `version`, or the `path`) and run it before `qvr lock`:

```text
$ qvr migrate --dependency worlds@1.0.0..2.0.0 runs/fit.json
migrated experiments/pick.qvr
migrated experiments/tally.qvr
migrated runs/fit.json
run `qvr lock` to pin worlds 2.0.0
```

In a literate module, the migration edits the resolved names in the module's
code blocks. It preserves Markdown, including fence indentation and line endings.
Review any mentions in prose or example fences and run `qvr test` again.

Every name that resolves to a renamed symbol is respelled, in imports, selection lists, qualified
references, and patterns. A symbol that moved to another module of the dependency moves its
imports with it: an import whose uses all moved to one module names that module, and an import
whose uses are now in several modules is split into one import per module (the module with the
most uses keeps the alias; the others take `<alias>_<module>`, unique in the module), as the
migration guide shows; a run record's site table and site values are rewritten to the new
program's sites, matched by identity. A place that refers to a symbol the new version removed has no
lens and is listed with its location, and its file is left unchanged:

```text
experiments/pick.qvr:1:40: unmigratable: worlds.boolean.weight: worlds.boolean.weight was removed from worlds in 3.0.0 and has no replacement
```

The migration guide describes the procedure in full: [migrating dependents of a
package](../../guides/migration.md#migrating-dependents-of-a-package).
