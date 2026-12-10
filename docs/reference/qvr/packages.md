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

## The manifest

```toml
[package]
name = "discourse"
version = "1.2.0"
modules = ["discourse.score", "discourse.sigs"]
source = "src"

[holes]
Worlds = { default = "worlds.boolean" }

[links]
Lexicon = "lexicon.core"

[dependencies]
worlds = { version = "1.0.0", index = "main" }
lexicon = { git = "https://example.org/lexicon.git", rev = "v2.0.0" }
grammar = { path = "../grammar" }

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
| `package.modules` | the modules other packages may import; every other module of the package is private to it |
| `package.source` | the directory below the package that module paths are relative to (`.` by default) |
| `holes` | the package's [holes](linking-and-sites.md#holes), each with the module that fills it when no link does |
| `links` | links this package's builds use, overriding every default |
| `dependencies` | each dependency, from a `path`, a `git` repository at `rev` (a commit, a tag, or a branch), an indexed `version`, or a `version` of the atproto `package` `@<handle-or-did>/<name>` |
| `indexes` | the package indexes indexed dependencies are looked up in: git repositories, or atproto accounts `at://<handle-or-did>` that grant names to packages |
| `data` | the [data the package ships](#data-dependencies) beside its code: a file inside the package, or a Layers collection read from a Lairs dataset directory |

A module of the package `discourse` is `discourse` or `discourse.*`, found below `source`:
`discourse.score` is `src/discourse/score.qvr`. An unknown key, a mistyped value, a module outside
the namespace, a dependency that names two sources, and a version range are refused, each naming
the key:

```text
qvr.toml: dependencies.worlds: '>=1.0.0' is a version range; a dependency names the minimum
version it was built against (e.g. 1.2.0), and any later version on that compatibility line
satisfies it
```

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

A published version carries its data pins in its [index entry](#package-indexes). They travel with
the version but never constrain a dependent: two packages may pin different contents of the same
collection, since data is keyed by content, not by name.

### Versions and compatibility

Two versions are *compatible* when they share a compatibility line, the components up to the
leftmost nonzero one: `1.4.2` is on line `1.x`, `0.3.7` on `0.3.x`, and `0.0.4` only on itself. An
indexed dependency names the version it was built against, and any later version on that line
satisfies it.

### The standard library

The package `std` ships with quivers, and every package depends on it without naming it. Its
modules (`std.semiring`, ...) are found from any entry point, with or without a manifest; its
version is the release of quivers it ships with. Naming `std` as a dependency is refused.

## Resolution and the lockfile

`qvr lock` resolves the manifest, checks every module of every package, and writes `qvr.lock`
beside the manifest:

```bash
$ qvr lock
locked discourse 0.3.0 (https://example.org/discourse.git at 3f0c1d9e2a7b), 2 modules
locked worlds 1.0.0 (https://example.org/qvr-index.git), 1 module
wrote /work/experiments/qvr.lock
```

Resolution is minimal version selection [@cox2018minimal]: it visits every version any
requirement names, with that version's own requirements, and selects for each package the largest
version any visited requirement names. It never moves to a newer version on its own, needs no
search, and gives the same build from the same manifest and index anywhere. A package from a
directory or a git commit is *pinned*: its version is its manifest's, every requirement on it must
name the same source, and every indexed requirement on it must be satisfied by that version.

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
[grants and handles](#packages-on-atproto) read on atproto, and for every other package its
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
library is recorded by its version alone.

Data dependencies are pinned too, the root's under `[[data]]` and a dependency's under
`[[package.data]]`. A lockfile that pins data or atproto packages is written with
`lock-version = 2`, so a `qvr` that predates them refuses it instead of skipping them; one with
neither keeps `lock-version = 1`:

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

A build enforces the package boundary at every import, naming the import:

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

## Package indexes

An index is a git repository of package metadata; no service is needed. Each published version is
one file, `<name>/<version>.toml`:

```toml
[package]
name = "worlds"
version = "1.0.0"
git = "https://example.org/worlds.git"
commit = "3f0c1d9e2a7b5c4d6e8f0a1b2c3d4e5f6a7b8c9d"

[dependencies]
logic = "1.0.0"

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
git index depends only on packages of that index. `qvr lock` refuses an indexed version whose
modules do not hash to what its entry publishes, or whose data does not pin to what its entry
publishes (`package-data-mismatch`).

## Packages on atproto

A package can also be published to atproto, where its identity is its publisher's DID and its
name. The publisher's repository holds one `dev.quivers.package.package` record per package, keyed
by its name, and one `dev.quivers.package.version` record per version, keyed `<name>:<version>`:

```text
at://did:plc:alice/dev.quivers.package.package/worlds
at://did:plc:alice/dev.quivers.package.version/worlds:1.2.0
```

A version record carries what a git index file carries (the source repository and commit, the
module hashes, and the data pins), a strong reference (AT-URI and CID) to its package record, and
each dependency by the depended-on package's AT-URI in DID form, so a version resolves from its
publisher's repository alone. Only the publisher writes under its DID, and two publishers may each
publish a `worlds`.

An index is any atproto account that grants names to packages: one `dev.quivers.index.entry`
record per name, keyed by the name, naming the package's AT-URI and a status. A grant gives a
package its own name, since a package's name is the first segment of its module paths. Whether an
index grants names on request or reviews each one is the index's policy. A manifest reaches an
atproto package through an index, or names it directly by its publisher's handle or DID:

```toml
[indexes]
main = "at://index.example"

[dependencies]
grammar = { version = "1.4.0", index = "main" }
worlds = { version = "1.2.0", package = "@alice.example/worlds" }
```

`qvr lock` reads each grant and resolves each handle once, records both, and locks each atproto
package by its AT-URI in DID form and the CID of its version record:

```toml
[[grant]]
index = "at://index.example"
name = "grammar"
package = "at://did:plc:lab/dev.quivers.package.package/grammar"
status = "active"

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

`qvr build` resolves through the recorded grants and handles, so a name the index later repoints
or a handle that moves to another account changes nothing until `qvr lock` runs again. A locked
build refuses a version record whose CID differs from its pin, since a published version never
changes, and every build checks module hashes and data as it does for a git index. Two
requirements on one name that resolve to different packages are refused, naming both, as two
sources of one package are:

```text
Because app depends on worlds 1.x from 1.0.0
  and helper 0.1.0 depends on worlds 1.x from 1.0.0,
  app is incompatible with helper 0.1.0 (worlds resolves to two packages, at://did:plc:alice/dev.quivers.package.package/worlds and at://did:plc:bob/dev.quivers.package.package/worlds, and a build has one package named worlds).
So, because app depends on helper from path /work/helper, version solving failed.
```

A grant's status is `active`; `deprecated`, which resolution follows and `qvr lock` reports; or
`transferred`, which marks a name the index has repointed at the package's new publisher. A
package that moves to another DID is a new package, and builds locked against the old one keep
resolving it.

`qvr publish at://<did-or-handle> --git URL --rev REV` makes the checks of publishing to a git
index against the versions the publisher has already published, and writes the version record
(and, for a package's first version, its package record) in the signed-in account's repository. A
version published this way depends only on atproto packages, through an atproto index or by
reference, and records each by the AT-URI resolution found for it. `qvr grant
at://<did-or-handle> @<publisher>/<name> [--status STATUS]` writes the index's grant of the
package's name, replacing any grant of that name, and refuses a package its publisher has not
published. Both sign in with the app password in `QVR_ATPROTO_IDENTIFIER` and
`QVR_ATPROTO_APP_PASSWORD`, or use the session `lairs login` saved, and refuse a repository the
account does not own. Atproto packages need the `layers` extra (`pip install 'quivers[layers]'`).
The record schemas ship as lexicons in `quivers/packages/lexicons/`, and
[`Publisher`][quivers.packages.atindex.Publisher] and
[`AtprotoIndex`][quivers.packages.atindex.AtprotoIndex] read them from Python.

## Versions from interface diffs

`qvr bump --against REF` checks the package and the previous version (`REF` is a directory or a
git revision of the repository holding the package, such as the tag `v1.2.0`), compares their
interfaces symbol by symbol, and prints every change with the version it requires
[@lam2020putting]:

```text
$ qvr bump --against v1.0.0
major  lib.model.model.prior: the site:sample was renamed to lib.model.model.center; dependents migrate along the lens
lib: a major change from 1.0.0; the next version is 2.0.0
```

The interface of a package version lists every exported declaration, constructor, sample site of an
exported program, and data parameter. Each change is classified:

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

## Migrating dependents

`qvr migrate --dependency worlds@1.0.0..2.0.0 [RECORDS...]` moves the package's modules, and the run
records given, from the locked version of a dependency to the version its manifest now resolves
to. Edit the manifest (the `rev`, the `version`, or the `path`) and run it before `qvr lock`:

```text
$ qvr migrate --dependency worlds@1.0.0..2.0.0 runs/fit.json
migrated experiments/pick.qvr
migrated experiments/tally.qvr
migrated runs/fit.json
run `qvr lock` to pin worlds 2.0.0
```

Every name that resolves to a renamed symbol is respelled, in imports, selection lists, qualified
references, and patterns; a run record's site table and site values are rewritten to the new
program's sites, matched by identity. A place that names a symbol the new version removed has no
lens and is listed with its location, and its file is left unchanged:

```text
experiments/pick.qvr:1:40: unmigratable: worlds.boolean.weight: worlds.boolean.weight was removed from worlds in 3.0.0 and has no replacement
```

The migration guide describes the procedure in full: [migrating dependents of a
package](../../guides/migration.md#migrating-dependents-of-a-package).
