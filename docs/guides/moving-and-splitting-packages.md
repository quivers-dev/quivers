# Moving, splitting, and merging packages

A published package record and its version records are never edited or deleted, so every
lockfile that pins one keeps building. A package thus changes hands, or is reorganized, by
publishing new records that state how the old and new publications relate. Each
case is carried out from the command line. The [packages reference](../reference/qvr/packages.md#moving-a-package)
describes the records and [`qvr provenance`](../reference/qvr/packages.md#provenance-commands), and
[package provenance](../semantics/provenance.md) defines the relations and their checks.

| Change | Relation | Version histories | Who writes what |
| --- | --- | --- | --- |
| a package moves to another account | succession | join into one lineage | the new account claims, the old account endorses |
| a package moves to another workspace of its account | succession | join into one lineage | the publisher claims |
| a package is split into several | derivation | stay separate | the publisher of the targets claims, the publisher of the source endorses |
| packages are merged into one | derivation | stay separate | as for a split, with every source publisher endorsing |
| packages are gathered into a workspace | workspace derivation | continue unchanged | the workspace publisher claims |
| a package moves to another repository under the same account | none | unchanged | the publisher records the new repository in the package's metadata |

```mermaid
flowchart TD
  q1{"Does the package keep its member name under another account or workspace?"}
  q1 -- "yes" --> move["Succession: qvr provenance move, then qvr provenance endorse from the old account if it is another"]
  q1 -- "no" --> q2{"Do its exports go to other packages?"}
  q2 -- "yes" --> derive["Derivation: qvr provenance derive, complete the draft, qvr provenance publish"]
  q2 -- "no" --> q3{"Does only its repository change?"}
  q3 -- "yes" --> meta["qvr metadata NAME --source URL"]
  q3 -- "no" --> none["Nothing to record"]
```

The examples move `worlds` from `alice.example` to `bob.example`. Every command that writes takes
`--dry-run`, which runs every check and writes nothing.

## Move a package to another account

A repository using `qvr ci` can commit a [move declaration](../reference/qvr/packages.md#declare-provenance)
for the affected release. CI checks the succession in the release plan and
publishes it after the new package is available. The old account endorses the
result, or the configured index attests to it if it also publishes the successor.
Use the commands below for a move handled outside the release workflow.

1. Publish from the new account. Sign in as the successor and publish the package as usual.
   To carry a version across unchanged, publish the same version from any repository and commit
   whose module pins equal the predecessor's:

   ```bash
   qvr login bob.example
   qvr publish
   ```

2. Claim the succession. Still signed in as the successor, name the predecessor. Each
   `--republish VERSION` pairs the successor's release of that version with the predecessor's,
   after checking pin by pin that the two have the same content:

   ```bash
   qvr provenance move worlds --from @alice.example --republish 1.2.0
   ```

   The claim carries every release the predecessor has published, and the command prints the line
   the predecessor runs. Until the predecessor endorses it, the claim is *claimed*: resolution
   ignores it, and the package index shows it as a claim only.

3. Endorse from the old account. Sign in as the predecessor and endorse the claim by its URI:

   ```bash
   qvr login alice.example
   qvr provenance endorse at://did:plc:bob/dev.quivers.package.succession/3mbx2c7xkqk2a
   ```

   The succession is now *established*. A fresh `qvr lock` treats both publications as one
   package, and a project that reaches `worlds` through either account gets one `worlds`.

4. Check it. `verify` exits with 0 once the claim is established and with 3 while it waits
   for an endorsement, so a CI job can tell "not yet endorsed" from "wrong":

   ```bash
   qvr provenance verify at://did:plc:bob/dev.quivers.package.succession/3mbx2c7xkqk2a
   qvr provenance show @bob.example/worlds
   ```

Existing lockfiles do not change: they keep their pins to the predecessor's records. Run
`qvr update worlds` in a dependent to move its lock onto the lineage's newer versions. Publish
later versions from the new account only; a release the predecessor publishes after the move is
not a version of the package, and builds never select it.

**Within one account.** A package that joins a workspace, leaves one, or moves from one workspace
to another of the same account is published from where it goes. The succession names the package
before and after the move, each by its qualified or bare name. No other account is a party, so the
claim is established once it is published. Here the standalone package `worlds` of `alice.example`
joins the account's workspace `logics`:

```bash
qvr provenance move logics/worlds --from @alice.example/worlds --republish 1.2.0
```

**If the old account is lost.** The predecessor cannot endorse, so an index that dependents'
manifests trust attests in its place, signed in as the index account:

```bash
qvr provenance attest at://did:plc:bob/dev.quivers.package.succession/3mbx2c7xkqk2a \
    --verdict attests --for did:plc:alice --reason account-lost
```

The succession is then established for builds whose manifests trust that index.

**Withdrawing.** Either side withdraws by revoking its own record, which stays readable. Fresh
locks stop joining the histories, and a lockfile that recorded the succession keeps building
until it is locked again; `qvr lock --check` warns about it.

```bash
qvr provenance revoke at://did:plc:alice/dev.quivers.provenance.endorsement/3mbx2dq4a5c2b \
    --reason "the move was made in error"
```

## Split a package
For a repository that releases with `qvr ci`, commit a [provenance
declaration](../reference/qvr/packages.md#declare-provenance) for the
release. CI builds and checks the claim in the approved plan and resolves
target CIDs during publication. The steps below use the manual commands
with published targets.

A split publishes the target packages, then a derivation claim that relates their exports to the
source's exports.

1. Publish the targets from the new account, each as its own package or as members of a
   workspace.
2. Draft the claim. `derive` builds every source and target release, records every
   content-identical pair as `same` or `renamed`, and lists under `unaccounted` the source
   exports and target exports that no pair uses yet:

   ```bash
   qvr provenance derive --from @alice.example/models@0.1.0 \
       --to @bob.example/core@0.1.0 --to @bob.example/noise@0.1.0 --draft split.json
   ```

3. Complete the draft. For each path listed under `unaccounted`, decide and remove it from
   the list. Name each symbol by its release (its index in `sources` or `targets`) and its path;
   `publish` reads the rest from the build.
   - An export edited on its way to a target is an `adapted` pair with the change level that
     [`qvr bump`](../reference/qvr/packages.md#versions-from-interface-diffs) would assign to it:

     ```json
     {"source": {"release": 0, "path": "models.core.tweak"},
      "target": {"release": 0, "path": "core.main.tweak"},
      "relation": "adapted", "change": "patch"}
     ```

   - An export no target keeps is a drop with a reason. When other target symbols take over its
     role (a change of kind, which is never a pair), list them under `supersededBy`:

     ```json
     {"symbol": {"release": 0, "path": "models.core.gone"}, "reason": "Each package fixes its scale."}
     ```

   - A target export with no source is new; remove it from the list.
   - Once every export of a source is paired or dropped, add its index to `complete`.

   Leave the inferred pairs alone: a claim that omits a content-identical pair, or labels one
   `adapted`, is refused.
4. Publish the claim. `publish` rebuilds the releases, checks every label and change level
   against the interfaces, and writes the record:

   ```bash
   qvr provenance publish split.json
   ```

5. Endorse it, signed in as the source's publisher, exactly as for a move. A split within one
   account is established as soon as it is published.

Once the derivation is established, dependents of the source migrate across it with
`qvr migrate --derivation`; see [migrating across a derivation](migration.md#migrating-across-a-derivation).
A large split may be published as several claims: a source's coverage counts every established
claim about it, so a later claim can account for what an earlier one left out.

## Merge packages

A merge is a derivation with several sources and one target. Draft it with one `--from` per source
release:

```bash
qvr provenance derive --from @alice.example/kernels@0.2.0 --from @carol.example/filters@0.4.0 \
    --to @bob.example/signal@1.0.0 --draft merge.json
```

A declaration identical in both sources becomes two `same` pairs into one target, and two
declarations combined into one become two `adapted` pairs. Complete and publish the draft as for a
split; every source account then endorses the claim.

## Derive a package from files

When a package's declarations were written from files that are not a published release (a
grammar fragment, a table, another program's source), name each file at a commit with
`--from-file GIT@COMMIT:PATH`, alone or beside `--from` releases:

```bash
qvr provenance derive --from-file https://github.com/bob-example/notes@4c1e9a7:rules.md \
    --to @bob.example/rules@0.1.0 --draft rules.json
```

`derive` resolves the commit, reads the file's git blob id there, and records it under
`fileSources`. With one file source, every target export that no pair uses is drafted as derived
from it under `fromFiles`; with several, add a `fromFiles` entry for each such export, giving the
file by its index and the export by its release and path:

```json
{"file": 1, "target": {"release": 0, "path": "rules.core.attach"}}
```

A file that does not resolve at its commit is refused with `provenance-file-unresolved`. A
derivation from files alone has no other party, so it is established once published.
`qvr provenance verify --source` reads each file's blob again and reports a different one as
`provenance-stale-ref`, and a repository it cannot reach as `provenance-file-unreachable`; without
`--source`, `verify` warns that the file sources were not checked.

## Gather packages into a workspace
For a repository that releases with `qvr ci`, commit a [provenance
declaration](../reference/qvr/packages.md#declare-provenance) for the
release. CI builds and checks the claim in the approved plan and resolves
target CIDs during publication. The steps below use the manual commands
with published targets.

When packages published separately become members of one workspace, publish a workspace release
that pins them, then claim that the workspace gathers them. Their histories continue, and each member
is a release of its source's lineage.

```bash
qvr publish-workspace 0.1.0 --git https://github.com/bob-example/parsing --rev v0.1.0
qvr provenance workspace --kind gathered \
    --from @bob.example/charts@0.3.0 --from @bob.example/rules@0.3.0 \
    --to @bob.example/parsing@0.1.0
```

The members are published as `parsing/charts` and `parsing/rules`. A package that was published as the
standalone `charts` moves into the workspace by a succession, which the claim rests on.

A workspace release may pin a member release published earlier from another repository when its
content equals the member directory at the workspace revision. A workspace factored out of another
uses `--kind factored`, and one merged from several `--kind merged`; give each succession or
derivation it rests on as `--witness URI`, and each member with no source as `--new REL`.

## Change the repository a package is published from

Under one account a change of repository changes no identity, so no provenance record is needed.
Publish the next version from the new repository, and record it in the package's metadata so
readers find current development:

```bash
qvr metadata worlds --source https://github.com/bob-example/worlds
```

Earlier version records still refer to the old repository and commit, so keep the old repository
fetchable (archive it rather than delete it). In a repository holding several packages, tag each
member's releases `<package>/vMAJOR.MINOR.PATCH`; `qvr bump --against worlds/v1.2.0` then compares
with that tag even if the package lived elsewhere in the repository at the time.
