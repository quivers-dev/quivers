# Packages and dependency lenses

A package build uses the identities pinned in its lockfile to select the
modules it assembles. The interface determines how a change affects the
version and what a dependency lens must preserve when migrating a dependent.
The [packages reference](../reference/qvr/packages.md) gives the corresponding
commands and declarations, and [package provenance](provenance.md) defines how
publications join into lineages and how releases derive from one another.

## Builds

A *package* is a manifest and a set of modules whose paths begin with the package's name. A
*requirement* specifies a package and either a pinned source (a directory, a git commit, or the
standard library) or a minimum version in a *listing*: a git index, or an atproto package, which is
identified by its publisher's DID and its name (qualified for a member of a workspace, bare
otherwise), whether an index's grant or a package reference names it. A package's modules are imported by
its member name alone, so a build is a map from member names to package versions.

Write $v \sqsubseteq w$ when the versions $v$ and $w$ share a compatibility line (the components up
to the leftmost nonzero one) and $v \le w$. An indexed requirement $(p, v)$ is satisfied by a
version $w$ of $p$ when $v \sqsubseteq w$.

**Minimal version selection.** Let $R_0$ be the root's requirements. The *visited set* $N$ is the
least set of package versions such that every indexed requirement $(p, v)$ in $R_0$ or in the
requirements of a member of $N$ puts $p@v$ in $N$, and every pinned requirement puts the package
at its source in $N$. The build selects, for each package $p$ with only indexed requirements, the
largest $v$ with $p@v \in N$ [@cox2018minimal]; for a pinned package, its source's version. The
build is refused when, for some $p$,

* two requirements name different pinned sources,
* two indexed requirements name different listings (two indexes, or packages of
  one member name from two publishers or two workspaces),
* two indexed requirements lie on different compatibility lines,
* a pinned version fails to satisfy an indexed requirement on it, or
* a visited version is not in its listing.

Every requirement is a lower bound. For a fresh build, a yanked candidate adds
a requirement for the earliest available compatible release above it, if one
exists. The solver visits that release's requirements as well. Selective
updates add a requirement within the target's compatibility line, retaining
unrelated locked selections when compatible. The lockfile records the
resulting selections, grants, workspace listings, and handles for replay. A yank changes
availability for new resolutions while leaving the version record and its CID
available to locked builds. A refusal is explained by the derivation PubGrub reports
[@pubgrub2018solver]. An incompatible pair of requirements has no common version.
Each requirement edge lifts the incompatibility one step toward the root of the build.

**Lineages in a build.** An atproto listing is a [lineage](provenance.md#lineages), not a
publication: a requirement $(p, v)$ on a publication $p$ is read as a requirement $(L, v)$ on the
lineage $L$ that holds $p$, with respect to the successions established for the root's trusted
indexes, and the versions of $L$ are the version numbers of $\mathrm{Rel}(L)$. Minimal version
selection then runs unchanged with lineages for publications. A requirement keeps $p$ as its
origin beside $L$, so an explanation reports the publication a manifest or version record wrote,
while requirements are grouped and compared by $L$. Its refusals gain two cases:

* a requirement refers to a version of $p$ that is an orphan, a release outside $\mathrm{Rel}(L)$; and
* two releases of $\mathrm{Rel}(L)$ share a version without a within-version pair.

The selected version $v$ of $L$ is realized by one release: the release of a within-version pair
that the lockfile being replaced pins, and otherwise the successor's. A build *relies* on $L$ when
the publications its requirements name, together with the selected release's, number two or more;
the lockfile then records the successions of $L$ with their evidence, and a strict replay computes
$L$ from those records alone, so a succession revoked after locking changes nothing until the
build locks again.

**Workspaces in a build.** A workspace release $w$ pins one release of each member, $M(w)$. A
requirement $(W, u)$ on a workspace $W$ is a node of the requirement graph whose own requirements
are $\{(m, v) : m@v \in M(W@u)\}$, every pinned member version a minimum. Requirements on $W$
select the largest $u$ on one compatibility line, exactly as for a package, and the members of the
selected release are dependencies of every package that requires $W$. Since a later release on the
line must satisfy every requirement an earlier one stated, a workspace version is
[computed from its member changes](../reference/qvr/packages.md#publish-a-workspace-release): with
$w \sqsubseteq w'$ on one line, each member of $w$ is a member of $w'$ at a compatible version no
earlier than its pin in $w$.

A feature selection projects a manifest to the dependencies and modules
available to that build. An item declared in several features is available
when the selection includes any of them. A package used as a dependency
uses its default selection. The lockfile records the root's selected features
so builds apply the same projection.

## Pins

For a module $m$ checked as the root of its own module graph, with the build's links,

* $\mathrm{core}(m)$ is the digest of the multiset of $(k, h)$ over $m$'s own checked declarations
  of kind $k$ and [content hash](content-identity.md) $h$;
* $\mathrm{interface}(m)$ is the digest of $m$'s public interface (its exported names, their kinds,
  and their origins).

A module that needs holes no link fills is hashed by its checking program, which checks it against
the holes' signatures. The lockfile records $(\mathrm{core}(m), \mathrm{interface}(m))$ for every
exposed module of every dependency, and a build recomputes and compares them before checking
anything else. Since $\mathrm{core}$ is invariant under renaming, reformatting, and comments, a pin
fails exactly when a declaration's meaning changes or the module's public names change. An indexed
version also carries the pins its index entry or version record publishes, and a build refuses a
source that does not hash to them; an atproto version is further pinned by its record's CID, so a
rewritten record is refused. The standard library ships with quivers, so its version, the quivers release,
identifies it.

## Interfaces and versions

The interface $I$ of a package version is a finite set of symbols. Each symbol $s$ has a path
$\pi(s)$ (how dependents spell it), a kind, an identity $\iota(s)$, facts (type, effects, support,
index), and a body hash. The identity of a declaration is its content hash, of a constructor its
family's hash and its ordinal, of a site its [site identity](linking.md), and of a data parameter
its program's hash and ordinal. Facts are digests of core forms in which references to declarations
are their content hashes, so a fact is invariant under renaming any declaration.

For interfaces $I$ and $J$, a *rename* is a pair $(s, t)$ with $s \in I$, $t \in J$,
$\pi(s) \notin \pi(J)$, $\pi(t) \notin \pi(I)$, the same kind, $\iota(s) = \iota(t)$, and no other
such pair sharing $s$ or $t$'s identity. The renames define a partial map
$\phi : \pi(I) \rightharpoonup \pi(J)$: identity on paths present in both, the rename on renamed
paths, and undefined on *removed* paths. A path of $J$ outside the image of $\phi$ is *added*.

Each change is classified as in the [reference](../reference/qvr/packages.md#versions-from-interface-diffs):
Removals, renames, changes in facts or kinds, and additions requiring data from a
dependent are major. Other additions and changes to the body of a program fit to data
are minor. Other changes to a body are patches. The required version is the old one bumped at the largest level,
and a published version below it is refused. A semantic version is then a claim about dependents
that the interface diff supports [@lam2020putting]: a patch keeps every fact and path, a minor
change keeps every path and fact of the old interface, and only a major change removes or alters
one.

## Dependency lenses

A dependency lens is stated in panproto's terms, as bidirectional transformations of tree-shaped
data are [@foster2007combinators; @litt2020cambria]:

* the *inventory* of $I$ is a schema with one vertex per path of $I$ (with a vertex for the places
  that name it), and a dependent's *usage* is an instance of the inventory: each path it names, with
  the places it names it;
* $\phi$ restricted to the paths it is defined on is a [theory morphism](theories.md#the-category-of-presentations) between the inventories'
  theories;
* the *residual chain* $\eta$ is the protolens chain panproto derives from the inventory of $I$ and
  the inventory of $J$ spelled in $I$'s paths (through $\phi^{-1}$): it drops exactly the removed
  paths and adds exactly the added ones;
* the composite of $\eta$, lifted along $\phi$, is applied to every dependent's usage schema at
  once. Getting a usage through the lens it instantiates keeps every place that refers to a path in the
  domain of $\phi$ and puts every other place in the lens's *complement*.

A kept place is respelled $\phi(\pi(s))$; a place in the complement has no lens and is reported
with its location. Nothing is dropped silently: the complement is exactly the set of places naming
removed symbols. A run record is migrated by the same construction over the sites of its program,
with the record's site table as $I$ and the migrated program's as $J$.

**Preservation.** Let $m$ be a dependent module that checks against $I$ and whose usage has an empty
complement, and let $m'$ be its migration. Every name of $m'$ that names a symbol of $J$ resolves to
$\phi$ of the symbol it named in $m$ (the migration checks this after rewriting and refuses a module
in which a new name is captured by another declaration), and a renamed symbol keeps its content
hash. Since a reference to a declaration enters a content hash as the declaration's hash, every own
declaration of $m'$ checked against $J$ has the content hash it had in $m$ checked against $I$: a
dependency lens changes spellings, never meaning, and the migrated programs give the same results.
