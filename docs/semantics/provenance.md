# Package provenance: lineages and derivations

A published package keeps its identity, its versions, and its module pins forever: no record
is edited or removed. What changes over time is how packages relate. A package can move to
another publisher, a package can be split into several, several can be merged into one, and
packages can be gathered into a workspace. This page defines the two relations that describe
those changes, and the checks that make a claim of either one verifiable from published records.
[`quivers.packages.provenance`](../api/packages/provenance.md) implements the checks.
[Moving, splitting, and merging packages](../guides/moving-and-splitting-packages.md) walks through
the commands.

The two relations differ in what they join:

1. A **succession** says that two publications, a package record under one DID and a package
   record of the same member name under another DID or in another workspace, are one package. Their version histories join into a
   *lineage*, which a build resolves as one package.
2. A **derivation** says that the exported symbols of some releases were taken, renamed, or
   adapted into the exported symbols of other releases. Histories never join; a derivation
   relates components, and doubles as a cross-package
   [dependency lens](packages.md#dependency-lenses).

Identity is an intent of the publishers that content equality cannot establish. A package
that moves after a breaking release is still the same package though its interface changed, and a
byte-identical copy under another name is a different package. Succession therefore records the
intent, and the component checker of derivations checks the content it implies.

## Objects

A **publication** $p$ is a package record, with a DID $d(p)$, a member name $n(p)$, and a
workspace $w(p)$, which is empty for a package of no workspace. A **release** $r$
is a version record of a publication $\mathrm{pub}(r)$ with version $v(r)$. Releases are named by
strong reference, an AT-URI and a CID; a reference is *live* when the record at that URI has that
CID. The same definitions apply to workspaces, with workspace releases in place of package
releases.

The **exports** $\mathrm{Exp}(r)$ of a release are the symbols of its
[package interface](packages.md#interfaces-and-versions), computed from its pinned commit. For an
export $x$, write $\pi(x)$ for its path, $\mu(x)$ for its module, $\lambda(x)$ for its local name
(the last segment of its path, or the label of a site or data parameter), $\beta(x)$ for its body
hash, and

$$\kappa(x) = (\mathrm{kind}(x), \iota(x))$$

for its *key*, its kind paired with its rename-stable identity $\iota(x)$. Identities are
[content hashes](content-identity.md) or are derived from them, so a key does not depend on the
module, the package, or the publisher that holds the declaration. Moving a declaration elsewhere
leaves its key unchanged as long as what it references is unchanged.

The **component universe** of a set of releases $A$ is the disjoint union of their exports,

$$X_A = \coprod_{r \in A} \mathrm{Exp}(r) = \{(r, x) : r \in A,\ x \in \mathrm{Exp}(r)\}.$$

## Lineages

A succession is an ordered pair of publications $(p, q)$ with $n(p) = n(q)$ and $(d(p), w(p)) \ne (d(q), w(q))$,
together with the set $C(p, q)$ of releases of $p$ it **carries** and a set of **within-version
pairs** $W(p, q) \subseteq C(p, q) \times \mathrm{Rel}(q)$. Let $S$ be the set of established
successions (see [trust](#trust)).

**Well-formedness.** $S$, as a relation on publications, is a
[partial injection](https://en.wikipedia.org/wiki/Partial_function) without cycles: each
publication has at most one established successor and at most one established predecessor. Its
connected components are then chains

$$p_0 \to p_1 \to \cdots \to p_k,$$

the **lineages**, whose last publication $p_k$ is the **head**. Two established successors or two
established predecessors of one publication make the lineage ambiguous
(`package-succession-ambiguous`), and a cycle makes it undefined (`package-succession-cycle`);
both are refused, and the refusal lists the claims.

```mermaid
flowchart LR
  subgraph P0["@alice.example/worlds"]
    a1["0.1.0 (carried)"]
    a2["0.2.0 (carried)"]
    a3["0.3.0 (orphan)"]
  end
  subgraph P1["@lab.example/worlds (head)"]
    b2["0.2.0"]
    b3["0.4.0"]
  end
  a2 -. "within-version pair" .- b2
  P0 == "succession" ==> P1
```

**Releases of a lineage.** A lineage $L$ has the releases

$$\mathrm{Rel}(L) = \bigcup_{i < k} C(p_i, p_{i+1}) \cup \mathrm{Rel}(p_k).$$

The carried releases are closed downward in version: a release of $p_i$ older than a carried one
is carried too, so a succession cannot leave a gap in the history it joins
(`succession-gap`). A release of $p_i$
that its succession does not carry is an **orphan**: the predecessor published it after the
succession, and it is not a version of the lineage.

**Versions.** The version function is injective on $\mathrm{Rel}(L)$ up to within-version pairs:
if $v(a) = v(b)$ for $a \ne b$, then $(a, b)$ or $(b, a)$ is a within-version pair, and one
version published twice without a pair is refused (`package-succession-collision`). A
within-version pair must be **content-identical** (`succession-not-identical` otherwise):

$$a \approx b \iff \mathrm{mods}(a) = \mathrm{mods}(b) \wedge \mathrm{data}(a) = \mathrm{data}(b)
\wedge \mathrm{quivers}(a) = \mathrm{quivers}(b) \wedge \mathrm{deps}(a) \equiv_L \mathrm{deps}(b),$$

where $\mathrm{mods}$ is the set of module pins $(\text{path}, \text{core}, \text{interface})$,
$\mathrm{data}$ the set of data pins, $\mathrm{quivers}$ the runtime constraint, and $\equiv_L$
compares dependency lists by name, by minimum, and by the lineage of the named package rather than
its URI. Every term is in the version records, so $a \approx b$ is decided without building
anything; since every build checks module pins against source, equal pins imply equal source for
every module either side builds. The repository, commit, subdirectory, and documentation may
differ.

Versions of a lineage are ordered by version number, which is the order
[minimal version selection](packages.md#builds) uses. The releases a succession carries precede
it and the successor's follow it, whatever their numbers. In the vocabulary of
[PROV-O](https://www.w3.org/TR/prov-o/), each publication is a `specializationOf` its lineage and
the two releases of a within-version pair are `alternateOf` each other.

## Derivations

A **derivation claim** $\delta$ consists of source releases $A$, target releases $B$, a relation
$R \subseteq X_A \times X_B$, and a set $D \subseteq X_A$ of **dropped** source symbols, each with a
reason.

### Labels

Each pair of the relation carries a label, and the label is a function of the two endpoints, never
a choice of the claim's author:

$$\ell(s, t) = \begin{cases}
\mathtt{same} & \kappa(s) = \kappa(t) \wedge \beta(s) = \beta(t) \wedge \lambda(s) = \lambda(t)\\
\mathtt{renamed} & \kappa(s) = \kappa(t) \wedge \beta(s) = \beta(t) \wedge \lambda(s) \ne \lambda(t)\\
\mathtt{adapted} & \mathrm{kind}(s) = \mathrm{kind}(t) \wedge \neg\bigl(\kappa(s) = \kappa(t) \wedge \beta(s) = \beta(t)\bigr)\\
\bot & \mathrm{kind}(s) \ne \mathrm{kind}(t)
\end{cases}$$

`same` is a declaration moved unchanged to another module or package under its local name,
`renamed` one moved under another local name, and `adapted` an edited declaration of the same kind.
A pair labeled $\bot$ is not a derivation pair: a change of kind is a drop together with a new
symbol. An `adapted` pair also carries the level $c(s, t) \in \{\mathtt{patch}, \mathtt{minor},
\mathtt{major}\}$ that the [interface diff rules](../reference/qvr/packages.md#versions-from-interface-diffs)
assign to the change from $s$ to $t$ considered as a one-symbol interface.

A declaration of a [nominal kind](content-identity.md#structure-declarations), whose content hash
includes its own name (a category, a morphism, an encoder, a decoder, a relation, a theory),
changes its key when renamed, so it is never `renamed`: under
another local name it is `adapted`.

Since a reference enters a content hash as the hash of its target, `same` is a deep statement. A
family whose constructor mentions a family of another package is `same` in a target only if that
other family is still the identical declaration; if it was adapted, the family is truthfully
`adapted` though its text did not change.

### Consistency

A claim is **consistent** when:

| Check | Condition | Code of a failure |
| --- | --- | --- |
| D1, live references | every source and target reference is live | `provenance-stale-ref` |
| D2, authorship | every target release is published by the claim's author | `provenance-not-author` |
| D3, symbols exist | each recorded symbol $(r, x)$ is in $\mathrm{Exp}(r)$ with its recorded path, kind, identity, and body | `provenance-unknown-symbol` |
| D4, labels true | every recorded label is $\ell(s, t) \ne \bot$, and every recorded level is $c(s, t)$ | `provenance-label-false`, `provenance-kind-change`, `provenance-change-false` |
| D5, no hidden identity | $\kappa(s) = \kappa(t) \wedge \beta(s) = \beta(t) \Rightarrow (s, t) \in R$ for all $s \in X_A$, $t \in X_B$ | `provenance-hidden-identity` |
| D6, drops disjoint | $D \cap \mathrm{dom}(R) = \emptyset$, within the claim and across established claims | `provenance-drop-conflict` |
| D7, coverage | every source declared complete is covered (see [coverage](#coverage)) | `provenance-incomplete` |
| D8, export digests | each release's recorded export count and digest are those of $\mathrm{Exp}(r)$ | `provenance-exports-mismatch` |

D5 keeps identity from being hidden or invented. Content identity is a fact the checker
sees whether or not the author states it, so a claim may not omit an identical pair, nor call one
`adapted`. Together with D4, it makes `same` and `renamed` pairs exactly the content-identical
pairs.

The checks have two depths. A **record-consistent** claim passes D1, D2, D4 over the recorded
identities, D5 among the recorded symbols, D6, and D7 against the recorded export counts: every
term is in the records, so a reader with no build (the package index in a browser) can check it. A
**source-verified** claim passes all eight, with every release rebuilt from its pinned commit and
its interface recomputed.

Nothing requires $R$ to be a function in either direction. A source symbol with several targets
is a **duplication**, and a target with several sources is a **merge** (two adapted declarations
combined, or one declaration identical in two sources). A split, a merge, and any mixture of the
two are the same object.

Two further parts of a claim relate nothing and so enter no check on $R$. A drop may name the
target symbols that **supersede** the dropped one, such as a family that takes over the role of a
record (a change of kind, so no pair); each must exist among the targets (D3). And a target symbol
may be derived from a **file source**, a file of a repository at a commit identified by its git
blob, when it comes from code that was never a published symbol. A file source must exist at its
commit with its blob (D1); no label function applies to it, and D5 and D7 do not range over it.

### Coverage

Coverage belongs to a source release, not to one claim, so a large split can be published as
several claims, and a later claim can account for what an earlier one left out. For a source
release $r$, let $\Delta(r)$ be the established claims with $r$ among their sources:

$$\mathrm{cov}(r) = \bigcup_{\delta \in \Delta(r)} \{x : (r, x) \in \mathrm{dom}(R_\delta) \cup D_\delta\}.$$

A claim declares some of its sources **complete**; the declaration holds iff
$\mathrm{cov}(r) = \mathrm{Exp}(r)$. A source not declared complete is **partial**, with coverage
$|\mathrm{cov}(r)| / |\mathrm{Exp}(r)|$ and a list of its unaccounted symbols. A symbol dropped in
one established claim and related in another is inconsistent across the two.

A succession's within-version pair is checked as the degenerate derivation: $R$ is the identity on
the exports, every label is `same`, and every module pin is equal. This is $a \approx b$ stated at
the level of symbols.

## Composition

The provenance of a component across successive steps is a path in the **provenance graph**, whose
nodes are releases and whose edges are of two kinds:

1. derivation edges, carrying the relations $R_\delta$;
2. version edges between consecutive releases $r \to r'$ of one lineage, carrying the **version
   relation**: pairs of exports with equal paths and kinds, together with the renames that the
   interface diff of $r$ and $r'$ finds.

A relation $R \subseteq X \times Y$ is a jointly monic
[span](https://ncatlab.org/nlab/show/span) $X \leftarrow R \rightarrow Y$, and composing spans by
pullback is [relational composition](https://en.wikipedia.org/wiki/Composition_of_relations):

$$R_1 ; R_2 = \{(a, c) : \exists b.\ (a, b) \in R_1 \wedge (b, c) \in R_2\}.$$

```mermaid
flowchart LR
  a["a in X"] -- "R1" --> b["b in Y"]
  b -- "R2" --> c["c in Z"]
  a -. "R1 ; R2, labeled by l(a, c)" .-> c
```

Since labels are functions of endpoints, a composite needs no table of label products: the label
of $(a, c)$ is $\ell(a, c)$, recomputed. Two properties follow.

- **Identity is transitive.** If every step of a path relates by `same` or `renamed`, then
  $\kappa(a) = \kappa(c)$ and $\beta(a) = \beta(c)$, so the composite is `same` or `renamed`.
- **Kinds are preserved.** Every step relates equal kinds, so $\ell(a, c) \ne \bot$.

Coverage composes too: $a$ is covered by $R_1 ; R_2$ iff some image of $a$ under $R_1$ is in
$\mathrm{dom}(R_2)$. A symbol dropped at any step has no composite image, and a composite through a
partially covered release is reported with its gap.

## Induced module and package relations

A claim's symbol relation induces coarser ones. Its **package projection** and **module
projection** are

$$\mathrm{pkg}(R) = \{(r, t) : \exists x, y.\ ((r, x), (t, y)) \in R\},\qquad
\mathrm{mod}(R) = \{((r, \mu(x)), (t, \mu(y))) : ((r, x), (t, y)) \in R\}.$$

Both are computed and never recorded, so the package and module edges a reader is shown cannot
disagree with the symbols. A module pair with equal `core` pins is an *identical module*: every
declaration, private ones included, is the same.

Let $\Pi$ be the union of the package projections of every established derivation, and let
$\Lambda$ be the **lineage order**: $(r, t) \in \Lambda$ iff $r$ and $t$ are releases of one
lineage with $v(r) \le v(t)$.

## The workspace relation as an image

Let $\mathrm{mem}$ relate each workspace release to the member releases it pins. A **workspace
derivation claim** gives its sources $A_W$ (workspace releases, or package releases for a gathered
workspace), one target workspace release $T$, a kind, and **witnesses**: the established package
claims it rests on. Write $M_A = \bigcup_{W \in A_W} \mathrm{mem}(W)$ for workspace sources and
$M_A = A_W$ for package sources, and $\Pi_{\mathrm{wit}}$ for the package projection of the
witnesses. The **induced member relation** is

$$E = \{(s, t) \in M_A \times \mathrm{mem}(T) : (s, t) \in \Pi_{\mathrm{wit}} \cup \Lambda\},$$

and the **workspace relation** is the relational image of the member relation under membership,

$$\Omega = \mathrm{mem} \mathbin{;} (\Pi \cup \Lambda) \mathbin{;} \mathrm{mem}^{\circ}.$$

```mermaid
flowchart LR
  W["source workspace release W"] -- "mem" --> s["member release s"]
  s -- "derivation or lineage" --> t["member release t"]
  T["target workspace release T"] -- "mem" --> t
  W -. "Omega" .-> T
```

A workspace claim is consistent iff:

| Check | Condition | Code of a failure |
| --- | --- | --- |
| W1, authorship | $T$ is published by the claim's author, and every reference is live | `provenance-not-author`, `provenance-stale-ref` |
| W2, relevant witnesses | each witness is established, and its package projection contains a pair in $M_A \times \mathrm{mem}(T)$ | `workspace-witness-unestablished`, `workspace-witness-irrelevant` |
| W3, image under membership | $(W, T) \in \Omega$ for every source workspace $W$ | `workspace-not-an-image` |
| W4, kind | as below | `workspace-kind` |
| W5, recorded map | a recorded member map equals $E$ | `workspace-members-mismatch` |

The kinds differ in what W4 requires:

- **factored**: some witness pair lies in $M_A \times \mathrm{mem}(T)$ (some member was derived,
  not only carried over), and every member of $T$ is in the range of $E$ or is declared new;
- **gathered**: the sources are package releases, every member $t$ of $T$ has $(s, t) \in \Lambda$
  for some source $s$, and no witness is needed, since the members' histories continue;
- **merged**: there are at least two source workspaces, and every member of $T$ is in the range of
  $E$ or is declared new.

W3 is the sense in which the workspace relation and the package relations agree: a workspace claim
can exist only where derivations and lineages connect the two memberships, and $E$ is its
explanation. The converse is not required: members may be derived across workspaces that state no
workspace relation.

## Trust

A package repository may declare its evidence policy with [CI provenance
declarations](../reference/qvr/packages.md#declare-provenance). When the
publisher is also the configured index, its release can attest to the
claims it has checked at the source level. When the policy names
endorsers, their accounts write the endorsement records after the claim
is published.

Every succession, derivation, and workspace derivation is a **claim**, held in the repository of
its **author**, the publisher of its targets. Its **parties** are the DIDs that publish a record it
names as a source. For a set $\mathcal{T}$ of trusted index DIDs, a claim is **established** iff it
is consistent and

1. every party other than the author has live, unrevoked evidence: an endorsement in its own
   repository that pins the claim's URI and CID, or an attestation by an index in $\mathcal{T}$
   that pins the claim and stands for that party; and
2. no index in $\mathcal{T}$ has a live, unrevoked attestation disputing the claim.

A claim whose only party is its author is established by consistency alone. An endorsement by an
account that is not a party is ignored. The other states are taken in this order of precedence: a
claim its author revoked is **revoked**; else one that fails a check is **inconsistent**; else one
an index of $\mathcal{T}$ disputes is **disputed**; else, when evidence is missing, one whose every
endorsement was withdrawn is **revoked** and any other is **claimed**. Only established claims
join lineages in resolution, count toward coverage, and drive migration.

Evidence pins a claim by CID, so a claim edited in place loses all its evidence and fails closed.
Withdrawal is a separate revocation record, so nothing a lockfile pins is ever edited.

For a build, $\mathcal{T}$ is the set of atproto indexes the root manifest declares, together with
the Quivers registry when a dependency resolves through it; the package index in a browser trusts
the Quivers registry. A lockfile records each succession a build relies on with the evidence that
established it, and a locked build computes its lineages from those records alone, so a later
revocation changes nothing until the build locks again
([lineages in a build](packages.md#builds)).

## Mapping to PROV-O and SPDX

The relations map onto [PROV-O](https://www.w3.org/TR/prov-o/) and the relationship types of
[SPDX 2.3](https://spdx.github.io/spdx-spec/v2.3.1/relationships-between-SPDX-elements/) for export;
neither is the published form.

| Relation | PROV-O | SPDX 2.3 |
| --- | --- | --- |
| `same`, `renamed` | `wasQuotedFrom` | `COPY_OF` |
| `adapted` | `wasRevisionOf` | `FILE_MODIFIED`, `DESCENDANT_OF` |
| target release of a derivation | `wasDerivedFrom` each source release | `GENERATED_FROM` |
| publication in a lineage | `specializationOf` the lineage | |
| within-version pair | `alternateOf` | `COPY_OF` |
| workspace and member | `Collection`, `hadMember` | `CONTAINS` |
| claim author | `wasAttributedTo` | |

The split between a component's intrinsic identity, its content hash, and the extrinsic fact of
which DID publishes it follows software heritage identifiers [@dicosmo2020referencing]; it is why
a move changes no component's identity.
