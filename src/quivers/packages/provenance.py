"""The provenance of packages and workspaces: the pure relation checks.

Two relations connect publications on atproto. A *succession* says that a
package record under one account and a package record of the same name
under another are one package, so their version histories join into a
*lineage*. A *derivation* says that the exported symbols of some target
releases were taken, renamed, or adapted from the exported symbols of some
source releases (or derived from files at a commit), so histories never
join. A *workspace derivation* relates workspace releases through their
members. This module holds what those claims mean and how they are checked,
with no network access: `quivers.packages.atprovenance` reads and writes the
records and feeds them here.

**Components.** A release's exports are the symbols
`quivers.packages.interface.package_interface` computes. A component is keyed
by content: ``kappa(x) = (kind, identity)`` and its ``body``. Its local name
is the last segment of its path, and its module the path without the name
(without the program and the label, for a site or data parameter).

**Labels are functions of the endpoints** (`label`):

* ``same``: equal kind, identity, body, and local name;
* ``renamed``: equal kind, identity, and body, another local name;
* ``adapted``: equal kind, but identity or body differs; it carries the
  change level the interface diff rules assign (`change_level`);
* no label when the kinds differ: a kind change is a drop plus a new symbol.

**Consistency of a derivation** (`check_derivation`), with the codes it
reports:

* D1 ``provenance-stale-ref``: every release reference (and file source) is live;
* D2 ``provenance-not-author``: every target release is the author's;
* D3 ``provenance-unknown-symbol``: every recorded symbol exists, as recorded;
* D4 ``provenance-label-false``, ``provenance-change-false``,
  ``provenance-kind-change``: every recorded label and change level is the
  computed one;
* D5 ``provenance-hidden-identity``: every content-identical source and target
  pair is related;
* D6 ``provenance-drop-conflict``: no symbol is both dropped and related, in one
  claim or across established claims;
* D7 ``provenance-incomplete``: a source declared complete has every export
  related or dropped, over the union of the established claims about it;
* D8 ``provenance-exports-mismatch``: recorded export counts and digests are
  those of the release.

Record-level checking uses the recorded symbols and counts; source-level
checking is given every release's interface and checks all of D1 to D8.

**Composition** is relational composition of component relations
(`compose`); a composite pair's label is recomputed at its endpoints, so no
label algebra is needed. **Lineages** (`lineages`, `lineage_releases`) are
computed from `Succession` facts, the one data type every consumer of moves
reads. **Establishment** (`establish`) applies the trust rule: a consistent
claim is established when every party other than its author has endorsed it,
or a trusted index attests in its place, and no trusted index disputes it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Literal

import didactic.api as dx

from quivers.packages.atindex import PublishedVersion
from quivers.packages.atnames import SCHEME, package_uri
from quivers.packages.atrepo import JsonObject, JsonValue
from quivers.packages.bump import symbol_change_level
from quivers.packages.index import IndexEntry
from quivers.packages.interface import InterfaceSymbol
from quivers.packages.versions import Version
from quivers.qiec.content_hash import CoreJson, tagged_digest

type Relation = Literal["same", "renamed", "adapted"]
"""The label of a derivation pair, a function of its two symbols."""

type Change = Literal["patch", "minor", "major"]
"""The change level of an ``adapted`` pair."""

type ClaimState = Literal[
    "established", "claimed", "disputed", "revoked", "inconsistent"
]
"""Where a claim stands, in the order displays list them."""

type WorkspaceKind = Literal["factored", "gathered", "merged"]
"""How a workspace release came from its sources."""

type EvidenceKind = Literal["endorsement", "attestation"]
"""What establishes a claim for a party."""

type Verdict = Literal["attests", "disputes"]
"""An index attestation's verdict."""

type MemberVia = Literal["lineage", "derivation"]
"""Why a source member relates to a target member."""

type ProvenanceCode = Literal[
    "provenance-malformed",
    "provenance-stale-ref",
    "provenance-not-author",
    "provenance-unknown-symbol",
    "provenance-label-false",
    "provenance-change-false",
    "provenance-kind-change",
    "provenance-hidden-identity",
    "provenance-drop-conflict",
    "provenance-incomplete",
    "provenance-exports-mismatch",
    "workspace-witness-unestablished",
    "workspace-witness-irrelevant",
    "workspace-not-an-image",
    "workspace-kind",
    "workspace-members-mismatch",
]
"""The code of a failed provenance check."""

type LineageCode = Literal[
    "package-succession-ambiguous",
    "package-succession-cycle",
    "package-succession-collision",
    "succession-name-mismatch",
    "succession-same-account",
    "succession-not-identical",
    "succession-gap",
    "succession-stale-ref",
]
"""The code of a refused succession or lineage."""

RELATIONS: tuple[Relation, ...] = ("same", "renamed", "adapted")
"""Every derivation label."""

CHANGES: tuple[Change, ...] = ("patch", "minor", "major")
"""Every change level of an adapted pair, ascending."""

CLAIM_STATES: tuple[ClaimState, ...] = (
    "established",
    "claimed",
    "disputed",
    "revoked",
    "inconsistent",
)
"""Every claim state, in display order."""

EXPORTS_TAG = "provenance-exports"
"""The digest tag of a release's export set."""

_NESTED_KINDS = ("site:", "data:")
"""Symbol kinds whose path nests a label under a program."""


# -- references and components --------------------------------------------------


def did_of(uri: str) -> str:
    """The DID (or handle) an AT-URI's authority names.

    Parameters
    ----------
    uri : str
        ``at://<authority>/<collection>/<rkey>``.

    Returns
    -------
    str
        The authority.

    Raises
    ------
    ValueError
        If the URI is not an ``at://`` URI.
    """
    if not uri.startswith(SCHEME):
        raise ValueError(f"{uri} is not an AT-URI")
    return uri.removeprefix(SCHEME).partition("/")[0]


def collection_of(uri: str) -> str:
    """The collection an AT-URI names.

    Parameters
    ----------
    uri : str
        ``at://<authority>/<collection>/<rkey>``.

    Returns
    -------
    str
        The collection NSID.
    """
    return uri.removeprefix(SCHEME).split("/")[1]


def rkey_of(uri: str) -> str:
    """The record key an AT-URI names.

    Parameters
    ----------
    uri : str
        ``at://<authority>/<collection>/<rkey>``.

    Returns
    -------
    str
        The record key.
    """
    return uri.removeprefix(SCHEME).split("/", 2)[2]


class StrongRef(dx.Model):
    """A record pinned by AT-URI and CID.

    Attributes
    ----------
    uri : str
        The record's AT-URI.
    cid : str
        The CID the reference pins.
    """

    uri: str
    cid: str

    def live(self, records: Mapping[str, str]) -> bool:
        """Whether the record at the URI still has the pinned CID.

        Parameters
        ----------
        records : Mapping[str, str]
            The current CID of each record by URI; a URI absent from it has
            no record (it was deleted).

        Returns
        -------
        bool
            Whether the reference is live.
        """
        return records.get(self.uri) == self.cid

    def to_json(self) -> JsonObject:
        """The reference as a ``com.atproto.repo.strongRef`` value.

        Returns
        -------
        JsonObject
            ``{"uri": ..., "cid": ...}``.
        """
        return {"uri": self.uri, "cid": self.cid}


def module_of(path: str, kind: str) -> str:
    """The module that exposes a symbol.

    Parameters
    ----------
    path : str
        The symbol's path.
    kind : str
        Its kind; a site or data parameter (``site:*``, ``data:*``) nests its
        label under its program's name.

    Returns
    -------
    str
        The path without the name (and the program, for a nested symbol).
    """
    segments = path.split(".")
    drop = 2 if kind.startswith(_NESTED_KINDS) else 1
    return ".".join(segments[:-drop])


class Export(dx.Model):
    """One exported symbol, keyed by content.

    Attributes
    ----------
    path : str
        How dependents spell it.
    kind : str
        Its kind (`quivers.packages.interface.InterfaceSymbol.kind`).
    identity : str
        Its rename-stable identity.
    body : str
        Its whole content hash.
    """

    path: str
    kind: str
    identity: str
    body: str

    @classmethod
    def of(cls, symbol: InterfaceSymbol) -> Export:
        """The export of an interface symbol.

        Parameters
        ----------
        symbol : InterfaceSymbol
            The symbol.

        Returns
        -------
        Export
            Its path, kind, identity, and body.
        """
        return cls(
            path=symbol.path,
            kind=symbol.kind,
            identity=symbol.identity,
            body=symbol.body,
        )

    @property
    def key(self) -> tuple[str, str]:
        """``kappa``: the kind and the identity.

        Returns
        -------
        tuple[str, str]
            ``(kind, identity)``.
        """
        return (self.kind, self.identity)

    @property
    def local_name(self) -> str:
        """``lambda``: the last segment of the path.

        Returns
        -------
        str
            The local name, or a site's or data parameter's label.
        """
        return self.path.rpartition(".")[2]

    @property
    def module(self) -> str:
        """``mu``: the exposing module.

        Returns
        -------
        str
            `module_of` the path and kind.
        """
        return module_of(self.path, self.kind)

    def identical(self, other: Export) -> bool:
        """Whether two exports are content-identical (equal key and body).

        Parameters
        ----------
        other : Export
            The other export.

        Returns
        -------
        bool
            ``kappa`` and ``beta`` are equal.
        """
        return self.key == other.key and self.body == other.body


class ExportDigest(dx.Model):
    """The size and digest of a release's export set.

    Attributes
    ----------
    count : int
        The number of exports.
    digest : str
        The tagged digest `EXPORTS_TAG` of the sorted lines
        ``kind NUL identity NUL body NUL path``.
    """

    count: int
    digest: str


def export_digest(exports: Iterable[Export]) -> ExportDigest:
    """The digest a claim records for a release's exports.

    Parameters
    ----------
    exports : Iterable[Export]
        The release's exports.

    Returns
    -------
    ExportDigest
        Their count and digest.
    """
    lines: list[CoreJson] = []
    lines.extend(
        sorted(
            "\0".join((item.kind, item.identity, item.body, item.path))
            for item in exports
        )
    )
    return ExportDigest(count=len(lines), digest=tagged_digest(EXPORTS_TAG, lines))


def label(source: Export, target: Export) -> Relation | None:
    """The label of a pair, computed from its endpoints.

    Parameters
    ----------
    source : Export
        The source symbol.
    target : Export
        The target symbol.

    Returns
    -------
    Relation | None
        ``same``, ``renamed``, or ``adapted``; ``None`` when the kinds
        differ, which makes the pair no derivation pair.
    """
    if source.kind != target.kind:
        return None
    if source.identical(target):
        return "same" if source.local_name == target.local_name else "renamed"
    return "adapted"


def change_level(source: InterfaceSymbol, target: InterfaceSymbol) -> Change:
    """The change level of an adapted pair.

    Parameters
    ----------
    source : InterfaceSymbol
        The source symbol.
    target : InterfaceSymbol
        The target symbol, of the same kind.

    Returns
    -------
    Change
        The level `quivers.packages.bump.symbol_change_level` assigns.

    Raises
    ------
    ValueError
        If the pair is not adapted (its kinds differ, or it is
        content-identical).
    """
    relation = label(Export.of(source), Export.of(target))
    if relation != "adapted":
        raise ValueError(
            f"{source.path} -> {target.path} is {relation or 'a kind change'}, "
            "not adapted; only an adapted pair has a change level"
        )
    level = symbol_change_level(source, target)
    if level == "none":
        raise ValueError(f"{source.path} -> {target.path}: no change to classify")
    return level


# -- claims ------------------------------------------------------------------------


class ClaimRelease(dx.Model):
    """A release a derivation relates.

    Attributes
    ----------
    ref : StrongRef
        The version (or workspace release) record.
    name : str
        The package's name.
    version : str
        The version.
    exports : ExportDigest | None
        The recorded size and digest of its exports, when recorded.
    """

    ref: StrongRef
    name: str
    version: str
    exports: ExportDigest | None = None


class Symbol(dx.Model):
    """A symbol as a claim records it.

    Attributes
    ----------
    release : int
        The index of its release in the claim's sources (for a source
        symbol) or targets (for a target symbol).
    path : str
        Its path.
    kind : str
        Its kind.
    identity : str
        Its identity.
    body : str
        Its body.
    """

    release: int
    path: str
    kind: str
    identity: str
    body: str

    @property
    def export(self) -> Export:
        """The recorded export.

        Returns
        -------
        Export
            The path, kind, identity, and body.
        """
        return Export(
            path=self.path, kind=self.kind, identity=self.identity, body=self.body
        )

    @classmethod
    def of(cls, release: int, export: Export) -> Symbol:
        """Record an export of the release at an index.

        Parameters
        ----------
        release : int
            The release's index in the claim's sources or targets.
        export : Export
            The export.

        Returns
        -------
        Symbol
            The recorded symbol.
        """
        return cls(
            release=release,
            path=export.path,
            kind=export.kind,
            identity=export.identity,
            body=export.body,
        )


class Pair(dx.Model):
    """One pair of a derivation's relation.

    Attributes
    ----------
    source : Symbol
        The source symbol.
    target : Symbol
        The target symbol.
    relation : Relation
        The recorded label.
    change : Change | None
        For ``adapted``, the recorded change level.
    note : str
        The author's note.
    """

    source: Symbol
    target: Symbol
    relation: Relation
    change: Change | None = None
    note: str = ""


class Drop(dx.Model):
    """A source symbol the targets do not carry on.

    Attributes
    ----------
    symbol : Symbol
        The dropped source symbol.
    reason : str
        Why.
    superseded_by : tuple[Symbol, ...]
        Target symbols that take over its role without deriving from it (a
        declaration of another kind, for instance). They relate nothing.
    """

    symbol: Symbol
    reason: str
    superseded_by: tuple[Symbol, ...] = ()


class FileSource(dx.Model):
    """A file at a commit that target symbols were derived from.

    Attributes
    ----------
    git : str
        The repository URL.
    commit : str
        The full commit SHA.
    path : str
        The file's path at the commit.
    blob : str
        The file's git blob id at the commit.
    anchor : str
        A symbol or heading in the file, for readers.
    """

    git: str
    commit: str
    path: str
    blob: str
    anchor: str = ""

    @property
    def key(self) -> str:
        """The file's display key, ``git@commit:path``.

        Returns
        -------
        str
            The key.
        """
        return f"{self.git}@{self.commit}:{self.path}"


class FromFile(dx.Model):
    """A target symbol derived from a file source.

    Attributes
    ----------
    file : int
        The index of the file in the claim's file sources.
    target : Symbol
        The target symbol.
    note : str
        The author's note.
    """

    file: int
    target: Symbol
    note: str = ""


class Derivation(dx.Model):
    """A derivation claim.

    Attributes
    ----------
    claim : StrongRef
        The claim record.
    author : str
        The DID whose repository holds it.
    sources : tuple[ClaimRelease, ...]
        The source releases.
    targets : tuple[ClaimRelease, ...]
        The target releases, the author's.
    pairs : tuple[Pair, ...]
        The relation.
    dropped : tuple[Drop, ...]
        Dropped source symbols.
    complete : tuple[int, ...]
        Indexes of the sources declared complete.
    file_sources : tuple[FileSource, ...]
        Files the targets were derived from.
    from_files : tuple[FromFile, ...]
        Target symbols derived from those files.
    note : str
        The author's note.
    """

    claim: StrongRef
    author: str
    sources: tuple[ClaimRelease, ...] = ()
    targets: tuple[ClaimRelease, ...] = ()
    pairs: tuple[Pair, ...] = ()
    dropped: tuple[Drop, ...] = ()
    complete: tuple[int, ...] = ()
    file_sources: tuple[FileSource, ...] = ()
    from_files: tuple[FromFile, ...] = ()
    note: str = ""

    def source_uri(self, index: int) -> str:
        """The record URI of a source release.

        Parameters
        ----------
        index : int
            The release's index in `sources`.

        Returns
        -------
        str
            Its AT-URI.
        """
        return self.sources[index].ref.uri

    def target_uri(self, index: int) -> str:
        """The record URI of a target release.

        Parameters
        ----------
        index : int
            The release's index in `targets`.

        Returns
        -------
        str
            Its AT-URI.
        """
        return self.targets[index].ref.uri

    def parties(self) -> tuple[str, ...]:
        """The accounts other than the author whose releases it uses as sources.

        Returns
        -------
        tuple[str, ...]
            Their DIDs, sorted. A file source has no party.
        """
        return tuple(
            sorted({did_of(item.ref.uri) for item in self.sources} - {self.author})
        )


class Problem(dx.Model):
    """A failed check.

    Attributes
    ----------
    code : ProvenanceCode
        What failed.
    message : str
        What, naming the records and symbols involved.
    """

    code: ProvenanceCode
    message: str

    def render(self) -> str:
        """The problem as one line.

        Returns
        -------
        str
            ``<code>: <message>``.
        """
        return f"{self.code}: {self.message}"


class Coverage(dx.Model):
    """What the established claims about one source release account for.

    Attributes
    ----------
    release : StrongRef
        The source release.
    covered : tuple[str, ...]
        The paths related or dropped, sorted.
    total : int
        The number of exports.
    unaccounted : tuple[str, ...]
        The exports neither related nor dropped, sorted (known only when
        the export set is).
    """

    release: StrongRef
    covered: tuple[str, ...]
    total: int
    unaccounted: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        """Whether every export is accounted for.

        Returns
        -------
        bool
            Whether the covered paths number the exports.
        """
        return len(self.covered) == self.total and not self.unaccounted

    @property
    def fraction(self) -> float:
        """The share of exports accounted for.

        Returns
        -------
        float
            ``|covered| / total``; 1 for a release with no exports.
        """
        return 1.0 if self.total == 0 else len(self.covered) / self.total


def _source_paths(claim: Derivation, release: StrongRef) -> tuple[set[str], set[str]]:
    """The related and the dropped paths a claim records for one source release."""
    indexes = {index for index, item in enumerate(claim.sources) if item.ref == release}
    related = {
        pair.source.path for pair in claim.pairs if pair.source.release in indexes
    }
    dropped = {
        drop.symbol.path for drop in claim.dropped if drop.symbol.release in indexes
    }
    return related, dropped


def coverage(
    release: StrongRef,
    claims: Iterable[Derivation],
    *,
    exports: Iterable[Export] | None = None,
    count: int | None = None,
) -> Coverage:
    """Coverage of a source release over the union of claims about it.

    Parameters
    ----------
    release : StrongRef
        The source release.
    claims : Iterable[Derivation]
        The established claims (any claim not naming the release as a source
        contributes nothing).
    exports : Iterable[Export] | None
        The release's exports, for source-level coverage with the list of
        unaccounted symbols.
    count : int | None
        The recorded export count, for record-level coverage; ignored when
        ``exports`` is given.

    Returns
    -------
    Coverage
        The covered paths and, when the exports are known, the unaccounted
        ones.

    Raises
    ------
    ValueError
        If neither the exports nor a count is given.
    """
    covered: set[str] = set()
    for claim in claims:
        related, dropped = _source_paths(claim, release)
        covered |= related | dropped
    if exports is not None:
        paths = {item.path for item in exports}
        return Coverage(
            release=release,
            covered=tuple(sorted(covered & paths)),
            total=len(paths),
            unaccounted=tuple(sorted(paths - covered)),
        )
    if count is None:
        raise ValueError(f"coverage of {release.uri} needs its exports or a count")
    return Coverage(release=release, covered=tuple(sorted(covered)), total=count)


def _symbols(claim: Derivation) -> Iterable[tuple[str, Symbol]]:
    """Every recorded symbol with its side (``source`` or ``target``)."""
    for pair in claim.pairs:
        yield "source", pair.source
        yield "target", pair.target
    for drop in claim.dropped:
        yield "source", drop.symbol
        for successor in drop.superseded_by:
            yield "target", successor
    for derived in claim.from_files:
        yield "target", derived.target


def _structure(claim: Derivation) -> list[Problem]:
    problems: list[Problem] = []
    if not claim.sources and not claim.file_sources:
        problems.append(
            Problem(
                code="provenance-malformed",
                message=f"{claim.claim.uri} names no source release and no source file",
            )
        )
    if not claim.targets:
        problems.append(
            Problem(
                code="provenance-malformed",
                message=f"{claim.claim.uri} names no target",
            )
        )
    sides = {"source": len(claim.sources), "target": len(claim.targets)}
    for side, symbol in _symbols(claim):
        if not 0 <= symbol.release < sides[side]:
            problems.append(
                Problem(
                    code="provenance-malformed",
                    message=f"{symbol.path} names {side} release {symbol.release}, "
                    f"but the claim has {sides[side]}",
                )
            )
    for index in claim.complete:
        if not 0 <= index < len(claim.sources):
            problems.append(
                Problem(
                    code="provenance-malformed",
                    message=f"complete names source {index}, but the claim has "
                    f"{len(claim.sources)}",
                )
            )
    for derived in claim.from_files:
        if not 0 <= derived.file < len(claim.file_sources):
            problems.append(
                Problem(
                    code="provenance-malformed",
                    message=f"{derived.target.path} names file {derived.file}, but the "
                    f"claim has {len(claim.file_sources)}",
                )
            )
    return problems


def _pair_name(pair: Pair) -> str:
    return f"{pair.source.path} -> {pair.target.path}"


def check_derivation(
    claim: Derivation,
    *,
    records: Mapping[str, str],
    interfaces: Mapping[str, tuple[InterfaceSymbol, ...]] | None = None,
    blobs: Mapping[str, str] | None = None,
    others: Iterable[Derivation] = (),
) -> tuple[Problem, ...]:
    """Check a derivation claim, at record level or at source level.

    Parameters
    ----------
    claim : Derivation
        The claim.
    records : Mapping[str, str]
        The current CID of each record by URI (D1); every release the claim
        references must be in it to be live.
    interfaces : Mapping[str, tuple[InterfaceSymbol, ...]] | None
        For source-level checking, every source and target release's
        interface by the release record's URI. ``None`` checks at record
        level.
    blobs : Mapping[str, str] | None
        For source-level checking of file sources, the blob id each file
        has at its commit, by `FileSource.key`; a file absent from it does
        not exist at the commit.
    others : Iterable[Derivation]
        The other established claims, for drop conflicts and coverage over
        their union (D6, D7).

    Returns
    -------
    tuple[Problem, ...]
        Every failed check; empty when the claim is consistent.

    Raises
    ------
    ValueError
        If ``interfaces`` is given but lacks a release of the claim.
    """
    problems = _structure(claim)
    if problems:
        return tuple(problems)
    releases = (*claim.sources, *claim.targets)
    # D1
    for item in releases:
        if not item.ref.live(records):
            problems.append(
                Problem(
                    code="provenance-stale-ref",
                    message=f"{item.ref.uri} is not the record {item.ref.cid} the claim "
                    "pins",
                )
            )
    if blobs is not None:
        for source in claim.file_sources:
            found = blobs.get(source.key)
            if found != source.blob:
                problems.append(
                    Problem(
                        code="provenance-stale-ref",
                        message=f"{source.key} is "
                        + (f"blob {found}" if found else "absent")
                        + f", not the blob {source.blob} the claim pins",
                    )
                )
    # D2
    for item in claim.targets:
        if did_of(item.ref.uri) != claim.author:
            problems.append(
                Problem(
                    code="provenance-not-author",
                    message=f"target {item.ref.uri} is not published by the claim's "
                    f"author {claim.author}",
                )
            )
    computed: dict[tuple[str, int], dict[str, InterfaceSymbol]] = {}
    if interfaces is not None:
        for side, group in (("source", claim.sources), ("target", claim.targets)):
            for index, item in enumerate(group):
                if item.ref.uri not in interfaces:
                    raise ValueError(f"no interface given for {item.ref.uri}")
                computed[(side, index)] = {
                    symbol.path: symbol for symbol in interfaces[item.ref.uri]
                }
        # D3
        for side, symbol in _symbols(claim):
            found = computed[(side, symbol.release)].get(symbol.path)
            if found is None or Export.of(found) != symbol.export:
                problems.append(
                    Problem(
                        code="provenance-unknown-symbol",
                        message=f"{side} {symbol.path} "
                        + (
                            "is not an export of its release"
                            if found is None
                            else "is recorded with another kind, identity, or body "
                            "than its release computes"
                        ),
                    )
                )
        # D8
        for side, group in (("source", claim.sources), ("target", claim.targets)):
            for index, item in enumerate(group):
                if item.exports is None:
                    continue
                actual = export_digest(
                    Export.of(symbol) for symbol in computed[(side, index)].values()
                )
                if actual != item.exports:
                    problems.append(
                        Problem(
                            code="provenance-exports-mismatch",
                            message=f"{item.ref.uri} records {item.exports.count} exports "
                            f"with digest {item.exports.digest}; it has {actual.count} "
                            f"with digest {actual.digest}",
                        )
                    )
    # D4
    for pair in claim.pairs:
        computed_label = label(pair.source.export, pair.target.export)
        if computed_label is None:
            problems.append(
                Problem(
                    code="provenance-kind-change",
                    message=f"{_pair_name(pair)} relates a {pair.source.kind} to a "
                    f"{pair.target.kind}; a kind change is a drop and a new symbol",
                )
            )
            continue
        if computed_label != pair.relation:
            problems.append(
                Problem(
                    code="provenance-label-false",
                    message=f"{_pair_name(pair)} is recorded {pair.relation}; its "
                    f"endpoints make it {computed_label}",
                )
            )
            continue
        if pair.relation != "adapted":
            if pair.change is not None:
                problems.append(
                    Problem(
                        code="provenance-change-false",
                        message=f"{_pair_name(pair)} is {pair.relation} and records a "
                        f"change level {pair.change}",
                    )
                )
            continue
        expected: Change | None = None
        if interfaces is not None:
            expected = change_level(
                computed[("source", pair.source.release)][pair.source.path],
                computed[("target", pair.target.release)][pair.target.path],
            )
        if pair.change is None or (expected is not None and pair.change != expected):
            problems.append(
                Problem(
                    code="provenance-change-false",
                    message=f"{_pair_name(pair)} records "
                    + (f"change {pair.change}" if pair.change else "no change level")
                    + (f"; the interface diff makes it {expected}" if expected else ""),
                )
            )
    # D5
    related = {
        (pair.source.release, pair.source.path, pair.target.release, pair.target.path)
        for pair in claim.pairs
    }
    if interfaces is not None:
        source_universe = [
            (index, Export.of(symbol))
            for (side, index), table in computed.items()
            if side == "source"
            for symbol in table.values()
        ]
        target_universe = [
            (index, Export.of(symbol))
            for (side, index), table in computed.items()
            if side == "target"
            for symbol in table.values()
        ]
    else:
        source_universe = sorted(
            {
                (symbol.release, symbol.export)
                for side, symbol in _symbols(claim)
                if side == "source"
            },
            key=lambda item: (item[0], item[1].path),
        )
        target_universe = sorted(
            {
                (symbol.release, symbol.export)
                for side, symbol in _symbols(claim)
                if side == "target"
            },
            key=lambda item: (item[0], item[1].path),
        )
    by_content: dict[tuple[str, str, str], list[tuple[int, Export]]] = {}
    for index, export in target_universe:
        by_content.setdefault((*export.key, export.body), []).append((index, export))
    for source_index, source in source_universe:
        for target_index, target in by_content.get((*source.key, source.body), ()):
            if (source_index, source.path, target_index, target.path) not in related:
                problems.append(
                    Problem(
                        code="provenance-hidden-identity",
                        message=f"{source.path} and {target.path} are content-identical "
                        f"({label(source, target)}) but the claim does not relate them",
                    )
                )
    # D6
    for index, item in enumerate(claim.sources):
        related_paths, dropped_paths = _source_paths(claim, item.ref)
        for path in sorted(related_paths & dropped_paths):
            problems.append(
                Problem(
                    code="provenance-drop-conflict",
                    message=f"{path} of {item.ref.uri} is both dropped and related",
                )
            )
        for other in others:
            if other.claim == claim.claim:
                continue
            other_related, other_dropped = _source_paths(other, item.ref)
            for path in sorted(
                (related_paths & other_dropped) | (dropped_paths & other_related)
            ):
                problems.append(
                    Problem(
                        code="provenance-drop-conflict",
                        message=f"{path} of {item.ref.uri} is dropped in one claim and "
                        f"related in the other ({other.claim.uri})",
                    )
                )
    # D7
    union = [claim, *(other for other in others if other.claim != claim.claim)]
    for index in sorted(set(claim.complete)):
        item = claim.sources[index]
        if interfaces is not None:
            found = coverage(
                item.ref,
                union,
                exports=[
                    Export.of(symbol) for symbol in computed[("source", index)].values()
                ],
            )
        elif item.exports is not None:
            found = coverage(item.ref, union, count=item.exports.count)
        else:
            problems.append(
                Problem(
                    code="provenance-incomplete",
                    message=f"source {index} ({item.ref.uri}) is declared complete "
                    "without a recorded export count",
                )
            )
            continue
        if not found.complete:
            problems.append(
                Problem(
                    code="provenance-incomplete",
                    message=f"source {index} ({item.ref.uri}) is declared complete; "
                    f"{len(found.covered)} of {found.total} exports are accounted for"
                    + (
                        ": unaccounted " + ", ".join(found.unaccounted)
                        if found.unaccounted
                        else ""
                    ),
                )
            )
    return tuple(problems)


def infer_pairs(
    sources: tuple[tuple[InterfaceSymbol, ...], ...],
    targets: tuple[tuple[InterfaceSymbol, ...], ...],
) -> tuple[Pair, ...]:
    """Every pair D5 makes obligatory: content-identical source and target symbols.

    Parameters
    ----------
    sources : tuple[tuple[InterfaceSymbol, ...], ...]
        The source releases' interfaces, in claim order.
    targets : tuple[tuple[InterfaceSymbol, ...], ...]
        The target releases' interfaces, in claim order.

    Returns
    -------
    tuple[Pair, ...]
        One ``same`` or ``renamed`` pair per content-identical pair, by source
        then target path.
    """
    by_content: dict[tuple[str, str, str], list[tuple[int, Export]]] = {}
    for index, interface in enumerate(targets):
        for symbol in interface:
            export = Export.of(symbol)
            by_content.setdefault((*export.key, export.body), []).append(
                (index, export)
            )
    pairs: list[Pair] = []
    for source_index, interface in enumerate(sources):
        for symbol in interface:
            source = Export.of(symbol)
            for target_index, target in by_content.get((*source.key, source.body), ()):
                relation = label(source, target)
                assert relation in ("same", "renamed")
                pairs.append(
                    Pair(
                        source=Symbol.of(source_index, source),
                        target=Symbol.of(target_index, target),
                        relation=relation,
                    )
                )
    return tuple(
        sorted(
            pairs,
            key=lambda pair: (
                pair.source.release,
                pair.source.path,
                pair.target.release,
                pair.target.path,
            ),
        )
    )


# -- composition and induced relations --------------------------------------------


class Component(dx.Model):
    """An export of one release: an element of the component universe.

    Attributes
    ----------
    release : str
        The release record's AT-URI.
    export : Export
        The export.
    """

    release: str
    export: Export


type ComponentRelation = frozenset[tuple[Component, Component]]
"""A relation between components (a jointly monic span)."""


class LabelledPair(dx.Model):
    """A pair of a component relation with its label at the endpoints.

    Attributes
    ----------
    source : Component
        The source component.
    target : Component
        The target component.
    relation : Relation | None
        `label` of the two exports; ``None`` for a kind change.
    """

    source: Component
    target: Component
    relation: Relation | None


def claim_relation(claim: Derivation) -> ComponentRelation:
    """A derivation's relation over its components.

    Parameters
    ----------
    claim : Derivation
        The claim.

    Returns
    -------
    ComponentRelation
        One pair per recorded pair, keyed by the releases' URIs.
    """
    return frozenset(
        (
            Component(
                release=claim.source_uri(pair.source.release),
                export=pair.source.export,
            ),
            Component(
                release=claim.target_uri(pair.target.release),
                export=pair.target.export,
            ),
        )
        for pair in claim.pairs
    )


def version_relation(
    old_release: str,
    old: Iterable[Export],
    new_release: str,
    new: Iterable[Export],
    renames: Mapping[str, str],
) -> ComponentRelation:
    """The version relation between consecutive releases of one lineage.

    Parameters
    ----------
    old_release : str
        The earlier release's URI.
    old : Iterable[Export]
        Its exports.
    new_release : str
        The later release's URI.
    new : Iterable[Export]
        Its exports.
    renames : Mapping[str, str]
        Old path to new path, as `DependencyLens.between` finds them.

    Returns
    -------
    ComponentRelation
        Pairs of equal path and kind, and the renamed pairs.
    """
    by_path = {item.path: item for item in new}
    pairs: set[tuple[Component, Component]] = set()
    for item in old:
        for path in (item.path, renames.get(item.path)):
            if path is None:
                continue
            counterpart = by_path.get(path)
            if counterpart is None:
                continue
            if path == item.path and counterpart.kind != item.kind:
                continue
            pairs.add(
                (
                    Component(release=old_release, export=item),
                    Component(release=new_release, export=counterpart),
                )
            )
    return frozenset(pairs)


def compose(*relations: ComponentRelation) -> ComponentRelation:
    """Relational composition along a path of relations.

    Parameters
    ----------
    *relations : ComponentRelation
        The steps, in order.

    Returns
    -------
    ComponentRelation
        ``{(a, c) : exists b. (a, b) in R1 and (b, c) in R2}``, iterated; the
        identity on nothing for no steps.
    """
    if not relations:
        return frozenset()
    result = relations[0]
    for step in relations[1:]:
        forward: dict[Component, set[Component]] = {}
        for middle, end in step:
            forward.setdefault(middle, set()).add(end)
        result = frozenset(
            (start, end) for start, middle in result for end in forward.get(middle, ())
        )
    return result


def labelled(relation: ComponentRelation) -> tuple[LabelledPair, ...]:
    """A relation's pairs with their labels recomputed at the endpoints.

    Parameters
    ----------
    relation : ComponentRelation
        The relation (a composite, typically).

    Returns
    -------
    tuple[LabelledPair, ...]
        Each pair and its label, sorted by source then target.
    """
    return tuple(
        LabelledPair(
            source=source, target=target, relation=label(source.export, target.export)
        )
        for source, target in sorted(
            relation,
            key=lambda pair: (
                pair[0].release,
                pair[0].export.path,
                pair[1].release,
                pair[1].export.path,
            ),
        )
    )


class Trace(dx.Model):
    """Where one component goes along a path of relations.

    Attributes
    ----------
    component : Component
        The starting component.
    images : tuple[Component, ...]
        Its composite images.
    lost_at : int | None
        The index of the first step at which it had no image (dropped or
        unaccounted there), or ``None`` when it reaches the end.
    """

    component: Component
    images: tuple[Component, ...]
    lost_at: int | None = None


def trace(
    domain: Iterable[Component], *relations: ComponentRelation
) -> tuple[Trace, ...]:
    """Follow components along a path of relations, reporting gaps.

    Parameters
    ----------
    domain : Iterable[Component]
        The starting components.
    *relations : ComponentRelation
        The steps, in order.

    Returns
    -------
    tuple[Trace, ...]
        One trace per component, sorted by release and path. A component
        is covered by the composite iff its trace has images.
    """
    traces: list[Trace] = []
    for component in sorted(domain, key=lambda item: (item.release, item.export.path)):
        frontier = {component}
        lost: int | None = None
        for index, step in enumerate(relations):
            frontier = {end for start, end in step if start in frontier}
            if not frontier:
                lost = index
                break
        traces.append(
            Trace(
                component=component,
                images=tuple(
                    sorted(frontier, key=lambda item: (item.release, item.export.path))
                ),
                lost_at=lost,
            )
        )
    return tuple(traces)


class ReleasePair(dx.Model):
    """A pair of releases a relation connects.

    Attributes
    ----------
    source : str
        The source release record's AT-URI.
    target : str
        The target release record's AT-URI.
    """

    source: str
    target: str


class ModuleRef(dx.Model):
    """A module of one release.

    Attributes
    ----------
    release : str
        The release record's AT-URI.
    module : str
        The module path.
    """

    release: str
    module: str


def package_projection(relation: ComponentRelation) -> frozenset[ReleasePair]:
    """The release pairs a component relation connects.

    Parameters
    ----------
    relation : ComponentRelation
        The relation.

    Returns
    -------
    frozenset[ReleasePair]
        ``pi(R)``: the (source release, target release) pairs.
    """
    return frozenset(
        ReleasePair(source=source.release, target=target.release)
        for source, target in relation
    )


def module_projection(
    relation: ComponentRelation,
) -> frozenset[tuple[ModuleRef, ModuleRef]]:
    """The module pairs a component relation connects.

    Parameters
    ----------
    relation : ComponentRelation
        The relation.

    Returns
    -------
    frozenset[tuple[ModuleRef, ModuleRef]]
        ``M(R)``: pairs of (release, module).
    """
    return frozenset(
        (
            ModuleRef(release=source.release, module=source.export.module),
            ModuleRef(release=target.release, module=target.export.module),
        )
        for source, target in relation
    )


def identical_modules(
    pairs: Iterable[tuple[ModuleRef, ModuleRef]], cores: Mapping[ModuleRef, str]
) -> frozenset[tuple[ModuleRef, ModuleRef]]:
    """The module pairs whose ``core`` pins are equal: every declaration is the same.

    Parameters
    ----------
    pairs : Iterable[tuple[ModuleRef, ModuleRef]]
        Module pairs, typically `module_projection` of a claim.
    cores : Mapping[ModuleRef, str]
        Each module's ``core`` pin, from its release's version record.

    Returns
    -------
    frozenset[tuple[ModuleRef, ModuleRef]]
        The pairs whose two pins are known and equal.
    """
    return frozenset(
        (source, target)
        for source, target in pairs
        if source in cores and cores.get(source) == cores.get(target)
    )


# -- successions and lineages -------------------------------------------------------


class LineageError(ValueError):
    """A succession or lineage that cannot be accepted.

    Parameters
    ----------
    code : LineageCode
        What was refused.
    message : str
        Why, naming the records.
    """

    def __init__(self, code: LineageCode, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code: LineageCode = code


class Evidence(dx.Model):
    """What establishes a claim for one party.

    Attributes
    ----------
    kind : EvidenceKind
        An endorsement by the party, or an index's attestation standing for
        it.
    uri : str
        The evidence record's AT-URI.
    cid : str
        Its CID.
    party : str
        The DID it stands for.
    """

    kind: EvidenceKind
    uri: str
    cid: str
    party: str


class WithinVersionPair(dx.Model):
    """A predecessor's release and the successor's release of the same version.

    Attributes
    ----------
    predecessor : StrongRef
        The predecessor's release.
    successor : StrongRef
        The successor's release, content-identical to it.
    """

    predecessor: StrongRef
    successor: StrongRef


class Succession(dx.Model):
    """An established succession between two publications.

    This is the only shape in which moves reach lineages, resolution,
    lockfiles, displays, and the index: how a succession is represented on
    the network and what establishes it is the business of
    `quivers.packages.atprovenance.successions` alone.

    Attributes
    ----------
    claim : StrongRef
        The record that states it.
    predecessor : str
        The predecessor publication's AT-URI.
    successor : str
        The successor publication's AT-URI.
    carried : tuple[StrongRef, ...]
        The predecessor's releases in the lineage.
    pairs : tuple[WithinVersionPair, ...]
        Within-version pairs.
    evidence : tuple[Evidence, ...]
        What established it.
    """

    claim: StrongRef
    predecessor: str
    successor: str
    carried: tuple[StrongRef, ...] = ()
    pairs: tuple[WithinVersionPair, ...] = ()
    evidence: tuple[Evidence, ...] = ()


def publication_name(uri: str) -> tuple[str, str]:
    """The collection and name of a package or workspace record.

    Parameters
    ----------
    uri : str
        The publication's AT-URI.

    Returns
    -------
    tuple[str, str]
        Its collection and record key (the name).
    """
    return collection_of(uri), rkey_of(uri)


def check_succession_ends(predecessor: str, successor: str) -> None:
    """Refuse a succession between publications that cannot be one package.

    Parameters
    ----------
    predecessor : str
        The predecessor publication's AT-URI.
    successor : str
        The successor publication's AT-URI.

    Raises
    ------
    LineageError
        ``succession-name-mismatch`` if the collections or names differ,
        ``succession-same-account`` if one account publishes both.
    """
    if publication_name(predecessor) != publication_name(successor):
        raise LineageError(
            "succession-name-mismatch",
            f"{predecessor} and {successor} are not records of one collection and "
            "name; a succession joins two publications of the same name",
        )
    if did_of(predecessor) == did_of(successor):
        raise LineageError(
            "succession-same-account",
            f"{predecessor} and {successor} are published by one account; a "
            "succession joins publications of two accounts",
        )


class Lineage(dx.Model):
    """The publications that established successions join into one package.

    Attributes
    ----------
    publications : tuple[str, ...]
        The chain ``p0 -> p1 -> ... -> pk``, oldest first.
    successions : tuple[Succession, ...]
        The successions joining consecutive publications.
    """

    publications: tuple[str, ...]
    successions: tuple[Succession, ...] = ()

    @property
    def head(self) -> str:
        """The newest publication, ``pk``.

        Returns
        -------
        str
            Its AT-URI.
        """
        return self.publications[-1]

    def holds(self, publication: str) -> bool:
        """Whether a publication belongs to the lineage.

        Parameters
        ----------
        publication : str
            The publication's AT-URI.

        Returns
        -------
        bool
            Whether it is one of `publications`.
        """
        return publication in self.publications


def lineages(successions: Iterable[Succession]) -> tuple[Lineage, ...]:
    """Join publications into lineages along established successions.

    Parameters
    ----------
    successions : Iterable[Succession]
        Established successions.

    Returns
    -------
    tuple[Lineage, ...]
        One lineage per chain of two or more publications, by head.

    Raises
    ------
    LineageError
        ``package-succession-ambiguous`` when a publication has two
        successors or two predecessors (naming both claims);
        ``package-succession-cycle`` when the successions form a cycle;
        the errors of `check_succession_ends`.
    """
    after: dict[str, Succession] = {}
    before: dict[str, Succession] = {}
    for succession in successions:
        check_succession_ends(succession.predecessor, succession.successor)
        for table, key, role in (
            (after, succession.predecessor, "successors"),
            (before, succession.successor, "predecessors"),
        ):
            seen = table.get(key)
            if seen is not None and seen.claim != succession.claim:
                raise LineageError(
                    "package-succession-ambiguous",
                    f"{key} has two established {role}: {seen.claim.uri} and "
                    f"{succession.claim.uri}",
                )
            table[key] = succession
    found: list[Lineage] = []
    visited: set[str] = set()
    for start in sorted(set(after) - set(before)):
        chain = [start]
        steps: list[Succession] = []
        while chain[-1] in after:
            step = after[chain[-1]]
            steps.append(step)
            chain.append(step.successor)
        visited.update(chain)
        found.append(Lineage(publications=tuple(chain), successions=tuple(steps)))
    cyclic = sorted(set(after) - visited)
    if cyclic:
        raise LineageError(
            "package-succession-cycle",
            "established successions form a cycle through " + ", ".join(cyclic),
        )
    return tuple(sorted(found, key=lambda lineage: lineage.head))


def lineage_of(publication: str, found: Iterable[Lineage]) -> Lineage:
    """The lineage a publication belongs to.

    Parameters
    ----------
    publication : str
        The publication's AT-URI.
    found : Iterable[Lineage]
        The lineages `lineages` computed.

    Returns
    -------
    Lineage
        The lineage holding it, or its own one-publication lineage.
    """
    for lineage in found:
        if lineage.holds(publication):
            return lineage
    return Lineage(publications=(publication,))


def content_differences(
    a: IndexEntry, b: IndexEntry, lineage_key: Callable[[str], str]
) -> tuple[str, ...]:
    """How two releases differ in content (``a ~ b`` iff there is no difference).

    Compared: module pins (path, core, interface), data pins, the Quivers
    constraint, and the dependencies by name, minimum, and lineage of the
    named package. Repository, commit, subdirectory, and documentation may
    differ.

    Parameters
    ----------
    a : IndexEntry
        One release.
    b : IndexEntry
        The other.
    lineage_key : Callable[[str], str]
        The lineage of a package URI (its head, or the URI itself when it
        is in no lineage).

    Returns
    -------
    tuple[str, ...]
        One line per differing pin; empty when content-identical.
    """
    found: list[str] = []
    modules_a = {module.path: module for module in a.modules}
    modules_b = {module.path: module for module in b.modules}
    for path in sorted(set(modules_a) | set(modules_b)):
        left, right = modules_a.get(path), modules_b.get(path)
        if left is None or right is None:
            found.append(f"module {path}: only in {'one' if left else 'the other'}")
        elif left != right:
            found.append(
                f"module {path}: core {left.core} / {right.core}, interface "
                f"{left.interface} / {right.interface}"
            )
    data_a = {datum.name: datum for datum in a.data}
    data_b = {datum.name: datum for datum in b.data}
    for name in sorted(set(data_a) | set(data_b)):
        if data_a.get(name) != data_b.get(name):
            found.append(f"data {name}: pins differ")
    if a.quivers != b.quivers:
        found.append(f"quivers: {a.quivers or '(any)'} / {b.quivers or '(any)'}")
    deps_a = {item.name: item for item in a.dependencies}
    deps_b = {item.name: item for item in b.dependencies}
    for name in sorted(set(deps_a) | set(deps_b)):
        left_dep, right_dep = deps_a.get(name), deps_b.get(name)
        if left_dep is None or right_dep is None:
            found.append(f"dependency {name}: only in one release")
            continue
        if left_dep.minimum != right_dep.minimum:
            found.append(
                f"dependency {name}: minimum {left_dep.minimum.render()} / "
                f"{right_dep.minimum.render()}"
            )
        if lineage_key(left_dep.package) != lineage_key(right_dep.package):
            found.append(
                f"dependency {name}: {left_dep.package} and {right_dep.package} are "
                "not one package"
            )
    return tuple(found)


def publication_of(release: PublishedVersion) -> str:
    """The package record a version record belongs to.

    Parameters
    ----------
    release : PublishedVersion
        The version.

    Returns
    -------
    str
        ``at://<its DID>/dev.quivers.package.package/<name>``.
    """
    return package_uri(did_of(release.uri), release.entry.name)


class LineageVersion(dx.Model):
    """One version of a lineage.

    Attributes
    ----------
    version : Version
        The version.
    release : PublishedVersion
        The release resolution uses by default: the successor's of a
        within-version pair, else the only one.
    alternate : PublishedVersion | None
        The other release of a within-version pair.
    """

    version: Version
    release: PublishedVersion
    alternate: PublishedVersion | None = None

    @property
    def publication(self) -> str:
        """The publication of `release`.

        Returns
        -------
        str
            Its package AT-URI.
        """
        return publication_of(self.release)


class LineageReleases(dx.Model):
    """The versions of a lineage and the releases that are not versions of it.

    Attributes
    ----------
    lineage : Lineage
        The lineage.
    versions : tuple[LineageVersion, ...]
        Its versions, ascending.
    orphans : tuple[PublishedVersion, ...]
        Releases a predecessor published that no succession carries.
    """

    lineage: Lineage
    versions: tuple[LineageVersion, ...]
    orphans: tuple[PublishedVersion, ...] = ()

    def version(self, version: Version) -> LineageVersion | None:
        """The lineage version of a number.

        Parameters
        ----------
        version : Version
            The number.

        Returns
        -------
        LineageVersion | None
            It, or ``None`` when the lineage has no such version.
        """
        for item in self.versions:
            if item.version == version:
                return item
        return None

    def orphan(self, version: Version) -> PublishedVersion | None:
        """The orphan release of a number, if one exists.

        Parameters
        ----------
        version : Version
            The number.

        Returns
        -------
        PublishedVersion | None
            The orphan, or ``None``.
        """
        for item in self.orphans:
            if item.entry.version == version:
                return item
        return None


def lineage_releases(
    lineage: Lineage,
    releases: Mapping[str, tuple[PublishedVersion, ...]],
    lineage_key: Callable[[str], str],
) -> LineageReleases:
    """The versions of a lineage, checked.

    Parameters
    ----------
    lineage : Lineage
        The lineage.
    releases : Mapping[str, tuple[PublishedVersion, ...]]
        Every live release of each publication of the lineage, by
        publication URI.
    lineage_key : Callable[[str], str]
        The lineage of a package URI, for comparing dependencies.

    Returns
    -------
    LineageReleases
        Its versions, ascending, and the orphans.

    Raises
    ------
    LineageError
        ``succession-stale-ref`` when a carried or paired release is not a
        live release of its publication; ``succession-gap`` when a
        predecessor release older than a carried one is not carried;
        ``succession-not-identical`` when a within-version pair differs in
        content; ``package-succession-collision`` when two publications
        publish one version without a pair.
    """
    chosen: dict[Version, LineageVersion] = {}
    orphans: list[PublishedVersion] = []

    def add(item: LineageVersion) -> None:
        seen = chosen.get(item.version)
        if seen is not None:
            raise LineageError(
                "package-succession-collision",
                f"{seen.release.uri} and {item.release.uri} both publish "
                f"{item.version.render()} of the lineage of {lineage.head}, and no "
                "succession pairs them",
            )
        chosen[item.version] = item

    for succession in lineage.successions:
        published = {
            item.uri: item for item in releases.get(succession.predecessor, ())
        }
        successor = {item.uri: item for item in releases.get(succession.successor, ())}
        carried: dict[str, PublishedVersion] = {}
        for reference in succession.carried:
            release = published.get(reference.uri)
            if release is None or release.cid != reference.cid:
                raise LineageError(
                    "succession-stale-ref",
                    f"{succession.claim.uri} carries {reference.uri}, which is not a "
                    f"live release of {succession.predecessor}",
                )
            carried[release.uri] = release
        if carried:
            newest = max(carried.values(), key=lambda item: item.entry.version.key())
            for release in published.values():
                if release.uri in carried:
                    continue
                if release.entry.version.key() < newest.entry.version.key():
                    raise LineageError(
                        "succession-gap",
                        f"{succession.claim.uri} carries releases of "
                        f"{succession.predecessor} up to "
                        f"{newest.entry.version.render()} but not "
                        f"{release.entry.version.render()} ({release.uri})",
                    )
                orphans.append(release)
        else:
            orphans.extend(published.values())
        paired: dict[str, PublishedVersion] = {}
        for pair in succession.pairs:
            left = carried.get(pair.predecessor.uri)
            right = successor.get(pair.successor.uri)
            if left is None or right is None or right.cid != pair.successor.cid:
                raise LineageError(
                    "succession-stale-ref",
                    f"{succession.claim.uri} pairs {pair.predecessor.uri} with "
                    f"{pair.successor.uri}, which are not a carried and a live "
                    "successor release",
                )
            differences = content_differences(left.entry, right.entry, lineage_key)
            if left.entry.version != right.entry.version or differences:
                raise LineageError(
                    "succession-not-identical",
                    f"{left.uri} and {right.uri} are not one version's content: "
                    + "; ".join(
                        differences
                        or (
                            f"versions {left.entry.version.render()} / "
                            f"{right.entry.version.render()}",
                        )
                    ),
                )
            paired[left.uri] = right
        for release in carried.values():
            add(
                LineageVersion(
                    version=release.entry.version,
                    release=paired.get(release.uri, release),
                    alternate=release if release.uri in paired else None,
                )
            )
    paired_successors = {
        pair.successor.uri
        for succession in lineage.successions
        for pair in succession.pairs
    }
    for release in releases.get(lineage.head, ()):
        if release.uri in paired_successors:
            continue
        add(LineageVersion(version=release.entry.version, release=release))
    return LineageReleases(
        lineage=lineage,
        versions=tuple(sorted(chosen.values(), key=lambda item: item.version.key())),
        orphans=tuple(sorted(orphans, key=lambda item: item.entry.version.key())),
    )


def lineage_order(found: LineageReleases) -> frozenset[ReleasePair]:
    """``iota``: release pairs of one lineage in version order.

    Parameters
    ----------
    found : LineageReleases
        A lineage's versions.

    Returns
    -------
    frozenset[ReleasePair]
        ``(r, t)`` for releases ``r``, ``t`` of the lineage with
        ``v(r) <= v(t)``; both releases of a within-version pair are
        included.
    """
    members = [
        (item.version.key(), release.uri)
        for item in found.versions
        for release in (item.release, item.alternate)
        if release is not None
    ]
    return frozenset(
        ReleasePair(source=left, target=right)
        for left_key, left in members
        for right_key, right in members
        if left_key <= right_key
    )


# -- workspace derivations ----------------------------------------------------------


class MemberEdge(dx.Model):
    """One edge of a workspace claim's member relation.

    Attributes
    ----------
    source : StrongRef
        A source member release.
    target : StrongRef
        A target member release.
    via : MemberVia
        ``lineage`` (one package's history continues) or ``derivation``.
    """

    source: StrongRef
    target: StrongRef
    via: MemberVia


class WorkspaceDerivation(dx.Model):
    """A workspace derivation claim.

    Attributes
    ----------
    claim : StrongRef
        The claim record.
    author : str
        The DID whose repository holds it.
    kind : WorkspaceKind
        ``factored``, ``gathered``, or ``merged``.
    sources : tuple[StrongRef, ...]
        Workspace releases (factored, merged) or package releases
        (gathered).
    target : StrongRef
        The target workspace release.
    witnesses : tuple[StrongRef, ...]
        The package-level claims the member relation rests on.
    members : tuple[MemberEdge, ...] | None
        The recorded member relation, when recorded.
    new : tuple[StrongRef, ...]
        Target members with no source.
    note : str
        The author's note.
    """

    claim: StrongRef
    author: str
    kind: WorkspaceKind
    sources: tuple[StrongRef, ...]
    target: StrongRef
    witnesses: tuple[StrongRef, ...] = ()
    members: tuple[MemberEdge, ...] | None = None
    new: tuple[StrongRef, ...] = ()
    note: str = ""

    def parties(self) -> tuple[str, ...]:
        """The accounts other than the author whose releases it uses as sources.

        Returns
        -------
        tuple[str, ...]
            Their DIDs, sorted.
        """
        return tuple(
            sorted({did_of(item.uri) for item in self.sources} - {self.author})
        )


class Witness(dx.Model):
    """What a workspace claim needs to know of a witness.

    Attributes
    ----------
    claim : StrongRef
        The witness claim (a derivation or a succession).
    established : bool
        Whether it is established under the trust set in use.
    projection : tuple[ReleasePair, ...]
        Its package projection; for a succession, its carried and paired releases joined to
        the successor's releases in lineage order.
    """

    claim: StrongRef
    established: bool
    projection: tuple[ReleasePair, ...]


def member_relation(
    claim: WorkspaceDerivation,
    membership: Mapping[str, tuple[StrongRef, ...]],
    witnesses: Iterable[Witness],
    order: frozenset[ReleasePair],
) -> tuple[MemberEdge, ...]:
    """``E``: the member relation a workspace claim induces.

    Parameters
    ----------
    claim : WorkspaceDerivation
        The claim.
    membership : Mapping[str, tuple[StrongRef, ...]]
        The pinned member releases of each workspace release, by URI.
    witnesses : Iterable[Witness]
        The claim's witnesses.
    order : frozenset[ReleasePair]
        ``iota``, the lineage order of the releases involved.

    Returns
    -------
    tuple[MemberEdge, ...]
        Every (source member, target member) pair in the witnesses'
        projection (``derivation``) or in lineage order (``lineage``), sorted.
    """
    sources = _source_members(claim, membership)
    targets = membership.get(claim.target.uri, ())
    derived = {pair for witness in witnesses for pair in witness.projection}
    edges: list[MemberEdge] = []
    for source in sources:
        for target in targets:
            if ReleasePair(source=source.uri, target=target.uri) in derived:
                edges.append(MemberEdge(source=source, target=target, via="derivation"))
            if ReleasePair(source=source.uri, target=target.uri) in order:
                edges.append(MemberEdge(source=source, target=target, via="lineage"))
    return tuple(
        sorted(edges, key=lambda edge: (edge.source.uri, edge.target.uri, edge.via))
    )


def _source_members(
    claim: WorkspaceDerivation, membership: Mapping[str, tuple[StrongRef, ...]]
) -> tuple[StrongRef, ...]:
    if claim.kind == "gathered":
        return claim.sources
    return tuple(
        member for source in claim.sources for member in membership.get(source.uri, ())
    )


def check_workspace_derivation(
    claim: WorkspaceDerivation,
    *,
    records: Mapping[str, str],
    membership: Mapping[str, tuple[StrongRef, ...]],
    witnesses: Iterable[Witness],
    order: frozenset[ReleasePair],
) -> tuple[Problem, ...]:
    """Check a workspace claim (W1 to W5).

    Parameters
    ----------
    claim : WorkspaceDerivation
        The claim.
    records : Mapping[str, str]
        The current CID of each record by URI.
    membership : Mapping[str, tuple[StrongRef, ...]]
        The pinned member releases of each workspace release involved.
    witnesses : Iterable[Witness]
        One entry per witness the claim names.
    order : frozenset[ReleasePair]
        ``iota`` over the releases involved.

    Returns
    -------
    tuple[Problem, ...]
        Every failed check; empty when consistent.
    """
    problems: list[Problem] = []
    given = {witness.claim: witness for witness in witnesses}
    # W1
    if did_of(claim.target.uri) != claim.author:
        problems.append(
            Problem(
                code="provenance-not-author",
                message=f"target {claim.target.uri} is not published by {claim.author}",
            )
        )
    references = [claim.target, *claim.sources, *claim.witnesses, *claim.new]
    if claim.members is not None:
        references += [edge.source for edge in claim.members]
        references += [edge.target for edge in claim.members]
    for reference in dict.fromkeys(references):
        if not reference.live(records):
            problems.append(
                Problem(
                    code="provenance-stale-ref",
                    message=f"{reference.uri} is not the record {reference.cid} the "
                    "claim pins",
                )
            )
    sources = _source_members(claim, membership)
    targets = membership.get(claim.target.uri, ())
    source_uris = {item.uri for item in sources}
    target_uris = {item.uri for item in targets}
    # W2
    relevant: list[Witness] = []
    for reference in claim.witnesses:
        witness = given.get(reference)
        if witness is None or not witness.established:
            problems.append(
                Problem(
                    code="workspace-witness-unestablished",
                    message=f"witness {reference.uri} is not established",
                )
            )
            continue
        if not any(
            pair.source in source_uris and pair.target in target_uris
            for pair in witness.projection
        ):
            problems.append(
                Problem(
                    code="workspace-witness-irrelevant",
                    message=f"witness {reference.uri} relates no source member to a "
                    "target member",
                )
            )
            continue
        relevant.append(witness)
    edges = member_relation(claim, membership, relevant, order)
    reached = {edge.target.uri for edge in edges}
    new = {item.uri for item in claim.new}
    for item in claim.new:
        if item.uri not in target_uris:
            problems.append(
                Problem(
                    code="workspace-kind",
                    message=f"new member {item.uri} is not a member of {claim.target.uri}",
                )
            )
    # W3
    for source in claim.sources:
        members = (
            {source.uri}
            if claim.kind == "gathered"
            else {item.uri for item in membership.get(source.uri, ())}
        )
        if not any(edge.source.uri in members for edge in edges):
            problems.append(
                Problem(
                    code="workspace-not-an-image",
                    message=f"no member of {source.uri} relates to a member of "
                    f"{claim.target.uri}, so the claim is not the image of the member "
                    "relation",
                )
            )
    # W4
    unreached = sorted(target_uris - reached - new)
    if claim.kind == "factored":
        if not any(edge.via == "derivation" for edge in edges):
            problems.append(
                Problem(
                    code="workspace-kind",
                    message="a factored workspace needs a derived member; its witnesses "
                    "relate no member pair",
                )
            )
    if claim.kind == "merged" and len(claim.sources) < 2:
        problems.append(
            Problem(
                code="workspace-kind",
                message="a merged workspace has two or more sources",
            )
        )
    if claim.kind == "gathered":
        unreached = sorted(
            uri
            for uri in target_uris - new
            if not any(
                edge.target.uri == uri and edge.via == "lineage" for edge in edges
            )
        )
    for uri in unreached:
        problems.append(
            Problem(
                code="workspace-kind",
                message=f"target member {uri} "
                + (
                    "continues no source's lineage at a later or equal version"
                    if claim.kind == "gathered"
                    else "has no source member and is not listed as new"
                ),
            )
        )
    # W5
    if claim.members is not None:
        recorded = set(claim.members)
        computed = set(edges)
        for edge in sorted(
            recorded - computed, key=lambda item: (item.source.uri, item.target.uri)
        ):
            problems.append(
                Problem(
                    code="workspace-members-mismatch",
                    message=f"recorded edge {edge.source.uri} -> {edge.target.uri} "
                    f"({edge.via}) is not in the computed member relation",
                )
            )
        for edge in sorted(
            computed - recorded, key=lambda item: (item.source.uri, item.target.uri)
        ):
            problems.append(
                Problem(
                    code="workspace-members-mismatch",
                    message=f"computed edge {edge.source.uri} -> {edge.target.uri} "
                    f"({edge.via}) is missing from the recorded members",
                )
            )
    return tuple(problems)


# -- establishment ------------------------------------------------------------------


class Endorsement(dx.Model):
    """A party's endorsement of a claim.

    Attributes
    ----------
    ref : StrongRef
        The endorsement record.
    subject : StrongRef
        The claim it pins.
    note : str
        The endorser's note.
    """

    ref: StrongRef
    subject: StrongRef
    note: str = ""

    @property
    def author(self) -> str:
        """The endorsing account.

        Returns
        -------
        str
            The DID whose repository holds the endorsement.
        """
        return did_of(self.ref.uri)


class Attestation(dx.Model):
    """An index's attestation to, or dispute of, a claim.

    Attributes
    ----------
    ref : StrongRef
        The attestation record.
    subject : StrongRef
        The claim it pins.
    verdict : Verdict
        ``attests`` or ``disputes``.
    stands_for : tuple[str, ...]
        Parties whose endorsement it replaces.
    checks : tuple[str, ...]
        What the index checked (``records``, ``content``).
    checker : str
        The Quivers release that checked.
    reason : str
        Why (``account-lost``, ``account-compromised``, ``review``, ...).
    """

    ref: StrongRef
    subject: StrongRef
    verdict: Verdict
    stands_for: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()
    checker: str = ""
    reason: str = ""

    @property
    def index(self) -> str:
        """The attesting index.

        Returns
        -------
        str
            The DID whose repository holds the attestation.
        """
        return did_of(self.ref.uri)


class Revocation(dx.Model):
    """An account's withdrawal of one of its own records.

    Attributes
    ----------
    ref : StrongRef
        The revocation record.
    subject : StrongRef
        The revoked claim, endorsement, or attestation.
    reason : str
        Why.
    """

    ref: StrongRef
    subject: StrongRef
    reason: str

    @property
    def author(self) -> str:
        """The revoking account.

        Returns
        -------
        str
            The DID whose repository holds the revocation.
        """
        return did_of(self.ref.uri)


class Establishment(dx.Model):
    """Where a claim stands under a trust set, and why.

    Attributes
    ----------
    state : ClaimState
        The state.
    evidence : tuple[Evidence, ...]
        The live evidence, one per party it establishes.
    missing : tuple[str, ...]
        Parties with no evidence.
    disputes : tuple[StrongRef, ...]
        Trusted disputes pinning the claim.
    revoked : tuple[StrongRef, ...]
        Revocations of the claim or of evidence for it.
    problems : tuple[Problem, ...]
        The failed checks, for an inconsistent claim.
    """

    state: ClaimState
    evidence: tuple[Evidence, ...] = ()
    missing: tuple[str, ...] = ()
    disputes: tuple[StrongRef, ...] = ()
    revoked: tuple[StrongRef, ...] = ()
    problems: tuple[Problem, ...] = ()

    @property
    def established(self) -> bool:
        """Whether the claim is established.

        Returns
        -------
        bool
            ``state == "established"``.
        """
        return self.state == "established"


def establish(
    claim: StrongRef,
    *,
    author: str,
    parties: Iterable[str],
    problems: Iterable[Problem],
    endorsements: Iterable[Endorsement],
    attestations: Iterable[Attestation],
    revocations: Iterable[Revocation],
    trust: Iterable[str],
    records: Mapping[str, str],
) -> Establishment:
    """Apply the trust rule to a claim.

    A claim is established iff it is consistent, every party other than
    the author has a live, unrevoked endorsement pinning the claim's URI and
    CID or a live, unrevoked ``attests`` attestation by a trusted index
    standing for it, and no trusted index has a live, unrevoked ``disputes``
    attestation pinning it. Evidence counts only when live: a deleted
    endorsement is a revoked one, and an endorsement of an edited claim pins
    a CID the claim no longer has. An endorsement by an account that is not
    a party is ignored. Precedence: a claim its author revoked is
    ``revoked``; then an inconsistent claim is ``inconsistent``; then a
    disputed one ``disputed``; then ``established`` when every party has
    evidence; else ``revoked`` when every endorsement it had was withdrawn,
    and ``claimed`` otherwise.

    Parameters
    ----------
    claim : StrongRef
        The claim record, as live.
    author : str
        The claim's author.
    parties : Iterable[str]
        The accounts whose records it uses as sources.
    problems : Iterable[Problem]
        Its failed checks (empty when consistent).
    endorsements : Iterable[Endorsement]
        Endorsements found pinning it (by any account).
    attestations : Iterable[Attestation]
        Attestations found pinning it (by any index).
    revocations : Iterable[Revocation]
        Revocations by the claim's author and by the evidence authors.
    trust : Iterable[str]
        The DIDs of the trusted indexes.
    records : Mapping[str, str]
        The current CID of each record by URI.

    Returns
    -------
    Establishment
        The state, with its evidence.
    """
    trusted = frozenset(trust)
    failed = tuple(problems)
    needed = sorted(set(parties) - {author})
    withdrawals = list(revocations)

    def revoked(reference: StrongRef, by: str) -> StrongRef | None:
        for revocation in withdrawals:
            if (
                revocation.subject == reference
                and revocation.author == by
                and revocation.ref.live(records)
            ):
                return revocation.ref
        return None

    claim_revoked = revoked(claim, author)
    if claim_revoked is not None:
        return Establishment(state="revoked", revoked=(claim_revoked,), problems=failed)
    if failed:
        return Establishment(
            state="inconsistent", problems=failed, missing=tuple(needed)
        )
    evidence: dict[str, Evidence] = {}
    withdrawn: list[StrongRef] = []
    had_endorsement = False
    for endorsement in endorsements:
        if endorsement.subject != claim or endorsement.author not in needed:
            continue
        had_endorsement = True
        withdrawal = revoked(endorsement.ref, endorsement.author)
        if withdrawal is not None:
            withdrawn.append(withdrawal)
            continue
        if not endorsement.ref.live(records):
            withdrawn.append(endorsement.ref)
            continue
        evidence.setdefault(
            endorsement.author,
            Evidence(
                kind="endorsement",
                uri=endorsement.ref.uri,
                cid=endorsement.ref.cid,
                party=endorsement.author,
            ),
        )
    disputes: list[StrongRef] = []
    for attestation in attestations:
        if (
            attestation.subject != claim
            or attestation.index not in trusted
            or not attestation.ref.live(records)
        ):
            continue
        withdrawal = revoked(attestation.ref, attestation.index)
        if withdrawal is not None:
            withdrawn.append(withdrawal)
            continue
        if attestation.verdict == "disputes":
            disputes.append(attestation.ref)
            continue
        for party in attestation.stands_for:
            if party in needed:
                evidence.setdefault(
                    party,
                    Evidence(
                        kind="attestation",
                        uri=attestation.ref.uri,
                        cid=attestation.ref.cid,
                        party=party,
                    ),
                )
    found = tuple(evidence[party] for party in needed if party in evidence)
    missing = tuple(party for party in needed if party not in evidence)
    if disputes:
        return Establishment(
            state="disputed",
            evidence=found,
            missing=missing,
            disputes=tuple(disputes),
            revoked=tuple(withdrawn),
        )
    if not missing:
        return Establishment(
            state="established", evidence=found, revoked=tuple(withdrawn)
        )
    state: ClaimState = (
        "revoked" if had_endorsement and withdrawn and not found else "claimed"
    )
    return Establishment(
        state=state, evidence=found, missing=missing, revoked=tuple(withdrawn)
    )


# -- PROV-O and SPDX ------------------------------------------------------------------


SPDX_RELATIONSHIPS: dict[str, str] = {
    "same": "COPY_OF",
    "renamed": "COPY_OF",
    "adapted": "FILE_MODIFIED",
    "derived": "GENERATED_FROM",
    "alternate": "COPY_OF",
    "member": "CONTAINS",
}
"""The SPDX 2.3 relationship type of each provenance relation."""

PROV_TYPES: dict[str, str] = {
    "same": "prov:Quotation",
    "renamed": "prov:Quotation",
    "adapted": "prov:Revision",
}
"""The PROV-O derivation subtype of each label (``wasQuotedFrom``, ``wasRevisionOf``)."""


def prov_document(
    derivations: Iterable[Derivation],
    successions: Iterable[Succession],
    workspaces: Iterable[WorkspaceDerivation] = (),
    membership: Mapping[str, tuple[StrongRef, ...]] | None = None,
) -> JsonObject:
    """Export provenance as a PROV-JSON document.

    The mapping: a target release ``wasDerivedFrom`` each source release; a
    ``same`` or ``renamed`` pair is a quotation and an ``adapted`` pair a
    revision (``prov:type`` on the component derivation, with the SPDX
    relationship as ``quivers:spdx``); a file source derives its targets
    (``GENERATED_FROM``); each publication of a lineage is a
    ``specializationOf`` the lineage; a within-version pair are
    ``alternateOf`` each other; a workspace release is a collection that
    ``hadMember`` its members; a claim ``wasAttributedTo`` its author.

    Parameters
    ----------
    derivations : Iterable[Derivation]
        Derivation claims.
    successions : Iterable[Succession]
        Established successions.
    workspaces : Iterable[WorkspaceDerivation]
        Workspace claims.
    membership : Mapping[str, tuple[StrongRef, ...]] | None
        Member releases of workspace releases, for ``hadMember``.

    Returns
    -------
    JsonObject
        The PROV-JSON document.
    """
    entity: dict[str, JsonValue] = {}
    agent: dict[str, JsonValue] = {}
    derived: dict[str, JsonValue] = {}
    attributed: dict[str, JsonValue] = {}
    specialization: dict[str, JsonValue] = {}
    alternate: dict[str, JsonValue] = {}
    members: dict[str, JsonValue] = {}

    def node(uri: str, kind: str) -> str:
        entity.setdefault(uri, {"prov:type": kind})
        return uri

    def attribute(claim: StrongRef, author: str) -> None:
        node(claim.uri, "quivers:Claim")
        agent.setdefault(author, {"prov:type": "prov:Agent"})
        attributed[f"_:attr{len(attributed)}"] = {
            "prov:entity": claim.uri,
            "prov:agent": author,
        }

    for claim in derivations:
        attribute(claim.claim, claim.author)
        for target in claim.targets:
            node(target.ref.uri, "quivers:Release")
            for source in claim.sources:
                node(source.ref.uri, "quivers:Release")
                derived[f"_:d{len(derived)}"] = {
                    "prov:generatedEntity": target.ref.uri,
                    "prov:usedEntity": source.ref.uri,
                    "quivers:claim": claim.claim.uri,
                    "quivers:spdx": "GENERATED_FROM",
                }
        for pair in claim.pairs:
            source_id = node(
                f"{claim.source_uri(pair.source.release)}#{pair.source.path}",
                "quivers:Component",
            )
            target_id = node(
                f"{claim.target_uri(pair.target.release)}#{pair.target.path}",
                "quivers:Component",
            )
            derived[f"_:d{len(derived)}"] = {
                "prov:generatedEntity": target_id,
                "prov:usedEntity": source_id,
                "prov:type": PROV_TYPES[pair.relation],
                "quivers:relation": pair.relation,
                "quivers:spdx": SPDX_RELATIONSHIPS[pair.relation],
                "quivers:claim": claim.claim.uri,
            }
        for derived_file in claim.from_files:
            source_file = claim.file_sources[derived_file.file]
            source_id = node(source_file.key, "quivers:File")
            target_id = node(
                f"{claim.target_uri(derived_file.target.release)}#{derived_file.target.path}",
                "quivers:Component",
            )
            derived[f"_:d{len(derived)}"] = {
                "prov:generatedEntity": target_id,
                "prov:usedEntity": source_id,
                "quivers:spdx": SPDX_RELATIONSHIPS["derived"],
                "quivers:claim": claim.claim.uri,
            }
    for succession in successions:
        lineage = f"{succession.successor}#lineage"
        node(lineage, "quivers:Lineage")
        for publication in (succession.predecessor, succession.successor):
            node(publication, "quivers:Publication")
            specialization[f"_:s{len(specialization)}"] = {
                "prov:specificEntity": publication,
                "prov:generalEntity": lineage,
            }
        for pair in succession.pairs:
            alternate[f"_:a{len(alternate)}"] = {
                "prov:alternate1": node(pair.predecessor.uri, "quivers:Release"),
                "prov:alternate2": node(pair.successor.uri, "quivers:Release"),
                "quivers:spdx": SPDX_RELATIONSHIPS["alternate"],
            }
    for claim in workspaces:
        attribute(claim.claim, claim.author)
        node(claim.target.uri, "prov:Collection")
        for source in claim.sources:
            derived[f"_:d{len(derived)}"] = {
                "prov:generatedEntity": claim.target.uri,
                "prov:usedEntity": node(source.uri, "quivers:Release"),
                "quivers:kind": claim.kind,
                "quivers:claim": claim.claim.uri,
            }
    for workspace, pinned in sorted((membership or {}).items()):
        node(workspace, "prov:Collection")
        for member in pinned:
            members[f"_:m{len(members)}"] = {
                "prov:collection": workspace,
                "prov:entity": node(member.uri, "quivers:Release"),
                "quivers:spdx": SPDX_RELATIONSHIPS["member"],
            }
    document: JsonObject = {
        "prefix": {"quivers": "https://quivers.dev/ns/provenance#"},
        "entity": entity,
    }
    for key, table in (
        ("agent", agent),
        ("wasDerivedFrom", derived),
        ("wasAttributedTo", attributed),
        ("specializationOf", specialization),
        ("alternateOf", alternate),
        ("hadMember", members),
    ):
        if table:
            document[key] = table
    return document


__all__ = [
    "CHANGES",
    "CLAIM_STATES",
    "EXPORTS_TAG",
    "PROV_TYPES",
    "RELATIONS",
    "SPDX_RELATIONSHIPS",
    "Attestation",
    "Change",
    "ClaimRelease",
    "ClaimState",
    "Component",
    "ComponentRelation",
    "Coverage",
    "Derivation",
    "Drop",
    "Endorsement",
    "Establishment",
    "Evidence",
    "EvidenceKind",
    "Export",
    "ExportDigest",
    "FileSource",
    "FromFile",
    "LabelledPair",
    "Lineage",
    "LineageCode",
    "LineageError",
    "LineageReleases",
    "LineageVersion",
    "MemberEdge",
    "MemberVia",
    "ModuleRef",
    "Pair",
    "Problem",
    "ProvenanceCode",
    "Relation",
    "ReleasePair",
    "Revocation",
    "StrongRef",
    "Succession",
    "Symbol",
    "Trace",
    "Verdict",
    "WithinVersionPair",
    "Witness",
    "WorkspaceDerivation",
    "WorkspaceKind",
    "change_level",
    "check_derivation",
    "check_succession_ends",
    "claim_relation",
    "collection_of",
    "compose",
    "content_differences",
    "coverage",
    "did_of",
    "establish",
    "export_digest",
    "identical_modules",
    "infer_pairs",
    "label",
    "labelled",
    "lineage_of",
    "lineage_order",
    "lineage_releases",
    "lineages",
    "member_relation",
    "module_of",
    "module_projection",
    "package_projection",
    "prov_document",
    "publication_name",
    "publication_of",
    "rkey_of",
    "trace",
    "version_relation",
]
