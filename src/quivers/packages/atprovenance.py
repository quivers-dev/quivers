"""Derivation and workspace derivation claims on atproto.

A ``dev.quivers.package.derivation`` record states how the exports of an
author's target releases came from source releases (and files at a commit);
a ``dev.quivers.workspace.derivation`` record relates workspace releases
through their members. This module builds and parses both, publishes them
after checking them (`publish_derivation`, `publish_workspace_derivation`),
discovers them from either end, and establishes them under a trust set with
the evidence `quivers.packages.atlineage` reads. The checks themselves are
`quivers.packages.provenance`.

Coverage (D7) is a property of the union of established claims about a
source release, and whether a claim is established depends on its
coverage. `derivation_establishment` takes the greatest consistent set: it
starts from every discovered claim about the same sources that has
evidence, and drops claims that fail their checks against the rest until
none does.

Successions, endorsements, attestations, revocations, the view, and the
trust set are `quivers.packages.atlineage`, re-exported here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime

import didactic.api as dx

from quivers.packages.atlineage import (
    CLAIM_COLLECTIONS,
    MATCHED_PAIR,
    RELEASE_COLLECTIONS,
    VERDICTS,
    CarriedRelease,
    MatchedPair,
    ProvenanceAuthoringError,
    ProvenanceView,
    SuccessionClaim,
    SuccessionRepresentation,
    SuccessionStatus,
    attest,
    attestation_record,
    claim_parties,
    claim_succession,
    endorse,
    endorsement_record,
    establish_claim,
    new_tid,
    parse_attestation,
    parse_endorsement,
    parse_revocation,
    parse_strong_ref,
    parse_succession,
    read_succession,
    record_uri,
    revocation_record,
    revoke,
    succession_problems,
    succession_record,
    successions,
    trust_set,
    publication_of_release,
)
from quivers.packages.atnames import (
    COLLECTION,
    DERIVATION_COLLECTION,
    SUCCESSION_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
)
from quivers.packages.atrepo import JsonObject, JsonValue, RecordRepository
from quivers.packages.atworkspace import parse_workspace_release
from quivers.packages.claims import Establishment, Problem
from quivers.packages.index import PackageIndexError
from quivers.packages.interface import InterfaceSymbol
from quivers.packages.lineage import (
    ReleasePair,
    StrongRef,
    collection_of,
    did_of,
    lineage_of,
    lineage_order,
    lineage_releases,
    lineages,
)
from quivers.packages.provenance import (
    CHANGES,
    RELATIONS,
    Change,
    Relation,
    ClaimRelease,
    Derivation,
    Drop,
    ExportDigest,
    FileSource,
    FromFile,
    MemberEdge,
    Pair,
    Symbol,
    Witness,
    WorkspaceDerivation,
    WorkspaceKind,
    check_derivation,
    check_workspace_derivation,
    claim_relation,
    member_relation,
    package_projection,
)

WORKSPACE_KINDS: tuple[WorkspaceKind, ...] = ("factored", "gathered", "merged")
"""Every workspace derivation kind."""

_DRAFT_KEY = "draft"

_RELATIONS: dict[str, Relation] = {item: item for item in RELATIONS}
_CHANGES: dict[str, Change] = {item: item for item in CHANGES}
_KINDS: dict[str, WorkspaceKind] = {item: item for item in WORKSPACE_KINDS}


# -- json helpers ----------------------------------------------------------------


def _object(value: JsonValue, where: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, dict):
        raise PackageIndexError(f"{where}: must be an object")
    return value


def _text(
    table: Mapping[str, JsonValue], key: str, where: str, *, required: bool = True
) -> str:
    value = table.get(key)
    if value is None and not required:
        return ""
    if not isinstance(value, str):
        raise PackageIndexError(f"{where}: {key} must be a string")
    return value


def _integer(table: Mapping[str, JsonValue], key: str, where: str) -> int:
    value = table.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise PackageIndexError(f"{where}: {key} must be an integer")
    return value


def _items(
    table: Mapping[str, JsonValue], key: str, where: str
) -> tuple[JsonValue, ...]:
    value = table.get(key, ())
    if not isinstance(value, list | tuple):
        raise PackageIndexError(f"{where}: {key} must be an array")
    return tuple(value)


def _ref(table: Mapping[str, JsonValue], key: str, where: str) -> StrongRef:
    if key not in table:
        raise PackageIndexError(f"{where}: {key} is required")
    return parse_strong_ref(table[key], f"{where}: {key}")


def _typed(value: JsonValue, collection: str, where: str) -> Mapping[str, JsonValue]:
    table = _object(value, where)
    if table.get("$type") != collection:
        raise PackageIndexError(
            f"{where}: a {table.get('$type')} record, not a {collection}"
        )
    return table


def _timestamp(created: datetime | None) -> str:
    moment = created if created is not None else datetime.now(UTC)
    return moment.isoformat().replace("+00:00", "Z")


# -- derivation records ---------------------------------------------------------


def _symbol_json(symbol: Symbol) -> JsonObject:
    return {
        "release": symbol.release,
        "path": symbol.path,
        "kind": symbol.kind,
        "identity": symbol.identity,
        "body": symbol.body,
    }


def _release_json(release: ClaimRelease) -> JsonObject:
    value: JsonObject = {
        "ref": release.ref.to_json(),
        "name": release.name,
        "version": release.version,
    }
    if release.exports is not None:
        value["exports"] = {
            "count": release.exports.count,
            "digest": release.exports.digest,
        }
    return value


def derivation_record(
    *,
    sources: Iterable[ClaimRelease],
    targets: Iterable[ClaimRelease],
    pairs: Iterable[Pair],
    dropped: Iterable[Drop] = (),
    complete: Iterable[int] = (),
    file_sources: Iterable[FileSource] = (),
    from_files: Iterable[FromFile] = (),
    note: str = "",
    created: datetime | None = None,
) -> JsonObject:
    """The value of a derivation record.

    Parameters
    ----------
    sources : Iterable[ClaimRelease]
        The source releases.
    targets : Iterable[ClaimRelease]
        The target releases, the author's.
    pairs : Iterable[Pair]
        The relation.
    dropped : Iterable[Drop]
        Dropped source symbols.
    complete : Iterable[int]
        Indexes of the sources declared complete.
    file_sources : Iterable[FileSource]
        Files the targets were derived from.
    from_files : Iterable[FromFile]
        Target symbols derived from those files.
    note : str
        The author's note.
    created : datetime | None
        The creation time; now when omitted.

    Returns
    -------
    JsonObject
        The record value.
    """
    pair_values: list[JsonValue] = []
    for pair in pairs:
        item: JsonObject = {
            "source": _symbol_json(pair.source),
            "target": _symbol_json(pair.target),
            "relation": pair.relation,
        }
        if pair.change is not None:
            item["change"] = pair.change
        if pair.note:
            item["note"] = pair.note
        pair_values.append(item)
    value: JsonObject = {
        "$type": DERIVATION_COLLECTION,
        "sources": [_release_json(item) for item in sources],
        "targets": [_release_json(item) for item in targets],
        "pairs": pair_values,
        "createdAt": _timestamp(created),
    }
    drops: list[JsonValue] = []
    for drop in dropped:
        entry: JsonObject = {"symbol": _symbol_json(drop.symbol), "reason": drop.reason}
        if drop.superseded_by:
            entry["supersededBy"] = [_symbol_json(item) for item in drop.superseded_by]
        drops.append(entry)
    if drops:
        value["dropped"] = drops
    indexes: list[JsonValue] = list(complete)
    if indexes:
        value["complete"] = indexes
    files: list[JsonValue] = []
    for source in file_sources:
        entry = {
            "git": source.git,
            "commit": source.commit,
            "path": source.path,
            "blob": source.blob,
        }
        if source.anchor:
            entry["anchor"] = source.anchor
        files.append(entry)
    if files:
        value["fileSources"] = files
    derived: list[JsonValue] = []
    for derivation in from_files:
        entry = {"file": derivation.file, "target": _symbol_json(derivation.target)}
        if derivation.note:
            entry["note"] = derivation.note
        derived.append(entry)
    if derived:
        value["fromFiles"] = derived
    if note:
        value["note"] = note
    return value


def _symbol(value: JsonValue, where: str) -> Symbol:
    table = _object(value, where)
    return Symbol(
        release=_integer(table, "release", where),
        path=_text(table, "path", where),
        kind=_text(table, "kind", where),
        identity=_text(table, "identity", where),
        body=_text(table, "body", where),
    )


def _release(value: JsonValue, where: str) -> ClaimRelease:
    table = _object(value, where)
    exports: ExportDigest | None = None
    if "exports" in table:
        recorded = _object(table["exports"], f"{where}: exports")
        exports = ExportDigest(
            count=_integer(recorded, "count", where),
            digest=_text(recorded, "digest", where),
        )
    return ClaimRelease(
        ref=_ref(table, "ref", where),
        name=_text(table, "name", where),
        version=_text(table, "version", where),
        exports=exports,
    )


def _pair(value: JsonValue, where: str) -> Pair:
    table = _object(value, where)
    relation = _text(table, "relation", where)
    change = _text(table, "change", where, required=False)
    found_relation = _RELATIONS.get(relation)
    if found_relation is None:
        raise PackageIndexError(
            f"{where}: relation {relation!r} is not one of {RELATIONS}"
        )
    found_change = _CHANGES.get(change)
    if change and found_change is None:
        raise PackageIndexError(f"{where}: change {change!r} is not one of {CHANGES}")
    return Pair(
        source=_symbol(table.get("source"), f"{where}: source"),
        target=_symbol(table.get("target"), f"{where}: target"),
        relation=found_relation,
        change=found_change,
        note=_text(table, "note", where, required=False),
    )


def parse_derivation(claim: StrongRef, value: JsonValue) -> Derivation:
    """Read a derivation record.

    Parameters
    ----------
    claim : StrongRef
        The record's URI and CID.
    value : JsonValue
        Its value.

    Returns
    -------
    Derivation
        The claim, its author the repository's DID.

    Raises
    ------
    PackageIndexError
        If the value is not a well-formed derivation record.
    """
    where = claim.uri
    table = _typed(value, DERIVATION_COLLECTION, where)
    complete: list[int] = []
    for index, item in enumerate(_items(table, "complete", where)):
        if not isinstance(item, int) or isinstance(item, bool):
            raise PackageIndexError(f"{where}: complete[{index}] must be an integer")
        complete.append(item)
    drops: list[Drop] = []
    for index, item in enumerate(_items(table, "dropped", where)):
        at = f"{where}: dropped[{index}]"
        entry = _object(item, at)
        drops.append(
            Drop(
                symbol=_symbol(entry.get("symbol"), f"{at}: symbol"),
                reason=_text(entry, "reason", at),
                superseded_by=tuple(
                    _symbol(successor, f"{at}: supersededBy")
                    for successor in _items(entry, "supersededBy", at)
                ),
            )
        )
    files: list[FileSource] = []
    for index, item in enumerate(_items(table, "fileSources", where)):
        at = f"{where}: fileSources[{index}]"
        entry = _object(item, at)
        files.append(
            FileSource(
                git=_text(entry, "git", at),
                commit=_text(entry, "commit", at),
                path=_text(entry, "path", at),
                blob=_text(entry, "blob", at),
                anchor=_text(entry, "anchor", at, required=False),
            )
        )
    derived: list[FromFile] = []
    for index, item in enumerate(_items(table, "fromFiles", where)):
        at = f"{where}: fromFiles[{index}]"
        entry = _object(item, at)
        derived.append(
            FromFile(
                file=_integer(entry, "file", at),
                target=_symbol(entry.get("target"), f"{at}: target"),
                note=_text(entry, "note", at, required=False),
            )
        )
    return Derivation(
        claim=claim,
        author=did_of(claim.uri),
        sources=tuple(
            _release(item, f"{where}: sources[{index}]")
            for index, item in enumerate(_items(table, "sources", where))
        ),
        targets=tuple(
            _release(item, f"{where}: targets[{index}]")
            for index, item in enumerate(_items(table, "targets", where))
        ),
        pairs=tuple(
            _pair(item, f"{where}: pairs[{index}]")
            for index, item in enumerate(_items(table, "pairs", where))
        ),
        dropped=tuple(drops),
        complete=tuple(complete),
        file_sources=tuple(files),
        from_files=tuple(derived),
        note=_text(table, "note", where, required=False),
    )


# -- reading and discovering derivations ------------------------------------------


def read_derivation(view: ProvenanceView, uri: str) -> Derivation:
    """Read one derivation claim as it stands.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    uri : str
        The claim's AT-URI.

    Returns
    -------
    Derivation
        The claim.

    Raises
    ------
    PackageIndexError
        If the record does not exist, is not a derivation, or is malformed.
    """
    if collection_of(uri) != DERIVATION_COLLECTION:
        raise PackageIndexError(f"{uri} is not a {DERIVATION_COLLECTION} record")
    record = view.record(uri)
    if record is None:
        raise PackageIndexError(f"{uri} does not exist")
    return parse_derivation(StrongRef(uri=uri, cid=record.cid), record.value)


def derivation_claims(view: ProvenanceView, did: str) -> tuple[Derivation, ...]:
    """The readable derivation claims in one repository.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    did : str
        The author's DID.

    Returns
    -------
    tuple[Derivation, ...]
        The claims, by URI; unreadable records go to the view's
        ``malformed``.
    """
    found: list[Derivation] = []
    for rkey, record in sorted(view.records(did, DERIVATION_COLLECTION).items()):
        ref = StrongRef(
            uri=record_uri(did, DERIVATION_COLLECTION, rkey), cid=record.cid
        )
        try:
            found.append(parse_derivation(ref, record.value))
        except PackageIndexError as error:
            view.note_malformed(ref.uri, error)
    return tuple(found)


def _subjects(
    view: ProvenanceView, dids: Iterable[str], trust: Iterable[str]
) -> set[str]:
    subjects = {item.subject.uri for did in dids for item in view.endorsements(did)}
    subjects |= {
        item.subject.uri for index in trust for item in view.attestations(index)
    }
    return subjects


def discover_derivations(
    view: ProvenanceView, releases: Iterable[str], trust: Iterable[str]
) -> tuple[Derivation, ...]:
    """Derivation claims naming any of some releases, as a source or a target.

    Claims about an account's targets are in its own repository; claims
    using its releases as sources are found through its endorsements and
    through the trusted indexes' attestations.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    releases : Iterable[str]
        Release record AT-URIs.
    trust : Iterable[str]
        The DIDs of the trusted indexes.

    Returns
    -------
    tuple[Derivation, ...]
        The claims, by URI.
    """
    wanted = set(releases)
    dids = sorted({did_of(uri) for uri in wanted})
    claims: dict[str, Derivation] = {}
    for did in dids:
        for claim in derivation_claims(view, did):
            claims[claim.claim.uri] = claim
    for uri in sorted(_subjects(view, dids, trust)):
        if collection_of(uri) != DERIVATION_COLLECTION or uri in claims:
            continue
        try:
            claims[uri] = read_derivation(view, uri)
        except PackageIndexError as error:
            view.note_malformed(uri, error)
    return tuple(
        claims[uri]
        for uri in sorted(claims)
        if any(
            item.ref.uri in wanted
            for item in (*claims[uri].sources, *claims[uri].targets)
        )
    )


def _references(claim: Derivation) -> list[str]:
    return [item.ref.uri for item in (*claim.sources, *claim.targets)]


def _evidenced(
    claim: Derivation, view: ProvenanceView, trust: tuple[str, ...]
) -> Establishment:
    return establish_claim(
        claim.claim, parties=claim.parties(), problems=(), view=view, trust=trust
    )


def derivation_establishment(
    view: ProvenanceView,
    uri: str,
    trust: Iterable[str],
    *,
    interfaces: Mapping[str, tuple[InterfaceSymbol, ...]] | None = None,
    blobs: Mapping[str, str] | None = None,
) -> Establishment:
    """Where a derivation claim stands under a trust set.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    uri : str
        The claim's AT-URI.
    trust : Iterable[str]
        The DIDs of the trusted indexes.
    interfaces : Mapping[str, tuple[InterfaceSymbol, ...]] | None
        For source-level checking, each release's interface by URI; the
        claim is checked at record level when omitted.
    blobs : Mapping[str, str] | None
        For source-level checking of file sources, each file's blob id at
        its commit.

    Returns
    -------
    Establishment
        Its state and evidence; an inconsistent claim carries its problems.

    Raises
    ------
    PackageIndexError
        If the record does not exist or is malformed.
    """
    trusted = tuple(sorted(set(trust)))
    claim = read_derivation(view, uri)
    sources = {item.ref.uri for item in claim.sources}
    candidates = [
        other
        for other in discover_derivations(view, sources, trusted)
        if other.claim != claim.claim
        and sources & {item.ref.uri for item in other.sources}
        and _evidenced(other, view, trusted).state in ("established",)
    ]
    while True:
        failing = [
            other
            for other in candidates
            if check_derivation(
                other,
                records=view.live(_references(other)),
                others=tuple(item for item in candidates if item != other),
            )
        ]
        if not failing:
            break
        candidates = [other for other in candidates if other not in failing]
    problems = check_derivation(
        claim,
        records=view.live(_references(claim)),
        interfaces=interfaces,
        blobs=blobs,
        others=tuple(candidates),
    )
    return establish_claim(
        claim.claim,
        parties=claim.parties(),
        problems=problems,
        view=view,
        trust=trusted,
    )


class DerivationStatus(dx.Model):
    """A derivation claim and where it stands.

    Attributes
    ----------
    claim : Derivation
        The claim.
    establishment : Establishment
        Its state and evidence.
    """

    claim: Derivation
    establishment: Establishment


def derivation_statuses(
    view: ProvenanceView, releases: Iterable[str], trust: Iterable[str]
) -> tuple[DerivationStatus, ...]:
    """Every derivation claim naming some releases, with where it stands.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    releases : Iterable[str]
        Release record AT-URIs.
    trust : Iterable[str]
        The DIDs of the trusted indexes.

    Returns
    -------
    tuple[DerivationStatus, ...]
        The claims, by URI, each with its record-level establishment.
    """
    trusted = tuple(sorted(set(trust)))
    return tuple(
        DerivationStatus(
            claim=claim,
            establishment=derivation_establishment(view, claim.claim.uri, trusted),
        )
        for claim in discover_derivations(view, releases, trusted)
    )


def publish_derivation(
    repository: RecordRepository,
    view: ProvenanceView,
    *,
    sources: Iterable[ClaimRelease],
    targets: Iterable[ClaimRelease],
    pairs: Iterable[Pair],
    dropped: Iterable[Drop] = (),
    complete: Iterable[int] = (),
    file_sources: Iterable[FileSource] = (),
    from_files: Iterable[FromFile] = (),
    note: str = "",
    interfaces: Mapping[str, tuple[InterfaceSymbol, ...]] | None = None,
    blobs: Mapping[str, str] | None = None,
    trust: Iterable[str] = (),
    dry_run: bool = False,
) -> Derivation:
    """Check and publish a derivation claim under a fresh TID key.

    Parameters
    ----------
    repository : RecordRepository
        The author's repository, signed in.
    view : ProvenanceView
        The records.
    sources, targets, pairs, dropped, complete, file_sources, from_files, note
        The claim's fields (`derivation_record`).
    interfaces : Mapping[str, tuple[InterfaceSymbol, ...]] | None
        Each release's interface, to check the claim at source level before
        publishing; record level when omitted.
    blobs : Mapping[str, str] | None
        Each file source's blob id at its commit, for source-level checking.
    trust : Iterable[str]
        The trusted indexes, whose established claims about the same
        sources count toward coverage.
    dry_run : bool
        Check the claim and return it without writing it; its URI then has
        the record key ``draft`` and its CID is empty.

    Returns
    -------
    Derivation
        The claim as written (or as it would be written).

    Raises
    ------
    ProvenanceAuthoringError
        If the claim fails a check.
    """
    fields = {
        "sources": tuple(sources),
        "targets": tuple(targets),
        "pairs": tuple(pairs),
        "dropped": tuple(dropped),
        "complete": tuple(complete),
        "file_sources": tuple(file_sources),
        "from_files": tuple(from_files),
    }
    value = derivation_record(
        sources=fields["sources"],
        targets=fields["targets"],
        pairs=fields["pairs"],
        dropped=fields["dropped"],
        complete=fields["complete"],
        file_sources=fields["file_sources"],
        from_files=fields["from_files"],
        note=note,
    )
    draft = parse_derivation(
        StrongRef(
            uri=record_uri(repository.did, DERIVATION_COLLECTION, _DRAFT_KEY), cid=""
        ),
        value,
    )
    trusted = tuple(sorted(set(trust)))
    sources_uris = {item.ref.uri for item in draft.sources}
    others = tuple(
        other
        for other in discover_derivations(view, sources_uris, trusted)
        if _evidenced(other, view, trusted).established
    )
    problems = check_derivation(
        draft,
        records=view.live(_references(draft)),
        interfaces=interfaces,
        blobs=blobs,
        others=others,
    )
    if problems:
        raise ProvenanceAuthoringError(
            "the derivation would not hold: "
            + "; ".join(item.render() for item in problems),
            problems,
        )
    if dry_run:
        return draft
    stored = repository.create_record(DERIVATION_COLLECTION, new_tid(), value)
    view.forget(repository.did)
    return parse_derivation(
        StrongRef(
            uri=record_uri(repository.did, DERIVATION_COLLECTION, stored.rkey),
            cid=stored.cid,
        ),
        value,
    )


# -- workspace derivation records --------------------------------------------------


def workspace_derivation_record(
    kind: WorkspaceKind,
    sources: Iterable[StrongRef],
    target: StrongRef,
    *,
    witnesses: Iterable[StrongRef] = (),
    members: Iterable[MemberEdge] | None = None,
    new: Iterable[StrongRef] = (),
    note: str = "",
    created: datetime | None = None,
) -> JsonObject:
    """The value of a workspace derivation record.

    Parameters
    ----------
    kind : WorkspaceKind
        ``factored``, ``gathered``, or ``merged``.
    sources : Iterable[StrongRef]
        Workspace releases, or package releases for ``gathered``.
    target : StrongRef
        The target workspace release.
    witnesses : Iterable[StrongRef]
        The package-level claims the member relation rests on.
    members : Iterable[MemberEdge] | None
        The member relation, recorded when given.
    new : Iterable[StrongRef]
        Target members with no source.
    note : str
        The author's note.
    created : datetime | None
        The creation time; now when omitted.

    Returns
    -------
    JsonObject
        The record value.
    """
    value: JsonObject = {
        "$type": WORKSPACE_DERIVATION_COLLECTION,
        "kind": kind,
        "sources": [item.to_json() for item in sources],
        "target": target.to_json(),
        "createdAt": _timestamp(created),
    }
    for key, items in (("witnesses", witnesses), ("new", new)):
        listed: list[JsonValue] = [item.to_json() for item in items]
        if listed:
            value[key] = listed
    if members is not None:
        value["members"] = [
            {
                "source": edge.source.to_json(),
                "target": edge.target.to_json(),
                "via": edge.via,
            }
            for edge in members
        ]
    if note:
        value["note"] = note
    return value


def parse_workspace_derivation(
    claim: StrongRef, value: JsonValue
) -> WorkspaceDerivation:
    """Read a workspace derivation record.

    Parameters
    ----------
    claim : StrongRef
        The record's URI and CID.
    value : JsonValue
        Its value.

    Returns
    -------
    WorkspaceDerivation
        The claim.

    Raises
    ------
    PackageIndexError
        If the value is not a well-formed workspace derivation record.
    """
    where = claim.uri
    table = _typed(value, WORKSPACE_DERIVATION_COLLECTION, where)
    kind = _text(table, "kind", where)
    found_kind = _KINDS.get(kind)
    if found_kind is None:
        raise PackageIndexError(
            f"{where}: kind {kind!r} is not one of {WORKSPACE_KINDS}"
        )
    members: tuple[MemberEdge, ...] | None = None
    if "members" in table:
        edges: list[MemberEdge] = []
        for index, item in enumerate(_items(table, "members", where)):
            at = f"{where}: members[{index}]"
            entry = _object(item, at)
            via = _text(entry, "via", at)
            if via not in ("lineage", "derivation"):
                raise PackageIndexError(
                    f"{at}: via {via!r} is not lineage or derivation"
                )
            edges.append(
                MemberEdge(
                    source=_ref(entry, "source", at),
                    target=_ref(entry, "target", at),
                    via="lineage" if via == "lineage" else "derivation",
                )
            )
        members = tuple(edges)

    def references(key: str) -> tuple[StrongRef, ...]:
        return tuple(
            parse_strong_ref(item, f"{where}: {key}[{index}]")
            for index, item in enumerate(_items(table, key, where))
        )

    return WorkspaceDerivation(
        claim=claim,
        author=did_of(claim.uri),
        kind=found_kind,
        sources=references("sources"),
        target=_ref(table, "target", where),
        witnesses=references("witnesses"),
        members=members,
        new=references("new"),
        note=_text(table, "note", where, required=False),
    )


def read_workspace_derivation(view: ProvenanceView, uri: str) -> WorkspaceDerivation:
    """Read one workspace derivation claim as it stands.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    uri : str
        The claim's AT-URI.

    Returns
    -------
    WorkspaceDerivation
        The claim.

    Raises
    ------
    PackageIndexError
        If the record does not exist, is not a workspace derivation, or is
        malformed.
    """
    if collection_of(uri) != WORKSPACE_DERIVATION_COLLECTION:
        raise PackageIndexError(
            f"{uri} is not a {WORKSPACE_DERIVATION_COLLECTION} record"
        )
    record = view.record(uri)
    if record is None:
        raise PackageIndexError(f"{uri} does not exist")
    return parse_workspace_derivation(StrongRef(uri=uri, cid=record.cid), record.value)


def workspace_members(view: ProvenanceView, uri: str) -> tuple[StrongRef, ...]:
    """The pinned member releases of a workspace release.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    uri : str
        The workspace release's AT-URI.

    Returns
    -------
    tuple[StrongRef, ...]
        Each member's release record, pinned; empty when the record does
        not exist (the claim then fails its live-reference check).

    Raises
    ------
    PackageIndexError
        If the record is not a workspace release, or is malformed.
    """
    if collection_of(uri) != WORKSPACE_RELEASE_COLLECTION:
        raise PackageIndexError(f"{uri} is not a {WORKSPACE_RELEASE_COLLECTION} record")
    record = view.record(uri)
    if record is None:
        return ()
    release = parse_workspace_release(record, did=did_of(uri))
    return tuple(
        StrongRef(uri=member.release, cid=member.release_cid)
        for member in release.members
    )


def release_order(
    view: ProvenanceView, releases: Iterable[str], trust: Iterable[str]
) -> frozenset[ReleasePair]:
    """``iota`` over some package releases: pairs of one lineage in version order.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    releases : Iterable[str]
        Package release record AT-URIs.
    trust : Iterable[str]
        The DIDs of the trusted indexes, which decide the successions.

    Returns
    -------
    frozenset[ReleasePair]
        Every ``(r, t)`` of the lineages the releases belong to with
        ``v(r) <= v(t)``.
    """
    trusted = tuple(sorted(set(trust)))
    publications = sorted(
        {
            publication_of_release(uri)
            for uri in releases
            if collection_of(uri) == COLLECTION
        }
    )
    order: set[ReleasePair] = set()
    done: set[str] = set()
    heads: dict[str, str] = {}

    def head(publication: str) -> str:
        """The newest publication of a package, a compared dependency's too.

        Parameters
        ----------
        publication : str
            The package record's AT-URI.

        Returns
        -------
        str
            The AT-URI of its lineage's head.
        """
        if publication not in heads:
            found = lineages(successions(publication, view, trusted))
            lineage = lineage_of(publication, found)
            heads.update(dict.fromkeys(lineage.publications, lineage.head))
        return heads[publication]

    for publication in publications:
        if publication in done:
            continue
        lineage = lineage_of(
            publication, lineages(successions(publication, view, trusted))
        )
        done.update(lineage.publications)
        joined = lineage_releases(
            lineage,
            {uri: view.releases(uri) for uri in lineage.publications},
            head,
        )
        order |= lineage_order(joined)
    return frozenset(order)


def _witness(
    view: ProvenanceView, reference: StrongRef, trust: tuple[str, ...]
) -> Witness:
    collection = collection_of(reference.uri)
    live = view.cid(reference.uri) == reference.cid
    if collection == DERIVATION_COLLECTION and live:
        claim = read_derivation(view, reference.uri)
        return Witness(
            claim=reference,
            established=derivation_establishment(
                view, reference.uri, trust
            ).established,
            projection=tuple(
                sorted(
                    package_projection(claim_relation(claim)),
                    key=lambda pair: (pair.source, pair.target),
                )
            ),
            via="derivation",
        )
    if collection == SUCCESSION_COLLECTION and live:
        succession = view.succession_claim(reference.uri)
        status = MATCHED_PAIR.status(succession, view, trust)
        later = view.releases(succession.successor.uri)
        projection = {
            ReleasePair(source=item.release.uri, target=release.uri)
            for item in succession.carried
            for release in later
        }
        return Witness(
            claim=reference,
            established=status.establishment.established,
            projection=tuple(
                sorted(projection, key=lambda pair: (pair.source, pair.target))
            ),
            via="lineage",
        )
    return Witness(
        claim=reference,
        established=False,
        projection=(),
        via="lineage" if collection == SUCCESSION_COLLECTION else "derivation",
    )


def workspace_establishment(
    view: ProvenanceView, uri: str, trust: Iterable[str]
) -> Establishment:
    """Where a workspace derivation claim stands under a trust set.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    uri : str
        The claim's AT-URI.
    trust : Iterable[str]
        The DIDs of the trusted indexes.

    Returns
    -------
    Establishment
        Its state and evidence; an inconsistent claim carries its problems
        (W1 to W5).

    Raises
    ------
    PackageIndexError
        If the record, or a workspace release it names, is malformed.
    """
    trusted = tuple(sorted(set(trust)))
    claim = read_workspace_derivation(view, uri)
    _, _, _, problems = workspace_checks(view, claim, trusted)
    return establish_claim(
        claim.claim,
        parties=claim.parties(),
        problems=problems,
        view=view,
        trust=trusted,
    )


def workspace_checks(
    view: ProvenanceView,
    claim: WorkspaceDerivation,
    trust: tuple[str, ...],
    *,
    target_members: tuple[StrongRef, ...] | None = None,
) -> tuple[
    dict[str, tuple[StrongRef, ...]],
    tuple[Witness, ...],
    frozenset[ReleasePair],
    tuple[Problem, ...],
]:
    """Read the evidence and check a workspace derivation.

    Parameters
    ----------
    view : ProvenanceView
        The releases and witnesses.
    claim : WorkspaceDerivation
        The claim.
    trust : tuple[str, ...]
        Trusted indexes.
    target_members : tuple[StrongRef, ...] | None
        Reviewed membership of a planned workspace release, when supplied.

    Returns
    -------
    tuple
        Membership, witnesses, release order, and the problems with the claim.

    Raises
    ------
    PackageIndexError
        A referenced record is malformed.
    """
    workspaces = () if claim.kind == "gathered" else claim.sources
    membership = {item.uri: workspace_members(view, item.uri) for item in workspaces}
    membership[claim.target.uri] = (
        workspace_members(view, claim.target.uri)
        if target_members is None
        else target_members
    )
    members = {member.uri for pinned in membership.values() for member in pinned}
    if claim.kind == "gathered":
        members |= {item.uri for item in claim.sources}
    witnesses = tuple(_witness(view, reference, trust) for reference in claim.witnesses)
    references = [
        claim.target.uri,
        *(item.uri for item in claim.sources),
        *(item.uri for item in claim.witnesses),
        *(item.uri for item in claim.new),
    ]
    if claim.members is not None:
        references += [edge.source.uri for edge in claim.members]
        references += [edge.target.uri for edge in claim.members]
    order = release_order(view, members, trust)
    problems = check_workspace_derivation(
        claim,
        records=view.live(references),
        membership=membership,
        witnesses=witnesses,
        order=order,
    )
    return membership, witnesses, order, problems


def publish_workspace_derivation(
    repository: RecordRepository,
    view: ProvenanceView,
    kind: WorkspaceKind,
    sources: Iterable[StrongRef],
    target: StrongRef,
    *,
    witnesses: Iterable[StrongRef] = (),
    record_members: bool = True,
    new: Iterable[StrongRef] = (),
    note: str = "",
    trust: Iterable[str] = (),
    dry_run: bool = False,
) -> WorkspaceDerivation:
    """Check and publish a workspace derivation claim under a fresh TID key.

    Parameters
    ----------
    repository : RecordRepository
        The author's repository, signed in.
    view : ProvenanceView
        The records.
    kind : WorkspaceKind
        ``factored``, ``gathered``, or ``merged``.
    sources : Iterable[StrongRef]
        Workspace releases, or package releases for ``gathered``.
    target : StrongRef
        The author's target workspace release.
    witnesses : Iterable[StrongRef]
        The package-level claims the member relation rests on.
    record_members : bool
        Whether to record the computed member relation.
    new : Iterable[StrongRef]
        Target members with no source.
    note : str
        The author's note.
    trust : Iterable[str]
        The trusted indexes, which decide the witnesses and the lineages.
    dry_run : bool
        Check the claim and return it without writing it; its URI then has
        the record key ``draft`` and its CID is empty.

    Returns
    -------
    WorkspaceDerivation
        The claim as written (or as it would be written).

    Raises
    ------
    ProvenanceAuthoringError
        If the claim fails a check.
    """
    trusted = tuple(sorted(set(trust)))
    source_refs = tuple(sources)
    witness_refs = tuple(witnesses)
    new_refs = tuple(new)
    value = workspace_derivation_record(
        kind, source_refs, target, witnesses=witness_refs, new=new_refs, note=note
    )
    draft = parse_workspace_derivation(
        StrongRef(
            uri=record_uri(repository.did, WORKSPACE_DERIVATION_COLLECTION, _DRAFT_KEY),
            cid="",
        ),
        value,
    )
    membership, witness_values, order, problems = workspace_checks(view, draft, trusted)
    if problems:
        raise ProvenanceAuthoringError(
            "the workspace derivation would not hold: "
            + "; ".join(item.render() for item in problems),
            problems,
        )
    if record_members:
        relevant = [witness for witness in witness_values if witness.established]
        edges = member_relation(draft, membership, relevant, order)
        value = workspace_derivation_record(
            kind,
            source_refs,
            target,
            witnesses=witness_refs,
            members=edges,
            new=new_refs,
            note=note,
        )
    if dry_run:
        return parse_workspace_derivation(draft.claim, value)
    stored = repository.create_record(WORKSPACE_DERIVATION_COLLECTION, new_tid(), value)
    view.forget(repository.did)
    return parse_workspace_derivation(
        StrongRef(
            uri=record_uri(
                repository.did, WORKSPACE_DERIVATION_COLLECTION, stored.rkey
            ),
            cid=stored.cid,
        ),
        value,
    )


__all__ = [
    "CLAIM_COLLECTIONS",
    "MATCHED_PAIR",
    "RELEASE_COLLECTIONS",
    "VERDICTS",
    "WORKSPACE_KINDS",
    "CarriedRelease",
    "DerivationStatus",
    "MatchedPair",
    "Problem",
    "ProvenanceAuthoringError",
    "ProvenanceView",
    "SuccessionClaim",
    "SuccessionRepresentation",
    "SuccessionStatus",
    "attest",
    "attestation_record",
    "claim_parties",
    "claim_succession",
    "derivation_claims",
    "derivation_establishment",
    "derivation_record",
    "derivation_statuses",
    "discover_derivations",
    "endorse",
    "endorsement_record",
    "establish_claim",
    "new_tid",
    "parse_attestation",
    "parse_derivation",
    "parse_endorsement",
    "parse_revocation",
    "parse_strong_ref",
    "parse_succession",
    "parse_workspace_derivation",
    "publish_derivation",
    "publish_workspace_derivation",
    "read_derivation",
    "read_succession",
    "read_workspace_derivation",
    "record_uri",
    "release_order",
    "revocation_record",
    "revoke",
    "succession_problems",
    "succession_record",
    "successions",
    "trust_set",
    "workspace_derivation_record",
    "workspace_establishment",
    "published_workspace_members",
]


published_workspace_members = workspace_members
"""The member references of a published workspace release."""
