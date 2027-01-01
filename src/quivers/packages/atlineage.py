"""Successions, endorsements, revocations, and attestations on atproto.

A move of a package between accounts is a matched pair: the successor's
``dev.quivers.package.succession`` claim, and the predecessor's
``dev.quivers.provenance.endorsement`` pinning it by CID. When the
predecessor's account is lost, a trusted index's
``dev.quivers.index.attestation`` stands in for the endorsement, and an index
disputes a claim the same way. `successions` is the one function the rest of
Quivers reads moves through; it returns `quivers.packages.lineage.Succession`
values, so another representation of moves plugs in behind
`SuccessionRepresentation` without touching lineages, resolution, lockfiles,
or displays.

`ProvenanceView` reads the records, caching every collection it lists per
account, and finds successions with no backlink indexer: from a predecessor
through its endorsements, from a successor through its claims, and through
the trusted indexes' attestations, repeating in both directions until the
chain ends.

The authoring functions (`claim_succession`, `endorse`, `revoke`, `attest`)
create records under fresh TID keys and never edit or delete one: a
correction is a new claim plus a revocation of the old one.

This module imports only the record layers below provenance checking
(`quivers.packages.lineage`, `quivers.packages.claims`, and the atproto
index modules), so resolution can import it.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import Protocol

import didactic.api as dx

from quivers.packages import atindex
from quivers.packages.atindex import PublishedVersion, parse_record
from quivers.packages.atnames import (
    ATTESTATION_COLLECTION,
    COLLECTION,
    DERIVATION_COLLECTION,
    ENDORSEMENT_COLLECTION,
    PACKAGE_COLLECTION,
    REVOCATION_COLLECTION,
    SCHEME,
    SUCCESSION_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
)
from quivers.packages.atrepo import (
    JsonObject,
    JsonValue,
    RecordRepository,
    actor_of,
    is_atproto_index,
    StoredRecord,
)
from quivers.packages.claims import (
    Attestation,
    ClaimState,
    Endorsement,
    Establishment,
    Problem,
    Revocation,
    Verdict,
    establish,
)
from quivers.packages.index import PackageIndexError
from quivers.packages.manifest import DEFAULT_INDEX_NAME, IndexSource, Manifest
from quivers.packages.lineage import (
    LineageError,
    StrongRef,
    Succession,
    WithinVersionPair,
    check_succession_ends,
    collection_of,
    did_of,
    rkey_of,
)

CLAIM_COLLECTIONS: tuple[str, ...] = (
    SUCCESSION_COLLECTION,
    DERIVATION_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
)
"""The collections whose records are claims."""

RELEASE_COLLECTIONS: dict[str, str] = {
    PACKAGE_COLLECTION: COLLECTION,
    WORKSPACE_COLLECTION: WORKSPACE_RELEASE_COLLECTION,
}
"""The release collection of each publication collection."""

VERDICTS: tuple[Verdict, ...] = ("attests", "disputes")
"""The attestation verdicts this release gives weight to."""

_TID_ALPHABET = "234567abcdefghijklmnopqrstuvwxyz"


def new_tid() -> str:
    """A fresh atproto TID record key: microseconds since the epoch and a clock id.

    Returns
    -------
    str
        Thirteen base32-sortable characters.
    """
    value = ((time.time_ns() // 1000) << 10) | secrets.randbits(10)
    return "".join(_TID_ALPHABET[(value >> shift) & 31] for shift in range(60, -1, -5))


def publication_of_release(uri: str) -> str:
    """The package or workspace a release record is a release of.

    Parameters
    ----------
    uri : str
        The release record's AT-URI.

    Returns
    -------
    str
        The publication's AT-URI, which the release's key begins with.

    Raises
    ------
    PackageIndexError
        If the record is of no release collection.
    """
    collection = collection_of(uri)
    for publication, releases in RELEASE_COLLECTIONS.items():
        if releases == collection:
            return record_uri(did_of(uri), publication, rkey_of(uri).partition(":")[0])
    raise PackageIndexError(f"{uri} is not a release record")


def _now(created: datetime | None) -> str:
    moment = created if created is not None else datetime.now(UTC)
    return moment.isoformat().replace("+00:00", "Z")


def record_uri(did: str, collection: str, rkey: str) -> str:
    """The AT-URI of a record.

    Parameters
    ----------
    did : str
        The repository's DID.
    collection : str
        The collection.
    rkey : str
        The record key.

    Returns
    -------
    str
        ``at://<did>/<collection>/<rkey>``.
    """
    return f"{SCHEME}{did}/{collection}/{rkey}"


# -- record parsing helpers ------------------------------------------------------


def _object(value: JsonValue, where: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, dict):
        raise PackageIndexError(f"{where}: a record value must be an object")
    return value


def _typed(value: JsonValue, collection: str, where: str) -> Mapping[str, JsonValue]:
    table = _object(value, where)
    kind = table.get("$type")
    if kind != collection:
        raise PackageIndexError(f"{where}: a {kind} record, not a {collection}")
    return table


def _text(
    table: Mapping[str, JsonValue], key: str, where: str, *, required: bool = True
) -> str:
    value = table.get(key)
    if value is None and not required:
        return ""
    if not isinstance(value, str):
        raise PackageIndexError(f"{where}: {key} must be a string")
    return value


def _items(
    table: Mapping[str, JsonValue], key: str, where: str
) -> tuple[JsonValue, ...]:
    value = table.get(key, ())
    if not isinstance(value, list | tuple):
        raise PackageIndexError(f"{where}: {key} must be an array")
    return tuple(value)


def parse_strong_ref(value: JsonValue, where: str) -> StrongRef:
    """Read a ``com.atproto.repo.strongRef`` value.

    Parameters
    ----------
    value : JsonValue
        The value.
    where : str
        The diagnostics name of the field.

    Returns
    -------
    StrongRef
        The reference.

    Raises
    ------
    PackageIndexError
        If it is not an object with string ``uri`` and ``cid``, or the URI is
        not an AT-URI of a record.
    """
    table = _object(value, where)
    uri = _text(table, "uri", where)
    if not uri.startswith(SCHEME) or uri.removeprefix(SCHEME).count("/") != 2:
        raise PackageIndexError(f"{where}: {uri} is not the AT-URI of a record")
    return StrongRef(uri=uri, cid=_text(table, "cid", where))


def _ref(table: Mapping[str, JsonValue], key: str, where: str) -> StrongRef:
    if key not in table:
        raise PackageIndexError(f"{where}: {key} is required")
    return parse_strong_ref(table[key], f"{where}: {key}")


def _stored_ref(did: str, collection: str, record: StoredRecord) -> StrongRef:
    return StrongRef(uri=record_uri(did, collection, record.rkey), cid=record.cid)


# -- successions -------------------------------------------------------------------


class CarriedRelease(dx.Model):
    """A predecessor's release a succession carries into the lineage.

    Attributes
    ----------
    release : StrongRef
        The predecessor's release record.
    republished : StrongRef | None
        The successor's release of the same version, for a move within a
        version.
    """

    release: StrongRef
    republished: StrongRef | None = None


class SuccessionClaim(dx.Model):
    """A ``dev.quivers.package.succession`` record as read.

    Attributes
    ----------
    claim : StrongRef
        The record.
    predecessor : StrongRef
        The predecessor's package (or workspace) record, pinned.
    successor : StrongRef
        The successor's record of the same collection and name, pinned.
    carried : tuple[CarriedRelease, ...]
        The predecessor's releases in the lineage.
    note : str
        The author's note.
    created_at : str
        When it was created.
    """

    claim: StrongRef
    predecessor: StrongRef
    successor: StrongRef
    carried: tuple[CarriedRelease, ...]
    note: str = ""
    created_at: str = ""

    @property
    def author(self) -> str:
        """The account whose repository holds the claim.

        Returns
        -------
        str
            Its DID.
        """
        return did_of(self.claim.uri)

    def parties(self) -> tuple[str, ...]:
        """The accounts other than the author whose records it uses as sources.

        Returns
        -------
        tuple[str, ...]
            The predecessor's DID, unless the author publishes it.
        """
        party = did_of(self.predecessor.uri)
        return () if party == self.author else (party,)

    def succession(self, evidence: Establishment | None = None) -> Succession:
        """The claim as the succession every consumer reads.

        Parameters
        ----------
        evidence : Establishment | None
            What established it; ``None`` reads the claim without evidence.

        Returns
        -------
        Succession
            The predecessor and successor URIs, the carried releases, the
            within-version pairs, and the evidence.
        """
        return Succession(
            claim=self.claim,
            predecessor=self.predecessor.uri,
            successor=self.successor.uri,
            carried=tuple(item.release for item in self.carried),
            pairs=tuple(
                WithinVersionPair(predecessor=item.release, successor=item.republished)
                for item in self.carried
                if item.republished is not None
            ),
            evidence=() if evidence is None else evidence.evidence,
        )


def succession_record(
    predecessor: StrongRef,
    successor: StrongRef,
    carried: Iterable[CarriedRelease],
    *,
    note: str = "",
    created: datetime | None = None,
) -> JsonObject:
    """The value of a succession record.

    Parameters
    ----------
    predecessor : StrongRef
        The predecessor's package or workspace record.
    successor : StrongRef
        The successor's record.
    carried : Iterable[CarriedRelease]
        The predecessor's releases in the lineage.
    note : str
        The author's note.
    created : datetime | None
        The creation time; now when omitted.

    Returns
    -------
    JsonObject
        The record value.
    """
    items: list[JsonValue] = []
    for item in carried:
        entry: JsonObject = {"release": item.release.to_json()}
        if item.republished is not None:
            entry["republished"] = item.republished.to_json()
        items.append(entry)
    value: JsonObject = {
        "$type": SUCCESSION_COLLECTION,
        "predecessor": predecessor.to_json(),
        "successor": successor.to_json(),
        "carried": items,
        "createdAt": _now(created),
    }
    if note:
        value["note"] = note
    return value


def parse_succession(claim: StrongRef, value: JsonValue) -> SuccessionClaim:
    """Read a succession record.

    Parameters
    ----------
    claim : StrongRef
        The record's URI and CID.
    value : JsonValue
        Its value.

    Returns
    -------
    SuccessionClaim
        The claim.

    Raises
    ------
    PackageIndexError
        If the value is not a well-formed succession record.
    """
    where = claim.uri
    table = _typed(value, SUCCESSION_COLLECTION, where)
    carried: list[CarriedRelease] = []
    for index, item in enumerate(_items(table, "carried", where)):
        entry = _object(item, f"{where}: carried[{index}]")
        carried.append(
            CarriedRelease(
                release=_ref(entry, "release", f"{where}: carried[{index}]"),
                republished=(
                    _ref(entry, "republished", f"{where}: carried[{index}]")
                    if "republished" in entry
                    else None
                ),
            )
        )
    if not carried:
        raise PackageIndexError(f"{where}: a succession carries at least one release")
    return SuccessionClaim(
        claim=claim,
        predecessor=_ref(table, "predecessor", where),
        successor=_ref(table, "successor", where),
        carried=tuple(carried),
        note=_text(table, "note", where, required=False),
        created_at=_text(table, "createdAt", where),
    )


# -- evidence records --------------------------------------------------------------


def endorsement_record(
    subject: StrongRef, *, note: str = "", created: datetime | None = None
) -> JsonObject:
    """The value of an endorsement record.

    Parameters
    ----------
    subject : StrongRef
        The claim, pinned by CID.
    note : str
        The endorser's note.
    created : datetime | None
        The creation time; now when omitted.

    Returns
    -------
    JsonObject
        The record value.
    """
    value: JsonObject = {
        "$type": ENDORSEMENT_COLLECTION,
        "subject": subject.to_json(),
        "createdAt": _now(created),
    }
    if note:
        value["note"] = note
    return value


def parse_endorsement(ref: StrongRef, value: JsonValue) -> Endorsement:
    """Read an endorsement record.

    Parameters
    ----------
    ref : StrongRef
        The record's URI and CID.
    value : JsonValue
        Its value.

    Returns
    -------
    Endorsement
        The endorsement.

    Raises
    ------
    PackageIndexError
        If the value is not a well-formed endorsement.
    """
    table = _typed(value, ENDORSEMENT_COLLECTION, ref.uri)
    return Endorsement(
        ref=ref,
        subject=_ref(table, "subject", ref.uri),
        note=_text(table, "note", ref.uri, required=False),
    )


def revocation_record(
    subject: StrongRef, reason: str, *, created: datetime | None = None
) -> JsonObject:
    """The value of a revocation record.

    Parameters
    ----------
    subject : StrongRef
        The revoked record, pinned by CID.
    reason : str
        Why.
    created : datetime | None
        The creation time; now when omitted.

    Returns
    -------
    JsonObject
        The record value.
    """
    return {
        "$type": REVOCATION_COLLECTION,
        "subject": subject.to_json(),
        "reason": reason,
        "createdAt": _now(created),
    }


def parse_revocation(ref: StrongRef, value: JsonValue) -> Revocation:
    """Read a revocation record.

    Parameters
    ----------
    ref : StrongRef
        The record's URI and CID.
    value : JsonValue
        Its value.

    Returns
    -------
    Revocation
        The revocation.

    Raises
    ------
    PackageIndexError
        If the value is not a well-formed revocation.
    """
    table = _typed(value, REVOCATION_COLLECTION, ref.uri)
    return Revocation(
        ref=ref,
        subject=_ref(table, "subject", ref.uri),
        reason=_text(table, "reason", ref.uri),
    )


def attestation_record(
    subject: StrongRef,
    verdict: Verdict,
    *,
    stands_for: Iterable[str] = (),
    checks: Iterable[str] = (),
    checker: str = "",
    reason: str = "",
    created: datetime | None = None,
) -> JsonObject:
    """The value of an index attestation record.

    Parameters
    ----------
    subject : StrongRef
        The claim, pinned by CID.
    verdict : Verdict
        ``attests`` or ``disputes``.
    stands_for : Iterable[str]
        Parties whose endorsement it replaces.
    checks : Iterable[str]
        What the index checked (``records``, ``content``).
    checker : str
        The Quivers release that checked.
    reason : str
        Why (``account-lost``, ``account-compromised``, ``review``, ...).
    created : datetime | None
        The creation time; now when omitted.

    Returns
    -------
    JsonObject
        The record value.
    """
    value: JsonObject = {
        "$type": ATTESTATION_COLLECTION,
        "subject": subject.to_json(),
        "verdict": verdict,
        "createdAt": _now(created),
    }
    parties: list[JsonValue] = list(stands_for)
    checked: list[JsonValue] = list(checks)
    if parties:
        value["standsFor"] = parties
    if checked:
        value["checks"] = checked
    if checker:
        value["checker"] = checker
    if reason:
        value["reason"] = reason
    return value


def parse_attestation(ref: StrongRef, value: JsonValue) -> Attestation | None:
    """Read an attestation record.

    The verdict is an open set on the wire; a verdict outside `VERDICTS`
    carries no weight in this release, so such a record reads as ``None``.

    Parameters
    ----------
    ref : StrongRef
        The record's URI and CID.
    value : JsonValue
        Its value.

    Returns
    -------
    Attestation | None
        The attestation, or ``None`` for a verdict this release does not
        give weight to.

    Raises
    ------
    PackageIndexError
        If the value is not a well-formed attestation.
    """
    table = _typed(value, ATTESTATION_COLLECTION, ref.uri)
    verdict = _text(table, "verdict", ref.uri)
    strings: dict[str, tuple[str, ...]] = {}
    for key in ("standsFor", "checks"):
        items = _items(table, key, ref.uri)
        found = tuple(item for item in items if isinstance(item, str))
        if len(found) != len(items):
            raise PackageIndexError(f"{ref.uri}: {key} must be an array of strings")
        strings[key] = found
    subject = _ref(table, "subject", ref.uri)
    checker = _text(table, "checker", ref.uri, required=False)
    reason = _text(table, "reason", ref.uri, required=False)
    for known in VERDICTS:
        if verdict == known:
            return Attestation(
                ref=ref,
                subject=subject,
                verdict=known,
                stands_for=strings["standsFor"],
                checks=strings["checks"],
                checker=checker,
                reason=reason,
            )
    return None


# -- the view ----------------------------------------------------------------------


class ProvenanceView:
    """Provenance records read from the network, cached per account.

    Each collection is listed once per account and kept, so one view is a
    consistent snapshot; `forget` drops an account's cache after writing to
    it.

    Parameters
    ----------
    connect : Callable[[str], RecordRepository] | None
        Reaches an account's repository from its ``at://`` URL; when
        omitted, `quivers.packages.atindex.connect_repository`, looked up at
        each call.
    """

    def __init__(
        self, connect: Callable[[str], RecordRepository] | None = None
    ) -> None:
        self._connect = connect
        self._repositories: dict[str, RecordRepository] = {}
        self._records: dict[tuple[str, str], dict[str, StoredRecord]] = {}
        self._malformed: dict[str, Problem] = {}

    def repository(self, did: str) -> RecordRepository:
        """The repository of an account.

        Parameters
        ----------
        did : str
            The account's DID (or handle).

        Returns
        -------
        RecordRepository
            Its repository, connected once.
        """
        found = self._repositories.get(did)
        if found is None:
            connect = self._connect or atindex.connect_repository
            found = connect(f"{SCHEME}{did}")
            self._repositories[did] = found
        return found

    def records(self, did: str, collection: str) -> dict[str, StoredRecord]:
        """Every record of one collection in one repository, by record key.

        Parameters
        ----------
        did : str
            The account's DID.
        collection : str
            The collection.

        Returns
        -------
        dict[str, StoredRecord]
            The records, listed once per view.
        """
        key = (did, collection)
        found = self._records.get(key)
        if found is None:
            listed = self.repository(did).list_records(collection)
            found = {record.rkey: record for record in listed}
            self._records[key] = found
        return found

    def record(self, uri: str) -> StoredRecord | None:
        """The record at an AT-URI.

        Parameters
        ----------
        uri : str
            The record's AT-URI.

        Returns
        -------
        StoredRecord | None
            The record, or ``None`` when it does not exist.
        """
        return self.records(did_of(uri), collection_of(uri)).get(rkey_of(uri))

    def cid(self, uri: str) -> str | None:
        """The current CID of the record at an AT-URI.

        Parameters
        ----------
        uri : str
            The record's AT-URI.

        Returns
        -------
        str | None
            Its CID, or ``None`` when it does not exist.
        """
        found = self.record(uri)
        return None if found is None else found.cid

    def live(self, uris: Iterable[str]) -> dict[str, str]:
        """The current CID of each record that exists.

        Parameters
        ----------
        uris : Iterable[str]
            AT-URIs.

        Returns
        -------
        dict[str, str]
            The CID of each existing record by URI.
        """
        found: dict[str, str] = {}
        for uri in uris:
            cid = self.cid(uri)
            if cid is not None:
                found[uri] = cid
        return found

    def forget(self, did: str) -> None:
        """Drop the cached records of an account, after writing to it.

        Parameters
        ----------
        did : str
            The account's DID.
        """
        for key in [key for key in self._records if key[0] == did]:
            del self._records[key]

    def note_malformed(self, uri: str, error: PackageIndexError) -> None:
        """Record a provenance record that could not be read.

        Parameters
        ----------
        uri : str
            The record.
        error : PackageIndexError
            Why it could not be read.
        """
        self._malformed[uri] = Problem(code="provenance-malformed", message=str(error))

    @property
    def malformed(self) -> tuple[Problem, ...]:
        """Provenance records the view met that could not be read.

        Returns
        -------
        tuple[Problem, ...]
            One problem per record, by URI.
        """
        return tuple(self._malformed[uri] for uri in sorted(self._malformed))

    def _read[T](
        self,
        did: str,
        collection: str,
        parse: Callable[[StrongRef, JsonValue], T],
    ) -> list[T]:
        found: list[T] = []
        for record in self.records(did, collection).values():
            ref = _stored_ref(did, collection, record)
            try:
                found.append(parse(ref, record.value))
            except PackageIndexError as error:
                self.note_malformed(ref.uri, error)
        return found

    def succession_claims(self, did: str) -> tuple[SuccessionClaim, ...]:
        """The readable succession claims in a repository.

        Parameters
        ----------
        did : str
            The account's DID.

        Returns
        -------
        tuple[SuccessionClaim, ...]
            The claims, by URI; unreadable records go to `malformed`.
        """
        return tuple(
            sorted(
                self._read(did, SUCCESSION_COLLECTION, parse_succession),
                key=lambda claim: claim.claim.uri,
            )
        )

    def succession_claim(self, uri: str) -> SuccessionClaim:
        """Read one succession claim.

        Parameters
        ----------
        uri : str
            Its AT-URI.

        Returns
        -------
        SuccessionClaim
            The claim, as it stands now.

        Raises
        ------
        PackageIndexError
            If the record does not exist, is not a succession, or is
            malformed.
        """
        if collection_of(uri) != SUCCESSION_COLLECTION:
            raise PackageIndexError(f"{uri} is not a {SUCCESSION_COLLECTION} record")
        record = self.record(uri)
        if record is None:
            raise PackageIndexError(f"{uri} does not exist")
        return parse_succession(StrongRef(uri=uri, cid=record.cid), record.value)

    def endorsements(self, did: str) -> tuple[Endorsement, ...]:
        """The readable endorsements in a repository.

        Parameters
        ----------
        did : str
            The account's DID.

        Returns
        -------
        tuple[Endorsement, ...]
            The endorsements.
        """
        return tuple(self._read(did, ENDORSEMENT_COLLECTION, parse_endorsement))

    def revocations(self, did: str) -> tuple[Revocation, ...]:
        """The readable revocations in a repository.

        Parameters
        ----------
        did : str
            The account's DID.

        Returns
        -------
        tuple[Revocation, ...]
            The revocations.
        """
        return tuple(self._read(did, REVOCATION_COLLECTION, parse_revocation))

    def attestations(self, did: str) -> tuple[Attestation, ...]:
        """The readable attestations of known verdict in an index's repository.

        Parameters
        ----------
        did : str
            The index's DID.

        Returns
        -------
        tuple[Attestation, ...]
            The attestations.
        """
        return tuple(
            item
            for item in self._read(did, ATTESTATION_COLLECTION, parse_attestation)
            if item is not None
        )

    def releases(self, publication: str) -> tuple[PublishedVersion, ...]:
        """Every live release of a package publication.

        Parameters
        ----------
        publication : str
            The package record's AT-URI.

        Returns
        -------
        tuple[PublishedVersion, ...]
            Its version records, by version.

        Raises
        ------
        PackageIndexError
            If the publication is not a package record, or one of its version
            records is malformed.
        """
        if collection_of(publication) != PACKAGE_COLLECTION:
            raise PackageIndexError(
                f"{publication} is not a {PACKAGE_COLLECTION} record"
            )
        did, name = did_of(publication), rkey_of(publication)
        found: list[PublishedVersion] = []
        for rkey, record in self.records(did, COLLECTION).items():
            if rkey.partition(":")[0] != name:
                continue
            uri = record_uri(did, COLLECTION, rkey)
            entry = parse_record(record.value, where=uri, package=publication)
            found.append(PublishedVersion(entry=entry, uri=uri, cid=record.cid))
        return tuple(sorted(found, key=lambda item: item.entry.version.key()))


def trust_set(manifest: Manifest, view: ProvenanceView) -> tuple[str, ...]:
    """The DIDs of the indexes a build trusts for provenance.

    These are the atproto indexes the manifest's ``[indexes]`` declares, plus the
    index named ``default`` (the Quivers registry unless the manifest
    redeclares it) when a dependency or a workspace resolves through it.

    Parameters
    ----------
    manifest : Manifest
        The root manifest.
    view : ProvenanceView
        Resolves an index declared by handle to its DID.

    Returns
    -------
    tuple[str, ...]
        The DIDs, sorted.
    """
    urls = {index.url for index in manifest.indexes}
    if any(
        isinstance(dependency.source, IndexSource)
        and dependency.source.index == DEFAULT_INDEX_NAME
        for dependency in manifest.dependencies
    ) or any(
        workspace.index == DEFAULT_INDEX_NAME for workspace in manifest.workspaces
    ):
        urls.add(manifest.index_url(DEFAULT_INDEX_NAME))
    found: set[str] = set()
    for url in urls:
        if not is_atproto_index(url):
            continue
        actor = actor_of(url)
        found.add(actor if actor.startswith("did:") else view.repository(actor).did)
    return tuple(sorted(found))


# -- checking and establishing a succession ------------------------------------------


def succession_problems(
    claim: SuccessionClaim, view: ProvenanceView
) -> tuple[Problem, ...]:
    """Check a succession claim against the records.

    Parameters
    ----------
    claim : SuccessionClaim
        The claim.
    view : ProvenanceView
        The records.

    Returns
    -------
    tuple[Problem, ...]
        Every failed check: the publications must be of one collection and
        name, the successor the author's, every pinned
        record live, every carried release the predecessor's and every
        republished release the successor's. Content identity of
        within-version pairs needs the version records and is checked when
        lineages are read (`quivers.packages.lineage.lineage_releases`).
    """
    problems: list[Problem] = []
    try:
        check_succession_ends(claim.predecessor.uri, claim.successor.uri)
    except LineageError as error:
        problems.append(Problem(code=error.code, message=str(error)))
    if did_of(claim.successor.uri) != claim.author:
        problems.append(
            Problem(
                code="provenance-not-author",
                message=f"{claim.claim.uri} names {claim.successor.uri} as successor, "
                "which its author does not publish",
            )
        )
    publication = collection_of(claim.predecessor.uri)
    releases = RELEASE_COLLECTIONS.get(publication)
    if releases is None:
        problems.append(
            Problem(
                code="provenance-malformed",
                message=f"{claim.predecessor.uri} is not a package or workspace record",
            )
        )
    references = [claim.predecessor, claim.successor]
    for item in claim.carried:
        checks = [(item.release, claim.predecessor.uri, "predecessor")]
        if item.republished is not None:
            checks.append((item.republished, claim.successor.uri, "successor"))
        for reference, owner, side in checks:
            references.append(reference)
            if (
                collection_of(reference.uri) != releases
                or publication_of_release(reference.uri) != owner
            ):
                problems.append(
                    Problem(
                        code="provenance-malformed",
                        message=f"{reference.uri} is not a release of the {side}",
                    )
                )
    live = view.live(reference.uri for reference in references)
    for reference in references:
        if not reference.live(live):
            problems.append(
                Problem(
                    code="succession-stale-ref",
                    message=f"{reference.uri} is not the record {reference.cid} the "
                    f"claim {claim.claim.uri} pins",
                )
            )
    return tuple(problems)


def establish_claim(
    claim: StrongRef,
    *,
    parties: Iterable[str],
    problems: Iterable[Problem],
    view: ProvenanceView,
    trust: Iterable[str],
) -> Establishment:
    """Gather the evidence for any claim and apply the trust rule.

    Endorsements are read from each party's repository, attestations from
    each trusted index's, and revocations from the author's, each party's,
    and each trusted index's.

    Parameters
    ----------
    claim : StrongRef
        The claim, as live.
    parties : Iterable[str]
        The accounts other than the author whose records it uses as sources.
    problems : Iterable[Problem]
        Its failed checks.
    view : ProvenanceView
        The records.
    trust : Iterable[str]
        The DIDs of the trusted indexes.

    Returns
    -------
    Establishment
        Its state and evidence.
    """
    author = did_of(claim.uri)
    needed = tuple(sorted(set(parties) - {author}))
    trusted = tuple(sorted(set(trust)))
    endorsements = [
        item
        for party in needed
        for item in view.endorsements(party)
        if item.subject.uri == claim.uri
    ]
    attestations = [
        item
        for index in trusted
        for item in view.attestations(index)
        if item.subject.uri == claim.uri
    ]
    revocations = [
        item
        for account in sorted({author, *needed, *trusted})
        for item in view.revocations(account)
    ]
    records = view.live(
        [
            claim.uri,
            *(item.ref.uri for item in endorsements),
            *(item.ref.uri for item in attestations),
            *(item.ref.uri for item in revocations),
        ]
    )
    return establish(
        claim,
        author=author,
        parties=needed,
        problems=problems,
        endorsements=endorsements,
        attestations=attestations,
        revocations=revocations,
        trust=trusted,
        records=records,
    )


class SuccessionStatus(dx.Model):
    """A succession claim and where it stands.

    Attributes
    ----------
    claim : SuccessionClaim
        The claim.
    establishment : Establishment
        Its state and evidence.
    """

    claim: SuccessionClaim
    establishment: Establishment

    @property
    def state(self) -> ClaimState:
        """The claim's state.

        Returns
        -------
        ClaimState
            ``established``, ``claimed``, ``disputed``, ``revoked``, or
            ``inconsistent``.
        """
        return self.establishment.state


class SuccessionRepresentation(Protocol):
    """How moves are represented on the network and what establishes them."""

    def successions(
        self, publication: str, view: ProvenanceView, trust: Iterable[str]
    ) -> tuple[Succession, ...]:
        """Established successions into and out of a publication's lineage."""
        ...

    def read(self, view: ProvenanceView, uri: str) -> Succession:
        """One succession record as a succession, without its evidence."""
        ...


class MatchedPair:
    """Moves as the successor's claim plus the predecessor's endorsement.

    A trusted index's attestation standing for the predecessor replaces its
    endorsement (a lost account), and a trusted index's dispute overrides
    both.
    """

    def status(
        self, claim: SuccessionClaim, view: ProvenanceView, trust: Iterable[str]
    ) -> SuccessionStatus:
        """Where one claim stands.

        Parameters
        ----------
        claim : SuccessionClaim
            The claim.
        view : ProvenanceView
            The records.
        trust : Iterable[str]
            The DIDs of the trusted indexes.

        Returns
        -------
        SuccessionStatus
            The claim with its establishment.
        """
        return SuccessionStatus(
            claim=claim,
            establishment=establish_claim(
                claim.claim,
                parties=claim.parties(),
                problems=succession_problems(claim, view),
                view=view,
                trust=trust,
            ),
        )

    def _claims_about(
        self, publication: str, view: ProvenanceView, trusted: tuple[str, ...]
    ) -> list[SuccessionClaim]:
        """Every succession claim that names a publication and can be found from it.

        These are its own account's claims, and the claims its account endorses
        or a trusted index attests to.

        Parameters
        ----------
        publication : str
            A package or workspace record's AT-URI.
        view : ProvenanceView
            The records.
        trusted : tuple[str, ...]
            The DIDs of the trusted indexes.

        Returns
        -------
        list[SuccessionClaim]
            The claims, in any state; one found twice is listed twice.
        """
        did = did_of(publication)
        found = [
            claim
            for claim in view.succession_claims(did)
            if publication in (claim.predecessor.uri, claim.successor.uri)
        ]
        subjects = {
            item.subject.uri
            for item in view.endorsements(did)
            if collection_of(item.subject.uri) == SUCCESSION_COLLECTION
        }
        subjects |= {
            item.subject.uri
            for index in trusted
            for item in view.attestations(index)
            if collection_of(item.subject.uri) == SUCCESSION_COLLECTION
        }
        for uri in sorted(subjects):
            try:
                claim = view.succession_claim(uri)
            except PackageIndexError as error:
                view.note_malformed(uri, error)
                continue
            if publication in (claim.predecessor.uri, claim.successor.uri):
                found.append(claim)
        return found

    def statuses(
        self, publication: str, view: ProvenanceView, trust: Iterable[str]
    ) -> tuple[SuccessionStatus, ...]:
        """Every succession claim reachable from a publication, with its state.

        Discovery starts at the publication and repeats in both directions
        from every publication a claim names, with a visited set, until no
        claim names a new publication.

        Parameters
        ----------
        publication : str
            A package or workspace record's AT-URI.
        view : ProvenanceView
            The records.
        trust : Iterable[str]
            The DIDs of the trusted indexes.

        Returns
        -------
        tuple[SuccessionStatus, ...]
            Every claim found, in any state, by URI.
        """
        trusted = tuple(sorted(set(trust)))
        visited: set[str] = set()
        frontier = [publication]
        claims: dict[str, SuccessionClaim] = {}
        while frontier:
            current = frontier.pop()
            if current in visited:
                continue
            visited.add(current)
            for claim in self._claims_about(current, view, trusted):
                claims[claim.claim.uri] = claim
                frontier.extend((claim.predecessor.uri, claim.successor.uri))
        return tuple(self.status(claims[uri], view, trusted) for uri in sorted(claims))

    def successions(
        self, publication: str, view: ProvenanceView, trust: Iterable[str]
    ) -> tuple[Succession, ...]:
        """Established successions reachable from a publication.

        Parameters
        ----------
        publication : str
            A package or workspace record's AT-URI.
        view : ProvenanceView
            The records.
        trust : Iterable[str]
            The DIDs of the trusted indexes.

        Returns
        -------
        tuple[Succession, ...]
            The established ones, with their evidence, by claim URI.
        """
        return tuple(
            status.claim.succession(status.establishment)
            for status in self.statuses(publication, view, trust)
            if status.establishment.established
        )

    def read(self, view: ProvenanceView, uri: str) -> Succession:
        """One succession record as a succession, without its evidence.

        Parameters
        ----------
        view : ProvenanceView
            The records.
        uri : str
            The claim's AT-URI.

        Returns
        -------
        Succession
            The claim's publications, carried releases, and pairs, with no
            evidence; nothing is checked.
        """
        return view.succession_claim(uri).succession()


MATCHED_PAIR = MatchedPair()
"""The representation of moves this release reads and writes."""


def successions(
    publication: str,
    view: ProvenanceView,
    trust: Iterable[str],
    *,
    representation: SuccessionRepresentation = MATCHED_PAIR,
) -> tuple[Succession, ...]:
    """Established successions into and out of a publication's lineage.

    Parameters
    ----------
    publication : str
        A package or workspace record's AT-URI.
    view : ProvenanceView
        The records.
    trust : Iterable[str]
        The DIDs of the trusted indexes.
    representation : SuccessionRepresentation
        How moves are represented; `MATCHED_PAIR` by default.

    Returns
    -------
    tuple[Succession, ...]
        Every established succession found from the publication, in both
        directions; `quivers.packages.lineage.lineages` joins them.
    """
    return representation.successions(publication, view, trust)


def read_succession(
    view: ProvenanceView,
    uri: str,
    *,
    representation: SuccessionRepresentation = MATCHED_PAIR,
) -> Succession:
    """Read one succession by its claim's AT-URI, without checking trust.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    uri : str
        The claim's AT-URI.
    representation : SuccessionRepresentation
        How moves are represented; `MATCHED_PAIR` by default.

    Returns
    -------
    Succession
        The succession with no evidence (strict replay takes its evidence
        from the lockfile).
    """
    return representation.read(view, uri)


# -- authoring ---------------------------------------------------------------------


class ProvenanceAuthoringError(ValueError):
    """A provenance record the commands refuse to write.

    Parameters
    ----------
    message : str
        Why.
    problems : tuple[Problem, ...]
        The failed checks, when the refusal is a claim that would not hold.
    """

    def __init__(self, message: str, problems: tuple[Problem, ...] = ()) -> None:
        super().__init__(message)
        self.problems = problems


def claim_parties(uri: str, value: JsonValue) -> tuple[str, ...]:
    """The accounts a claim record uses as sources, read from the record.

    Parameters
    ----------
    uri : str
        The claim's AT-URI.
    value : JsonValue
        Its value.

    Returns
    -------
    tuple[str, ...]
        The DIDs of the predecessor (a succession), of the source releases
        (a derivation), or of the source releases of a workspace claim,
        sorted, the author's excluded.

    Raises
    ------
    PackageIndexError
        If the record is not a claim, or is malformed.
    """
    collection = collection_of(uri)
    table = _typed(value, collection, uri)
    if collection == SUCCESSION_COLLECTION:
        sources = [_ref(table, "predecessor", uri)]
    elif collection == DERIVATION_COLLECTION:
        sources = [
            _ref(_object(item, f"{uri}: sources"), "ref", f"{uri}: sources")
            for item in _items(table, "sources", uri)
        ]
    elif collection == WORKSPACE_DERIVATION_COLLECTION:
        sources = [
            parse_strong_ref(item, f"{uri}: sources")
            for item in _items(table, "sources", uri)
        ]
    else:
        raise PackageIndexError(
            f"{uri} is not a claim ({', '.join(CLAIM_COLLECTIONS)})"
        )
    return tuple(sorted({did_of(item.uri) for item in sources} - {did_of(uri)}))


def _live_claim(view: ProvenanceView, uri: str) -> tuple[StrongRef, StoredRecord]:
    if collection_of(uri) not in CLAIM_COLLECTIONS:
        raise ProvenanceAuthoringError(
            f"{uri} is not a claim ({', '.join(CLAIM_COLLECTIONS)})"
        )
    record = view.record(uri)
    if record is None:
        raise ProvenanceAuthoringError(f"{uri} does not exist")
    return StrongRef(uri=uri, cid=record.cid), record


def _create(
    repository: RecordRepository,
    view: ProvenanceView,
    collection: str,
    value: JsonObject,
) -> StrongRef:
    stored = repository.create_record(collection, new_tid(), value)
    view.forget(repository.did)
    return _stored_ref(repository.did, collection, stored)


def claim_succession(
    repository: RecordRepository,
    view: ProvenanceView,
    predecessor: str,
    successor: str,
    *,
    carried: Iterable[StrongRef] | None = None,
    republished: Mapping[str, StrongRef] | None = None,
    note: str = "",
    dry_run: bool = False,
) -> SuccessionClaim:
    """Publish a succession claim from a predecessor to this account's publication.

    Parameters
    ----------
    repository : RecordRepository
        The successor's repository, signed in.
    view : ProvenanceView
        The records.
    predecessor : str
        The predecessor's package or workspace record's AT-URI.
    successor : str
        The record's AT-URI in this account, of the same name; a package's may
        be in another workspace.
    carried : Iterable[StrongRef] | None
        The predecessor's releases to carry; every live release of a
        package when omitted.
    republished : Mapping[str, StrongRef] | None
        For a move within a version, the successor's release of each
        carried release's version, by the carried release's URI.
    note : str
        A note for readers.
    dry_run : bool
        Check the claim and return it without writing it; its URI then
        has the record key ``draft`` and its CID is empty.

    Returns
    -------
    SuccessionClaim
        The claim as written (or as it would be written).

    Raises
    ------
    ProvenanceAuthoringError
        If the publications are missing, or the claim would fail its checks
        (`succession_problems`).
    """
    pinned = view.record(predecessor)
    own = view.record(successor)
    if pinned is None or own is None:
        missing = predecessor if pinned is None else successor
        raise ProvenanceAuthoringError(f"{missing} does not exist")
    if carried is None:
        carried = [
            StrongRef(uri=item.uri, cid=item.cid) for item in view.releases(predecessor)
        ]
    pairs = republished or {}
    items = tuple(
        CarriedRelease(release=item, republished=pairs.get(item.uri))
        for item in carried
    )
    unknown = sorted(set(pairs) - {item.release.uri for item in items})
    if unknown:
        raise ProvenanceAuthoringError(
            "republished releases name releases the claim does not carry: "
            + ", ".join(unknown)
        )
    if not items:
        raise ProvenanceAuthoringError(f"{predecessor} has no release to carry")
    draft = SuccessionClaim(
        claim=StrongRef(
            uri=record_uri(repository.did, SUCCESSION_COLLECTION, "draft"), cid=""
        ),
        predecessor=StrongRef(uri=predecessor, cid=pinned.cid),
        successor=StrongRef(uri=successor, cid=own.cid),
        carried=items,
        note=note,
    )
    problems = succession_problems(draft, view)
    if problems:
        raise ProvenanceAuthoringError(
            "the succession would not hold: "
            + "; ".join(item.render() for item in problems),
            problems,
        )
    if dry_run:
        return draft
    value = succession_record(draft.predecessor, draft.successor, items, note=note)
    ref = _create(repository, view, SUCCESSION_COLLECTION, value)
    return parse_succession(ref, value)


def endorse(
    repository: RecordRepository, view: ProvenanceView, claim: str, *, note: str = ""
) -> Endorsement:
    """Endorse a claim that uses this account's records as sources.

    Parameters
    ----------
    repository : RecordRepository
        The party's repository, signed in.
    view : ProvenanceView
        The records.
    claim : str
        The claim's AT-URI; the endorsement pins its current CID.
    note : str
        A note for readers.

    Returns
    -------
    Endorsement
        The endorsement as written.

    Raises
    ------
    ProvenanceAuthoringError
        If the claim does not exist or this account is not one of its
        parties.
    """
    subject, record = _live_claim(view, claim)
    parties = claim_parties(claim, record.value)
    if repository.did not in parties:
        raise ProvenanceAuthoringError(
            f"{repository.did} is not a party to {claim}: its parties are "
            + (", ".join(parties) or "none (its author alone establishes it)")
        )
    value = endorsement_record(subject, note=note)
    return parse_endorsement(
        _create(repository, view, ENDORSEMENT_COLLECTION, value), value
    )


def revoke(
    repository: RecordRepository, view: ProvenanceView, subject: str, reason: str
) -> Revocation:
    """Revoke a claim, endorsement, or attestation this account published.

    Parameters
    ----------
    repository : RecordRepository
        The account's repository, signed in.
    view : ProvenanceView
        The records.
    subject : str
        The revoked record's AT-URI; the revocation pins its current CID.
    reason : str
        Why.

    Returns
    -------
    Revocation
        The revocation as written.

    Raises
    ------
    ProvenanceAuthoringError
        If the record is another account's, is not a provenance record, or
        does not exist.
    """
    if did_of(subject) != repository.did:
        raise ProvenanceAuthoringError(
            f"{subject} is not a record of {repository.did}; only its author may "
            "revoke it"
        )
    revocable = (*CLAIM_COLLECTIONS, ENDORSEMENT_COLLECTION, ATTESTATION_COLLECTION)
    if collection_of(subject) not in revocable:
        raise ProvenanceAuthoringError(
            f"{subject} is not a claim, an endorsement, or an attestation"
        )
    record = view.record(subject)
    if record is None:
        raise ProvenanceAuthoringError(f"{subject} does not exist")
    value = revocation_record(StrongRef(uri=subject, cid=record.cid), reason)
    return parse_revocation(
        _create(repository, view, REVOCATION_COLLECTION, value), value
    )


def attest(
    repository: RecordRepository,
    view: ProvenanceView,
    claim: str,
    verdict: Verdict,
    *,
    stands_for: Iterable[str] = (),
    checks: Iterable[str] = (),
    checker: str = "",
    reason: str = "",
) -> Attestation:
    """Attest to, or dispute, a claim as an index.

    Parameters
    ----------
    repository : RecordRepository
        The index's repository, signed in.
    view : ProvenanceView
        The records.
    claim : str
        The claim's AT-URI; the attestation pins its current CID.
    verdict : Verdict
        ``attests`` or ``disputes``.
    stands_for : Iterable[str]
        Parties whose endorsement an ``attests`` verdict replaces.
    checks : Iterable[str]
        What the index checked.
    checker : str
        The Quivers release that checked.
    reason : str
        Why.

    Returns
    -------
    Attestation
        The attestation as written.

    Raises
    ------
    ProvenanceAuthoringError
        If the claim does not exist, a ``disputes`` verdict stands for a
        party, or a named party is not one of the claim's parties.
    """
    subject, record = _live_claim(view, claim)
    standing = tuple(dict.fromkeys(stands_for))
    if verdict == "disputes" and standing:
        raise ProvenanceAuthoringError("a dispute stands for no party")
    parties = claim_parties(claim, record.value)
    strangers = [party for party in standing if party not in parties]
    if strangers:
        raise ProvenanceAuthoringError(
            f"{', '.join(strangers)} {'is' if len(strangers) == 1 else 'are'} not a "
            f"party to {claim}"
        )
    value = attestation_record(
        subject,
        verdict,
        stands_for=standing,
        checks=checks,
        checker=checker,
        reason=reason,
    )
    written = parse_attestation(
        _create(repository, view, ATTESTATION_COLLECTION, value), value
    )
    assert written is not None
    return written


__all__ = [
    "CLAIM_COLLECTIONS",
    "MATCHED_PAIR",
    "RELEASE_COLLECTIONS",
    "VERDICTS",
    "CarriedRelease",
    "MatchedPair",
    "ProvenanceAuthoringError",
    "ProvenanceView",
    "SuccessionClaim",
    "SuccessionRepresentation",
    "SuccessionStatus",
    "attest",
    "attestation_record",
    "claim_parties",
    "claim_succession",
    "endorse",
    "endorsement_record",
    "establish_claim",
    "new_tid",
    "parse_attestation",
    "parse_endorsement",
    "parse_revocation",
    "parse_strong_ref",
    "parse_succession",
    "read_succession",
    "record_uri",
    "revocation_record",
    "revoke",
    "succession_problems",
    "succession_record",
    "successions",
    "trust_set",
]
