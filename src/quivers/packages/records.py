"""The Quivers records accounts hold, and whether they are coherent.

An account's repository holds records of several collections
(`quivers.packages.atnames.COLLECTIONS`), which name one another by AT-URI and,
in a strong reference, by CID. `read_account` reads every ``dev.quivers.*``
record of an account, and `references` lists what a record names.

`check_records` holds the records of one or more accounts against what the
package commands need of them:

- every collection is one the lexicons define, and every record has its
  collection's fields, parses, and is stored under the key its value spells;
- every ``dev.quivers.*`` record a record names exists, and has the CID a strong
  reference pins;
- a granted name belongs to a package of no workspace with an available version,
  or to a workspace with a release, and to one of the two;
- every package has a version, and each dependency of a version has an available
  version that satisfies its minimum;
- every workspace has a release, and every package of a workspace is in one;
- every provenance claim is established;
- every grant request waits for a decision of another account.

A release that a newer one supersedes and nothing names is noted: it may be kept.
Reading needs no sign-in, and nothing here writes.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

import didactic.api as dx

from quivers.packages._grant_requests import (
    REQUEST_COLLECTIONS,
    granted_name,
    read_request,
)
from quivers.packages.atindex import (
    GrantKind,
    PublishedVersion,
    Publisher,
    parse_grant,
    parse_package_record,
    parse_record,
)
from quivers.packages.atlineage import (
    MATCHED_PAIR,
    ProvenanceView,
    parse_attestation,
    parse_endorsement,
    parse_revocation,
    parse_succession,
)
from quivers.packages.atnames import (
    ATTESTATION_COLLECTION,
    COLLECTION,
    DERIVATION_COLLECTION,
    ENDORSEMENT_COLLECTION,
    ENTRY_COLLECTION,
    METADATA_COLLECTION,
    PACKAGE_COLLECTION,
    PROFILE_COLLECTION,
    REQUEST_COLLECTION,
    REVOCATION_COLLECTION,
    SCHEME,
    SUCCESSION_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    WORKSPACE_ENTRY_COLLECTION,
    WORKSPACE_METADATA_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    WORKSPACE_REQUEST_COLLECTION,
    YANK_COLLECTION,
    package_name_of_key,
    package_uri,
    parse_workspace_reference,
    split_package_uri,
    split_version_key,
)
from quivers.packages.atprovenance import (
    derivation_establishment,
    parse_derivation,
    parse_workspace_derivation,
    workspace_establishment,
)
from quivers.packages.atrepo import JsonValue, StoredRecord, actor_of
from quivers.packages.atworkspace import (
    WorkspacePublisher,
    parse_workspace_record,
    parse_workspace_release,
    split_workspace_uri,
    workspace_uri,
)
from quivers.packages.claims import Establishment
from quivers.packages.git import GitCache
from quivers.packages.index import PackageIndexError
from quivers.packages.lineage import StrongRef
from quivers.packages.manifest import DEFAULT_INDEX_URL
from quivers.packages.release import package_version_interface, released_directory
from quivers.packages.versions import Version

NAMESPACE = "dev.quivers."
"""The prefix every Quivers collection begins with."""

_RECORD = re.compile(
    r"at://(?P<did>did:[a-z]+:[A-Za-z0-9._:%-]+)"
    r"/(?P<collection>[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)/(?P<key>[A-Za-z0-9._:~-]+)"
)

FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    PROFILE_COLLECTION: ((), ("displayName", "description", "website", "links")),
    ENTRY_COLLECTION: (("name", "package", "status", "createdAt"), ()),
    WORKSPACE_ENTRY_COLLECTION: (("name", "workspace", "status", "createdAt"), ()),
    ATTESTATION_COLLECTION: (
        ("subject", "verdict", "createdAt"),
        ("standsFor", "checks", "checker", "reason"),
    ),
    PACKAGE_COLLECTION: (("name", "source", "createdAt"), ("workspace", "registry")),
    COLLECTION: (
        ("package", "name", "version", "git", "commit", "createdAt"),
        (
            "quivers",
            "language",
            "subdir",
            "documentation",
            "dependencies",
            "modules",
            "data",
            "workspaces",
        ),
    ),
    METADATA_COLLECTION: (("package",), ("description", "source", "tags", "examples")),
    YANK_COLLECTION: (("version", "yanked", "createdAt"), ()),
    REQUEST_COLLECTION: (("index", "package", "createdAt"), ()),
    SUCCESSION_COLLECTION: (
        ("predecessor", "successor", "carried", "createdAt"),
        ("note",),
    ),
    DERIVATION_COLLECTION: (
        ("sources", "targets", "pairs", "createdAt"),
        ("dropped", "complete", "fileSources", "fromFiles", "note"),
    ),
    WORKSPACE_COLLECTION: (("name", "source", "registry", "createdAt"), ()),
    WORKSPACE_RELEASE_COLLECTION: (
        ("workspace", "name", "version", "git", "commit", "members", "createdAt"),
        ("subdir", "documentation"),
    ),
    WORKSPACE_METADATA_COLLECTION: (("workspace",), ("displayName", "description")),
    WORKSPACE_REQUEST_COLLECTION: (("index", "workspace", "createdAt"), ()),
    WORKSPACE_DERIVATION_COLLECTION: (
        ("kind", "sources", "target", "createdAt"),
        ("witnesses", "members", "new", "note"),
    ),
    ENDORSEMENT_COLLECTION: (("subject", "createdAt"), ("note",)),
    REVOCATION_COLLECTION: (("subject", "reason", "createdAt"), ()),
}
"""The required and the optional fields of each collection's records."""


class RecordReference(dx.Model):
    """A record that another record names.

    Parameters
    ----------
    uri : str
        The named record's AT-URI.
    cid : str
        The CID a strong reference pins; empty when the record is named by its
        AT-URI alone.
    """

    uri: str
    cid: str = ""


class HeldRecord(dx.Model):
    """A Quivers record an account holds.

    Parameters
    ----------
    did : str
        The account's DID.
    collection : str
        The record's collection.
    record : StoredRecord
        The record.
    """

    did: str
    collection: str
    record: StoredRecord

    def uri(self) -> str:
        """The record's AT-URI.

        Returns
        -------
        str
            The URI.
        """
        return f"{SCHEME}{self.did}/{self.collection}/{self.record.rkey}"

    def references(self) -> tuple[RecordReference, ...]:
        """The Quivers records it names.

        Returns
        -------
        tuple[RecordReference, ...]
            The references, each once, by AT-URI.
        """
        return references(self.record.value)


class RecordAccount(dx.Model):
    """An account's Quivers records.

    Parameters
    ----------
    did : str
        The account's DID.
    handle : str
        Its handle; empty when it was named by DID.
    records : tuple[HeldRecord, ...]
        Its ``dev.quivers.*`` records, by collection and key.
    """

    did: str
    handle: str
    records: tuple[HeldRecord, ...] = ()

    def name(self) -> str:
        """The account as output names it.

        Returns
        -------
        str
            Its handle when known, else its DID.
        """
        return self.handle or self.did


class RecordFinding(dx.Model):
    """Something a check found in the records.

    Parameters
    ----------
    code : str
        What kind of finding it is.
    uri : str
        The record it is about.
    message : str
        What is wrong with it.
    note : bool
        Whether it only informs, and the records are coherent with it.
    """

    code: str
    uri: str
    message: str
    note: bool = False

    def render(self) -> str:
        """The finding as one line.

        Returns
        -------
        str
            The record, the message, and the code.
        """
        return (
            f"{'note: ' if self.note else ''}{self.uri}: {self.message} [{self.code}]"
        )


def references(value: JsonValue) -> tuple[RecordReference, ...]:
    """The Quivers records a record's value names, however deep.

    Parameters
    ----------
    value : JsonValue
        The value.

    Returns
    -------
    tuple[RecordReference, ...]
        Each strong reference, and each other string that is a record's
        AT-URI; a record named twice in one way is listed once.
    """
    return tuple(
        sorted(set(_references(value)), key=lambda found: (found.uri, found.cid))
    )


def _references(value: JsonValue) -> Iterator[RecordReference]:
    """Every reference of a value, with repeats.

    Parameters
    ----------
    value : JsonValue
        The value.

    Yields
    ------
    RecordReference
        A reference.
    """
    if isinstance(value, str):
        if quivers_record(value):
            yield RecordReference(uri=value)
    elif isinstance(value, Mapping):
        uri, cid = value.get("uri"), value.get("cid")
        if isinstance(uri, str) and isinstance(cid, str) and quivers_record(uri):
            yield RecordReference(uri=uri, cid=cid)
            return
        for item in value.values():
            yield from _references(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _references(item)


def quivers_record(text: str) -> bool:
    """Whether a string is the AT-URI of a record of a Quivers collection.

    Parameters
    ----------
    text : str
        The string.

    Returns
    -------
    bool
        Whether it is.
    """
    match = _RECORD.fullmatch(text)
    return match is not None and match["collection"].startswith(NAMESPACE)


def read_account(actor: str, view: ProvenanceView) -> RecordAccount:
    """Every Quivers record of an account, whatever its shape.

    Parameters
    ----------
    actor : str
        The account's handle or DID, or its ``at://`` URL.
    view : ProvenanceView
        Reads and keeps the records.

    Returns
    -------
    RecordAccount
        The account.

    Raises
    ------
    PackageIndexError
        If the account does not resolve or its repository cannot be read.
    """
    url = actor if actor.startswith(SCHEME) else f"{SCHEME}{actor.removeprefix('@')}"
    repository = view.repository(actor_of(url))
    return RecordAccount(
        did=repository.did,
        handle=repository.handle,
        records=tuple(
            HeldRecord(did=repository.did, collection=collection, record=record)
            for collection in sorted(repository.collections())
            if collection.startswith(NAMESPACE)
            for _key, record in sorted(view.records(repository.did, collection).items())
        ),
    )


# -- the shape of one record ------------------------------------------------------


def shape_problem(held: HeldRecord) -> str:
    """Why a record is not one its collection can hold.

    Parameters
    ----------
    held : HeldRecord
        The record.

    Returns
    -------
    str
        The reason; empty when the record has its collection's fields, parses,
        and is stored under the key its value spells.
    """
    fields = FIELDS.get(held.collection)
    if fields is None:
        return f"{held.collection} is no collection the Quivers lexicons define"
    value = held.record.value
    if not isinstance(value, Mapping):
        return "its value is not a JSON object"
    if value.get("$type") != held.collection:
        return f"its $type is {value.get('$type')}"
    required, optional = fields
    missing = [name for name in required if name not in value]
    if missing:
        return f"it lacks {', '.join(missing)}"
    unknown = sorted(set(value) - {"$type", *required, *optional})
    if unknown:
        return f"it has fields its lexicon does not define: {', '.join(unknown)}"
    try:
        return _PARSERS[held.collection](held)
    except ValueError as error:
        return str(error).removeprefix(f"{held.uri()}: ")


def _key_problem(held: HeldRecord, field: str, subject: str) -> str:
    """Whether a record about another record is stored under that record's key.

    Parameters
    ----------
    held : HeldRecord
        The record.
    field : str
        Its field naming the other record, by AT-URI or strong reference.
    subject : str
        The other record's collection.

    Returns
    -------
    str
        The problem, or empty.
    """
    value = held.record.value
    assert isinstance(value, Mapping)
    found = references(value.get(field))
    expected = f"{SCHEME}{held.did}/{subject}/{held.record.rkey}"
    if [item.uri for item in found] != [expected]:
        return f"its {field} is not {expected}, the record its key names"
    return ""


def _package_shape(held: HeldRecord) -> str:
    """Read a package record.

    Parameters
    ----------
    held : HeldRecord
        The record.

    Returns
    -------
    str
        Empty; a malformed record raises.
    """
    parse_package_record(held.record, did=held.did)
    return ""


def _version_shape(held: HeldRecord) -> str:
    """Read a version record and compare it with its key.

    Parameters
    ----------
    held : HeldRecord
        The record.

    Returns
    -------
    str
        The problem, or empty; a malformed record raises.
    """
    name, version = split_version_key(held.record.rkey)
    entry = parse_record(
        held.record.value, where=held.uri(), package=package_uri(held.did, name)
    )
    if entry.version.render() != version:
        return f"its version is {entry.version.render()}, but its key names {version}"
    return ""


def _workspace_shape(held: HeldRecord) -> str:
    """Read a workspace record.

    Parameters
    ----------
    held : HeldRecord
        The record.

    Returns
    -------
    str
        Empty; a malformed record raises.
    """
    parse_workspace_record(held.record, did=held.did)
    return ""


def _release_shape(held: HeldRecord) -> str:
    """Read a workspace release record.

    Parameters
    ----------
    held : HeldRecord
        The record.

    Returns
    -------
    str
        Empty; a malformed record raises.
    """
    parse_workspace_release(held.record, did=held.did)
    return ""


def _grant_shape(kind: GrantKind) -> Callable[[HeldRecord], str]:
    """The reader of an index's grants of one kind.

    Parameters
    ----------
    kind : GrantKind
        What they grant names to.

    Returns
    -------
    Callable[[HeldRecord], str]
        Reads a grant and compares it with its key.
    """

    def read(held: HeldRecord) -> str:
        """Read a grant.

        Parameters
        ----------
        held : HeldRecord
            The record.

        Returns
        -------
        str
            The problem, or empty; a malformed record raises.
        """
        grant = parse_grant(held.record.value, where=held.uri(), kind=kind)
        if grant.name != held.record.rkey:
            return f"it grants {grant.name}, but its key names {held.record.rkey}"
        return ""

    return read


def _request_shape(kind: GrantKind) -> Callable[[HeldRecord], str]:
    """The reader of grant requests of one kind.

    Parameters
    ----------
    kind : GrantKind
        What they ask names for.

    Returns
    -------
    Callable[[HeldRecord], str]
        Reads a request.
    """

    def read(held: HeldRecord) -> str:
        """Read a request.

        Parameters
        ----------
        held : HeldRecord
            The record.

        Returns
        -------
        str
            The problem, or empty.
        """
        if read_request(held.record, kind, held.did) is None:
            return (
                f"it is not a request for a {kind} of this account that can have a "
                "name of its own, keyed by the index and the subject"
            )
        return ""

    return read


def _claim_shape[T](
    parse: Callable[[StrongRef, JsonValue], T],
) -> Callable[[HeldRecord], str]:
    """The reader of one provenance collection's records.

    Parameters
    ----------
    parse : Callable[[StrongRef, JsonValue], T]
        The collection's parser.

    Returns
    -------
    Callable[[HeldRecord], str]
        Reads a record; its key says nothing about its value.
    """

    def read(held: HeldRecord) -> str:
        """Read a provenance record.

        Parameters
        ----------
        held : HeldRecord
            The record.

        Returns
        -------
        str
            The problem, or empty; a malformed record raises.
        """
        found = parse(StrongRef(uri=held.uri(), cid=held.record.cid), held.record.value)
        return "it states no known verdict" if found is None else ""

    return read


_PARSERS: dict[str, Callable[[HeldRecord], str]] = {
    PROFILE_COLLECTION: lambda held: (
        "" if held.record.rkey == "self" else "a profile's key is self"
    ),
    ENTRY_COLLECTION: _grant_shape("package"),
    WORKSPACE_ENTRY_COLLECTION: _grant_shape("workspace"),
    ATTESTATION_COLLECTION: _claim_shape(parse_attestation),
    PACKAGE_COLLECTION: _package_shape,
    COLLECTION: _version_shape,
    METADATA_COLLECTION: lambda held: _key_problem(held, "package", PACKAGE_COLLECTION),
    YANK_COLLECTION: lambda held: _key_problem(held, "version", COLLECTION),
    REQUEST_COLLECTION: _request_shape("package"),
    SUCCESSION_COLLECTION: _claim_shape(parse_succession),
    DERIVATION_COLLECTION: _claim_shape(parse_derivation),
    WORKSPACE_COLLECTION: _workspace_shape,
    WORKSPACE_RELEASE_COLLECTION: _release_shape,
    WORKSPACE_METADATA_COLLECTION: lambda held: _key_problem(
        held, "workspace", WORKSPACE_COLLECTION
    ),
    WORKSPACE_REQUEST_COLLECTION: _request_shape("workspace"),
    WORKSPACE_DERIVATION_COLLECTION: _claim_shape(parse_workspace_derivation),
    ENDORSEMENT_COLLECTION: _claim_shape(parse_endorsement),
    REVOCATION_COLLECTION: _claim_shape(parse_revocation),
}
"""What reads each collection's records, saying why one is not coherent in itself."""


# -- the coherence of several records ----------------------------------------------


class _Check:
    """One check over some accounts' records.

    Parameters
    ----------
    view : ProvenanceView
        Reads the records, of other accounts too.
    accounts : Sequence[RecordAccount]
        The accounts checked.
    index : str
        The DID of the index whose word establishes claims.
    """

    def __init__(
        self, view: ProvenanceView, accounts: Sequence[RecordAccount], index: str
    ) -> None:
        self.view = view
        self.accounts = accounts
        self.index = index
        self.findings: list[RecordFinding] = []
        self._publishers: dict[str, Publisher] = {}
        self._workspaces: dict[str, WorkspacePublisher] = {}
        self.sound: list[HeldRecord] = []

    def report(self, code: str, uri: str, message: str, *, note: bool = False) -> None:
        """Add a finding.

        Parameters
        ----------
        code : str
            Its kind.
        uri : str
            The record it is about.
        message : str
            What is wrong.
        note : bool
            Whether it only informs.
        """
        self.findings.append(
            RecordFinding(code=code, uri=uri, message=message, note=note)
        )

    def held(self, *collections: str) -> Iterator[HeldRecord]:
        """The well-formed records of some collections.

        Parameters
        ----------
        *collections : str
            The collections.

        Yields
        ------
        HeldRecord
            A record.
        """
        for held in self.sound:
            if held.collection in collections:
                yield held

    def available(self, package: str) -> tuple[Version, ...]:
        """The versions of a package that are not withdrawn.

        Parameters
        ----------
        package : str
            The package record's AT-URI.

        Returns
        -------
        tuple[Version, ...]
            The versions, in order.
        """
        did, name = split_package_uri(package)
        if did not in self._publishers:
            self._publishers[did] = Publisher(self.view.repository(did))
        try:
            return self._publishers[did].available(name)
        except ValueError:
            # A malformed record of the account, which its own check reports.
            return ()

    def releases(self, workspace: str) -> tuple[Version, ...]:
        """The releases of a workspace.

        Parameters
        ----------
        workspace : str
            The workspace record's AT-URI.

        Returns
        -------
        tuple[Version, ...]
            The releases' versions, in order.
        """
        did, name = split_workspace_uri(workspace)
        if did not in self._workspaces:
            self._workspaces[did] = WorkspacePublisher(self.view.repository(did))
        try:
            return self._workspaces[did].versions(name)
        except ValueError:
            # A malformed record of the account, which its own check reports.
            return ()

    def shapes(self) -> None:
        """Report each record its collection cannot hold; keep the others."""
        for account in self.accounts:
            for held in account.records:
                problem = shape_problem(held)
                if not problem:
                    self.sound.append(held)
                    continue
                code = (
                    "malformed" if held.collection in FIELDS else "unknown-collection"
                )
                self.report(code, held.uri(), problem)

    def named_records(self) -> None:
        """Report each reference to a record that is gone or has another CID."""
        for held in self.sound:
            for reference in held.references():
                try:
                    cid = self.view.cid(reference.uri)
                except PackageIndexError as error:
                    self.report(
                        "dangling",
                        held.uri(),
                        f"{reference.uri} is unreadable: {error}",
                    )
                    continue
                if cid is None:
                    self.report(
                        "dangling",
                        held.uri(),
                        f"it names {reference.uri}, which does not exist",
                    )
                elif reference.cid and reference.cid != cid:
                    self.report(
                        "stale",
                        held.uri(),
                        f"it pins {reference.uri} at {reference.cid}, but the record "
                        f"is {cid}",
                    )

    def exists(self, uri: str) -> bool:
        """Whether a record exists; `named_records` reports one that does not.

        Parameters
        ----------
        uri : str
            Its AT-URI.

        Returns
        -------
        bool
            Whether it does.
        """
        try:
            return self.view.cid(uri) is not None
        except PackageIndexError:
            return False

    def grants(self) -> None:
        """Report a grant of a name to nothing that can be used, or to two things."""
        names: dict[str, set[str]] = {}
        for held in self.held(ENTRY_COLLECTION):
            names.setdefault(held.did, set()).add(held.record.rkey)
            subject = parse_grant(
                held.record.value, where=held.uri(), kind="package"
            ).subject
            if self.exists(subject) and not self.available(subject):
                self.report("grant", held.uri(), f"{subject} has no available version")
        for held in self.held(WORKSPACE_ENTRY_COLLECTION):
            if held.record.rkey in names.get(held.did, ()):
                self.report(
                    "grant",
                    held.uri(),
                    f"the index grants {held.record.rkey} to a package as well",
                )
            subject = parse_grant(
                held.record.value, where=held.uri(), kind="workspace"
            ).subject
            if self.exists(subject) and not self.releases(subject):
                self.report("grant", held.uri(), f"{subject} has no release")

    def packages(self, staged: Callable[[str, str], bool]) -> None:
        """Report a package without a version, or in no release of its workspace.

        Parameters
        ----------
        staged : Callable[[str, str], bool]
            Whether an account's workspace is being released.
        """
        listed = {
            member.package
            for held in self.held(WORKSPACE_RELEASE_COLLECTION)
            for member in parse_workspace_release(held.record, did=held.did).members
        }
        versions = {
            (held.did, split_version_key(held.record.rkey)[0].key())
            for held in self.held(COLLECTION)
        }
        for held in self.held(PACKAGE_COLLECTION):
            name = package_name_of_key(held.record.rkey)
            if (held.did, name.key()) not in versions:
                self.report("package", held.uri(), "it has no version")
            if (
                name.workspace
                and held.uri() not in listed
                and not staged(held.did, name.workspace)
            ):
                self.report(
                    "package",
                    held.uri(),
                    f"no release of the workspace {name.workspace} lists it",
                )

    def versions(self) -> None:
        """Report a dependency no available version satisfies."""
        for held in self.held(COLLECTION):
            for requirement in self.entry(held).entry.dependencies:
                minimum = requirement.minimum
                if self.exists(requirement.package) and not any(
                    satisfies(version, minimum)
                    for version in self.available(requirement.package)
                ):
                    self.report(
                        "dependency",
                        held.uri(),
                        f"{requirement.package} has no available version at "
                        f"{minimum.render()} or above on the line "
                        f"{minimum.render_line()}",
                    )
            for used in self.entry(held).entry.workspaces:
                if self.exists(used.workspace) and used.minimum not in self.releases(
                    used.workspace
                ):
                    self.report(
                        "dependency",
                        held.uri(),
                        f"{used.workspace} has no release {used.minimum.render()}",
                    )

    def entry(self, held: HeldRecord) -> PublishedVersion:
        """A well-formed version record, read.

        Parameters
        ----------
        held : HeldRecord
            The record.

        Returns
        -------
        PublishedVersion
            The version.
        """
        name, _version = split_version_key(held.record.rkey)
        entry = parse_record(
            held.record.value, where=held.uri(), package=package_uri(held.did, name)
        )
        return PublishedVersion(entry=entry, uri=held.uri(), cid=held.record.cid)

    def workspaces(self, staged: Callable[[str, str], bool]) -> None:
        """Report a workspace without a release.

        Parameters
        ----------
        staged : Callable[[str, str], bool]
            Whether an account's workspace is being released.
        """
        for held in self.held(WORKSPACE_COLLECTION):
            name = held.record.rkey
            uri = workspace_uri(held.did, name)
            if not self.releases(uri) and not staged(held.did, name):
                self.report("workspace", held.uri(), "it has no release")

    def claims(self) -> None:
        """Report a claim that is not established."""
        trust = (self.index,)
        for held in self.held(
            SUCCESSION_COLLECTION,
            DERIVATION_COLLECTION,
            WORKSPACE_DERIVATION_COLLECTION,
        ):
            uri = held.uri()
            try:
                found = self._establishment(uri, held.collection, trust)
            except ValueError as error:
                self.report("claim", uri, str(error))
                continue
            if found.established:
                continue
            reasons = [problem.render() for problem in found.problems]
            if found.missing and not reasons:
                reasons.append(f"awaiting {', '.join(found.missing)}")
            detail = f": {'; '.join(reasons)}" if reasons else ""
            self.report("claim", uri, f"it is {found.state}{detail}")

    def _establishment(
        self, uri: str, collection: str, trust: tuple[str, ...]
    ) -> Establishment:
        """Where a claim stands.

        Parameters
        ----------
        uri : str
            The claim's AT-URI.
        collection : str
            Its collection.
        trust : tuple[str, ...]
            The DIDs of the trusted indexes.

        Returns
        -------
        Establishment
            Its state and evidence.
        """
        if collection == SUCCESSION_COLLECTION:
            claim = self.view.succession_claim(uri)
            return MATCHED_PAIR.status(claim, self.view, trust).establishment
        if collection == DERIVATION_COLLECTION:
            return derivation_establishment(self.view, uri, trust)
        return workspace_establishment(self.view, uri, trust)

    def requests(self) -> None:
        """Report a grant request that waits for no decision."""
        for kind, collection in REQUEST_COLLECTIONS.items():
            for held in self.held(collection):
                request = read_request(held.record, kind, held.did)
                assert request is not None
                index, name, _cid = request
                if index == held.did:
                    self.report(
                        "request", held.uri(), "the account asks itself for the name"
                    )
                    continue
                try:
                    granted = granted_name(self.view.repository(index), name)
                except PackageIndexError as error:
                    self.report("request", held.uri(), f"{index}: {error}")
                    continue
                if granted is not None:
                    self.report(
                        "request",
                        held.uri(),
                        f"{index} grants {name} to a {granted} already",
                    )

    def superseded(self, read: Iterable[HeldRecord]) -> None:
        """Note each version that a newer one supersedes and nothing names.

        Parameters
        ----------
        read : Iterable[HeldRecord]
            Every record read, of the accounts checked and of the index.
        """
        named: set[str] = set()
        for held in read:
            if held.collection == YANK_COLLECTION:
                continue
            named.update(reference.uri for reference in held.references())
        for held in self.held(COLLECTION):
            for requirement in self.entry(held).entry.dependencies:
                did, name = split_package_uri(requirement.package)
                named.add(
                    f"{SCHEME}{did}/{COLLECTION}/{name.key()}:"
                    f"{requirement.minimum.render()}"
                )
        newest: dict[tuple[str, str], Version] = {}
        found: list[tuple[HeldRecord, tuple[str, str], Version]] = []
        for held in self.held(COLLECTION):
            name, text = split_version_key(held.record.rkey)
            version, key = Version.parse(text), (held.did, name.key())
            found.append((held, key, version))
            if key not in newest or newest[key].key() < version.key():
                newest[key] = version
        for held, key, version in found:
            if version != newest[key] and held.uri() not in named:
                self.report(
                    "superseded",
                    held.uri(),
                    f"{newest[key].render()} supersedes it and no record names it",
                    note=True,
                )

    def builds(self, cache: GitCache) -> None:
        """Report a version the running Quivers cannot build.

        Parameters
        ----------
        cache : GitCache
            The cache sources are fetched through.
        """
        for held in self.held(COLLECTION):
            entry = self.entry(held).entry
            try:
                package_version_interface(
                    released_directory(entry, cache), cache, entry=entry
                )
            except (OSError, ValueError) as error:
                self.report("build", held.uri(), f"it does not build: {error}")


def satisfies(version: Version, minimum: Version) -> bool:
    """Whether a version is at or above a minimum, on its compatibility line.

    Parameters
    ----------
    version : Version
        The version.
    minimum : Version
        The minimum.

    Returns
    -------
    bool
        Whether it is.
    """
    return version.key() >= minimum.key() and minimum.compatible(version)


def check_records(
    actors: Sequence[str],
    *,
    index: str = DEFAULT_INDEX_URL,
    staged: Iterable[str] = (),
    build: GitCache | None = None,
    view: ProvenanceView | None = None,
) -> tuple[RecordFinding, ...]:
    """Check the Quivers records of some accounts.

    Parameters
    ----------
    actors : Sequence[str]
        The accounts, by handle, DID, or ``at://`` URL.
    index : str
        The ``at://`` URL of the index whose attestations establish claims. It
        is read, and checked only when it is one of the accounts.
    staged : Iterable[str]
        Workspaces being released, ``[@PUBLISHER/]NAME``, which may have no
        release yet and packages that none lists.
    build : GitCache | None
        The cache to build every version through; ``None`` to build none.
    view : ProvenanceView | None
        Reads the records; a fresh one when omitted.

    Returns
    -------
    tuple[RecordFinding, ...]
        What was found, by record; none when the records are coherent.

    Raises
    ------
    PackageIndexError
        If an account does not resolve or cannot be read.
    ValueError
        If a staged workspace is not a workspace reference.
    """
    view = ProvenanceView() if view is None else view
    accounts = {
        account.did: account
        for account in (read_account(actor, view) for actor in actors)
    }
    trusted = read_account(index, view)
    exempt: set[tuple[str, str]] = set()
    for text in staged:
        actor, name = parse_workspace_reference(text)
        exempt.add((view.repository(actor).did if actor else "", name))

    def is_staged(did: str, name: str) -> bool:
        """Whether an account's workspace is being released.

        Parameters
        ----------
        did : str
            The account.
        name : str
            The workspace.

        Returns
        -------
        bool
            Whether it was named as such.
        """
        return (did, name) in exempt or ("", name) in exempt

    check = _Check(view, tuple(accounts.values()), trusted.did)
    check.shapes()
    check.named_records()
    check.grants()
    check.packages(is_staged)
    check.versions()
    check.workspaces(is_staged)
    check.claims()
    check.requests()
    check.superseded(
        held
        for account in {**accounts, trusted.did: trusted}.values()
        for held in account.records
    )
    if build is not None:
        check.builds(build)
    return tuple(
        sorted(check.findings, key=lambda item: (item.note, item.uri, item.code))
    )


__all__ = [
    "HeldRecord",
    "RecordAccount",
    "RecordFinding",
    "RecordReference",
    "check_records",
    "read_account",
]
