"""Publisher-owned grant requests and the checks that admit them for review.

A publisher asks an index for the name of a package of no workspace, or for
the name of a workspace, which makes every package the workspace's releases
list official. Either request is a record of the publisher's own repository,
one per index and subject. It is read only while the index has not granted
the name (`pending_reviews`), and the publisher deletes it afterwards
(`withdraw_granted`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import datetime

import didactic.api as dx

from quivers.packages import atindex
from quivers.packages.atindex import GrantKind
from quivers.packages.atnames import (
    REQUEST_COLLECTION,
    SCHEME,
    WORKSPACE_REQUEST_COLLECTION,
    PackageName,
    is_name,
    parse_package_name,
    split_package_uri,
)
from quivers.packages.atrepo import (
    JsonObject,
    RecordRepository,
    StoredRecord,
    record_time,
)
from quivers.packages.atworkspace import WorkspacePublisher, split_workspace_uri
from quivers.packages.index import PackageIndexError

REQUEST_COLLECTIONS: dict[GrantKind, str] = {
    "package": REQUEST_COLLECTION,
    "workspace": WORKSPACE_REQUEST_COLLECTION,
}
"""The collection holding the requests of each kind; the kind is also the record's
field holding the strong reference to what the name is asked for."""


class Review(dx.Model):
    """A request verified against the publisher's current releases and the index.

    Parameters
    ----------
    index : str
        The DID of the index asked.
    publisher : str
        The publisher's DID.
    kind : GrantKind
        Whether the name is asked for a package or for a workspace.
    name : str
        The name asked for.
    version : str
        The newest available version of the package, or the newest release of
        the workspace.
    """

    index: str
    publisher: str
    kind: GrantKind
    name: str
    version: str

    @property
    def reference(self) -> str:
        """The publisher-qualified name to inspect before granting.

        Returns
        -------
        str
            ``@<did>/<name>``.
        """
        return f"@{self.publisher}/{self.name}"

    def arguments(self) -> str:
        """The reference as ``qvr grant`` and ``qvr info`` take it.

        Returns
        -------
        str
            The reference, after ``--workspace`` for a workspace.
        """
        return (
            f"--workspace {self.reference}"
            if self.kind == "workspace"
            else self.reference
        )


class _Subject(dx.Model):
    """What a name is asked for: its record and its newest available version.

    Parameters
    ----------
    uri : str
        The record's AT-URI.
    cid : str
        Its CID.
    version : str
        The version.
    """

    uri: str
    cid: str
    version: str


def request_key(index: str, subject: str) -> str:
    """The record key of a request.

    Parameters
    ----------
    index : str
        The index's DID.
    subject : str
        The AT-URI of the package or the workspace.

    Returns
    -------
    str
        The SHA-256 digest of the two, one per line, in hexadecimal.
    """
    return hashlib.sha256(f"{index}\n{subject}".encode()).hexdigest()


def _subject(
    repository: RecordRepository, kind: GrantKind, name: str
) -> _Subject | None:
    """What a publisher's package of no workspace, or workspace, offers an index.

    Parameters
    ----------
    repository : RecordRepository
        The publisher's repository.
    kind : GrantKind
        Which of the two.
    name : str
        Its name.

    Returns
    -------
    _Subject | None
        Its record and newest version; ``None`` when it does not exist or has
        no available version.

    Raises
    ------
    PackageIndexError
        If a record of it is malformed.
    """
    if kind == "workspace":
        workspaces = WorkspacePublisher(repository)
        workspace = workspaces.workspace(name)
        releases = workspaces.versions(name)
        if workspace is None or not releases:
            return None
        newest = workspaces.release(name, releases[-1])
        return _Subject(
            uri=workspace.uri, cid=workspace.cid, version=newest.version.render()
        )
    publisher = atindex.Publisher(repository)
    named = PackageName(member=name)
    package = publisher.package(named)
    versions = publisher.available(named)
    if package is None or not versions:
        return None
    version = publisher.version(named, versions[-1])
    return _Subject(
        uri=package.uri, cid=package.cid, version=version.entry.version.render()
    )


def granted_name(index: RecordRepository, name: str) -> GrantKind | None:
    """What an index grants a name to.

    Parameters
    ----------
    index : RecordRepository
        The index's repository.
    name : str
        The name.

    Returns
    -------
    GrantKind | None
        ``package`` or ``workspace``; ``None`` when the name is free.

    Raises
    ------
    PackageIndexError
        If the index's grant of the name is malformed.
    """
    url = f"{SCHEME}{index.did}"
    grant = atindex.AtprotoIndex("asked", url, index).held(name)
    return None if grant is None else grant.kind()


def _requested_name(text: str, kind: GrantKind) -> str:
    """Read the name a request is for.

    Parameters
    ----------
    text : str
        The name as the publisher writes it.
    kind : GrantKind
        What it names.

    Returns
    -------
    str
        The name.

    Raises
    ------
    PackageIndexError
        If it is not a name, or names a member of a workspace.
    """
    if kind == "workspace":
        if not is_name(text):
            raise PackageIndexError(
                f"{text!r} is not a workspace name: name the signed-in account's "
                "workspace alone, e.g. logics"
            )
        return text
    try:
        named = parse_package_name(text)
    except ValueError as error:
        raise PackageIndexError(str(error)) from error
    if named.workspace:
        raise PackageIndexError(
            f"{text} is a member of the workspace {named.workspace}: an index grants "
            "the workspace its name, which makes every member its releases list "
            f"official; request it with --workspace {named.workspace}"
        )
    return named.member


def request_grant(url: str, name: str, *, workspace: bool = False) -> str:
    """Record one request per index and subject, signed by the publisher.

    Parameters
    ----------
    url : str
        The index's account, ``at://<did-or-handle>``.
    name : str
        The signed-in publisher's package of no workspace, or workspace.
    workspace : bool
        Whether the name is a workspace's.

    Returns
    -------
    str
        The request record's AT-URI.

    Raises
    ------
    PackageIndexError
        If the name is malformed or a member's, the publisher is the index
        itself, the index grants the name already, or what it names has no
        available version.
    """
    kind: GrantKind = "workspace" if workspace else "package"
    named = _requested_name(name, kind)
    index = atindex.connect_repository(url)
    owner = atindex.connect_owned_repository()
    if owner.did == index.did:
        raise PackageIndexError(
            f"the signed-in account is the index {url}: it grants {named} itself, "
            "with qvr grant"
        )
    held = granted_name(index, named)
    if held is not None:
        raise PackageIndexError(f"{url} already grants {named} to a {held}")
    subject = _subject(owner, kind, named)
    if subject is None:
        raise PackageIndexError(
            f"the {kind} {named} needs an available release before review"
        )
    collection = REQUEST_COLLECTIONS[kind]
    key = request_key(index.did, subject.uri)
    previous = owner.get_record(collection, key)
    reference: JsonObject = {"uri": subject.uri, "cid": subject.cid}
    if previous is None or not (
        isinstance(previous.value, dict)
        and previous.value.get("$type") == collection
        and previous.value.get("index") == index.did
        and previous.value.get(kind) == reference
    ):
        owner.put_record(
            collection,
            key,
            {
                "$type": collection,
                "index": index.did,
                kind: reference,
                "createdAt": record_time(),
            },
        )
    return f"{SCHEME}{owner.did}/{collection}/{key}"


def read_request(
    record: StoredRecord, kind: GrantKind, publisher: str
) -> tuple[str, str, str] | None:
    """Read a request record.

    Parameters
    ----------
    record : StoredRecord
        The record.
    kind : GrantKind
        What its collection asks names for.
    publisher : str
        The DID of the repository holding it.

    Returns
    -------
    tuple[str, str, str] | None
        The index's DID, the name asked for, and the CID of the record it is
        asked for; ``None`` when the record is malformed, asks for another
        account's package or workspace or for a member of a workspace, or is
        not keyed by what it says.
    """
    value = record.value
    if not isinstance(value, dict) or value.get("$type") != REQUEST_COLLECTIONS[kind]:
        return None
    index, created, reference = (
        value.get("index"),
        value.get("createdAt"),
        value.get(kind),
    )
    if (
        not isinstance(index, str)
        or not isinstance(created, str)
        or not isinstance(reference, dict)
    ):
        return None
    uri, cid = reference.get("uri"), reference.get("cid")
    if not isinstance(uri, str) or not isinstance(cid, str) or not cid:
        return None
    try:
        if kind == "workspace":
            did, name = split_workspace_uri(uri)
        else:
            did, named = split_package_uri(uri)
            if named.workspace:
                return None
            name = named.member
        if datetime.fromisoformat(created).tzinfo is None:
            return None
    except ValueError:
        return None
    if did != publisher or record.rkey != request_key(index, uri):
        return None
    return index, name, cid


def pending_reviews(
    index: RecordRepository, owner: RecordRepository
) -> Iterator[Review]:
    """The requests of one publisher an index has to decide.

    Foreign, stale, unpublished, withdrawn, and already granted names are
    left out.

    Parameters
    ----------
    index : RecordRepository
        The index's repository.
    owner : RecordRepository
        The publisher's repository.

    Yields
    ------
    Review
        One request, with what it is for as published now.

    Raises
    ------
    PackageIndexError
        If a record of what a request is for is malformed.
    """
    for kind, collection in REQUEST_COLLECTIONS.items():
        for record in owner.list_records(collection):
            request = read_request(record, kind, owner.did)
            if request is None or request[0] != index.did:
                continue
            _index, name, cid = request
            if granted_name(index, name) is not None:
                continue
            subject = _subject(owner, kind, name)
            if subject is None or subject.cid != cid:
                continue
            yield Review(
                index=index.did,
                publisher=owner.did,
                kind=kind,
                name=name,
                version=subject.version,
            )


def withdraw_granted(
    index: RecordRepository, owner: RecordRepository
) -> tuple[str, ...]:
    """Delete a publisher's requests to an index for names the index grants.

    Parameters
    ----------
    index : RecordRepository
        The index's repository.
    owner : RecordRepository
        The publisher's repository, signed in as its owner.

    Returns
    -------
    tuple[str, ...]
        The deleted records' AT-URIs.

    Raises
    ------
    PackageIndexError
        If the repository refuses a deletion.
    """
    withdrawn: list[str] = []
    for kind, collection in REQUEST_COLLECTIONS.items():
        for record in tuple(owner.list_records(collection)):
            request = read_request(record, kind, owner.did)
            if (
                request is None
                or request[0] != index.did
                or granted_name(index, request[1]) is None
            ):
                continue
            owner.delete_record(collection, record.rkey, swap_record=record.cid)
            withdrawn.append(f"{SCHEME}{owner.did}/{collection}/{record.rkey}")
    return tuple(withdrawn)


__all__: list[str] = []
