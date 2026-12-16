"""Published workspaces as atproto records, read for resolution.

A workspace published to atproto is the record
``dev.quivers.workspace.workspace/<name>`` in its publisher's repository,
named, like a package, by its publisher's DID and its name::

    at://did:plc:abc123/dev.quivers.workspace.workspace/grammars

Each release is one ``dev.quivers.workspace.release`` record keyed
``<name>:<version>``, which pins every member by strong references to the
member's package record and to the exact version record of the member
release. A manifest's ``[workspaces]`` table depends on a workspace: its
releases are versions, selected by minimal version selection, and the
selected release expands into one requirement per member
(`quivers.packages.resolve`). `qvr publish-workspace` writes the records
(`quivers.packages._workspace_release`).
"""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx

from quivers.packages.atnames import (
    COLLECTION,
    PACKAGE_COLLECTION,
    SCHEME,
    WORKSPACE_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    is_did,
)
from quivers.packages.atrepo import JsonValue, RecordRepository, StoredRecord
from quivers.packages.index import PackageIndexError
from quivers.packages.versions import Version, VersionError


class WorkspaceMember(dx.Model):
    """One member a workspace release pins.

    Attributes
    ----------
    name : str
        The member package's name.
    version : Version
        The pinned release's version, the minimum a workspace dependency
        expands the member to.
    package : str
        The member's package record AT-URI.
    package_cid : str
        The package record's CID the release pins.
    release : str
        The member version record's AT-URI.
    release_cid : str
        Its CID.
    path : str
        The member's directory in the workspace, relative to the
        workspace's directory.
    """

    name: str
    version: Version
    package: str
    package_cid: str
    release: str
    release_cid: str
    path: str = "."


class PublishedWorkspaceRelease(dx.Model):
    """A workspace release record.

    Attributes
    ----------
    uri : str
        The release record's AT-URI.
    cid : str
        Its CID, which a lockfile pins.
    workspace : str
        The workspace record's AT-URI in DID form.
    name : str
        The workspace's name.
    version : Version
        The release's version.
    git : str
        The workspace repository.
    commit : str
        The workspace commit the release snapshots.
    subdir : str
        The workspace's directory in its repository.
    members : tuple[WorkspaceMember, ...]
        The pinned members, by name.
    """

    uri: str
    cid: str
    workspace: str
    name: str
    version: Version
    git: str
    commit: str
    subdir: str = ""
    members: tuple[WorkspaceMember, ...] = ()

    def member(self, name: str) -> WorkspaceMember | None:
        """The pin of one member.

        Parameters
        ----------
        name : str
            The member package's name.

        Returns
        -------
        WorkspaceMember | None
            The pin, or ``None`` when the release has no such member.
        """
        for member in self.members:
            if member.name == name:
                return member
        return None


def workspace_uri(did: str, name: str) -> str:
    """The AT-URI of a workspace: its publisher's DID and its name.

    Parameters
    ----------
    did : str
        The publisher's DID.
    name : str
        The workspace's name.

    Returns
    -------
    str
        ``at://<did>/dev.quivers.workspace.workspace/<name>``.
    """
    return f"{SCHEME}{did}/{WORKSPACE_COLLECTION}/{name}"


def split_workspace_uri(uri: str) -> tuple[str, str]:
    """The publisher's DID and the workspace's name a workspace AT-URI names.

    Parameters
    ----------
    uri : str
        ``at://<did>/dev.quivers.workspace.workspace/<name>``.

    Returns
    -------
    tuple[str, str]
        The DID and the name.

    Raises
    ------
    ValueError
        If the URI is not a workspace record's AT-URI in DID form.
    """
    did, _, rest = uri.removeprefix(SCHEME).partition("/")
    collection, _, name = rest.partition("/")
    if (
        not uri.startswith(SCHEME)
        or not is_did(did)
        or collection != WORKSPACE_COLLECTION
        or not name
        or "/" in name
    ):
        raise ValueError(
            f"{uri} is not a workspace's AT-URI: a workspace is "
            f"at://<did>/{WORKSPACE_COLLECTION}/<name>, named by its publisher's DID"
        )
    return did, name


def _text(table: Mapping[str, JsonValue], key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str):
        raise PackageIndexError(f"{where}: {key} must be a string")
    return value


def _reference(table: Mapping[str, JsonValue], key: str, where: str) -> tuple[str, str]:
    value = table.get(key)
    if not isinstance(value, dict):
        raise PackageIndexError(f"{where}: {key} must be a strong reference")
    return _text(value, "uri", f"{where}: {key}"), _text(
        value, "cid", f"{where}: {key}"
    )


def _member(item: JsonValue, where: str) -> WorkspaceMember:
    if not isinstance(item, dict):
        raise PackageIndexError(f"{where}: a member must be an object")
    package, package_cid = _reference(item, "package", where)
    release, release_cid = _reference(item, "release", where)
    prefix = f"{SCHEME}"
    did, _, rest = release.removeprefix(prefix).partition("/")
    collection, _, key = rest.partition("/")
    name, colon, text = key.partition(":")
    if (
        not release.startswith(prefix)
        or not is_did(did)
        or collection != COLLECTION
        or not colon
    ):
        raise PackageIndexError(
            f"{where}: member release {release} is not a package version record"
        )
    if package != f"{SCHEME}{did}/{PACKAGE_COLLECTION}/{name}":
        raise PackageIndexError(
            f"{where}: member release {release} is not a version of {package}"
        )
    try:
        version = Version.parse(text)
    except VersionError as error:
        raise PackageIndexError(
            f"{where}: member release {release}: {error}"
        ) from error
    path = item.get("path", ".")
    if not isinstance(path, str):
        raise PackageIndexError(f"{where}: member path must be a string")
    return WorkspaceMember(
        name=name,
        version=version,
        package=package,
        package_cid=package_cid,
        release=release,
        release_cid=release_cid,
        path=path,
    )


def parse_workspace_release(
    record: StoredRecord, *, did: str
) -> PublishedWorkspaceRelease:
    """Read a workspace release record.

    Parameters
    ----------
    record : StoredRecord
        The record, as its repository returns it.
    did : str
        The DID of the repository holding it.

    Returns
    -------
    PublishedWorkspaceRelease
        The release.

    Raises
    ------
    PackageIndexError
        If the value is not a workspace release, its key disagrees with its
        name and version, it belongs to another account's workspace, or a
        member is malformed or listed twice.
    """
    uri = f"{SCHEME}{did}/{WORKSPACE_RELEASE_COLLECTION}/{record.rkey}"
    value = record.value
    if not isinstance(value, dict):
        raise PackageIndexError(f"{uri}: a record value must be a JSON object")
    kind = value.get("$type")
    if kind is not None and kind != WORKSPACE_RELEASE_COLLECTION:
        raise PackageIndexError(
            f"{uri}: a {kind} record, not a {WORKSPACE_RELEASE_COLLECTION}"
        )
    name = _text(value, "name", uri)
    try:
        version = Version.parse(_text(value, "version", uri))
    except VersionError as error:
        raise PackageIndexError(f"{uri}: {error}") from error
    if record.rkey != f"{name}:{version.render()}":
        raise PackageIndexError(
            f"{uri} describes {name} {version.render()}; a workspace release is "
            "keyed <name>:<version>"
        )
    workspace, _cid = _reference(value, "workspace", uri)
    if workspace != workspace_uri(did, name):
        raise PackageIndexError(f"{uri} belongs to {workspace}, not to this workspace")
    members = value.get("members", ())
    if not isinstance(members, list | tuple) or not members:
        raise PackageIndexError(f"{uri}: members must be a nonempty array")
    parsed = [_member(item, uri) for item in members]
    names = [member.name for member in parsed]
    duplicated = sorted({item for item in names if names.count(item) > 1})
    if duplicated:
        raise PackageIndexError(f"{uri} pins {', '.join(duplicated)} twice")
    subdir = value.get("subdir", "")
    if not isinstance(subdir, str):
        raise PackageIndexError(f"{uri}: subdir must be a string")
    return PublishedWorkspaceRelease(
        uri=uri,
        cid=record.cid,
        workspace=workspace,
        name=name,
        version=version,
        git=_text(value, "git", uri),
        commit=_text(value, "commit", uri),
        subdir=subdir,
        members=tuple(sorted(parsed, key=lambda member: member.name)),
    )


class WorkspacePublisher:
    """The workspaces one atproto repository publishes.

    Parameters
    ----------
    repository : RecordRepository
        The publisher's repository.
    """

    def __init__(self, repository: RecordRepository) -> None:
        self.repository = repository
        self._releases: dict[str, StoredRecord] | None = None

    @property
    def did(self) -> str:
        """The publisher's DID.

        Returns
        -------
        str
            The repository's DID.
        """
        return self.repository.did

    def _records(self) -> dict[str, StoredRecord]:
        if self._releases is None:
            self._releases = {
                record.rkey: record
                for record in self.repository.list_records(WORKSPACE_RELEASE_COLLECTION)
            }
        return self._releases

    def versions(self, name: str) -> tuple[Version, ...]:
        """Every published release of a workspace.

        Parameters
        ----------
        name : str
            The workspace's name.

        Returns
        -------
        tuple[Version, ...]
            Its versions, ascending.
        """
        found: list[Version] = []
        for rkey in self._records():
            workspace, _, text = rkey.partition(":")
            if workspace != name:
                continue
            try:
                found.append(Version.parse(text))
            except VersionError:
                continue
        return tuple(sorted(found, key=Version.key))

    def release(self, name: str, version: Version) -> PublishedWorkspaceRelease:
        """One published release of a workspace.

        Parameters
        ----------
        name : str
            The workspace's name.
        version : Version
            The release's version.

        Returns
        -------
        PublishedWorkspaceRelease
            The release.

        Raises
        ------
        PackageIndexError
            If the publisher has no such release or its record is malformed.
        """
        key = f"{name}:{version.render()}"
        record = self._records().get(key)
        if record is None:
            raise PackageIndexError(
                f"{SCHEME}{self.did}/{WORKSPACE_RELEASE_COLLECTION}/{key} does not exist"
            )
        return parse_workspace_release(record, did=self.did)


__all__ = [
    "PublishedWorkspaceRelease",
    "WorkspaceMember",
    "WorkspacePublisher",
    "parse_workspace_release",
    "split_workspace_uri",
    "workspace_uri",
]
