"""Published workspaces as atproto records, read for resolution.

A workspace published to atproto is the record
``dev.quivers.workspace.workspace/<name>`` in its publisher's repository,
named, like a package, by its publisher's DID and its name::

    at://did:plc:abc123/dev.quivers.workspace.workspace/grammars

Its members are packages of the same repository whose names begin with the
workspace's (`quivers.packages.atnames.PackageName`). Each release is one ``dev.quivers.workspace.release`` record keyed
``<name>:<version>``, which pins every member by strong references to the
member's package record and to the exact version record of the member
release. A manifest's ``[workspaces]`` table depends on a workspace: its
releases are versions, selected by minimal version selection, and the
selected release expands into one requirement per member
(`quivers.packages.resolve`). When an index grants the workspace its name,
the packages its releases list are official under ``<workspace>/<member>``
(`official_listing`). `qvr publish-workspace` writes the records
(`quivers.packages._workspace_release`).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

import didactic.api as dx

from quivers.packages.atnames import (
    COLLECTION,
    DISCOVERY_ANCHOR,
    SCHEME,
    WORKSPACE_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    PackageName,
    is_did,
    is_name,
    package_uri,
    split_version_key,
)
from quivers.packages.atrepo import (
    JsonObject,
    JsonValue,
    RecordRepository,
    StoredRecord,
    record_time,
)
from quivers.packages.index import PackageIndexError
from quivers.packages.versions import Version, VersionError


class PublishedWorkspace(dx.Model):
    """A workspace record in its publisher's repository.

    Attributes
    ----------
    name : str
        The workspace's name.
    uri : str
        The record's AT-URI in DID form, the workspace's identity.
    cid : str
        The record's CID.
    source : str
        The Git repository that contains the workspace.
    """

    name: str
    uri: str
    cid: str
    source: str


class WorkspaceMember(dx.Model):
    """One member a workspace release pins.

    Attributes
    ----------
    name : str
        The package's member name, its name without the workspace.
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
            The package's member name.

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
        or not is_name(name)
    ):
        raise ValueError(
            f"{uri} is not a workspace's AT-URI: a workspace is "
            f"at://<did>/{WORKSPACE_COLLECTION}/<name>, named by its publisher's DID"
        )
    return did, name


def workspace_record(
    name: str, source: str, *, created: datetime | None = None
) -> JsonObject:
    """A workspace as a record value.

    Parameters
    ----------
    name : str
        The workspace's name.
    source : str
        The Git repository that contains it.
    created : datetime | None
        The ``createdAt`` time; now when ``None``.

    Returns
    -------
    JsonObject
        The record `parse_workspace_record` reads back.
    """
    return {
        "$type": WORKSPACE_COLLECTION,
        "name": name,
        "source": source,
        "registry": DISCOVERY_ANCHOR,
        "createdAt": record_time(created),
    }


def parse_workspace_record(record: StoredRecord, *, did: str) -> PublishedWorkspace:
    """Read a workspace record.

    Parameters
    ----------
    record : StoredRecord
        The record, as its repository returns it.
    did : str
        The DID of the repository holding it.

    Returns
    -------
    PublishedWorkspace
        The workspace.

    Raises
    ------
    PackageIndexError
        If the value is not a workspace record, or its key is not its name.
    """
    uri = workspace_uri(did, record.rkey)
    value = record.value
    if not isinstance(value, dict):
        raise PackageIndexError(f"{uri}: a record value must be a JSON object")
    kind = value.get("$type")
    if kind is not None and kind != WORKSPACE_COLLECTION:
        raise PackageIndexError(f"{uri}: a {kind} record, not a {WORKSPACE_COLLECTION}")
    name = _text(value, "name", uri)
    if name != record.rkey or not is_name(name):
        raise PackageIndexError(
            f"{uri} names the workspace {name!r}; a workspace record is keyed by its "
            "name"
        )
    return PublishedWorkspace(
        name=name, uri=uri, cid=record.cid, source=_text(value, "source", uri)
    )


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


def _member(item: JsonValue, where: str, did: str, workspace: str) -> WorkspaceMember:
    """Read one member pin of a workspace release.

    Parameters
    ----------
    item : JsonValue
        The pin.
    where : str
        The release record, for messages.
    did : str
        The DID of the repository holding the release.
    workspace : str
        The released workspace's name.

    Returns
    -------
    WorkspaceMember
        The member.

    Raises
    ------
    PackageIndexError
        If the pin is malformed, its release is not a version of its package,
        or the package belongs to another account or another workspace.
    """
    if not isinstance(item, dict):
        raise PackageIndexError(f"{where}: a member must be an object")
    package, package_cid = _reference(item, "package", where)
    release, release_cid = _reference(item, "release", where)
    prefix = f"{SCHEME}{did}/{COLLECTION}/"
    if not release.startswith(prefix):
        raise PackageIndexError(
            f"{where}: member release {release} is not a package version record of "
            "this repository"
        )
    try:
        name, text = split_version_key(release.removeprefix(prefix))
        version = Version.parse(text)
    except ValueError as error:
        raise PackageIndexError(
            f"{where}: member release {release}: {error}"
        ) from error
    if package != package_uri(did, name):
        raise PackageIndexError(
            f"{where}: member release {release} is not a version of {package}"
        )
    if name.workspace != workspace:
        raise PackageIndexError(
            f"{where}: {package} does not belong to the workspace {workspace}; its "
            f"members are keyed {workspace}.<member>"
        )
    path = item.get("path", ".")
    if not isinstance(path, str):
        raise PackageIndexError(f"{where}: member path must be a string")
    return WorkspaceMember(
        name=name.member,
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
        member is malformed, belongs to another workspace, or is listed
        twice.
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
    parsed = [_member(item, uri, did, name) for item in members]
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

    def workspace(self, name: str) -> PublishedWorkspace | None:
        """The workspace record of a name.

        Parameters
        ----------
        name : str
            The workspace's name.

        Returns
        -------
        PublishedWorkspace | None
            The workspace, or ``None`` when the publisher has none of that
            name.

        Raises
        ------
        PackageIndexError
            If the record is malformed.
        """
        record = self.repository.get_record(WORKSPACE_COLLECTION, name)
        return None if record is None else parse_workspace_record(record, did=self.did)

    def establish(self, name: str, source: str) -> PublishedWorkspace:
        """The workspace record of a name, created when there is none.

        Parameters
        ----------
        name : str
            The workspace's name.
        source : str
            The Git repository that contains it, for a new record.

        Returns
        -------
        PublishedWorkspace
            The workspace.

        Raises
        ------
        PackageIndexError
            If the repository refuses the record, or the one it holds is
            malformed.
        """
        found = self.workspace(name)
        if found is not None:
            return found
        try:
            created = self.repository.create_record(
                WORKSPACE_COLLECTION, name, workspace_record(name, source)
            )
        except PackageIndexError:
            found = self.workspace(name)
            if found is None:
                raise
            return found
        return parse_workspace_record(created, did=self.did)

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

    def listings(self, name: str, member: str) -> tuple[PublishedWorkspaceRelease, ...]:
        """The releases of a workspace that list a member.

        Parameters
        ----------
        name : str
            The workspace's name.
        member : str
            The package's member name.

        Returns
        -------
        tuple[PublishedWorkspaceRelease, ...]
            The releases, newest first.

        Raises
        ------
        PackageIndexError
            If a release record of the workspace is malformed.
        """
        releases = (
            self.release(name, version) for version in reversed(self.versions(name))
        )
        return tuple(item for item in releases if item.member(member) is not None)


def official_listing(
    publisher: WorkspacePublisher, workspace: str, member: str
) -> PublishedWorkspaceRelease:
    """The newest release of a workspace that lists a member.

    A member of a workspace an index grants is official when some release of
    the workspace lists it.

    Parameters
    ----------
    publisher : WorkspacePublisher
        The workspace's publisher.
    workspace : str
        The workspace's name.
    member : str
        The package's member name.

    Returns
    -------
    PublishedWorkspaceRelease
        The release.

    Raises
    ------
    PackageIndexError
        If the workspace has no release, or none lists the member, naming the
        members of its newest release.
    """
    found = publisher.listings(workspace, member)
    if found:
        return found[0]
    versions = publisher.versions(workspace)
    uri = workspace_uri(publisher.did, workspace)
    if not versions:
        raise PackageIndexError(f"the workspace {workspace} ({uri}) has no release")
    newest = publisher.release(workspace, versions[-1])
    listed = ", ".join(
        PackageName(member=item.name, workspace=workspace).render()
        for item in newest.members
    )
    raise PackageIndexError(
        f"no release of the workspace {workspace} ({uri}) lists {member}; its newest "
        f"release, {newest.version.render()}, lists {listed}"
    )


__all__ = [
    "PublishedWorkspace",
    "PublishedWorkspaceRelease",
    "WorkspaceMember",
    "WorkspacePublisher",
    "official_listing",
    "parse_workspace_record",
    "parse_workspace_release",
    "split_workspace_uri",
    "workspace_record",
    "workspace_uri",
]
