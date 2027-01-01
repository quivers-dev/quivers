"""Publish a workspace snapshot alongside its member packages.

The workspace is named by ``[workspace] name`` in the ``qvr-workspace.toml`` the
release snapshots, and its members are published as
``<workspace>.<member>``. A release's version must state its member changes from the newest earlier
release of the workspace (`quivers.packages.workspace_versions`): a version
that understates them is refused, naming each member change.
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from quivers.packages.atindex import Publisher, record_key
from quivers.packages.atnames import (
    COLLECTION,
    DISCOVERY_ANCHOR,
    SCHEME,
    WORKSPACE_COLLECTION,
    WORKSPACE_METADATA_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    PackageName,
    is_did,
    split_version_key,
)
from quivers.packages.atworkspace import WorkspacePublisher, workspace_uri
from quivers.packages.atrepo import (
    JsonObject,
    JsonValue,
    RecordRepository,
    StoredRecord,
    record_time,
)
from quivers.packages.git import GitCache, run_git, same_repository
from quivers.packages.index import IndexEntry, PackageIndexError, documentation_url
from quivers.packages.manifest import package_directory, package_subdir, read_manifest
from quivers.packages.metadata import _line
from quivers.packages.projects import workspace_members
from quivers.packages.release import (
    ReleaseError,
    _hosted_readme,
    released_workspace,
    release_content_differences,
)
from quivers.packages.versions import Version
from quivers.packages.workspace_versions import WorkspaceDiff, diff_workspace_members

_VERSION = re.compile(r"(?:0|[1-9][0-9]{0,14})(?:[.](?:0|[1-9][0-9]{0,14})){2}")


def _uri(repo: RecordRepository, collection: str, key: str) -> str:
    return f"{SCHEME}{repo.did}/{collection}/{key}"


def _path(path: str) -> str:
    if len(path.encode()) > 1024 or any(
        c in "?#" or ord(c) < 32 or ord(c) == 127 for c in path
    ):
        raise PackageIndexError(f"invalid workspace directory {path!r}")
    return package_subdir(path)


def _same(record: StoredRecord, expected: JsonObject, *, uri: str) -> None:
    if (
        not record.cid
        or not isinstance(record.value, dict)
        or any(
            json.dumps(record.value.get(key), sort_keys=True)
            != json.dumps(value, sort_keys=True)
            for key, value in expected.items()
        )
    ):
        raise PackageIndexError(f"{uri} already exists with different content")


def _create(
    repo: RecordRepository,
    collection: str,
    key: str,
    value: JsonObject,
) -> StoredRecord:
    try:
        return repo.create_record(
            collection, key, {**value, "createdAt": record_time()}
        )
    except PackageIndexError:
        # A retry can follow either a concurrent write or a response that was lost.
        existing = repo.get_record(collection, key)
        if existing is None:
            raise
        _same(existing, value, uri=_uri(repo, collection, key))
        return existing


def _source_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return url
    if parsed.scheme == "https" and parsed.netloc in ("github.com", "tangled.org"):
        return url.rstrip("/").removesuffix(".git")
    return url


def _tree(mirror: Path, commit: str, subdir: str) -> bytes:
    ref = f"{commit}:{subdir}" if subdir else f"{commit}^{{tree}}"
    return run_git(["rev-parse", "--verify", ref], cwd=mirror)


def _member_pins(
    repo: RecordRepository,
    workspace: str,
    mirror: Path,
    root: Path,
    url: str,
    commit: str,
    subdir: str,
    cache: GitCache,
    *,
    exact_members: bool,
) -> list[JsonValue]:
    publisher = Publisher(repo)
    projects = workspace_members(root)
    if len(projects) > 128:
        raise PackageIndexError("a published workspace can have at most 128 members")
    pins: list[JsonValue] = []
    for project in projects:
        path = _path(project.root.relative_to(root).as_posix())
        expected = _path(PurePosixPath(subdir, path).as_posix())
        manifest = read_manifest(project.root)
        if not _VERSION.fullmatch(manifest.version.render()):
            raise PackageIndexError(f"{manifest.name}: the member version is too long")
        name = PackageName(member=manifest.name, workspace=workspace)
        package = publisher.package(name)
        if package is None:
            raise PackageIndexError(
                f"publish {name.render()} before releasing the workspace"
            )
        published = publisher.version(name, manifest.version)
        stored = repo.get_record(COLLECTION, record_key(name, manifest.version))
        if (
            stored is None
            or stored.cid != published.cid
            or not isinstance(stored.value, dict)
        ):
            raise PackageIndexError(
                f"{published.uri} changed while the workspace was read"
            )
        reference = stored.value.get("package")
        if (
            not isinstance(reference, dict)
            or reference.get("uri") != package.uri
            or reference.get("cid") != package.cid
        ):
            raise PackageIndexError(
                f"{published.uri} does not pin the member's package record"
            )
        entry = published.entry
        here = same_repository(url, _source_url(entry.url)) and entry.subdir == expected
        if exact_members and not (here and entry.commit == commit):
            raise PackageIndexError(
                f"{published.uri} was not published from {expected or '.'} at "
                f"{commit}; --exact-members takes each member's release from the "
                "workspace's commit; publish an updated member version first"
            )
        if not (
            here
            and (
                entry.commit == commit
                or _tree(mirror, commit, expected)
                == _tree(mirror, entry.commit, expected)
            )
        ):
            _check_member_content(published.uri, entry, url, commit, expected, cache)
        pins.append(
            {
                "package": {"uri": package.uri, "cid": package.cid},
                "release": {"uri": published.uri, "cid": published.cid},
                "path": path or ".",
            }
        )
    return pins


def _check_member_content(
    uri: str, entry: IndexEntry, url: str, commit: str, path: str, cache: GitCache
) -> None:
    """Refuse a member release whose content differs from the member directory.

    A release published from another repository, another directory, or a
    different tree is the member's release when its content is what the
    member directory at the workspace's commit would publish
    (`release_content_differences`).

    Parameters
    ----------
    uri : str
        The member release's AT-URI.
    entry : IndexEntry
        Its entry.
    url : str
        The workspace's repository.
    commit : str
        The workspace's commit.
    path : str
        The member's directory in the repository.
    cache : GitCache
        The project cache.

    Raises
    ------
    PackageIndexError
        If the contents differ, naming each difference.
    """
    try:
        differences = release_content_differences(entry, url, commit, path, cache)
    except ReleaseError as error:
        raise PackageIndexError(f"{path or '.'} at {commit}: {error}") from error
    if differences:
        raise PackageIndexError(
            f"{uri} differs from {path or '.'} at {commit}: "
            + "; ".join(differences)
            + "; publish an updated member version first"
        )


def _member_versions(pins: list[JsonValue]) -> dict[str, Version]:
    versions: dict[str, Version] = {}
    for pin in pins:
        assert isinstance(pin, dict)
        release = pin["release"]
        assert isinstance(release, dict) and isinstance(release["uri"], str)
        name, text = split_version_key(release["uri"].rpartition("/")[2])
        versions[name.member] = Version.parse(text)
    return versions


def workspace_change(
    repository: RecordRepository,
    name: str,
    version: Version,
    members: dict[str, Version],
) -> WorkspaceDiff | None:
    """The member changes from a workspace's newest earlier release.

    Parameters
    ----------
    repository : RecordRepository
        The workspace publisher's repository.
    name : str
        The workspace's name.
    version : Version
        The version of the new release.
    members : dict[str, Version]
        The new release's member pins, by member name.

    Returns
    -------
    WorkspaceDiff | None
        The classified changes, or ``None`` when no earlier release exists.

    Raises
    ------
    PackageIndexError
        If the earlier release's record is malformed.
    """
    publisher = WorkspacePublisher(repository)
    earlier = [
        found for found in publisher.versions(name) if found.key() < version.key()
    ]
    if not earlier:
        return None
    previous = publisher.release(name, earlier[-1])
    return diff_workspace_members(
        name,
        previous.version,
        {member.name: member.version for member in previous.members},
        members,
    )


def _write_metadata(
    repo: RecordRepository, name: str, workspace: str, fields: JsonObject
) -> None:
    if not fields:
        return
    identity: JsonObject = {
        "$type": WORKSPACE_METADATA_COLLECTION,
        "workspace": workspace,
    }
    record = repo.get_record(WORKSPACE_METADATA_COLLECTION, name)
    if record is None:
        try:
            repo.create_record(
                WORKSPACE_METADATA_COLLECTION, name, {**identity, **fields}
            )
        except PackageIndexError:
            record = repo.get_record(WORKSPACE_METADATA_COLLECTION, name)
            if record is None:
                raise
        else:
            return
    _same(record, identity, uri=_uri(repo, WORKSPACE_METADATA_COLLECTION, name))
    assert isinstance(record.value, dict)
    value = {**record.value, **fields}
    if value != record.value:
        repo.put_record(
            WORKSPACE_METADATA_COLLECTION, name, value, swap_record=record.cid
        )


def _settle_source(
    repo: RecordRepository, stored: StoredRecord, identity: JsonObject, *, write: bool
) -> StoredRecord:
    """Give a workspace record the repository the workspace is released from.

    Publishing a member before its workspace has any release creates the
    workspace record with the member's own repository as its source, which is
    another one when the member is published from a repository of its own.
    The first release states the workspace's repository; no record pins the
    workspace record by CID before it.

    Parameters
    ----------
    repo : RecordRepository
        The publisher's repository.
    stored : StoredRecord
        The workspace record.
    identity : JsonObject
        The fields the released workspace's record has.
    write : bool
        Whether to write the record, or only to check that it could be.

    Returns
    -------
    StoredRecord
        The record, with the release's source when it was written.

    Raises
    ------
    PackageIndexError
        If the workspace has a release and the record another source, or the
        record differs in anything else.
    """
    uri = workspace_uri(repo.did, stored.rkey)
    if WorkspacePublisher(repo).versions(stored.rkey):
        _same(stored, identity, uri=uri)
        return stored
    _same(
        stored,
        {key: value for key, value in identity.items() if key != "source"},
        uri=uri,
    )
    assert isinstance(stored.value, dict)
    if not write or stored.value.get("source") == identity["source"]:
        return stored
    return repo.put_record(
        WORKSPACE_COLLECTION,
        stored.rkey,
        {**stored.value, "source": identity["source"]},
        swap_record=stored.cid,
    )


def publish_workspace(
    repository: RecordRepository,
    version: Version,
    url: str,
    revision: str,
    cache: GitCache,
    *,
    subdir: str = "",
    documentation: str = "",
    display_name: str | None = None,
    description: str | None = None,
    dry_run: bool = False,
    check: bool = False,
    exact_members: bool = False,
) -> JsonObject:
    """Validate a workspace's published members and publish or check a release.

    Parameters
    ----------
    repository : RecordRepository
        The publisher's repository.
    version : Version
        The release's version.
    url : str
        The workspace's repository.
    revision : str
        The commit, tag, or branch to release; empty for the repository's
        default branch.
    cache : GitCache
        The project cache.
    subdir : str
        The workspace's directory in the repository, empty for its root.
    documentation : str
        The release's HTTPS documentation URL; the workspace's README when
        empty.
    display_name : str | None
        The display name to record in the workspace's metadata, if any.
    description : str | None
        The description to record there, if any.
    dry_run : bool
        Validate the release without writing it.
    check : bool
        Check that the release is published as it would be, without writing.
    exact_members : bool
        Whether every member's release must be at the released commit.

    Returns
    -------
    JsonObject
        The release's status, URI, name, version, commit, member pins, CID,
        and change from the newest earlier release.

    Raises
    ------
    PackageIndexError
        If the workspace has no name, a member is not published, its release
        differs from the workspace's directory, or the release exists with
        other content (or, for ``check``, does not exist).
    BumpError
        If the version understates the member changes.
    """
    if not _VERSION.fullmatch(version.render()) or not is_did(repository.did):
        raise PackageIndexError(
            "a workspace needs a catalog version and a publisher DID"
        )
    if len(url.encode()) > 2048 or any(ord(c) < 32 for c in url):
        raise PackageIndexError("invalid workspace repository URL")
    url = _source_url(url)
    subdir = _path(subdir)
    metadata: JsonObject = {
        key: _line(value, limit=limit, field=label)
        for key, label, limit, value in (
            ("displayName", "display name", 256, display_name),
            ("description", "description", 640, description),
        )
        if value is not None
    }

    mirror = cache.fetch(url)
    commit = (
        run_git(
            [
                "rev-parse",
                "--verify",
                "--end-of-options",
                f"{revision or 'HEAD'}^{{commit}}",
            ],
            cwd=mirror,
        )
        .decode("ascii")
        .strip()
    )
    if not run_git(
        ["for-each-ref", "--contains", commit, "--count=1", "--format=%(refname)"],
        cwd=mirror,
    ):
        raise PackageIndexError(f"no advertised ref of {url} contains {commit}")
    root = package_directory(cache.checkout(url, commit), subdir)
    try:
        name = released_workspace(root)
    except ReleaseError as error:
        raise PackageIndexError(f"{url} at {commit}: {error}") from error
    members = _member_pins(
        repository,
        name,
        mirror,
        root,
        url,
        commit,
        subdir,
        cache,
        exact_members=exact_members,
    )
    change = workspace_change(repository, name, version, _member_versions(members))
    if change is not None:
        change.check(version)
    docs = (
        documentation_url(documentation)
        if documentation
        else _hosted_readme(url, commit, root, subdir)
    )

    key = f"{name}:{version.render()}"
    uri = _uri(repository, WORKSPACE_RELEASE_COLLECTION, key)
    workspace = workspace_uri(repository.did, name)
    identity: JsonObject = {
        "$type": WORKSPACE_COLLECTION,
        "name": name,
        "source": url,
        "registry": DISCOVERY_ANCHOR,
    }
    value: JsonObject = {
        "$type": WORKSPACE_RELEASE_COLLECTION,
        "name": name,
        "version": version.render(),
        "git": url,
        "commit": commit,
        "members": members,
    }
    if subdir:
        value["subdir"] = subdir
    if docs:
        value["documentation"] = docs
    identity_record = repository.get_record(WORKSPACE_COLLECTION, name)
    if identity_record is not None:
        identity_record = _settle_source(
            repository, identity_record, identity, write=not (dry_run or check)
        )
        value["workspace"] = {"uri": workspace, "cid": identity_record.cid}
    release = repository.get_record(WORKSPACE_RELEASE_COLLECTION, key)
    if release is not None:
        if identity_record is None:
            raise PackageIndexError(f"{uri} has no workspace record")
        _same(release, value, uri=uri)

    if check and release is None:
        raise PackageIndexError(f"{uri} does not exist")
    if check:
        status = "verified"
    elif dry_run:
        status = "already published" if release else "would publish"
    else:
        if identity_record is None:
            identity_record = _create(repository, WORKSPACE_COLLECTION, name, identity)
            value["workspace"] = {"uri": workspace, "cid": identity_record.cid}
        _write_metadata(repository, name, workspace, metadata)
        status = "already published" if release else "published"
        if release is None:
            release = _create(repository, WORKSPACE_RELEASE_COLLECTION, key, value)

    return {
        "status": status,
        "uri": uri,
        "workspace": workspace,
        "commit": commit,
        "name": name,
        "version": version.render(),
        "members": members,
        "cid": release.cid if release else None,
        "change": change.level if change is not None else "initial",
        "required": change.required().render() if change is not None else None,
    }
