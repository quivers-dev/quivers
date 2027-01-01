"""Published packages and workspaces written as records, without building any source."""

from __future__ import annotations

from collections.abc import Sequence

from quivers.packages.atindex import PublishedVersion, Publisher
from quivers.packages.atnames import (
    DISCOVERY_ANCHOR,
    WORKSPACE_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    PackageName,
    package_uri,
)
from quivers.packages.atrepo import JsonObject, JsonValue
from quivers.packages.atworkspace import WorkspacePublisher, workspace_uri
from quivers.packages.index import IndexEntry, IndexRequirement, IndexWorkspace
from quivers.packages.versions import Version

from tests.packages._network import FakeNetwork

GIT = "https://example.org/sources.git"
CREATED = "2026-01-01T00:00:00Z"


def requirement(did: str, name: PackageName, minimum: str) -> IndexRequirement:
    """A dependency on a published package.

    Parameters
    ----------
    did : str
        The package's publisher.
    name : PackageName
        The package.
    minimum : str
        The minimum version.

    Returns
    -------
    IndexRequirement
        The requirement, naming the package's AT-URI.
    """
    return IndexRequirement(
        name=name.member,
        workspace=name.workspace,
        minimum=Version.parse(minimum),
        package=package_uri(did, name),
    )


def publish_version(
    network: FakeNetwork,
    did: str,
    name: PackageName,
    version: str,
    dependencies: Sequence[IndexRequirement] = (),
    workspaces: Sequence[IndexWorkspace] = (),
) -> PublishedVersion:
    """Write a version record, after its package's and its workspace's.

    Parameters
    ----------
    network : FakeNetwork
        The network.
    did : str
        The publisher.
    name : PackageName
        The package.
    version : str
        The version.
    dependencies : Sequence[IndexRequirement]
        Its dependencies.
    workspaces : Sequence[IndexWorkspace]
        The workspaces it uses.

    Returns
    -------
    PublishedVersion
        The version.
    """
    return Publisher(network.repository(did)).publish(
        IndexEntry(
            name=name.member,
            workspace=name.workspace,
            version=Version.parse(version),
            url=GIT,
            commit="0" * 40,
            dependencies=tuple(dependencies),
            workspaces=tuple(workspaces),
        )
    )


def release_workspace(
    network: FakeNetwork, did: str, name: str, version: str, members: dict[str, str]
) -> str:
    """Write a workspace release record pinning published members.

    Parameters
    ----------
    network : FakeNetwork
        The network.
    did : str
        The publisher.
    name : str
        The workspace.
    version : str
        The release's version.
    members : dict[str, str]
        Each member's name and pinned version.

    Returns
    -------
    str
        The release record's AT-URI.
    """
    repository = network.repository(did)
    publisher = Publisher(repository)
    workspace = WorkspacePublisher(repository).establish(name, GIT)
    pins: list[JsonValue] = []
    for member, pinned in sorted(members.items()):
        named = PackageName(member=member, workspace=name)
        package = publisher.package(named)
        assert package is not None
        found = publisher.version(named, Version.parse(pinned))
        pins.append(
            {
                "package": {"uri": package.uri, "cid": package.cid},
                "release": {"uri": found.uri, "cid": found.cid},
                "path": f"packages/{member}",
            }
        )
    value: JsonObject = {
        "$type": WORKSPACE_RELEASE_COLLECTION,
        "workspace": {"uri": workspace.uri, "cid": workspace.cid},
        "name": name,
        "version": version,
        "git": GIT,
        "commit": "0" * 40,
        "members": pins,
        "createdAt": CREATED,
    }
    key = f"{name}:{version}"
    repository.create_record(WORKSPACE_RELEASE_COLLECTION, key, value)
    return f"at://{did}/{WORKSPACE_RELEASE_COLLECTION}/{key}"


def workspace_value(name: str, source: str = GIT) -> JsonObject:
    """A workspace record's value with a fixed time.

    Parameters
    ----------
    name : str
        The workspace.
    source : str
        Its repository.

    Returns
    -------
    JsonObject
        The value.
    """
    return {
        "$type": WORKSPACE_COLLECTION,
        "name": name,
        "source": source,
        "registry": DISCOVERY_ANCHOR,
        "createdAt": CREATED,
    }


__all__ = [
    "CREATED",
    "GIT",
    "publish_version",
    "release_workspace",
    "requirement",
    "workspace_uri",
    "workspace_value",
]
