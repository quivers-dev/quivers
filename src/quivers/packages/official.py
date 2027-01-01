"""Which packages an index makes official, and what a name that is not may mean.

An index grants a name to a package of no workspace, or to a workspace. A
workspace's grant makes each package its releases list official under
``<workspace>/<member>``. A reference names one package by its whole name, so
one that names none is refused, and the refusal lists the packages whose names
end in the same member without choosing among them.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.packages.atindex import AtprotoIndex, Grant, Publisher
from quivers.packages.atlineage import ProvenanceView, successions
from quivers.packages.atnames import (
    PACKAGE_COLLECTION,
    PackageName,
    package_name_of_key,
)
from quivers.packages.atworkspace import (
    PublishedWorkspaceRelease,
    WorkspacePublisher,
    split_workspace_uri,
)
from quivers.packages.index import PackageIndexError
from quivers.packages.lineage import lineage_of, lineages


def workspace_head(subject: str, view: ProvenanceView, trust: Iterable[str]) -> str:
    """The publication a granted workspace's established successions lead to.

    Parameters
    ----------
    subject : str
        The granted workspace's AT-URI.
    view : ProvenanceView
        The provenance records.
    trust : Iterable[str]
        The DIDs of the trusted indexes.

    Returns
    -------
    str
        The AT-URI of the newest publication of the workspace, which is
        ``subject`` itself when it has not moved.
    """
    return lineage_of(subject, lineages(successions(subject, view, trust))).head


def workspace_releases(
    publisher: WorkspacePublisher, name: str
) -> tuple[PublishedWorkspaceRelease, ...]:
    """Every release of a workspace.

    Parameters
    ----------
    publisher : WorkspacePublisher
        The workspace's publisher.
    name : str
        The workspace's name.

    Returns
    -------
    tuple[PublishedWorkspaceRelease, ...]
        The releases, newest first.

    Raises
    ------
    PackageIndexError
        If a release record is malformed.
    """
    return tuple(
        publisher.release(name, version)
        for version in reversed(publisher.versions(name))
    )


def members_named(index: AtprotoIndex, member: str) -> tuple[PackageName, ...]:
    """The official packages of granted workspaces with one member name.

    Parameters
    ----------
    index : AtprotoIndex
        The index.
    member : str
        The member name.

    Returns
    -------
    tuple[PackageName, ...]
        Their names, by workspace.

    Raises
    ------
    PackageIndexError
        If a grant or a release record is malformed.
    """
    view = ProvenanceView()
    found: list[PackageName] = []
    for grant in index.grants():
        if grant.kind() != "workspace":
            continue
        did, name = split_workspace_uri(
            workspace_head(grant.subject, view, (index.repository.did,))
        )
        workspaces = WorkspacePublisher(Publisher.open(did).repository)
        if workspaces.listings(name, member):
            found.append(PackageName(member=member, workspace=name))
    return tuple(found)


def package_grant(index: AtprotoIndex, name: str) -> Grant:
    """An index's grant of a name to a package of no workspace.

    Parameters
    ----------
    index : AtprotoIndex
        The index.
    name : str
        The package's name.

    Returns
    -------
    Grant
        The grant.

    Raises
    ------
    PackageIndexError
        If the index grants no package the name, listing every package of a
        granted workspace whose member name it is, or a record is malformed.
    """
    try:
        return index.grant(name)
    except PackageIndexError as error:
        named = members_named(index, name)
        if not named:
            raise
        raise PackageIndexError(
            f"{error}; granted workspaces list "
            + ", ".join(item.render() for item in named)
            + ": name the package with its workspace"
        ) from error


def other_publications(publisher: Publisher, name: PackageName) -> str:
    """What an account publishes that a reference to no package of it may mean.

    Parameters
    ----------
    publisher : Publisher
        The account.
    name : PackageName
        The package it does not publish.

    Returns
    -------
    str
        A clause naming the workspace of that name and the forms that reach
        it, and every package with the same member name; empty when there is
        neither.

    Raises
    ------
    PackageIndexError
        If a record is malformed.
    """
    clauses: list[str] = []
    if not name.workspace:
        workspace = WorkspacePublisher(publisher.repository).workspace(name.member)
        if workspace is not None:
            clauses.append(
                f"{name.member} is a workspace there: depend on all of it with "
                f"--workspace @{publisher.did}/{name.member}, or on one member, "
                f"@{publisher.did}/{name.member}/<member>"
            )
    named = sorted(
        other.render()
        for record in publisher.repository.list_records(PACKAGE_COLLECTION)
        if (other := package_name_of_key(record.rkey)) != name
        and other.member == name.member
    )
    if named:
        clauses.append(
            f"it publishes {', '.join(f'@{publisher.did}/{other}' for other in named)}"
        )
    return "; ".join(clauses)


__all__: list[str] = []
