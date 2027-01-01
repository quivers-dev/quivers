"""Package discovery across git and atproto registries."""

from __future__ import annotations

from collections.abc import Iterator

import didactic.api as dx

from quivers.packages._runtime import compatible, runtime_version
from quivers.packages.atindex import AtprotoIndex, Grant, Publisher
from quivers.packages.atlineage import ProvenanceView, successions
from quivers.packages.atnames import (
    PackageName,
    parse_package_reference,
    parse_workspace_reference,
    split_package_uri,
)
from quivers.packages.atrepo import is_atproto_index
from quivers.packages.atworkspace import (
    PublishedWorkspaceRelease,
    WorkspacePublisher,
    official_listing,
    split_workspace_uri,
    workspace_uri,
)
from quivers.packages.git import GitCache
from quivers.packages.index import IndexEntry, PackageIndex, PackageIndexError
from quivers.packages.lineage import (
    Lineage,
    LineageError,
    did_of,
    lineage_of,
    lineage_releases,
    lineages,
    publication_of,
)
from quivers.packages.official import (
    other_publications,
    package_grant,
    workspace_head,
    workspace_releases,
)
from quivers.packages.versions import Version


class OfficialPackage(dx.Model):
    """A package an index makes official, and how.

    Parameters
    ----------
    name : PackageName
        The name it is official under.
    package : str
        Its AT-URI.
    grant : Grant
        The index's grant of its name, or of its workspace's.
    listing : PublishedWorkspaceRelease | None
        For a member of a workspace, the newest release that lists it.
    """

    name: PackageName
    package: str
    grant: Grant
    listing: PublishedWorkspaceRelease | None = None


def official_packages(
    index: AtprotoIndex, view: ProvenanceView
) -> tuple[OfficialPackage, ...]:
    """Every package an atproto index makes official.

    Parameters
    ----------
    index : AtprotoIndex
        The index.
    view : ProvenanceView
        The provenance records, read for the successions of granted
        workspaces.

    Returns
    -------
    tuple[OfficialPackage, ...]
        Each granted package, and each package a release of a granted
        workspace lists, by name.

    Raises
    ------
    PackageIndexError
        If a grant or a release record is malformed.
    """
    found: dict[str, OfficialPackage] = {}
    for grant in index.grants():
        if grant.kind() == "package":
            found[grant.name] = OfficialPackage(
                name=PackageName(member=grant.name), package=grant.subject, grant=grant
            )
            continue
        did, workspace = split_workspace_uri(
            workspace_head(grant.subject, view, (index.repository.did,))
        )
        publisher = WorkspacePublisher(Publisher.open(did).repository)
        for release in workspace_releases(publisher, workspace):
            for member in release.members:
                name = PackageName(member=member.name, workspace=workspace)
                found.setdefault(
                    name.render(),
                    OfficialPackage(
                        name=name, package=member.package, grant=grant, listing=release
                    ),
                )
    return tuple(found[name] for name in sorted(found))


def search(url: str, query: str, cache: GitCache) -> Iterator[tuple[str, Version, str]]:
    """Find official names containing a substring, and show their newest versions.

    In an atproto index each row is one lineage: an official package of a
    lineage that an established succession joins (trusting the index) is
    listed by the lineage's head, its newest available version, and the
    publications it moved from. A publication no established succession
    joins stays its own row.

    Parameters
    ----------
    url : str
        The registry: an atproto index or a git index.
    query : str
        The substring, compared with the qualified name without case.
    cache : GitCache
        The git cache, for a git index.

    Yields
    ------
    tuple[str, Version, str]
        The name, the newest available version, and where it is published.

    Raises
    ------
    PackageIndexError
        If a record of the index or of a publisher is malformed.
    """
    query = query.casefold()
    if is_atproto_index(url):
        index = AtprotoIndex.open("registry", url)
        view = ProvenanceView()
        trust = (index.repository.did,)
        rows: dict[str, tuple[Lineage, list[OfficialPackage]]] = {}
        for official in official_packages(index, view):
            if query not in official.name.render().casefold():
                continue
            found = lineage_of(
                official.package, lineages(successions(official.package, view, trust))
            )
            rows.setdefault(found.head, (found, []))[1].append(official)
        for head in sorted(rows, key=lambda uri: split_package_uri(uri)[1].render()):
            found, officials = rows[head]
            versions = _lineage_available(found, view, trust)
            if not versions:
                continue
            _did, name = split_package_uri(head)
            statuses = ", ".join(sorted({item.grant.status for item in officials}))
            where = f"{_written(head)} ({statuses})"
            earlier = [
                _written(publication)
                for publication in found.publications
                if publication != head
            ]
            if earlier:
                where += f", moved from {', '.join(earlier)}"
            yield name.render(), versions[-1], where
    else:
        index = PackageIndex.open("registry", url, cache)
        for name in index.packages():
            if query in name.render().casefold():
                versions = index.versions(name)
                if versions:
                    yield name.render(), versions[-1], url


def _written(publication: str) -> str:
    """A package's AT-URI as a reference.

    Parameters
    ----------
    publication : str
        The AT-URI.

    Returns
    -------
    str
        ``@<did>/<package>``.
    """
    did, name = split_package_uri(publication)
    return f"@{did}/{name.render()}"


def _lineage_available(
    found: Lineage, view: ProvenanceView, trust: tuple[str, ...]
) -> tuple[Version, ...]:
    """The available versions of a lineage, ascending.

    A lineage of one publication has its publisher's available versions;
    a longer one has the versions its successions carry and its head
    publishes, each available from the publication of its release.
    """
    if len(found.publications) == 1:
        did, name = split_package_uri(found.head)
        return Publisher.open(did).available(name)

    def lineage_key(uri: str) -> str:
        return lineage_of(uri, lineages(successions(uri, view, trust))).head

    try:
        checked = lineage_releases(
            found,
            {
                publication: view.releases(publication)
                for publication in found.publications
            },
            lineage_key,
        )
    except LineageError as error:
        raise PackageIndexError(str(error)) from error
    publishers: dict[str, Publisher] = {}
    available: list[Version] = []
    for item in checked.versions:
        owner = did_of(item.release.uri)
        if owner not in publishers:
            publishers[owner] = Publisher.open(owner)
        _did, name = split_package_uri(publication_of(item.release))
        if item.version in publishers[owner].available(name):
            available.append(item.version)
    return tuple(available)


class _Found(dx.Model):
    """A package a reference names, and what makes it official.

    Parameters
    ----------
    name : PackageName
        The package at its publisher or in the git index.
    publisher : str
        Its publisher's DID or handle; empty for a git index.
    grant : Grant | None
        The index's grant it was reached through.
    listings : tuple[PublishedWorkspaceRelease, ...]
        For a member of a granted workspace, the releases that list it,
        newest first.
    """

    name: PackageName
    publisher: str = ""
    grant: Grant | None = None
    listings: tuple[PublishedWorkspaceRelease, ...] = ()


def _find(url: str, reference: str) -> _Found:
    """The package a reference names.

    Parameters
    ----------
    url : str
        The registry a reference without a publisher is looked up in.
    reference : str
        The package reference.

    Returns
    -------
    _Found
        The package.

    Raises
    ------
    PackageIndexError
        If the text is no package reference, or an atproto index makes no
        such package official.
    """
    try:
        publisher, name = parse_package_reference(reference)
    except ValueError as error:
        raise PackageIndexError(str(error)) from error
    if publisher or not is_atproto_index(url):
        return _Found(name=name, publisher=publisher)
    index = AtprotoIndex.open("registry", url)
    if not name.workspace:
        grant = package_grant(index, name.member)
        did, granted = split_package_uri(grant.subject)
        return _Found(name=granted, publisher=did, grant=grant)
    grant = index.workspace_grant(name.workspace)
    did, workspace = split_workspace_uri(
        workspace_head(grant.subject, ProvenanceView(), (index.repository.did,))
    )
    releases = WorkspacePublisher(Publisher.open(did).repository)
    official_listing(releases, workspace, name.member)
    return _Found(
        name=name.with_(workspace=workspace),
        publisher=did,
        grant=grant,
        listings=releases.listings(workspace, name.member),
    )


def _absent(source: Publisher | PackageIndex, name: PackageName) -> str:
    """What a refusal adds when an account or index has no such package.

    Parameters
    ----------
    source : Publisher | PackageIndex
        Where the package was looked up.
    name : PackageName
        The package.

    Returns
    -------
    str
        A clause naming what the reference may mean, or an empty string.
    """
    other = (
        other_publications(source, name)
        if isinstance(source, Publisher)
        else ", ".join(
            item.render()
            for item in source.packages()
            if item != name and item.member == name.member
        )
    )
    if not other:
        return ""
    return f"; {other}" if isinstance(source, Publisher) else f"; it lists {other}"


def registry_entry(
    url: str,
    reference: str,
    cache: GitCache,
    version: Version | None = None,
    *,
    for_build: bool = False,
) -> IndexEntry:
    """Look up a release of a package, defaulting to the newest available one.

    The default version of a member reached through a granted workspace is the
    one pinned by the newest release that lists the member at an available
    version (and, for a build, one that supports the running Quivers).

    Parameters
    ----------
    url : str
        The registry a reference without a publisher is looked up in.
    reference : str
        The package reference.
    cache : GitCache
        The git cache, for a git index.
    version : Version | None
        The version, or ``None`` for the default.
    for_build : bool
        Whether the default must support the running Quivers.

    Returns
    -------
    IndexEntry
        The release.

    Raises
    ------
    PackageIndexError
        If the reference names no package, or the package has no such
        version or none that qualifies.
    """
    found = _find(url, reference)
    source = (
        Publisher.open(found.publisher)
        if found.publisher
        else PackageIndex.open("registry", url, cache)
    )
    if version is not None:
        return source.entry(found.name, version)
    available = (
        source.available(found.name)
        if isinstance(source, Publisher)
        else source.versions(found.name)
    )
    candidates = (
        [
            member.version
            for release in found.listings
            if (member := release.member(found.name.member)) is not None
            and member.version in available
        ]
        if found.listings
        else list(reversed(available))
    )
    if not candidates:
        raise PackageIndexError(
            f"{reference} has no available version" + _absent(source, found.name)
        )
    if not for_build:
        return source.entry(found.name, candidates[0])
    for candidate in candidates:
        entry = source.entry(found.name, candidate)
        if compatible(entry.quivers):
            return entry
    raise PackageIndexError(
        f"{reference} has no release for Quivers {runtime_version().render()}"
    )


class RegistryPackage(dx.Model):
    """The releases and selected entry of a package listing.

    Parameters
    ----------
    name : PackageName
        The package.
    publisher : str
        Its publisher's DID; empty in a git index.
    grant : Grant | None
        The grant it was reached through.
    listing : PublishedWorkspaceRelease | None
        The newest workspace release that makes it official, for a member of
        a granted workspace.
    available : tuple[Version, ...]
        The versions a new build may select, ascending.
    yanked : tuple[Version, ...]
        The withdrawn versions, ascending.
    entry : IndexEntry | None
        The release shown; ``None`` when every version is withdrawn.
    """

    name: PackageName
    publisher: str
    grant: Grant | None
    available: tuple[Version, ...]
    yanked: tuple[Version, ...]
    entry: IndexEntry | None
    listing: PublishedWorkspaceRelease | None = None


def registry_info(
    url: str, reference: str, cache: GitCache, version: Version | None = None
) -> RegistryPackage:
    """Read a package's listing, including its archived yanked releases.

    Parameters
    ----------
    url : str
        The registry a reference without a publisher is looked up in.
    reference : str
        The package reference.
    cache : GitCache
        The git cache, for a git index.
    version : Version | None
        The release to show; the newest available one when ``None``.

    Returns
    -------
    RegistryPackage
        The listing.

    Raises
    ------
    PackageIndexError
        If the reference names no package, or the package has no such
        version.
    """
    found = _find(url, reference)
    source = (
        Publisher.open(found.publisher)
        if found.publisher
        else PackageIndex.open("registry", url, cache)
    )
    versions = source.versions(found.name)
    if not versions:
        raise PackageIndexError(
            f"{reference} has no published versions" + _absent(source, found.name)
        )
    available = (
        source.available(found.name) if isinstance(source, Publisher) else versions
    )
    chosen = version if version is not None else (available[-1] if available else None)
    return RegistryPackage(
        name=found.name,
        publisher=source.did if isinstance(source, Publisher) else "",
        grant=found.grant,
        listing=found.listings[0] if found.listings else None,
        available=available,
        yanked=tuple(item for item in versions if item not in available),
        entry=source.entry(found.name, chosen) if chosen is not None else None,
    )


class RegistryWorkspace(dx.Model):
    """A published workspace and one of its releases.

    Parameters
    ----------
    name : str
        The workspace's name at its publisher.
    publisher : str
        Its publisher's DID.
    grant : Grant | None
        The index's grant it was reached through.
    versions : tuple[Version, ...]
        Its releases, ascending.
    release : PublishedWorkspaceRelease
        The release shown.
    """

    name: str
    publisher: str
    grant: Grant | None
    versions: tuple[Version, ...]
    release: PublishedWorkspaceRelease


def workspace_info(
    url: str, reference: str, version: Version | None = None
) -> RegistryWorkspace:
    """Read a workspace's releases and the members one of them lists.

    Parameters
    ----------
    url : str
        The atproto index a reference without a publisher is looked up in.
    reference : str
        The workspace reference.
    version : Version | None
        The release to show; the newest when ``None``.

    Returns
    -------
    RegistryWorkspace
        The workspace.

    Raises
    ------
    PackageIndexError
        If the text is no workspace reference, the index is a git repository
        or grants no workspace the name, or the workspace has no such
        release.
    """
    publisher, name, grant = _find_workspace(url, reference)
    versions = publisher.versions(name)
    if not versions:
        raise PackageIndexError(f"{reference} has no published release")
    if version is not None and version not in versions:
        raise PackageIndexError(
            f"{reference} has no release {version.render()} (it has "
            f"{', '.join(item.render() for item in versions)})"
        )
    return RegistryWorkspace(
        name=name,
        publisher=publisher.did,
        grant=grant,
        versions=versions,
        release=publisher.release(name, version or versions[-1]),
    )


def _find_workspace(
    url: str, reference: str
) -> tuple[WorkspacePublisher, str, Grant | None]:
    """The workspace a reference names.

    Parameters
    ----------
    url : str
        The atproto index a reference without a publisher is looked up in.
    reference : str
        The workspace reference.

    Returns
    -------
    tuple[WorkspacePublisher, str, Grant | None]
        Its publisher, its name there, and the grant it was reached through.

    Raises
    ------
    PackageIndexError
        If the text is no workspace reference, or the index is a git
        repository or grants no workspace the name.
    """
    try:
        publisher, name = parse_workspace_reference(reference)
    except ValueError as error:
        raise PackageIndexError(str(error)) from error
    if publisher:
        return WorkspacePublisher(Publisher.open(publisher).repository), name, None
    if not is_atproto_index(url):
        raise PackageIndexError(
            f"the git index {url} lists packages and no workspace releases: name the "
            f"workspace's publisher, @<handle-or-did>/{name}"
        )
    index = AtprotoIndex.open("registry", url)
    grant = index.workspace_grant(name)
    did, name = split_workspace_uri(
        workspace_head(grant.subject, ProvenanceView(), (index.repository.did,))
    )
    return WorkspacePublisher(Publisher.open(did).repository), name, grant


def newest_workspace_release(url: str, reference: str) -> tuple[str, Version]:
    """The workspace a reference names and its newest release.

    Parameters
    ----------
    url : str
        The atproto index a reference without a publisher is looked up in.
    reference : str
        The workspace reference.

    Returns
    -------
    tuple[str, Version]
        The workspace's AT-URI and the version of its newest release.

    Raises
    ------
    PackageIndexError
        If the text is no workspace reference, the index is a git repository
        or grants no workspace the name, or the workspace has no release.
    """
    publisher, name, _grant = _find_workspace(url, reference)
    versions = publisher.versions(name)
    if not versions:
        raise PackageIndexError(f"{reference} has no published release")
    return workspace_uri(publisher.did, name), versions[-1]


__all__: list[str] = []
