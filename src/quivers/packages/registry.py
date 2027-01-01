"""Package discovery across git and atproto registries."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from quivers.packages._runtime import compatible, runtime_version
from quivers.packages.atindex import AtprotoIndex, Grant, Publisher
from quivers.packages.atlineage import ProvenanceView, successions
from quivers.packages.atnames import (
    PackageName,
    is_did,
    parse_package_name,
    parse_package_reference,
    split_package_uri,
)
from quivers.packages.atrepo import actor_of, is_atproto_index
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
from quivers.packages.versions import Version


def search(url: str, query: str, cache: GitCache) -> Iterator[tuple[str, Version, str]]:
    """Find granted names containing a substring, and show their newest versions.

    In an atproto index each row is one lineage: a grant to any publication
    of a lineage that an established succession joins (trusting the index)
    lists the lineage's head, its newest available version, and the
    publications it moved from. A publication no established succession
    joins stays its own row.

    Parameters
    ----------
    url : str
        The registry: an atproto index or a git index.
    query : str
        The substring, compared without case.
    cache : GitCache
        The git cache, for a git index.

    Yields
    ------
    tuple[str, Version, str]
        The name, the newest available version, and where it is published.
    """
    query = query.casefold()
    if is_atproto_index(url):
        index = AtprotoIndex.open("registry", url)
        view = ProvenanceView()
        actor = actor_of(url)
        trust = (actor if is_did(actor) else view.repository(actor).did,)
        rows: dict[str, tuple[Lineage, list[Grant]]] = {}
        for grant in index.grants():
            if grant.kind() != "package" or query not in grant.name.casefold():
                continue
            found = lineage_of(
                grant.subject, lineages(successions(grant.subject, view, trust))
            )
            rows.setdefault(found.head, (found, []))[1].append(grant)
        for head in sorted(rows, key=lambda uri: split_package_uri(uri)[1].render()):
            found, grants = rows[head]
            versions = _lineage_available(found, view, trust)
            if not versions:
                continue
            _did, name = split_package_uri(head)
            statuses = ", ".join(sorted({grant.status for grant in grants}))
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


def _listing(
    url: str, reference: str, cache: GitCache
) -> tuple[Publisher | PackageIndex, PackageName, Grant | None]:
    if reference.startswith("@"):
        try:
            actor, name = parse_package_reference(reference)
        except ValueError as error:
            raise PackageIndexError(str(error)) from error
        return Publisher.open(actor), name, None
    if is_atproto_index(url):
        grant = AtprotoIndex.open("registry", url).grant(reference)
        actor, name = split_package_uri(grant.subject)
        return Publisher.open(actor), name, grant
    try:
        name = parse_package_name(reference)
    except ValueError as error:
        raise PackageIndexError(str(error)) from error
    return PackageIndex.open("registry", url, cache), name, None


def registry_entry(
    url: str,
    reference: str,
    cache: GitCache,
    version: Version | None = None,
    *,
    for_build: bool = False,
) -> IndexEntry:
    """Look up a named or publisher-qualified release, defaulting to the latest available."""
    source, name, _grant = _listing(url, reference, cache)
    if version is None:
        versions = (
            source.available(name)
            if isinstance(source, Publisher)
            else source.versions(name)
        )
        if not versions:
            raise PackageIndexError(f"{reference} has no available version")
        if for_build:
            for candidate in reversed(versions):
                entry = source.entry(name, candidate)
                if compatible(entry.quivers):
                    return entry
            raise PackageIndexError(
                f"{reference} has no release for Quivers {runtime_version().render()}"
            )
        version = versions[-1]
    return source.entry(name, version)


@dataclass(frozen=True)
class RegistryPackage:
    """The releases and selected entry of a package listing."""

    name: PackageName
    publisher: str
    grant: Grant | None
    available: tuple[Version, ...]
    yanked: tuple[Version, ...]
    entry: IndexEntry | None


def registry_info(
    url: str, reference: str, cache: GitCache, version: Version | None = None
) -> RegistryPackage:
    """Read a package's listing, including its archived yanked releases."""
    source, name, grant = _listing(url, reference, cache)
    versions = source.versions(name)
    if not versions:
        raise PackageIndexError(f"{reference} has no published versions")
    available = source.available(name) if isinstance(source, Publisher) else versions
    yanked = tuple(found for found in versions if found not in available)
    chosen = version if version is not None else (available[-1] if available else None)
    return RegistryPackage(
        name=name,
        publisher=source.did if isinstance(source, Publisher) else "",
        grant=grant,
        available=available,
        yanked=yanked,
        entry=source.entry(name, chosen) if chosen is not None else None,
    )


__all__: list[str] = []
