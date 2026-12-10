"""Package discovery across git and atproto registries."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from quivers.packages._runtime import compatible, runtime_version
from quivers.packages.atindex import AtprotoIndex, Grant, Publisher
from quivers.packages.atnames import parse_package_reference, split_package_uri
from quivers.packages.atrepo import is_atproto_index
from quivers.packages.git import GitCache
from quivers.packages.index import IndexEntry, PackageIndex, PackageIndexError
from quivers.packages.versions import Version


def search(url: str, query: str, cache: GitCache) -> Iterator[tuple[str, Version, str]]:
    """Find granted names containing a substring, and show their newest versions."""
    query = query.casefold()
    if is_atproto_index(url):
        index = AtprotoIndex.open("registry", url)
        publishers: dict[str, Publisher] = {}
        for grant in index.grants():
            if query not in grant.name.casefold():
                continue
            did, _name = split_package_uri(grant.package)
            if did not in publishers:
                publishers[did] = Publisher.open(did)
            versions = publishers[did].available(grant.name)
            if versions:
                yield grant.name, versions[-1], f"@{did}/{grant.name} ({grant.status})"
    else:
        index = PackageIndex.open("registry", url, cache)
        for name in index.packages():
            if query in name.casefold():
                versions = index.versions(name)
                if versions:
                    yield name, versions[-1], url


def _listing(
    url: str, reference: str, cache: GitCache
) -> tuple[Publisher | PackageIndex, str, Grant | None]:
    if reference.startswith("@"):
        try:
            actor, name = parse_package_reference(reference)
        except ValueError as error:
            raise PackageIndexError(str(error)) from error
        return Publisher.open(actor), name, None
    if is_atproto_index(url):
        grant = AtprotoIndex.open("registry", url).grant(reference)
        actor, name = split_package_uri(grant.package)
        return Publisher.open(actor), name, grant
    return PackageIndex.open("registry", url, cache), reference, None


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

    name: str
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
