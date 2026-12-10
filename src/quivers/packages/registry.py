"""Package discovery across git and atproto registries."""

from __future__ import annotations

from collections.abc import Iterator

from quivers.packages.atindex import AtprotoIndex, Publisher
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


def registry_entry(
    url: str, reference: str, cache: GitCache, version: Version | None = None
) -> IndexEntry:
    """Look up a named or publisher-qualified release, defaulting to the latest available."""
    if reference.startswith("@"):
        try:
            actor, name = parse_package_reference(reference)
        except ValueError as error:
            raise PackageIndexError(str(error)) from error
        source = Publisher.open(actor)
    elif is_atproto_index(url):
        grant = AtprotoIndex.open("registry", url).grant(reference)
        actor, name = split_package_uri(grant.package)
        source = Publisher.open(actor)
    else:
        name = reference
        source = PackageIndex.open("registry", url, cache)
    if version is None:
        versions = (
            source.available(name)
            if isinstance(source, Publisher)
            else source.versions(name)
        )
        if not versions:
            raise PackageIndexError(f"{reference} has no available version")
        version = versions[-1]
    return source.entry(name, version)
