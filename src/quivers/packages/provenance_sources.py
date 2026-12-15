"""Source-level evidence for provenance claims: builds, blobs, and history.

Record-level checking reads the recorded symbols and pins. Source-level
checking builds every release a claim names at its recorded commit, so the
claim's symbols, labels, and export digests are compared with the computed
interfaces (`release_interfaces`), reads the blob each file source names at
its commit (`file_blobs`), compares within-version pairs pin by pin
(`succession_content`), and reports whether the history of a package
continues where a later release lives in another repository
(`lineage_continuity`, built on
`quivers.packages.continuity.history_continues`). Continuity is evidence
for readers and never a condition of consistency.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from quivers.packages.atindex import PublishedVersion
from quivers.packages.atlineage import ProvenanceView, SuccessionClaim
from quivers.packages.atnames import COLLECTION, package_uri
from quivers.packages.claims import Problem
from quivers.packages.continuity import Continuity, history_continues
from quivers.packages.git import GitCache, GitError, run_git, same_repository
from quivers.packages.interface import InterfaceSymbol
from quivers.packages.lineage import (
    LineageReleases,
    collection_of,
    content_differences,
    did_of,
    rkey_of,
)
from quivers.packages.manifest import package_directory
from quivers.packages.provenance import Derivation, FileSource
from quivers.packages.release import package_version_interface


class ProvenanceSourceError(ValueError):
    """A release a claim names cannot be read or does not build as recorded."""


def published_release(view: ProvenanceView, uri: str) -> PublishedVersion:
    """The live version record at a URI.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    uri : str
        A version record's AT-URI.

    Returns
    -------
    PublishedVersion
        The record as its publisher lists it.

    Raises
    ------
    ProvenanceSourceError
        If the URI names no version record, or the record does not exist.
    """
    if collection_of(uri) != COLLECTION:
        raise ProvenanceSourceError(f"{uri} is not a {COLLECTION} record")
    name = rkey_of(uri).partition(":")[0]
    for release in view.releases(package_uri(did_of(uri), name)):
        if release.uri == uri:
            return release
    raise ProvenanceSourceError(f"{uri} is not a live version record")


def release_interface(
    release: PublishedVersion, cache: GitCache
) -> tuple[InterfaceSymbol, ...]:
    """Build a release at its recorded commit and compute its exports.

    Parameters
    ----------
    release : PublishedVersion
        The version record.
    cache : GitCache
        Where the commit is fetched and extracted.

    Returns
    -------
    tuple[InterfaceSymbol, ...]
        Its interface's symbols.

    Raises
    ------
    ProvenanceSourceError
        If the source at the record's commit builds another package or
        version.
    GitError
        If the commit cannot be fetched.
    """
    entry = release.entry
    directory = package_directory(cache.checkout(entry.url, entry.commit), entry.subdir)
    interface = package_version_interface(directory, cache).interface
    if (interface.package, interface.version) != (entry.name, entry.version):
        raise ProvenanceSourceError(
            f"{release.uri} records {entry.name} {entry.version.render()}, but "
            f"{entry.url} at {entry.commit} builds {interface.package} "
            f"{interface.version.render()}"
        )
    return interface.symbols


def release_interfaces(
    view: ProvenanceView, uris: Iterable[str], cache: GitCache
) -> dict[str, tuple[InterfaceSymbol, ...]]:
    """Build several releases and compute their exports.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    uris : Iterable[str]
        Version record AT-URIs.
    cache : GitCache
        Where the commits are fetched and extracted.

    Returns
    -------
    dict[str, tuple[InterfaceSymbol, ...]]
        Each release's symbols by URI.

    Raises
    ------
    ProvenanceSourceError
        If a release cannot be read or builds another package or version.
    GitError
        If a commit cannot be fetched.
    """
    found: dict[str, tuple[InterfaceSymbol, ...]] = {}
    for uri in dict.fromkeys(uris):
        found[uri] = release_interface(published_release(view, uri), cache)
    return found


def _blob(source: FileSource, cache: GitCache) -> str | None:
    if not cache.has_commit(source.git, source.commit):
        try:
            cache.fetch(source.git)
        except GitError:
            return None
        if not cache.has_commit(source.git, source.commit):
            return None
    mirror = cache.mirror_path(source.git)
    try:
        listed = run_git(
            ["ls-tree", source.commit, "--", source.path], cwd=mirror
        ).decode()
    except GitError:
        return None
    for line in listed.splitlines():
        meta, _, path = line.partition("\t")
        kind, _, rest = meta.partition(" ")[2].partition(" ")
        if path == source.path and kind == "blob":
            return rest
    return None


def file_blobs(claim: Derivation, cache: GitCache) -> dict[str, str]:
    """The blob each file source of a claim has at its commit.

    Parameters
    ----------
    claim : Derivation
        The claim.
    cache : GitCache
        Where the repositories are fetched.

    Returns
    -------
    dict[str, str]
        The blob id by `FileSource.key`; a file absent at its commit, or a
        commit that cannot be fetched, is missing (the claim's live-reference
        check then fails).
    """
    found: dict[str, str] = {}
    for source in claim.file_sources:
        blob = _blob(source, cache)
        if blob is not None:
            found[source.key] = blob
    return found


def succession_content(
    view: ProvenanceView, claim: SuccessionClaim, lineage_key: Callable[[str], str]
) -> tuple[Problem, ...]:
    """Compare each within-version pair of a succession pin by pin.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    claim : SuccessionClaim
        The claim.
    lineage_key : Callable[[str], str]
        The lineage of a package URI, for comparing dependencies.

    Returns
    -------
    tuple[Problem, ...]
        One ``succession-not-identical`` problem per pair whose module pins,
        data pins, Quivers constraint, or dependencies differ, listing each
        difference; a release that is not live is
        ``succession-stale-ref``.
    """
    problems: list[Problem] = []
    for item in claim.carried:
        if item.republished is None:
            continue
        try:
            before = published_release(view, item.release.uri)
            after = published_release(view, item.republished.uri)
        except ProvenanceSourceError as error:
            problems.append(Problem(code="succession-stale-ref", message=str(error)))
            continue
        differences = content_differences(before.entry, after.entry, lineage_key)
        if differences:
            problems.append(
                Problem(
                    code="succession-not-identical",
                    message=f"{after.uri} is not content-identical to {before.uri}: "
                    + "; ".join(differences),
                )
            )
    return tuple(problems)


def release_continuity(
    earlier: PublishedVersion, later: PublishedVersion, cache: GitCache
) -> Continuity | None:
    """Whether the history of an earlier release continues into a later one.

    Parameters
    ----------
    earlier : PublishedVersion
        The earlier release.
    later : PublishedVersion
        The later release.
    cache : GitCache
        Where the later release's repository is fetched.

    Returns
    -------
    Continuity | None
        The evidence, or ``None`` when both releases name one repository
        (their history is that repository's).
    """
    if same_repository(earlier.entry.url, later.entry.url):
        return None
    return history_continues(
        earlier.entry.url,
        earlier.entry.commit,
        later.entry.url,
        later.entry.commit,
        cache,
    )


def lineage_continuity(
    found: LineageReleases, cache: GitCache
) -> tuple[tuple[PublishedVersion, PublishedVersion, Continuity], ...]:
    """Continuity evidence between consecutive versions of a lineage.

    Parameters
    ----------
    found : LineageReleases
        The lineage's versions, ascending.
    cache : GitCache
        Where the repositories are fetched.

    Returns
    -------
    tuple[tuple[PublishedVersion, PublishedVersion, Continuity], ...]
        For each consecutive pair of versions whose releases name different
        repositories, the two releases and the evidence.
    """
    edges: list[tuple[PublishedVersion, PublishedVersion, Continuity]] = []
    versions = found.versions
    for before, after in zip(versions, versions[1:], strict=False):
        evidence = release_continuity(before.release, after.release, cache)
        if evidence is not None:
            edges.append((before.release, after.release, evidence))
    return tuple(edges)


def edge_continuity(
    view: ProvenanceView, pairs: Iterable[tuple[str, str]], cache: GitCache
) -> tuple[tuple[str, str, Continuity], ...]:
    """Continuity evidence on release edges whose releases name different repositories.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    pairs : Iterable[tuple[str, str]]
        ``(earlier, later)`` version record URIs, such as the lineage edges of
        a workspace claim's member relation.
    cache : GitCache
        Where the repositories are fetched.

    Returns
    -------
    tuple[tuple[str, str, Continuity], ...]
        The edges across repositories, each with its evidence.

    Raises
    ------
    ProvenanceSourceError
        If a release is not live.
    """
    found: list[tuple[str, str, Continuity]] = []
    for earlier, later in dict.fromkeys(pairs):
        evidence = release_continuity(
            published_release(view, earlier), published_release(view, later), cache
        )
        if evidence is not None:
            found.append((earlier, later, evidence))
    return tuple(found)


def interfaces_of(
    view: ProvenanceView, claim: Derivation, cache: GitCache
) -> Mapping[str, tuple[InterfaceSymbol, ...]]:
    """Build every release a derivation claim names.

    Parameters
    ----------
    view : ProvenanceView
        The records.
    claim : Derivation
        The claim.
    cache : GitCache
        Where the commits are fetched and extracted.

    Returns
    -------
    Mapping[str, tuple[InterfaceSymbol, ...]]
        Each source and target release's symbols by URI.

    Raises
    ------
    ProvenanceSourceError
        If a release cannot be read or builds another package or version.
    GitError
        If a commit cannot be fetched.
    """
    return release_interfaces(
        view, (item.ref.uri for item in (*claim.sources, *claim.targets)), cache
    )


__all__ = [
    "ProvenanceSourceError",
    "edge_continuity",
    "file_blobs",
    "interfaces_of",
    "lineage_continuity",
    "published_release",
    "release_continuity",
    "release_interface",
    "release_interfaces",
    "succession_content",
]
