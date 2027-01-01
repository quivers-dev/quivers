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
import re
from typing import Literal

from quivers.packages.atindex import PublishedVersion
from quivers.packages.atlineage import ProvenanceView, SuccessionClaim
from quivers.packages.atnames import COLLECTION, package_uri, split_version_key
from quivers.packages.atrepo import JsonObject, JsonValue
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
from quivers.packages.provenance import Derivation, FileSource
from quivers.packages.release import package_version_interface, released_directory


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
    try:
        name, _version = split_version_key(rkey_of(uri))
    except ValueError as error:
        raise ProvenanceSourceError(f"{uri}: {error}") from error
    for release in view.releases(package_uri(did_of(uri), name)):
        if release.uri == uri:
            return release
    raise ProvenanceSourceError(f"{uri} is not a live version record")


def release_interface(
    release: PublishedVersion, cache: GitCache
) -> tuple[InterfaceSymbol, ...]:
    """Build a release at its recorded commit and compute its exports.

    Its dependencies are the packages its record names.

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
    directory = released_directory(entry, cache)
    interface = package_version_interface(directory, cache, entry=entry).interface
    if (interface.package, interface.version) != (entry.name, entry.version):
        raise ProvenanceSourceError(
            f"{release.uri} records {entry.identity().render()} "
            f"{entry.version.render()}, but "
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


type FileStatus = Literal["found", "absent", "unreachable"]
"""Whether a file source was read: found, absent at its commit, or unreachable."""


def file_blob(
    git: str, commit: str, path: str, cache: GitCache
) -> tuple[FileStatus, str]:
    """The git blob id a file has at a commit.

    Parameters
    ----------
    git : str
        The repository URL.
    commit : str
        A full commit id.
    path : str
        The file's path in the repository.
    cache : GitCache
        Where the repository is fetched.

    Returns
    -------
    tuple[FileStatus, str]
        ``("found", blob)``; ``("absent", "")`` when the commit has no file
        at the path; ``("unreachable", why)`` when the repository cannot be
        fetched or has no such commit.
    """
    if not cache.has_commit(git, commit):
        try:
            cache.fetch(git)
        except GitError as error:
            return "unreachable", f"{git} cannot be fetched ({error})"
        if not cache.has_commit(git, commit):
            return "unreachable", f"{git} has no commit {commit}"
    listed = run_git(["ls-tree", commit, "--", path], cwd=cache.mirror_path(git))
    for line in listed.decode().splitlines():
        meta, _, found = line.partition("\t")
        kind, _, blob = meta.partition(" ")[2].partition(" ")
        if found == path and kind == "blob":
            return "found", blob
    return "absent", ""


def unreachable_files(claim: Derivation, cache: GitCache) -> tuple[str, ...]:
    """The file sources of a claim whose repository or commit cannot be read.

    Parameters
    ----------
    claim : Derivation
        The claim.
    cache : GitCache
        Where the repositories are fetched.

    Returns
    -------
    tuple[str, ...]
        One line per unreachable file source, naming it and why.
    """
    found: list[str] = []
    for source in claim.file_sources:
        status, detail = file_blob(source.git, source.commit, source.path, cache)
        if status == "unreachable":
            found.append(f"{source.key}: {detail}")
    return tuple(found)


_FILE_REFERENCE = re.compile(r"^(?P<git>.+)@(?P<revision>[^@:/]+):(?P<path>[^:]+)$")


def resolve_file_source(text: str, cache: GitCache) -> FileSource:
    """Read a file source written ``GIT@COMMIT:PATH``.

    Parameters
    ----------
    text : str
        The repository URL, a commit (or any revision naming one), and the
        file's path in the repository.
    cache : GitCache
        Where the repository is fetched.

    Returns
    -------
    FileSource
        The file with its full commit id and blob id.

    Raises
    ------
    DraftError
        ``provenance-file-unresolved`` when the text is not of that form,
        or the repository, the commit, or the file does not resolve.
    """
    matched = _FILE_REFERENCE.fullmatch(text)
    if matched is None:
        raise DraftError(
            "provenance-file-unresolved",
            f"{text!r} is not a file source: write GIT@COMMIT:PATH",
        )
    git, revision, path = matched["git"], matched["revision"], matched["path"]
    try:
        cache.fetch(git)
        commit = cache.resolve(git, revision)
    except GitError as error:
        raise DraftError(
            "provenance-file-unresolved",
            f"{git} at {revision} does not resolve: {error}",
        ) from error
    status, blob = file_blob(git, commit, path, cache)
    if status != "found":
        raise DraftError(
            "provenance-file-unresolved",
            blob or f"{git} at {commit} has no file {path}",
        )
    return FileSource(git=git, commit=commit, path=path, blob=blob)


def _blob(source: FileSource, cache: GitCache) -> str | None:
    status, blob = file_blob(source.git, source.commit, source.path, cache)
    return blob if status == "found" else None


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


type DraftCode = Literal[
    "provenance-malformed",
    "provenance-draft-unaccounted",
    "provenance-draft-unknown-path",
    "provenance-draft-ambiguous-path",
    "provenance-file-unresolved",
]
"""The code of a derivation draft that cannot be completed into a record."""

UNACCOUNTED_KEY = "unaccounted"
"""The draft section listing symbols no pair or drop accounts for yet."""

_SYMBOL_FIELDS = ("kind", "identity", "body")


class DraftError(ValueError):
    """A derivation draft that cannot be completed into a record.

    Parameters
    ----------
    code : DraftCode
        What is wrong.
    message : str
        Where, naming the release and the path.
    """

    def __init__(self, code: DraftCode, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code: DraftCode = code
        self.message = message


def unaccounted_section(
    sources: Iterable[tuple[str, tuple[InterfaceSymbol, ...]]],
    targets: Iterable[tuple[str, tuple[InterfaceSymbol, ...]]],
    pairs: Iterable[tuple[int, str, int, str]],
    derived: Iterable[tuple[int, str]] = (),
) -> JsonObject:
    """The draft section of the symbols the inferred pairs leave unaccounted.

    Parameters
    ----------
    sources : Iterable[tuple[str, tuple[InterfaceSymbol, ...]]]
        Each source release's display name and exports, in claim order.
    targets : Iterable[tuple[str, tuple[InterfaceSymbol, ...]]]
        Each target release's display name and exports, in claim order.
    pairs : Iterable[tuple[int, str, int, str]]
        The pairs as ``(source release, source path, target release,
        target path)``.
    derived : Iterable[tuple[int, str]]
        Target symbols the draft derives from file sources, as ``(target
        release, path)``.

    Returns
    -------
    JsonObject
        ``{"sources": [...], "targets": [...]}``, one entry per release with
        its index, name, and the sorted paths no pair uses; a source path is
        accounted for once a pair relates it or a drop names it.
    """
    used = list(pairs)
    from_files = list(derived)
    section: JsonObject = {}
    for side, releases, index_of in (
        ("sources", sources, 0),
        ("targets", targets, 2),
    ):
        entries: list[JsonValue] = []
        for index, (name, symbols) in enumerate(releases):
            taken = {pair[index_of + 1] for pair in used if pair[index_of] == index}
            if side == "targets":
                taken |= {path for release, path in from_files if release == index}
            paths: list[JsonValue] = [
                path for path in sorted({item.path for item in symbols} - taken)
            ]
            entries.append({"release": index, "name": name, "paths": paths})
        section[side] = entries
    return section


def _table(value: JsonValue, where: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise DraftError("provenance-malformed", f"{where} must be a JSON object")
    return value


def _list(table: Mapping[str, JsonValue], key: str, where: str) -> list[JsonValue]:
    found = table.get(key, [])
    if not isinstance(found, (list, tuple)):
        raise DraftError("provenance-malformed", f"{where}: {key} must be a list")
    return list(found)


def _complete_symbol(
    value: JsonValue,
    releases: Mapping[int, tuple[str, tuple[InterfaceSymbol, ...]]],
    where: str,
) -> JsonObject:
    table = _table(value, where)
    release = table.get("release")
    path = table.get("path")
    if not isinstance(release, int) or not isinstance(path, str):
        raise DraftError(
            "provenance-malformed", f"{where} needs an integer release and a path"
        )
    if release not in releases:
        raise DraftError(
            "provenance-draft-unknown-path",
            f"{where} names release {release}, which the draft does not list",
        )
    if all(isinstance(table.get(field), str) for field in _SYMBOL_FIELDS):
        return dict(table)
    name, symbols = releases[release]
    kind = table.get("kind")
    candidates = [
        item
        for item in symbols
        if item.path == path and (not isinstance(kind, str) or item.kind == kind)
    ]
    if not candidates:
        raise DraftError(
            "provenance-draft-unknown-path",
            f"{where}: {name} exports no {path}"
            + (f" of kind {kind}" if isinstance(kind, str) else ""),
        )
    if len(candidates) > 1:
        kinds = ", ".join(sorted(item.kind for item in candidates))
        raise DraftError(
            "provenance-draft-ambiguous-path",
            f"{where}: {name} exports {path} as {kinds}; add the kind to choose one",
        )
    symbol = candidates[0]
    return {
        "release": release,
        "path": path,
        "kind": symbol.kind,
        "identity": symbol.identity,
        "body": symbol.body,
    }


def complete_draft(
    draft: JsonValue, interfaces: Mapping[str, tuple[InterfaceSymbol, ...]]
) -> JsonObject:
    """Complete a derivation draft into the record it stands for.

    A symbol in a pair, a drop, a drop's ``supersededBy``, or a ``fromFiles``
    entry may be written as its release index and path alone, with its kind
    to choose between exports sharing a path; its kind, identity, and body
    are read from the built release. A symbol written in full (kind,
    identity, and body) is kept as written, so the checks report a recorded
    field that differs from the release. The draft's ``unaccounted`` section must be empty and is
    removed.

    Parameters
    ----------
    draft : JsonValue
        The draft, in the shape of a ``dev.quivers.package.derivation``
        record.
    interfaces : Mapping[str, tuple[InterfaceSymbol, ...]]
        Each source and target release's exports by record URI.

    Returns
    -------
    JsonObject
        The record value.

    Raises
    ------
    DraftError
        ``provenance-draft-unaccounted`` while the ``unaccounted`` section
        lists a path; ``provenance-draft-unknown-path`` for a path the
        release does not export; ``provenance-draft-ambiguous-path`` for a
        path several exports share; ``provenance-malformed`` for a draft
        not in the record's shape.
    """
    table = dict(_table(draft, "the draft"))
    section = table.pop(UNACCOUNTED_KEY, None)
    if section is not None:
        listed: list[str] = []
        for side in ("sources", "targets"):
            for entry in _list(_table(section, UNACCOUNTED_KEY), side, UNACCOUNTED_KEY):
                item = _table(entry, f"{UNACCOUNTED_KEY}.{side}")
                for path in _list(item, "paths", f"{UNACCOUNTED_KEY}.{side}"):
                    listed.append(f"{item.get('name', side)}: {path}")
        if listed:
            raise DraftError(
                "provenance-draft-unaccounted",
                "pair or drop each symbol the draft lists as unaccounted, then "
                "remove it from the list: " + "; ".join(listed),
            )

    def releases(side: str) -> dict[int, tuple[str, tuple[InterfaceSymbol, ...]]]:
        found: dict[int, tuple[str, tuple[InterfaceSymbol, ...]]] = {}
        for index, entry in enumerate(_list(table, side, "the draft")):
            item = _table(entry, f"{side}[{index}]")
            ref = _table(item.get("ref"), f"{side}[{index}].ref")
            uri = ref.get("uri")
            if not isinstance(uri, str) or uri not in interfaces:
                raise DraftError(
                    "provenance-malformed", f"{side}[{index}] names no built release"
                )
            found[index] = (
                f"{item.get('name', '')} {item.get('version', '')}".strip(),
                interfaces[uri],
            )
        return found

    sources, targets = releases("sources"), releases("targets")
    pairs: list[JsonValue] = []
    for index, entry in enumerate(_list(table, "pairs", "the draft")):
        pair = dict(_table(entry, f"pairs[{index}]"))
        pair["source"] = _complete_symbol(
            pair.get("source"), sources, f"pairs[{index}].source"
        )
        pair["target"] = _complete_symbol(
            pair.get("target"), targets, f"pairs[{index}].target"
        )
        pairs.append(pair)
    table["pairs"] = pairs
    if "dropped" in table:
        drops: list[JsonValue] = []
        for index, entry in enumerate(_list(table, "dropped", "the draft")):
            drop = dict(_table(entry, f"dropped[{index}]"))
            drop["symbol"] = _complete_symbol(
                drop.get("symbol"), sources, f"dropped[{index}].symbol"
            )
            if "supersededBy" in drop:
                drop["supersededBy"] = [
                    _complete_symbol(item, targets, f"dropped[{index}].supersededBy")
                    for item in _list(drop, "supersededBy", f"dropped[{index}]")
                ]
            drops.append(drop)
        table["dropped"] = drops
    if "fromFiles" in table:
        derived: list[JsonValue] = []
        for index, entry in enumerate(_list(table, "fromFiles", "the draft")):
            item = dict(_table(entry, f"fromFiles[{index}]"))
            item["target"] = _complete_symbol(
                item.get("target"), targets, f"fromFiles[{index}].target"
            )
            derived.append(item)
        table["fromFiles"] = derived
    return table


def draft_releases(draft: JsonValue) -> tuple[str, ...]:
    """The release record URIs a derivation draft lists as sources and targets.

    Parameters
    ----------
    draft : JsonValue
        The draft.

    Returns
    -------
    tuple[str, ...]
        The URIs, sources first.

    Raises
    ------
    DraftError
        ``provenance-malformed`` when a release has no URI.
    """
    table = _table(draft, "the draft")
    uris: list[str] = []
    for side in ("sources", "targets"):
        for index, entry in enumerate(_list(table, side, "the draft")):
            ref = _table(
                _table(entry, f"{side}[{index}]").get("ref"), f"{side}[{index}]"
            )
            uri = ref.get("uri")
            if not isinstance(uri, str):
                raise DraftError("provenance-malformed", f"{side}[{index}] has no URI")
            uris.append(uri)
    return tuple(uris)


__all__ = [
    "UNACCOUNTED_KEY",
    "DraftError",
    "complete_draft",
    "draft_releases",
    "unaccounted_section",
    "ProvenanceSourceError",
    "edge_continuity",
    "FileStatus",
    "file_blob",
    "file_blobs",
    "resolve_file_source",
    "unreachable_files",
    "interfaces_of",
    "lineage_continuity",
    "published_release",
    "release_continuity",
    "release_interface",
    "release_interfaces",
    "succession_content",
]
