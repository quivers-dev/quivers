"""Editable catalog metadata for published atproto packages.

A package's metadata record (`METADATA_COLLECTION`, keyed by the package's
name) holds what the package index shows beside a release: a description,
tags, the repository new versions come from, and the order of the release's
literate examples. A release's own manifest decides the description and the
examples when it sets them (``package.description``, ``package.examples``);
the record supplies them otherwise. `write_package_metadata` therefore
reads the release the index shows by default, its newest available version,
and refuses to record a field that release's manifest decides, or an example
the release has no file for.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import PurePosixPath
from urllib.parse import urlsplit

import didactic.api as dx

from quivers.packages.atindex import Publisher
from quivers.packages.atnames import (
    METADATA_COLLECTION,
    is_did,
    PackageName,
    package_uri,
    parse_package_name,
)
from quivers.packages.atrepo import JsonObject, JsonValue, RecordRepository
from quivers.packages.git import GitCache
from quivers.packages.index import IndexEntry, PackageIndexError
from quivers.packages.manifest import (
    DESCRIPTION_BYTES,
    EXAMPLES_DIRECTORY,
    MANIFEST_NAME,
    ManifestError,
    example_names,
    parse_manifest,
    single_line,
)
from quivers.packages.versions import Version

_AT_RECORD = re.compile(
    r"at://([^/]+)/[A-Za-z][A-Za-z0-9-]*(?:\.[A-Za-z][A-Za-z0-9-]*){2,}"
    r"/([A-Za-z0-9._~:-]{1,512})"
)
_HOST = re.compile(r"(?:[a-z0-9-]+\.)+[a-z]{2,63}", re.IGNORECASE)
_LITERATE = ".qvr.md"


class ReleaseCatalog(dx.Model):
    """What a published release's own files decide about its catalog entry.

    Attributes
    ----------
    name : PackageName
        The package.
    version : Version
        The release.
    description : str
        The description its manifest sets, or the empty string for none.
    examples : tuple[str, ...] | None
        The examples its manifest lists, in order, or ``None`` when it lists
        none.
    files : tuple[str, ...]
        The names of the examples it has a file for, sorted: each
        ``<source>/<name>/examples/<example>.qvr.md`` whose name is an
        identifier.
    """

    name: PackageName
    version: Version
    description: str = ""
    examples: tuple[str, ...] | None = None
    files: tuple[str, ...] = ()


def release_catalog(entry: IndexEntry, cache: GitCache) -> ReleaseCatalog:
    """Read a release's manifest and example files at its pinned commit.

    Parameters
    ----------
    entry : IndexEntry
        The release, naming its repository, commit, and subdirectory.
    cache : GitCache
        The git cache the repository is fetched into.

    Returns
    -------
    ReleaseCatalog
        The description and examples its manifest sets, and its example
        files.

    Raises
    ------
    PackageIndexError
        If the commit has no manifest, or its manifest is malformed or names
        another package or version.
    GitError
        If the commit cannot be read.
    """
    root = PurePosixPath(entry.subdir)
    where = f"{entry.url} at {entry.commit[:12]}: {root / MANIFEST_NAME}"
    text = cache.read(entry.url, entry.commit, (root / MANIFEST_NAME).as_posix())
    if text is None:
        raise PackageIndexError(f"{where} does not exist")
    try:
        manifest = parse_manifest(text, where=where)
    except ManifestError as error:
        raise PackageIndexError(str(error)) from error
    if (manifest.name, manifest.version) != (entry.name, entry.version):
        raise PackageIndexError(
            f"{where} is {manifest.name} {manifest.version.render()}, not "
            f"{entry.name} {entry.version.render()}"
        )
    directory = (root / manifest.source / manifest.name / EXAMPLES_DIRECTORY).as_posix()
    prefix = "" if directory == "." else directory + "/"
    found: list[str] = []
    for path in cache.files(entry.url, entry.commit):
        rest = path.removeprefix(prefix)
        if rest == path or "/" in rest or not rest.endswith(_LITERATE):
            continue
        try:
            found.extend(example_names([rest.removesuffix(_LITERATE)]))
        except ValueError:
            continue
    return ReleaseCatalog(
        name=entry.identity(),
        version=manifest.version,
        description=manifest.description,
        examples=manifest.examples,
        files=tuple(sorted(found)),
    )


def _concept_uri(value: str) -> str:
    if len(value.encode()) <= 2048 and not any(char.isspace() for char in value):
        at = _AT_RECORD.fullmatch(value)
        if at and is_did(at[1]) and at[2] not in {".", ".."}:
            return value
        try:
            url = urlsplit(value)
            domain = url.hostname or ""
            if (
                url.scheme == "https"
                and url.netloc == domain
                and _HOST.fullmatch(domain)
                and domain.rsplit(".", 1)[-1]
                not in {"local", "internal", "home", "lan", "arpa"}
            ):
                return value
        except ValueError:
            pass
    raise PackageIndexError(
        "a tag URI must be an HTTPS concept URL or a DID-based AT URI"
    )


def _line(value: str, *, limit: int, field: str) -> str:
    try:
        return single_line(value, limit=limit)
    except ValueError as error:
        raise PackageIndexError(f"{field} {error}") from error


def _tag_records(tags: Sequence[tuple[str, str | None]]) -> list[JsonValue]:
    if len(tags) > 12:
        raise PackageIndexError("a package can have at most 12 tags")
    seen: set[tuple[bool, str]] = set()
    result: list[JsonValue] = []
    for label, uri in tags:
        label = _line(label, field="tag label", limit=128)
        if not label:
            raise PackageIndexError("a tag needs a label")
        tag: JsonObject = {"label": label}
        if uri is not None:
            tag["uri"] = _concept_uri(uri)
        key = (uri is not None, uri if uri is not None else label.casefold())
        if key in seen:
            raise PackageIndexError(f"duplicate tag {uri or label!r}")
        seen.add(key)
        result.append(tag)
    return result


def _source(value: str) -> str:
    text = _line(value, field="source", limit=2048)
    if not text:
        return text
    parsed = urlsplit(text)
    if parsed.scheme not in ("https", "http", "ssh", "git") or not parsed.netloc:
        raise PackageIndexError(
            f"source {text!r} must be a repository URL (https, http, ssh, or git)"
        )
    return text


def _examples(names: Sequence[str]) -> tuple[str, ...]:
    try:
        return example_names(names)
    except ValueError as error:
        raise PackageIndexError(f"the examples list {error}") from error


def _shown_version(publisher: Publisher, name: PackageName, uri: str) -> Version:
    """The release the index shows by default: the newest available one."""
    if publisher.package(name) is None:
        raise PackageIndexError(f"{uri} has no published version")
    available = publisher.available(name) or publisher.versions(name)
    if not available:
        raise PackageIndexError(f"{uri} has no published version")
    return available[-1]


def _check_against(
    release: ReleaseCatalog,
    *,
    description: str | None,
    examples: tuple[str, ...] | None,
) -> None:
    """Refuse a record field the release decides, or an example it lacks."""
    shown = f"{release.name.render()} {release.version.render()}"
    if description is not None and release.description:
        raise PackageIndexError(
            f"{shown} sets its description in {MANIFEST_NAME}, which the index "
            "shows instead of the metadata record; change it there"
        )
    if examples is None:
        return
    if release.examples is not None:
        raise PackageIndexError(
            f"{shown} lists its examples in {MANIFEST_NAME}, which the index "
            "shows instead of the metadata record; change the list there"
        )
    missing = [example for example in examples if example not in release.files]
    if missing:
        known = ", ".join(release.files) or "none"
        raise PackageIndexError(
            f"{shown} has no example {', '.join(missing)} "
            f"({EXAMPLES_DIRECTORY}/<name>{_LITERATE}; its examples are {known})"
        )


def write_package_metadata(
    repository: RecordRepository,
    name: str,
    *,
    description: str | None,
    tags: Sequence[tuple[str, str | None]] | None,
    cache: GitCache,
    source: str | None = None,
    examples: Sequence[str] | None = None,
) -> str:
    """Update catalog fields in a publisher's repository.

    A description or an examples list is checked against the release the
    index shows by default, the package's newest available version: a field
    that release's manifest sets is refused, since the index shows the
    manifest's value, and so is an example it has no file for.

    Parameters
    ----------
    repository : RecordRepository
        The publisher's authenticated repository.
    name : str
        A package published by that account.
    description : str | None
        A single-line summary. An empty string clears it and `None` retains it.
    tags : Sequence[tuple[str, str | None]] | None
        Replacement labels and optional concept URIs. An empty sequence clears
        the tags and `None` retains them.
    cache : GitCache
        The git cache the shown release's repository is read through when a
        description or examples are given.
    source : str | None
        The repository the package is published from now, when it differs
        from the one its package record names. An empty string clears it and
        `None` retains it.
    examples : Sequence[str] | None
        The names of the examples in reading order, each
        ``examples/<name>.qvr.md`` under the package's module directory. An
        empty sequence removes the list, so the index lists the examples by
        name, and `None` retains it.

    Returns
    -------
    str
        The metadata record's AT URI.

    Raises
    ------
    PackageIndexError
        If the package or metadata is invalid, the shown release's manifest
        sets a given field, an example has no file in that release, or
        another edit changed the record before this write.
    GitError
        If the shown release's commit cannot be read.
    """
    try:
        package = parse_package_name(name)
    except ValueError as error:
        raise PackageIndexError(f"invalid package name {name!r}: {error}") from error
    uri = package_uri(repository.did, package)
    key = package.key()
    if description is None and tags is None and source is None and examples is None:
        raise PackageIndexError(
            "specify a description, tags, a source, examples, or several"
        )
    if description is not None:
        description = _line(description, field="description", limit=DESCRIPTION_BYTES)
    if source is not None:
        source = _source(source)
    names = _examples(examples) if examples is not None else None
    records = _tag_records(tags) if tags is not None else None
    publisher = Publisher(repository)
    shown = _shown_version(publisher, package, uri)
    if description is not None or names is not None:
        _check_against(
            release_catalog(publisher.entry(package, shown), cache),
            description=description,
            examples=names,
        )

    existing = repository.get_record(METADATA_COLLECTION, key)
    if existing is None:
        value: JsonObject = {"$type": METADATA_COLLECTION, "package": uri}
    elif (
        isinstance(existing.value, dict)
        and existing.value.get("$type") == METADATA_COLLECTION
        and existing.value.get("package") == uri
    ):
        value = dict(existing.value)
    else:
        raise PackageIndexError(f"{name!r} has an invalid package metadata record")
    if description is not None:
        value["description"] = description
    if records is not None:
        value["tags"] = records
    if source == "":
        value.pop("source", None)
    elif source is not None:
        value["source"] = source
    if names == ():
        value.pop("examples", None)
    elif names is not None:
        listed: list[JsonValue] = [*names]
        value["examples"] = listed
    if existing is None:
        repository.create_record(METADATA_COLLECTION, key, value)
    elif value != existing.value:
        repository.put_record(METADATA_COLLECTION, key, value, swap_record=existing.cid)
    return f"at://{repository.did}/{METADATA_COLLECTION}/{key}"


__all__ = ["ReleaseCatalog", "release_catalog", "write_package_metadata"]
