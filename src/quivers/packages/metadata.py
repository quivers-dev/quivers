"""Editable descriptions and tags for published atproto packages."""

from __future__ import annotations

import re
from collections.abc import Sequence
from urllib.parse import urlsplit

from quivers.packages.atindex import Publisher
from quivers.packages.atnames import (
    METADATA_COLLECTION,
    is_did,
    package_uri,
    split_package_uri,
)
from quivers.packages.atrepo import JsonObject, JsonValue, RecordRepository
from quivers.packages.index import PackageIndexError

_AT_RECORD = re.compile(
    r"at://([^/]+)/[A-Za-z][A-Za-z0-9-]*(?:\.[A-Za-z][A-Za-z0-9-]*){2,}"
    r"/([A-Za-z0-9._~:-]{1,512})"
)
_HOST = re.compile(r"(?:[a-z0-9-]+\.)+[a-z]{2,63}", re.IGNORECASE)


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
    if (
        len(value.encode()) > limit
        or len(value.splitlines()) > 1
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise PackageIndexError(
            f"{field} must be a single line of at most {limit} bytes"
        )
    return value.strip()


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


def write_package_metadata(
    repository: RecordRepository,
    name: str,
    *,
    description: str | None,
    tags: Sequence[tuple[str, str | None]] | None,
    source: str | None = None,
) -> str:
    """Update catalog fields in a publisher's repository.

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
    source : str | None
        The repository the package is published from now, when it differs
        from the one its package record names. An empty string clears it and
        `None` retains it.

    Returns
    -------
    str
        The metadata record's AT URI.

    Raises
    ------
    PackageIndexError
        If the package or metadata is invalid, or another edit changed the
        record before this write.
    """
    uri = package_uri(repository.did, name)
    try:
        split_package_uri(uri)
    except ValueError as error:
        raise PackageIndexError(f"invalid package name {name!r}") from error
    if description is None and tags is None and source is None:
        raise PackageIndexError("specify a description, tags, a source, or several")
    if description is not None:
        description = _line(description, field="description", limit=640)
    if source is not None:
        source = _source(source)
    records = _tag_records(tags) if tags is not None else None
    publisher = Publisher(repository)
    if publisher.package(name) is None or not publisher.versions(name):
        raise PackageIndexError(f"{uri} has no published version")

    existing = repository.get_record(METADATA_COLLECTION, name)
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
    if existing is None:
        repository.create_record(METADATA_COLLECTION, name, value)
    elif value != existing.value:
        repository.put_record(
            METADATA_COLLECTION, name, value, swap_record=existing.cid
        )
    return f"at://{repository.did}/{METADATA_COLLECTION}/{name}"


__all__ = ["write_package_metadata"]
