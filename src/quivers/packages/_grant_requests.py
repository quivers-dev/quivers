"""Publisher-owned grant requests and the checks that admit them for review."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime

import didactic.api as dx

from quivers.packages import atindex
from quivers.packages.atnames import (
    ENTRY_COLLECTION,
    REQUEST_COLLECTION as REQUEST,
    PackageName,
    package_uri,
    parse_package_name,
    split_package_uri,
)
from quivers.packages.atrepo import JsonObject, RecordRepository, StoredRecord
from quivers.packages.index import PackageIndexError


class Review(dx.Model):
    """A request verified against the publisher's current releases and the index."""

    index: str
    publisher: str
    name: str
    version: str

    @property
    def reference(self) -> str:
        """The publisher-qualified name to inspect before granting."""
        return f"@{self.publisher}/{self.name}"


def _key(index: str, package: str) -> str:
    return hashlib.sha256(f"{index}\n{package}".encode()).hexdigest()


def _published(
    publisher: atindex.Publisher, name: PackageName
) -> tuple[atindex.PublishedPackage, str] | None:
    package = publisher.package(name)
    versions = publisher.available(name)
    if package is None or package.name != name or not versions:
        return None
    version = publisher.version(name, versions[-1])
    return package, version.entry.version.render()


def request_grant(url: str, name: str) -> str:
    """Record one request per index and package, signed by the publisher."""
    index = atindex.connect_repository(url)
    owner = atindex.connect_owned_repository()
    try:
        named = parse_package_name(name)
    except ValueError as error:
        raise PackageIndexError(f"invalid package name {name!r}: {error}") from error
    uri = package_uri(owner.did, named)
    if index.get_record(ENTRY_COLLECTION, named.key()) is not None:
        raise PackageIndexError(f"{url} already grants {name}")
    found = _published(atindex.Publisher(owner), named)
    if found is None:
        raise PackageIndexError(f"{name} needs an available release before review")
    package, _ = found
    key = _key(index.did, uri)
    previous = owner.get_record(REQUEST, key)
    reference: JsonObject = {"uri": uri, "cid": package.cid}
    if previous is None or not (
        isinstance(previous.value, dict)
        and previous.value.get("$type") == REQUEST
        and previous.value.get("index") == index.did
        and previous.value.get("package") == reference
    ):
        owner.put_record(
            REQUEST,
            key,
            {
                "$type": REQUEST,
                "index": index.did,
                "package": reference,
                "createdAt": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            },
        )
    return f"at://{owner.did}/{REQUEST}/{key}"


def _candidate(
    record: StoredRecord, index: str, publisher: str
) -> tuple[PackageName, str] | None:
    value = record.value
    if (
        not isinstance(value, dict)
        or value.get("$type") != REQUEST
        or value.get("index") != index
    ):
        return None
    ref = value.get("package")
    created = value.get("createdAt")
    if not isinstance(ref, dict) or not isinstance(created, str):
        return None
    uri, cid = ref.get("uri"), ref.get("cid")
    if not isinstance(uri, str) or not isinstance(cid, str) or not cid:
        return None
    try:
        did, name = split_package_uri(uri)
        if datetime.fromisoformat(created).tzinfo is None:
            return None
    except ValueError:
        return None
    if did != publisher or record.rkey != _key(index, uri):
        return None
    return name, cid


def pending_reviews(
    index: RecordRepository, owner: RecordRepository
) -> Iterator[Review]:
    """Ignore foreign, stale, unpublished, withdrawn and already assigned names."""
    publisher = atindex.Publisher(owner)
    for record in owner.list_records(REQUEST):
        candidate = _candidate(record, index.did, owner.did)
        if candidate is None:
            continue
        named, cid = candidate
        if index.get_record(ENTRY_COLLECTION, named.key()) is not None:
            continue
        found = _published(publisher, named)
        if found is None or found[0].cid != cid:
            continue
        _, version = found
        yield Review(
            index=index.did,
            publisher=owner.did,
            name=named.render(),
            version=version,
        )


__all__: list[str] = []
