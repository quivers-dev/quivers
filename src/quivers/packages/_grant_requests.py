"""Publisher-owned grant requests and the checks that admit them for review."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime

import didactic.api as dx

from quivers.packages import atindex
from quivers.packages.atnames import ENTRY_COLLECTION, package_uri, split_package_uri
from quivers.packages.atrepo import JsonObject, RecordRepository, StoredRecord
from quivers.packages.index import PackageIndexError

REQUEST = "dev.quivers.package.grantRequest"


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
    publisher: atindex.Publisher, name: str
) -> tuple[atindex.PublishedPackage, str]:
    package = publisher.package(name)
    versions = publisher.available(name)
    if package is None or not versions:
        raise PackageIndexError(f"{name} needs an available release before review")
    version = publisher.version(name, versions[-1])
    return package, version.entry.version.render()


def request_grant(url: str, name: str) -> str:
    """Record one request per index and package, signed by the publisher."""
    index = atindex.connect_repository(url)
    owner = atindex.connect_owned_repository()
    uri = package_uri(owner.did, name)
    try:
        split_package_uri(uri)
    except ValueError as error:
        raise PackageIndexError(f"invalid package name {name!r}") from error
    if index.get_record(ENTRY_COLLECTION, name) is not None:
        raise PackageIndexError(f"{url} already grants {name}")
    package, _ = _published(atindex.Publisher(owner), name)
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
) -> tuple[str, str] | None:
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
        name, cid = candidate
        if index.get_record(ENTRY_COLLECTION, name) is not None:
            continue
        package = publisher.package(name)
        versions = publisher.available(name)
        if package is None or package.cid != cid or not versions:
            continue
        version = publisher.version(name, versions[-1])
        yield Review(
            index=index.did,
            publisher=owner.did,
            name=name,
            version=version.entry.version.render(),
        )


__all__: list[str] = []
