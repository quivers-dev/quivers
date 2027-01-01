"""The repository boundary of atproto packages and indexes.

`quivers.packages.atindex` reads and writes package, version, and grant
records through a `RecordRepository`. This module holds what both sides of
that boundary share: account URLs, the record shape a
repository returns, and the protocol itself; the record collections and the
package naming syntax are `quivers.packages.atnames`. The lairs transport
(`quivers.packages._atproto_transport`) implements the protocol and
depends on this module, never on `quivers.packages.atindex`, so the index
can import the transport at module top.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from typing import Protocol

import didactic.api as dx

from quivers.packages.atnames import SCHEME, is_actor
from quivers.packages.index import PackageIndexError

IDENTIFIER_VARIABLE = "QVR_ATPROTO_IDENTIFIER"
"""The environment variable naming the publishing account (handle or DID)."""

PASSWORD_VARIABLE = "QVR_ATPROTO_APP_PASSWORD"
"""The environment variable holding the publishing account's app password."""


type JsonValue = (
    str
    | int
    | float
    | bool
    | None
    | list[JsonValue]
    | tuple[JsonValue, ...]
    | dict[str, JsonValue]
)
"""A JSON value as a record carries it; arrays read back as tuples."""


type JsonObject = dict[str, JsonValue]
"""A JSON object, the shape of every record value."""


class StoredRecord(dx.Model):
    """A record as a repository returns it.

    Attributes
    ----------
    rkey : str
        The record key.
    cid : str
        The CID of the record's value.
    value : JsonValue
        The record's value, a JSON object.
    """

    rkey: str
    cid: str
    value: JsonValue


class RecordRepository(Protocol):
    """The record operations atproto packages and indexes need from one repository."""

    @property
    def did(self) -> str:
        """The repository's DID."""
        ...

    @property
    def handle(self) -> str:
        """The repository's handle, or ``""`` when unknown."""
        ...

    def list_records(self, collection: str) -> Iterator[StoredRecord]:
        """Every record of a collection."""
        ...

    def get_record(self, collection: str, rkey: str) -> StoredRecord | None:
        """One record, or ``None`` when the repository has no such record."""
        ...

    def create_record(
        self, collection: str, rkey: str, value: Mapping[str, JsonValue]
    ) -> StoredRecord:
        """Create a record at a key, failing when the key exists."""
        ...

    def put_record(
        self,
        collection: str,
        rkey: str,
        value: Mapping[str, JsonValue],
        *,
        swap_record: str | None = None,
    ) -> StoredRecord:
        """Create or replace the record, optionally requiring its current CID."""
        ...

    def delete_record(
        self, collection: str, rkey: str, *, swap_record: str | None = None
    ) -> None:
        """Delete the record at a key.

        Parameters
        ----------
        collection : str
            The collection NSID.
        rkey : str
            The record key.
        swap_record : str | None
            The CID the record must have, or ``None`` to delete it whatever
            its CID.
        """
        ...

    def collections(self) -> tuple[str, ...]:
        """Every collection the repository holds a record of."""
        ...


def record_time(created: datetime | None = None) -> str:
    """A ``createdAt`` value.

    Parameters
    ----------
    created : datetime | None
        The time; now when ``None``.

    Returns
    -------
    str
        The time in ISO 8601, with ``Z`` for UTC.
    """
    moment = created if created is not None else datetime.now(UTC)
    return moment.isoformat().replace("+00:00", "Z")


def is_atproto_index(url: str) -> bool:
    """Whether an index URL names an atproto repository.

    Parameters
    ----------
    url : str
        The index's URL, as a manifest's ``[indexes]`` writes it.

    Returns
    -------
    bool
        Whether it is an ``at://`` URL.
    """
    return url.startswith(SCHEME)


def actor_of(url: str) -> str:
    """The DID or handle an account's ``at://`` URL names.

    Parameters
    ----------
    url : str
        ``at://<did-or-handle>``: an index's account, or a publisher's.

    Returns
    -------
    str
        The DID or handle.

    Raises
    ------
    PackageIndexError
        If the URL is not an ``at://`` URL naming a DID or a handle alone.
    """
    if not is_atproto_index(url):
        raise PackageIndexError(f"{url} is not an at:// URL")
    actor = url[len(SCHEME) :].rstrip("/")
    if not is_actor(actor):
        raise PackageIndexError(
            f"{url}: an atproto account is at://<did-or-handle>, naming the account "
            "alone"
        )
    return actor


__all__ = [
    "IDENTIFIER_VARIABLE",
    "JsonObject",
    "JsonValue",
    "PASSWORD_VARIABLE",
    "RecordRepository",
    "StoredRecord",
    "actor_of",
    "is_atproto_index",
    "record_time",
]
