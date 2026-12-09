"""The repository boundary of atproto package indexes.

An atproto index (`quivers.packages.atindex`) reads and writes records
through a `RecordRepository`. This module holds what both sides of that
boundary share: the collection and URL conventions, the record shape a
repository returns, and the protocol itself. The lairs transport
(`quivers.packages._atproto_transport`) implements the protocol and
depends on this module, never on `quivers.packages.atindex`, so the index
can import the transport at module top.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Protocol

import didactic.api as dx

from quivers.packages.index import PackageIndexError

COLLECTION = "dev.quivers.package.version"
"""The record collection (lexicon NSID) of published package versions."""

SCHEME = "at://"
"""The URL prefix that marks an index as an atproto repository."""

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
    """The record operations an atproto index needs from one repository."""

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
    """The DID or handle an ``at://`` index URL names.

    Parameters
    ----------
    url : str
        ``at://<did-or-handle>``, optionally followed by ``/`` and the
        collection.

    Returns
    -------
    str
        The DID or handle.

    Raises
    ------
    PackageIndexError
        If the URL is not an ``at://`` URL, or names a collection other
        than `COLLECTION`.
    """
    if not is_atproto_index(url):
        raise PackageIndexError(f"{url} is not an at:// index")
    actor, _, rest = url[len(SCHEME) :].partition("/")
    rest = rest.strip("/")
    if not actor or (rest and rest != COLLECTION):
        raise PackageIndexError(
            f"{url}: an atproto index is at://<did-or-handle>, optionally followed "
            f"by /{COLLECTION}"
        )
    return actor


__all__ = [
    "COLLECTION",
    "IDENTIFIER_VARIABLE",
    "JsonObject",
    "JsonValue",
    "PASSWORD_VARIABLE",
    "RecordRepository",
    "SCHEME",
    "StoredRecord",
    "actor_of",
    "is_atproto_index",
]
