"""Package indexes as atproto records.

A publisher's atproto repository can serve as a package index. Each
published version is one record of the collection `COLLECTION` in the
publisher's repository, under the record key ``<name>:<version>``::

    at://did:plc:abc123/dev.quivers.package.version/worlds:1.2.0

The record carries what a git index entry carries (see
`quivers.packages.index`): the repository and commit of the version's
source, its dependencies on other packages of the same index, and the
content hashes of its modules::

    {
      "$type": "dev.quivers.package.version",
      "name": "worlds",
      "version": "1.2.0",
      "git": "https://example.org/worlds.git",
      "commit": "3f0c...e1",
      "dependencies": [{"name": "logic", "minimum": "1.0.0"}],
      "modules": [{"path": "worlds.boolean", "core": "9a1f...", "interface": "51c0..."}],
      "createdAt": "2026-12-09T14:00:00Z"
    }

A manifest names such an index by the repository's AT-URI, a DID or a
handle::

    [indexes]
    main = "at://did:plc:abc123"

Resolution lists the collection; the index's "commit", which the lockfile
records, is a digest of the listing (every record key with its CID), so a
lockfile says which records a build was resolved against. A published
version is never rewritten: publishing creates a record and refuses a key
that exists, and a locked build checks the record still names the commit
the lockfile pins.

The transport is lairs' atproto stack (``pip install quivers[layers]``),
imported only when an atproto index is opened.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from quivers.packages.git import GitCache
from quivers.packages.index import (
    IndexEntry,
    IndexRequirement,
    PackageIndex,
    PackageIndexError,
)
from quivers.packages.lockfile import LockedModule
from quivers.packages.versions import Version, VersionError, parse_requirement

COLLECTION = "dev.quivers.package.version"
"""The record collection (lexicon NSID) of published package versions."""

SCHEME = "at://"
"""The URL prefix that marks an index as an atproto repository."""

IDENTIFIER_VARIABLE = "QVR_ATPROTO_IDENTIFIER"
"""The environment variable naming the publishing account (handle or DID)."""

PASSWORD_VARIABLE = "QVR_ATPROTO_APP_PASSWORD"
"""The environment variable holding the publishing account's app password."""


type JsonObject = dict[str, object]


@dataclass(frozen=True)
class StoredRecord:
    """A record as a repository returns it.

    Attributes
    ----------
    rkey : str
        The record key.
    cid : str
        The CID of the record's value.
    value : Mapping[str, object]
        The record's value.
    """

    rkey: str
    cid: str
    value: Mapping[str, object]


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
        self, collection: str, rkey: str, value: Mapping[str, object]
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


def same_index(left: str, right: str, repository: RecordRepository) -> bool:
    """Whether an index URL names a repository's index.

    Parameters
    ----------
    left : str
        An index URL.
    right : str
        The URL the repository was opened from.
    repository : RecordRepository
        The repository.

    Returns
    -------
    bool
        Whether ``left`` names the repository by its DID, its handle, or
        the spelling ``right`` used.
    """
    if not is_atproto_index(left):
        return False
    actor = actor_of(left)
    names = {repository.did, actor_of(right)}
    if repository.handle:
        names.add(repository.handle)
    return actor in names


def record_key(name: str, version: Version) -> str:
    """The record key of a published version.

    Parameters
    ----------
    name : str
        The package.
    version : Version
        The version.

    Returns
    -------
    str
        ``<name>:<version>``, a valid atproto record key since package
        names are ``[a-z_][a-z0-9_]*`` and versions ``N.N.N``.
    """
    return f"{name}:{version.render()}"


def entry_record(entry: IndexEntry, *, created: datetime | None = None) -> JsonObject:
    """An index entry as a record value.

    Parameters
    ----------
    entry : IndexEntry
        The entry.
    created : datetime | None
        The ``createdAt`` time; now when ``None``.

    Returns
    -------
    JsonObject
        The record `parse_record` reads back.
    """
    moment = created if created is not None else datetime.now(UTC)
    return {
        "$type": COLLECTION,
        "name": entry.name,
        "version": entry.version.render(),
        "git": entry.url,
        "commit": entry.commit,
        "dependencies": [
            {"name": requirement.name, "minimum": requirement.minimum.render()}
            for requirement in sorted(entry.dependencies, key=lambda item: item.name)
        ],
        "modules": [
            {"path": module.path, "core": module.core, "interface": module.interface}
            for module in sorted(entry.modules, key=lambda item: item.path)
        ],
        "createdAt": moment.isoformat().replace("+00:00", "Z"),
    }


def _text(table: Mapping[str, object], key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str):
        raise PackageIndexError(f"{where}: {key} must be a string")
    return value


def _objects(
    table: Mapping[str, object], key: str, where: str
) -> list[Mapping[str, object]]:
    value = table.get(key, [])
    # lairs' record envelopes freeze json arrays into tuples
    if not isinstance(value, list | tuple) or not all(
        isinstance(item, Mapping) for item in value
    ):
        raise PackageIndexError(f"{where}: {key} must be an array of objects")
    return list(value)


def parse_record(value: Mapping[str, object], *, where: str) -> IndexEntry:
    """Read a record value as an index entry.

    Parameters
    ----------
    value : Mapping[str, object]
        The record's value.
    where : str
        The record diagnostics name.

    Returns
    -------
    IndexEntry
        The entry.

    Raises
    ------
    PackageIndexError
        If the value is not a package version record.
    """
    kind = value.get("$type")
    if kind is not None and kind != COLLECTION:
        raise PackageIndexError(f"{where}: a {kind} record, not a {COLLECTION}")
    try:
        version = Version.parse(_text(value, "version", where))
        dependencies = tuple(
            IndexRequirement(
                name=_text(item, "name", where),
                minimum=parse_requirement(_text(item, "minimum", where)),
            )
            for item in _objects(value, "dependencies", where)
        )
    except VersionError as error:
        raise PackageIndexError(f"{where}: {error}") from error
    modules = tuple(
        LockedModule(
            path=_text(item, "path", where),
            core=_text(item, "core", where),
            interface=_text(item, "interface", where),
        )
        for item in _objects(value, "modules", where)
    )
    return IndexEntry(
        name=_text(value, "name", where),
        version=version,
        url=_text(value, "git", where),
        commit=_text(value, "commit", where),
        dependencies=tuple(sorted(dependencies, key=lambda item: item.name)),
        modules=tuple(sorted(modules, key=lambda item: item.path)),
    )


def listing_digest(records: Mapping[str, str]) -> str:
    """The digest an atproto index records as its commit.

    Parameters
    ----------
    records : Mapping[str, str]
        Record key to CID.

    Returns
    -------
    str
        The SHA-256 of the sorted ``<rkey> <cid>`` lines, in hex.
    """
    text = "".join(f"{rkey} {records[rkey]}\n" for rkey in sorted(records))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AtprotoIndex:
    """A package index read from one atproto repository.

    Parameters
    ----------
    name : str
        The index's name in the root manifest.
    url : str
        Its ``at://`` URL.
    repository : RecordRepository
        The repository holding its records.
    """

    def __init__(self, name: str, url: str, repository: RecordRepository) -> None:
        self.name = name
        self.url = url
        self.repository = repository
        self._records: dict[str, StoredRecord] = {
            record.rkey: record for record in repository.list_records(COLLECTION)
        }
        self.commit = listing_digest(
            {rkey: record.cid for rkey, record in self._records.items()}
        )

    @classmethod
    def open(
        cls,
        name: str,
        url: str,
        *,
        repository: RecordRepository | None = None,
    ) -> AtprotoIndex:
        """Open an atproto index.

        Parameters
        ----------
        name : str
            The index's name.
        url : str
            Its ``at://`` URL.
        repository : RecordRepository | None
            The repository; `connect_repository` reaches the URL's when ``None``.

        Returns
        -------
        AtprotoIndex
            The index.
        """
        return cls(
            name, url, repository if repository is not None else connect_repository(url)
        )

    def _where(self, rkey: str) -> str:
        return f"index {self.name} ({self.url}): {COLLECTION}/{rkey}"

    def versions(self, package: str) -> tuple[Version, ...]:
        """Every published version of a package.

        Parameters
        ----------
        package : str
            The package.

        Returns
        -------
        tuple[Version, ...]
            Its versions, ascending.
        """
        found: list[Version] = []
        for rkey in self._records:
            name, _, text = rkey.partition(":")
            if name != package:
                continue
            try:
                found.append(Version.parse(text))
            except VersionError:
                continue
        return tuple(sorted(found, key=Version.key))

    def packages(self) -> tuple[str, ...]:
        """Every package the index lists.

        Returns
        -------
        tuple[str, ...]
            Their names, sorted.
        """
        return tuple(sorted({rkey.partition(":")[0] for rkey in self._records}))

    def entry(self, package: str, version: Version) -> IndexEntry:
        """The entry of one published version.

        Parameters
        ----------
        package : str
            The package.
        version : Version
            The version.

        Returns
        -------
        IndexEntry
            Its entry.

        Raises
        ------
        PackageIndexError
            If the index does not list that version, or its record
            disagrees with its key.
        """
        rkey = record_key(package, version)
        where = self._where(rkey)
        record = self._records.get(rkey)
        if record is None:
            raise PackageIndexError(f"{where} does not exist")
        entry = parse_record(record.value, where=where)
        if entry.name != package or entry.version != version:
            raise PackageIndexError(
                f"{where} describes {entry.name} {entry.version.render()}, not "
                f"{package} {version.render()}"
            )
        return entry

    def create(self, entry: IndexEntry) -> str:
        """Publish an entry as a new record.

        Parameters
        ----------
        entry : IndexEntry
            The entry.

        Returns
        -------
        str
            The record's AT-URI.

        Raises
        ------
        PackageIndexError
            If the index already has a record at the entry's key.
        """
        rkey = record_key(entry.name, entry.version)
        if rkey in self._records or (
            self.repository.get_record(COLLECTION, rkey) is not None
        ):
            raise PackageIndexError(
                f"{self._where(rkey)} exists; a published version never changes"
            )
        record = self.repository.create_record(COLLECTION, rkey, entry_record(entry))
        self._records[rkey] = record
        return f"at://{self.repository.did}/{COLLECTION}/{rkey}"


type AnyIndex = PackageIndex | AtprotoIndex


def open_index(name: str, url: str, cache: GitCache, *, commit: str = "") -> AnyIndex:
    """Open a package index, a git repository or an atproto repository.

    Parameters
    ----------
    name : str
        The index's name.
    url : str
        Its URL: ``at://...`` for an atproto index, else a git repository.
    cache : GitCache
        The project cache a git index is read through.
    commit : str
        For a git index, the commit to read; for an atproto index, the
        listing digest a lockfile recorded (records are immutable, so the
        current listing is read and the digest is informational).

    Returns
    -------
    AnyIndex
        The index.
    """
    if is_atproto_index(url):
        return AtprotoIndex.open(name, url)
    return PackageIndex.open(name, url, cache, commit=commit)


# -- the lairs transport --------------------------------------------------------


def _require_lairs() -> None:
    try:
        import lairs.atproto  # noqa: F401
    except ImportError as error:
        raise PackageIndexError(
            "atproto package indexes need lairs: pip install 'quivers[layers]'"
        ) from error


def connect_repository(url: str) -> RecordRepository:
    """Reach the repository an ``at://`` index URL names, for reading.

    Parameters
    ----------
    url : str
        The index URL.

    Returns
    -------
    RecordRepository
        The repository, on the PDS its DID document names.

    Raises
    ------
    PackageIndexError
        If lairs is not installed or the identity does not resolve.
    """
    _require_lairs()
    from quivers.packages._atproto_transport import open_repository

    return open_repository(url)


def connect_owned_repository(url: str) -> RecordRepository:
    """Reach the repository an index URL names, signed in as its owner.

    The account is the one `IDENTIFIER_VARIABLE` and `PASSWORD_VARIABLE`
    name (an app password), else the session ``lairs login`` saved.

    Parameters
    ----------
    url : str
        The index URL.

    Returns
    -------
    RecordRepository
        The repository, with a client that carries the session.

    Raises
    ------
    PackageIndexError
        If lairs is not installed, no account is signed in, or the account
        does not own the repository the URL names.
    """
    _require_lairs()
    from quivers.packages._atproto_transport import open_owned_repository

    return open_owned_repository(url)


__all__ = [
    "AnyIndex",
    "AtprotoIndex",
    "COLLECTION",
    "IDENTIFIER_VARIABLE",
    "PASSWORD_VARIABLE",
    "RecordRepository",
    "SCHEME",
    "StoredRecord",
    "actor_of",
    "connect_owned_repository",
    "connect_repository",
    "entry_record",
    "is_atproto_index",
    "listing_digest",
    "open_index",
    "parse_record",
    "record_key",
    "same_index",
]
