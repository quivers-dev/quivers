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
      "data": [{"name": "norms", "source": "file", "location": "data/norms.csv", "blake3": "7c2e..."}],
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

The transport is lairs' atproto stack, which the ``layers`` extra installs
(``pip install 'quivers[layers]'``). Without it, git indexes work as
before and opening an atproto index raises `PackageIndexError`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from datetime import UTC, datetime

from quivers.packages.atrepo import (
    COLLECTION,
    JsonObject,
    JsonValue,
    RecordRepository,
    StoredRecord,
    actor_of,
    is_atproto_index,
)
from quivers.packages.git import GitCache
from quivers.packages.index import (
    IndexEntry,
    IndexRequirement,
    PackageIndex,
    PackageIndexError,
)
from quivers.packages.lockfile import LockedData, LockedModule
from quivers.packages.versions import Version, VersionError, parse_requirement

_TRANSPORT_MODULES = frozenset({"httpx", "lairs"})
"""The top-level modules the atproto transport needs from the ``layers`` extra."""


def _transport_missing(error: ModuleNotFoundError) -> bool:
    """Whether a failed import means the ``layers`` extra is absent.

    Parameters
    ----------
    error : ModuleNotFoundError
        The error importing the transport raised.

    Returns
    -------
    bool
        Whether the missing module is one of `_TRANSPORT_MODULES`
        (or a submodule of one). Any other missing module is a defect in
        quivers, not a missing extra.
    """
    if error.name is None:
        return False
    return error.name.partition(".")[0] in _TRANSPORT_MODULES


try:
    from quivers.packages._atproto_transport import (
        open_owned_repository as _open_owned_repository,
    )
    from quivers.packages._atproto_transport import (
        open_repository as _open_repository,
    )
except ModuleNotFoundError as _error:
    if not _transport_missing(_error):
        raise
    _TRANSPORT_UNAVAILABLE: ModuleNotFoundError | None = _error
    _open_repository: Callable[[str], RecordRepository] | None = None
    _open_owned_repository: Callable[[str], RecordRepository] | None = None
else:
    _TRANSPORT_UNAVAILABLE = None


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
        "data": [
            _data_record(datum)
            for datum in sorted(entry.data, key=lambda item: item.name)
        ],
        "createdAt": moment.isoformat().replace("+00:00", "Z"),
    }


def _data_record(datum: LockedData) -> JsonObject:
    """A data pin as a record value.

    Parameters
    ----------
    datum : LockedData
        The pin.

    Returns
    -------
    JsonObject
        The object `_data_pin` reads back; the Layers fields appear only
        for a Layers collection.
    """
    record: JsonObject = {
        "name": datum.name,
        "source": datum.source,
        "location": datum.location,
        "blake3": datum.blake3,
    }
    if datum.source == "layers":
        record.update(
            uri=datum.uri,
            revision=datum.revision,
            schema=datum.schema,
            records=datum.records,
        )
    return record


def _data_pin(item: Mapping[str, JsonValue], where: str) -> LockedData:
    """Read one data pin of a version record.

    Parameters
    ----------
    item : Mapping[str, JsonValue]
        The object `_data_record` wrote.
    where : str
        The record diagnostics name.

    Returns
    -------
    LockedData
        The pin.

    Raises
    ------
    PackageIndexError
        If the object is not a data pin.
    """
    name = _text(item, "name", where)
    here = f"{where}: data {name}"
    source = _text(item, "source", here)
    location = _text(item, "location", here)
    blake3 = _text(item, "blake3", here)
    if source == "file":
        return LockedData(name=name, source=source, location=location, blake3=blake3)
    if source != "layers":
        raise PackageIndexError(f"{here}: source {source!r} is not a data source kind")
    records = item.get("records")
    if not isinstance(records, int) or isinstance(records, bool) or records < 0:
        raise PackageIndexError(f"{here}: records must be a count")
    return LockedData(
        name=name,
        source=source,
        location=location,
        blake3=blake3,
        uri=_text(item, "uri", here),
        revision=_text(item, "revision", here),
        schema=_text(item, "schema", here),
        records=records,
    )


def _text(table: Mapping[str, JsonValue], key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str):
        raise PackageIndexError(f"{where}: {key} must be a string")
    return value


def _objects(
    table: Mapping[str, JsonValue], key: str, where: str
) -> list[dict[str, JsonValue]]:
    value = table.get(key, ())
    # lairs' record envelopes freeze json arrays into tuples
    if not isinstance(value, list | tuple):
        raise PackageIndexError(f"{where}: {key} must be an array of objects")
    items = [item for item in value if isinstance(item, dict)]
    if len(items) != len(value):
        raise PackageIndexError(f"{where}: {key} must be an array of objects")
    return items


def parse_record(value: JsonValue, *, where: str) -> IndexEntry:
    """Read a record value as an index entry.

    Parameters
    ----------
    value : JsonValue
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
    if not isinstance(value, dict):
        raise PackageIndexError(f"{where}: a record value must be a JSON object")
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
    data = tuple(_data_pin(item, where) for item in _objects(value, "data", where))
    return IndexEntry(
        name=_text(value, "name", where),
        version=version,
        url=_text(value, "git", where),
        commit=_text(value, "commit", where),
        dependencies=tuple(sorted(dependencies, key=lambda item: item.name)),
        modules=tuple(sorted(modules, key=lambda item: item.path)),
        data=tuple(sorted(data, key=lambda item: item.name)),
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
"""A package index of either kind: a git repository or an atproto repository."""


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


_TRANSPORT_MESSAGE = "atproto package indexes need lairs: pip install 'quivers[layers]'"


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
    if _open_repository is None:
        raise PackageIndexError(_TRANSPORT_MESSAGE) from _TRANSPORT_UNAVAILABLE
    return _open_repository(url)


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
    if _open_owned_repository is None:
        raise PackageIndexError(_TRANSPORT_MESSAGE) from _TRANSPORT_UNAVAILABLE
    return _open_owned_repository(url)


__all__ = [
    "AnyIndex",
    "AtprotoIndex",
    "connect_owned_repository",
    "connect_repository",
    "entry_record",
    "listing_digest",
    "open_index",
    "parse_record",
    "record_key",
    "same_index",
]
