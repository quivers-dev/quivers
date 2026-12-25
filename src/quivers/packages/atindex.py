"""Packages and package indexes as atproto records.

A package published to atproto lives in its publisher's repository. Its
identity is the publisher's DID and its name: the record
``dev.quivers.package.package/<name>`` (`PACKAGE_COLLECTION`) is the
package, and nobody else can publish under that DID::

    at://did:plc:abc123/dev.quivers.package.package/worlds

Each published version is one record of `COLLECTION` in the same
repository, under the record key ``<name>:<version>``. It carries what a git
index entry carries (see `quivers.packages.index`): the repository and commit
of the version's source, the content hashes of its modules, and the pins of
its data. It names its package by strong reference (AT-URI and CID), and
each dependency by the depended-on package's AT-URI in DID form, so a
version resolves from the publisher's repository alone::

    {
      "$type": "dev.quivers.package.version",
      "package": {"uri": "at://did:plc:abc123/dev.quivers.package.package/worlds", "cid": "bafy..."},
      "name": "worlds",
      "version": "1.2.0",
      "git": "https://example.org/worlds.git",
      "commit": "3f0c...e1",
      "dependencies": [{"package": "at://did:plc:def456/dev.quivers.package.package/logic", "name": "logic", "minimum": "1.0.0"}],
      "modules": [{"path": "worlds.boolean", "core": "9a1f...", "interface": "51c0..."}],
      "data": [{"name": "norms", "source": "file", "location": "data/norms.csv", "blake3": "7c2e..."}],
      "createdAt": "2026-12-09T14:00:00Z"
    }

An index is any account that grants short names to packages: one
``dev.quivers.index.entry/<name>`` record (`ENTRY_COLLECTION`) per name,
naming the package's AT-URI and the grant's status. A manifest reaches a
package through an index, or names it directly by its publisher::

    [indexes]
    main = "at://index.example"

    [dependencies]
    grammar = { version = "1.4.0", index = "main" }
    worlds = { version = "1.2.0", package = "@alice.example/worlds" }

A grant names a package by its own name, since a package's name is the
first segment of its module paths. The status says where the grant stands
(`GRANT_STATUSES`); resolution follows the granted package whatever the
status, and ``qvr lock`` reports a deprecated or transferred grant. A
published version is never rewritten: publishing creates a record and refuses
a key that exists, and a locked build checks that each version record still
has the CID the lockfile pins.

The transport is lairs' atproto stack, which the ``layers`` extra installs
(``pip install 'quivers[layers]'``). Without it, git indexes work as
before and reaching an atproto account raises `PackageIndexError`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime

import didactic.api as dx

from quivers.packages._runtime import constraint
from quivers.packages.atnames import (
    DISCOVERY_ANCHOR,
    COLLECTION,
    ENTRY_COLLECTION,
    PACKAGE_COLLECTION,
    SCHEME,
    YANK_COLLECTION,
    GrantStatus,
    grant_status,
    package_uri,
    split_package_uri,
)
from quivers.packages.atrepo import (
    JsonObject,
    JsonValue,
    RecordRepository,
    StoredRecord,
)
from quivers.packages.atworkspace import split_workspace_uri
from quivers.packages.index import (
    IndexEntry,
    IndexRequirement,
    IndexWorkspace,
    PackageIndexError,
    documentation_url,
)
from quivers.packages.lockfile import LockedData, LockedModule
from quivers.packages.manifest import ManifestError, package_subdir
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
    _open_owned_repository: Callable[[str | None], RecordRepository] | None = None
else:
    _TRANSPORT_UNAVAILABLE = None


def save_publisher_login(identifier: str, password: str) -> str:
    """Save a publisher session using the atproto transport."""
    if _open_owned_repository is None:
        raise PackageIndexError(_TRANSPORT_MESSAGE) from _TRANSPORT_UNAVAILABLE
    from quivers.packages._atproto_transport import save_login

    return save_login(identifier, password)


def publisher_identity() -> tuple[str, str, str, str]:
    """Return the authenticated handle, DID, PDS, and credential source."""
    if _open_owned_repository is None:
        raise PackageIndexError(_TRANSPORT_MESSAGE) from _TRANSPORT_UNAVAILABLE
    from quivers.packages._atproto_transport import login_identity

    return login_identity()


def remove_publisher_login() -> bool:
    """Remove the stored publisher session."""
    if _open_owned_repository is None:
        raise PackageIndexError(_TRANSPORT_MESSAGE) from _TRANSPORT_UNAVAILABLE
    from quivers.packages._atproto_transport import delete_login

    return delete_login()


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


def _now(created: datetime | None) -> str:
    moment = created if created is not None else datetime.now(UTC)
    return moment.isoformat().replace("+00:00", "Z")


class PublishedPackage(dx.Model):
    """A package record in its publisher's repository.

    Attributes
    ----------
    name : str
        The package's name.
    uri : str
        The record's AT-URI in DID form, the package's identity.
    cid : str
        The record's CID.
    source : str
        The repository its versions' sources are published from.
    """

    name: str
    uri: str
    cid: str
    source: str


class PublishedVersion(dx.Model):
    """A version record in its publisher's repository.

    Attributes
    ----------
    entry : IndexEntry
        The version, as an index entry.
    uri : str
        The record's AT-URI.
    cid : str
        The record's CID, which a lockfile pins.
    """

    entry: IndexEntry
    uri: str
    cid: str


class Grant(dx.Model):
    """An index's grant of a name to a package.

    Attributes
    ----------
    name : str
        The name, the record key of the grant and the package's own name.
    package : str
        The package's AT-URI in DID form.
    status : GrantStatus
        Where the grant stands: ``active``, ``deprecated`` (resolution
        follows it, and ``qvr lock`` reports it), or ``transferred`` (the
        name was granted before an established succession joined the
        package to another publication).
    """

    name: str
    package: str
    status: GrantStatus = "active"


def package_record(
    name: str, source: str, *, created: datetime | None = None
) -> JsonObject:
    """A package as a record value.

    Parameters
    ----------
    name : str
        The package's name.
    source : str
        The repository its versions' sources are published from.
    created : datetime | None
        The ``createdAt`` time; now when ``None``.

    Returns
    -------
    JsonObject
        The record `parse_package_record` reads back.
    """
    return {
        "$type": PACKAGE_COLLECTION,
        "registry": DISCOVERY_ANCHOR,
        "name": name,
        "source": source,
        "createdAt": _now(created),
    }


def parse_package_record(record: StoredRecord, *, did: str) -> PublishedPackage:
    """Read a package record.

    Parameters
    ----------
    record : StoredRecord
        The record, as its repository returns it.
    did : str
        The DID of the repository holding it.

    Returns
    -------
    PublishedPackage
        The package.

    Raises
    ------
    PackageIndexError
        If the value is not a package record, or names a package other than
        its record key.
    """
    uri = package_uri(did, record.rkey)
    value = record.value
    if not isinstance(value, dict):
        raise PackageIndexError(f"{uri}: a record value must be a JSON object")
    _check_type(value, PACKAGE_COLLECTION, uri)
    name = _text(value, "name", uri)
    if name != record.rkey:
        raise PackageIndexError(
            f"{uri} names the package {name}; a package record is keyed by its name"
        )
    return PublishedPackage(
        name=name, uri=uri, cid=record.cid, source=_text(value, "source", uri)
    )


def entry_record(
    entry: IndexEntry,
    *,
    package: PublishedPackage,
    created: datetime | None = None,
) -> JsonObject:
    """A published version as a record value.

    Parameters
    ----------
    entry : IndexEntry
        The version, with every dependency naming its package's AT-URI.
    package : PublishedPackage
        The package record the version belongs to.
    created : datetime | None
        The ``createdAt`` time; now when ``None``.

    Returns
    -------
    JsonObject
        The record `parse_record` reads back.

    Raises
    ------
    PackageIndexError
        If the entry belongs to another package, or a dependency names no
        package AT-URI.
    """
    if entry.name != package.name:
        raise PackageIndexError(
            f"{entry.name} {entry.version.render()} is not a version of {package.uri}"
        )
    for requirement in entry.dependencies:
        if not requirement.package:
            raise PackageIndexError(
                f"{entry.name} {entry.version.render()} depends on {requirement.name} "
                "without its package's AT-URI; a version record names every "
                "dependency by its publisher's DID"
            )
    return {
        "$type": COLLECTION,
        "package": {"uri": package.uri, "cid": package.cid},
        "name": entry.name,
        "version": entry.version.render(),
        "git": entry.url,
        "commit": entry.commit,
        **({"quivers": entry.quivers} if entry.quivers else {}),
        **({"language": entry.language} if entry.language else {}),
        **({"subdir": entry.subdir} if entry.subdir else {}),
        **({"documentation": entry.documentation} if entry.documentation else {}),
        "dependencies": [
            {
                "package": requirement.package,
                "name": requirement.name,
                "minimum": requirement.minimum.render(),
            }
            for requirement in sorted(entry.dependencies, key=lambda item: item.name)
        ],
        "modules": [
            {"path": module.path, "core": module.core, "interface": module.interface}
            for module in sorted(entry.modules, key=lambda item: item.path)
        ],
        **(
            {
                "workspaces": [
                    {
                        "workspace": workspace.workspace,
                        "name": workspace.name,
                        "minimum": workspace.minimum.render(),
                    }
                    for workspace in sorted(
                        entry.workspaces, key=lambda item: item.workspace
                    )
                ]
            }
            if entry.workspaces
            else {}
        ),
        "data": [
            _data_record(datum)
            for datum in sorted(entry.data, key=lambda item: item.name)
        ],
        "createdAt": _now(created),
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


def _check_type(value: Mapping[str, JsonValue], collection: str, where: str) -> None:
    kind = value.get("$type")
    if kind is not None and kind != collection:
        raise PackageIndexError(f"{where}: a {kind} record, not a {collection}")


def _package_uri(text: str, where: str) -> tuple[str, str]:
    try:
        return split_package_uri(text)
    except ValueError as error:
        raise PackageIndexError(f"{where}: {error}") from error


def parse_record(value: JsonValue, *, where: str, package: str) -> IndexEntry:
    """Read a version record as an index entry.

    Parameters
    ----------
    value : JsonValue
        The record's value.
    where : str
        The record diagnostics name.
    package : str
        The AT-URI of the package the record belongs to.

    Returns
    -------
    IndexEntry
        The entry, every dependency naming its package's AT-URI.

    Raises
    ------
    PackageIndexError
        If the value is not a version record, belongs to another package, or
        names a dependency by anything but a package AT-URI of the same name.
    """
    if not isinstance(value, dict):
        raise PackageIndexError(f"{where}: a record value must be a JSON object")
    _check_type(value, COLLECTION, where)
    reference = value.get("package")
    if not isinstance(reference, dict):
        raise PackageIndexError(
            f"{where}: package must be a strong reference to the package record"
        )
    _text(reference, "cid", f"{where}: package")
    owner = _text(reference, "uri", f"{where}: package")
    if owner != package:
        raise PackageIndexError(f"{where} belongs to {owner}, not to {package}")
    dependencies: list[IndexRequirement] = []
    try:
        version = Version.parse(_text(value, "version", where))
        quivers = (
            constraint(_text(value, "quivers", where)) if "quivers" in value else ""
        )
        for item in _objects(value, "dependencies", where):
            name = _text(item, "name", where)
            uri = _text(item, "package", f"{where}: dependency {name}")
            _did, named = _package_uri(uri, f"{where}: dependency {name}")
            if named != name:
                raise PackageIndexError(
                    f"{where}: dependency {name} names the package {uri}; a "
                    "package is depended on by its own name"
                )
            dependencies.append(
                IndexRequirement(
                    name=name,
                    minimum=parse_requirement(_text(item, "minimum", where)),
                    package=uri,
                )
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
    workspaces: list[IndexWorkspace] = []
    for item in _objects(value, "workspaces", where):
        workspace = _text(item, "workspace", f"{where}: workspace")
        name = _text(item, "name", f"{where}: workspace {workspace}")
        try:
            _did, named = split_workspace_uri(workspace)
            minimum = parse_requirement(
                _text(item, "minimum", f"{where}: workspace {workspace}")
            )
        except (ValueError, VersionError) as error:
            raise PackageIndexError(f"{where}: {error}") from error
        if named != name:
            raise PackageIndexError(
                f"{where}: workspace {name} names the workspace {workspace}; a "
                "workspace is depended on by its own name"
            )
        workspaces.append(
            IndexWorkspace(workspace=workspace, name=name, minimum=minimum)
        )
    try:
        subdir = (
            package_subdir(_text(value, "subdir", where)) if "subdir" in value else ""
        )
    except ManifestError as error:
        raise PackageIndexError(f"{where}: {error}") from error
    return IndexEntry(
        name=_text(value, "name", where),
        version=version,
        url=_text(value, "git", where),
        commit=_text(value, "commit", where),
        documentation=(
            documentation_url(_text(value, "documentation", where))
            if "documentation" in value
            else ""
        ),
        quivers=quivers,
        language=_text(value, "language", where) if "language" in value else "",
        subdir=subdir,
        dependencies=tuple(sorted(dependencies, key=lambda item: item.name)),
        workspaces=tuple(sorted(workspaces, key=lambda item: item.workspace)),
        modules=tuple(sorted(modules, key=lambda item: item.path)),
        data=tuple(sorted(data, key=lambda item: item.name)),
    )


def grant_record(grant: Grant, *, created: datetime | None = None) -> JsonObject:
    """A grant as a record value.

    Parameters
    ----------
    grant : Grant
        The grant.
    created : datetime | None
        The ``createdAt`` time; now when ``None``.

    Returns
    -------
    JsonObject
        The record `parse_grant` reads back.
    """
    return {
        "$type": ENTRY_COLLECTION,
        "name": grant.name,
        "package": grant.package,
        "status": grant.status,
        "createdAt": _now(created),
    }


def parse_grant(value: JsonValue, *, where: str) -> Grant:
    """Read a grant record.

    Parameters
    ----------
    value : JsonValue
        The record's value.
    where : str
        The record diagnostics name.

    Returns
    -------
    Grant
        The grant.

    Raises
    ------
    PackageIndexError
        If the value is not a grant, its status is unknown, or it grants a
        name to a package of another name.
    """
    if not isinstance(value, dict):
        raise PackageIndexError(f"{where}: a record value must be a JSON object")
    _check_type(value, ENTRY_COLLECTION, where)
    name = _text(value, "name", where)
    package = _text(value, "package", where)
    _did, named = _package_uri(package, where)
    if named != name:
        raise PackageIndexError(
            f"{where} grants {name} to {package}; an index grants a package its own "
            "name, the first segment of its module paths"
        )
    try:
        status = grant_status(_text(value, "status", where))
    except ValueError as error:
        raise PackageIndexError(f"{where}: {error}") from error
    return Grant(name=name, package=package, status=status)


class Publisher:
    """The packages one atproto repository publishes.

    Parameters
    ----------
    repository : RecordRepository
        The publisher's repository.
    """

    def __init__(self, repository: RecordRepository) -> None:
        self.repository = repository
        self._versions: dict[str, StoredRecord] | None = None
        self._yanks: dict[str, JsonObject] | None = None

    @classmethod
    def open(cls, actor: str) -> Publisher:
        """Reach a publisher by DID or handle.

        Parameters
        ----------
        actor : str
            The publisher's DID or handle.

        Returns
        -------
        Publisher
            The publisher, on the PDS its DID document names.
        """
        return cls(connect_repository(f"{SCHEME}{actor}"))

    @property
    def did(self) -> str:
        """The publisher's DID.

        Returns
        -------
        str
            The repository's DID.
        """
        return self.repository.did

    def _records(self) -> dict[str, StoredRecord]:
        if self._versions is None:
            self._versions = {
                record.rkey: record
                for record in self.repository.list_records(COLLECTION)
            }
        return self._versions

    def package(self, name: str) -> PublishedPackage | None:
        """The package record of a name.

        Parameters
        ----------
        name : str
            The package's name.

        Returns
        -------
        PublishedPackage | None
            The package, or ``None`` when the publisher has none of that
            name.
        """
        record = self.repository.get_record(PACKAGE_COLLECTION, name)
        if record is None:
            return None
        return parse_package_record(record, did=self.did)

    def versions(self, name: str) -> tuple[Version, ...]:
        """Every published version of a package.

        Parameters
        ----------
        name : str
            The package's name.

        Returns
        -------
        tuple[Version, ...]
            Its versions, ascending.
        """
        found: list[Version] = []
        for rkey in self._records():
            package, _, text = rkey.partition(":")
            if package != name:
                continue
            try:
                found.append(Version.parse(text))
            except VersionError:
                continue
        return tuple(sorted(found, key=Version.key))

    def available(self, name: str) -> tuple[Version, ...]:
        """List the published versions of a package that are available to resolve."""
        if self._yanks is None:
            self._yanks = {}
            for record in self.repository.list_records(YANK_COLLECTION):
                value = record.value
                if isinstance(value, dict) and value.get("$type") == YANK_COLLECTION:
                    self._yanks[record.rkey] = value
        return tuple(
            version
            for version in self.versions(name)
            if not self._is_yanked(name, version)
        )

    def _is_yanked(self, name: str, version: Version) -> bool:
        assert self._yanks is not None
        key = record_key(name, version)
        value = self._yanks.get(key)
        if value is None or value.get("yanked") is not True:
            return False
        record = self._records()[key]
        reference = value.get("version")
        return (
            isinstance(reference, dict)
            and reference.get("uri") == f"{SCHEME}{self.did}/{COLLECTION}/{key}"
            and reference.get("cid") == record.cid
        )

    def yank(self, name: str, version: Version, *, yanked: bool) -> str:
        """Set one published version's availability and return the status record URI."""
        published = self.version(name, version)
        key = record_key(name, version)
        value: JsonObject = {
            "$type": YANK_COLLECTION,
            "version": {"uri": published.uri, "cid": published.cid},
            "yanked": yanked,
            "createdAt": _now(None),
        }
        self.repository.put_record(YANK_COLLECTION, key, value)
        if self._yanks is not None:
            self._yanks[key] = value
        return f"{SCHEME}{self.did}/{YANK_COLLECTION}/{key}"

    def version(self, name: str, version: Version) -> PublishedVersion:
        """One published version.

        Parameters
        ----------
        name : str
            The package's name.
        version : Version
            The version.

        Returns
        -------
        PublishedVersion
            The version's entry, AT-URI, and CID.

        Raises
        ------
        PackageIndexError
            If the publisher has no such version, or its record disagrees
            with its key or names another package.
        """
        rkey = record_key(name, version)
        uri = f"{SCHEME}{self.did}/{COLLECTION}/{rkey}"
        record = self._records().get(rkey)
        if record is None:
            raise PackageIndexError(f"{uri} does not exist")
        entry = parse_record(
            record.value, where=uri, package=package_uri(self.did, name)
        )
        if entry.name != name or entry.version != version:
            raise PackageIndexError(
                f"{uri} describes {entry.name} {entry.version.render()}, not "
                f"{name} {version.render()}"
            )
        return PublishedVersion(entry=entry, uri=uri, cid=record.cid)

    def entry(self, name: str, version: Version) -> IndexEntry:
        """The entry of one published version.

        Parameters
        ----------
        name : str
            The package's name.
        version : Version
            The version.

        Returns
        -------
        IndexEntry
            Its entry.
        """
        return self.version(name, version).entry

    def publish(self, entry: IndexEntry) -> PublishedVersion:
        """Publish a version, creating its package record when it has none.

        Parameters
        ----------
        entry : IndexEntry
            The version, every dependency naming its package's AT-URI.

        Returns
        -------
        PublishedVersion
            The created version record.

        Raises
        ------
        PackageIndexError
            If the publisher already has a record at the version's key.
        """
        rkey = record_key(entry.name, entry.version)
        uri = f"{SCHEME}{self.did}/{COLLECTION}/{rkey}"
        if rkey in self._records() or (
            self.repository.get_record(COLLECTION, rkey) is not None
        ):
            raise PackageIndexError(f"{uri} exists; a published version never changes")
        package = self.package(entry.name)
        if package is None:
            try:
                created = self.repository.create_record(
                    PACKAGE_COLLECTION,
                    entry.name,
                    package_record(entry.name, entry.url),
                )
            except PackageIndexError:
                package = self.package(entry.name)
                if package is None:
                    raise
            else:
                package = parse_package_record(created, did=self.did)
        record = self.repository.create_record(
            COLLECTION, rkey, entry_record(entry, package=package)
        )
        self._records()[rkey] = record
        return PublishedVersion(entry=entry, uri=uri, cid=record.cid)


class AtprotoIndex:
    """A package index: the names one atproto account grants.

    Parameters
    ----------
    name : str
        The index's name in the manifest that names it.
    url : str
        Its ``at://`` URL.
    repository : RecordRepository
        The repository holding its grants.
    """

    def __init__(self, name: str, url: str, repository: RecordRepository) -> None:
        self.name = name
        self.url = url
        self.repository = repository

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

    def _where(self, name: str) -> str:
        return f"index {self.name} ({self.url}): {ENTRY_COLLECTION}/{name}"

    def grant(self, name: str) -> Grant:
        """The index's grant of a name.

        Parameters
        ----------
        name : str
            The package's name.

        Returns
        -------
        Grant
            The grant.

        Raises
        ------
        PackageIndexError
            If the index grants no such name, or its record is malformed.
        """
        where = self._where(name)
        record = self.repository.get_record(ENTRY_COLLECTION, name)
        if record is None:
            raise PackageIndexError(f"index {self.name} ({self.url}) grants no {name}")
        grant = parse_grant(record.value, where=where)
        if grant.name != name:
            raise PackageIndexError(f"{where} grants {grant.name}, not {name}")
        return grant

    def grants(self) -> tuple[Grant, ...]:
        """List the index's grants, by name."""
        grants: list[Grant] = []
        for record in self.repository.list_records(ENTRY_COLLECTION):
            where = self._where(record.rkey)
            grant = parse_grant(record.value, where=where)
            if grant.name != record.rkey:
                raise PackageIndexError(
                    f"{where} grants {grant.name}, not {record.rkey}"
                )
            grants.append(grant)
        return tuple(sorted(grants, key=lambda grant: grant.name))

    def put(self, grant: Grant) -> str:
        """Write a grant, replacing the index's grant of the same name.

        Parameters
        ----------
        grant : Grant
            The grant.

        Returns
        -------
        str
            The grant record's AT-URI.
        """
        self.repository.put_record(ENTRY_COLLECTION, grant.name, grant_record(grant))
        return f"{SCHEME}{self.repository.did}/{ENTRY_COLLECTION}/{grant.name}"


# -- the lairs transport --------------------------------------------------------


_TRANSPORT_MESSAGE = (
    "atproto packages and indexes need lairs: pip install 'quivers[layers]'"
)


def connect_repository(url: str) -> RecordRepository:
    """Reach the repository an account's ``at://`` URL names, for reading.

    Parameters
    ----------
    url : str
        ``at://<did-or-handle>``.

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


def connect_owned_repository(url: str | None = None) -> RecordRepository:
    """Reach the repository an account's ``at://`` URL names, signed in as its owner.

    The account is the one `IDENTIFIER_VARIABLE` and `PASSWORD_VARIABLE`
    name (an app password), else the session ``lairs login`` saved.

    Parameters
    ----------
    url : str
        ``at://<did-or-handle>``.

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
    "AtprotoIndex",
    "Grant",
    "PublishedPackage",
    "PublishedVersion",
    "Publisher",
    "connect_owned_repository",
    "connect_repository",
    "entry_record",
    "grant_record",
    "package_record",
    "parse_grant",
    "parse_package_record",
    "parse_record",
    "record_key",
]
