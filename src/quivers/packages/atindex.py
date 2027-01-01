"""Packages and package indexes as atproto records.

A package published to atproto lives in its publisher's repository. Its
identity is the publisher's DID and its name
(`quivers.packages.atnames.PackageName`): the record
``dev.quivers.package.package/<workspace>.<member>`` (`PACKAGE_COLLECTION`),
or ``.../<name>`` for a standalone package, is the package, and nobody
else can publish under that DID::

    at://did:plc:abc123/dev.quivers.package.package/logics.worlds

A member's package record names the record of its workspace, in the same
repository (`quivers.packages.atworkspace`). Each published version is one
record of `COLLECTION` in the repository, under the package's key, a colon,
and the version. It carries what a git
index entry carries (see `quivers.packages.index`): the repository and commit
of the version's source, the content hashes of its modules, and the pins of
its data. It names its package by strong reference (AT-URI and CID), and
each dependency by the depended-on package's AT-URI in DID form, so a
version resolves from the publisher's repository alone::

    {
      "$type": "dev.quivers.package.version",
      "package": {"uri": "at://did:plc:abc123/dev.quivers.package.package/logics.worlds", "cid": "bafy..."},
      "name": "worlds",
      "version": "1.2.0",
      "git": "https://example.org/worlds.git",
      "commit": "3f0c...e1",
      "dependencies": [{"package": "at://did:plc:def456/dev.quivers.package.package/logics.frames", "name": "frames", "minimum": "1.0.0"}],
      "modules": [{"path": "worlds.boolean", "core": "9a1f...", "interface": "51c0..."}],
      "data": [{"name": "norms", "source": "file", "location": "data/norms.csv", "blake3": "7c2e..."}],
      "createdAt": "2026-12-09T14:00:00Z"
    }

An index is any account that grants names. A workspace is granted its name
by one ``dev.quivers.index.workspaceEntry/<name>`` record
(`WORKSPACE_ENTRY_COLLECTION`), and every package a release of the workspace
lists is then official under ``<workspace>/<member>``. A package of no
workspace is granted its name by one ``dev.quivers.index.entry/<name>``
record (`ENTRY_COLLECTION`). Each names the granted record's AT-URI and the
grant's status, and a name is granted to a package or to a workspace, never
to both. A manifest reaches a
package through an index, or names it directly by its publisher::

    [indexes]
    main = "at://index.example"

    [dependencies]
    counts = { version = "1.4.0", index = "main" }
    worlds = { version = "1.2.0", package = "@alice.example/logics/worlds" }

A grant names a package or a workspace by its own name. The status says where the grant stands
(`GRANT_STATUSES`); resolution follows the granted record whatever the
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
from datetime import datetime
from typing import Literal

import didactic.api as dx

from quivers.packages._runtime import constraint
from quivers.packages.atnames import (
    DISCOVERY_ANCHOR,
    COLLECTION,
    ENTRY_COLLECTION,
    PACKAGE_COLLECTION,
    SCHEME,
    WORKSPACE_ENTRY_COLLECTION,
    YANK_COLLECTION,
    GrantStatus,
    PackageName,
    grant_status,
    package_name_of_key,
    package_uri,
    split_package_uri,
    split_version_key,
)
from quivers.packages.atrepo import (
    JsonObject,
    JsonValue,
    RecordRepository,
    StoredRecord,
    record_time,
)
from quivers.packages.atworkspace import WorkspacePublisher, split_workspace_uri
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


def record_key(name: PackageName, version: Version) -> str:
    """The record key of a published version.

    Parameters
    ----------
    name : PackageName
        The package.
    version : Version
        The version.

    Returns
    -------
    str
        ``<workspace>.<member>:<version>``, or ``<name>:<version>`` for a
        standalone package: a valid atproto record key since names are
        ``[a-z_][a-z0-9_]*`` and versions ``N.N.N``.
    """
    return f"{name.key()}:{version.render()}"


class PublishedPackage(dx.Model):
    """A package record in its publisher's repository.

    Attributes
    ----------
    name : PackageName
        The package's name, with its workspace.
    uri : str
        The record's AT-URI in DID form, the package's identity.
    cid : str
        The record's CID.
    source : str
        The repository its versions' sources are published from.
    """

    name: PackageName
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


type GrantKind = Literal["package", "workspace"]
"""What an index grants a name to."""

_GRANT_COLLECTIONS: dict[GrantKind, str] = {
    "package": ENTRY_COLLECTION,
    "workspace": WORKSPACE_ENTRY_COLLECTION,
}
"""The collection holding the grants of each kind; the kind is also the record's
field naming the granted record."""


def _granted_subject(uri: str) -> tuple[GrantKind, str]:
    """What kind of record a granted AT-URI names, and the name it is granted.

    Parameters
    ----------
    uri : str
        A package's or a workspace's AT-URI in DID form.

    Returns
    -------
    tuple[GrantKind, str]
        The kind and the record's own name.

    Raises
    ------
    ValueError
        If the URI names neither, or names a package of a workspace, which is
        official through the workspace's grant.
    """
    if f"/{PACKAGE_COLLECTION}/" not in uri:
        return "workspace", split_workspace_uri(uri)[1]
    _did, name = split_package_uri(uri)
    if name.workspace:
        raise ValueError(
            f"{uri} belongs to the workspace {name.workspace}; an index grants the "
            "workspace its name, not its members theirs"
        )
    return "package", name.member


class Grant(dx.Model):
    """An index's grant of a name to a standalone package or to a workspace.

    Attributes
    ----------
    name : str
        The name, the record key of the grant and the own name of what it is
        granted to.
    subject : str
        The AT-URI, in DID form, of the package or the workspace.
    status : GrantStatus
        Where the grant stands: ``active``, ``deprecated`` (resolution
        follows it, and ``qvr lock`` reports it), or ``transferred`` (the
        name was granted before an established succession joined the
        subject to another publication).
    """

    name: str
    subject: str
    status: GrantStatus = "active"

    def kind(self) -> GrantKind:
        """Whether the name is granted to a package or to a workspace.

        Returns
        -------
        GrantKind
            The kind, read from the subject's URI.

        Raises
        ------
        ValueError
            If the subject is neither a standalone package nor a
            workspace.
        """
        return _granted_subject(self.subject)[0]


def package_record(
    name: PackageName,
    source: str,
    *,
    workspace: str = "",
    created: datetime | None = None,
) -> JsonObject:
    """A package as a record value.

    Parameters
    ----------
    name : PackageName
        The package's name.
    source : str
        The repository its versions' sources are published from.
    workspace : str
        The AT-URI of the workspace record the package belongs to, in the
        same repository; empty exactly when the name has no workspace.
    created : datetime | None
        The ``createdAt`` time; now when ``None``.

    Returns
    -------
    JsonObject
        The record `parse_package_record` reads back.

    Raises
    ------
    PackageIndexError
        If the workspace record is not the one the name needs.
    """
    _check_workspace(name, workspace, name.render())
    return {
        "$type": PACKAGE_COLLECTION,
        "registry": DISCOVERY_ANCHOR,
        "name": name.member,
        **({"workspace": workspace} if workspace else {}),
        "source": source,
        "createdAt": record_time(created),
    }


def _check_workspace(name: PackageName, workspace: str, where: str) -> None:
    """Refuse a package record whose workspace disagrees with its name.

    Parameters
    ----------
    name : PackageName
        The package's name.
    workspace : str
        The workspace record's AT-URI, or empty for none.
    where : str
        The record diagnostics name.

    Raises
    ------
    PackageIndexError
        If one has a workspace and the other none, or they name two.
    """
    if not workspace:
        if name.workspace:
            raise PackageIndexError(
                f"{where} belongs to the workspace {name.workspace}, but its record "
                "names no workspace record"
            )
        return
    try:
        _did, named = split_workspace_uri(workspace)
    except ValueError as error:
        raise PackageIndexError(f"{where}: {error}") from error
    if named != name.workspace:
        raise PackageIndexError(
            f"{where} names the workspace record {workspace}, but its key "
            + (
                f"names the workspace {name.workspace}"
                if name.workspace
                else "names no workspace"
            )
        )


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
        If the value is not a package record, its key is not a package's,
        or it names a package, or a workspace record of this repository,
        other than the ones its key names.
    """
    uri = f"{SCHEME}{did}/{PACKAGE_COLLECTION}/{record.rkey}"
    try:
        name = package_name_of_key(record.rkey)
    except ValueError as error:
        raise PackageIndexError(f"{uri}: {error}") from error
    value = record.value
    if not isinstance(value, dict):
        raise PackageIndexError(f"{uri}: a record value must be a JSON object")
    _check_type(value, PACKAGE_COLLECTION, uri)
    member = _text(value, "name", uri)
    if member != name.member:
        raise PackageIndexError(
            f"{uri} names the package {member}; a package record is keyed by its name, "
            "after its workspace's"
        )
    workspace = _text(value, "workspace", uri) if "workspace" in value else ""
    _check_workspace(name, workspace, uri)
    if workspace and split_workspace_uri(workspace)[0] != did:
        raise PackageIndexError(
            f"{uri} names the workspace record {workspace} of another repository"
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
        package AT-URI or the AT-URI of another package.
    """
    if entry.identity() != package.name:
        raise PackageIndexError(
            f"{entry.identity().render()} {entry.version.render()} is not a version "
            f"of {package.uri}"
        )
    for requirement in entry.dependencies:
        if not requirement.package:
            raise PackageIndexError(
                f"{entry.identity().render()} {entry.version.render()} depends on "
                f"{requirement.name} "
                "without its package's AT-URI; a version record names every "
                "dependency by its publisher's DID"
            )
        where = (
            f"{entry.identity().render()} {entry.version.render()}: dependency "
            f"{requirement.name}"
        )
        named = _package_uri(requirement.package, where)[1]
        if named != requirement.identity():
            raise PackageIndexError(
                f"{where} is {requirement.identity().render()}, but names the package "
                f"{requirement.package}"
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
        "createdAt": record_time(created),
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


def _package_uri(text: str, where: str) -> tuple[str, PackageName]:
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
        The entry, every dependency naming its package's AT-URI. The
        workspaces of the package and of each dependency are the ones their
        AT-URIs name.

    Raises
    ------
    PackageIndexError
        If the value is not a version record, belongs to another package,
        has another name than its package, or names a dependency by anything
        but the AT-URI of a package of the same member name.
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
    _owner, identity = _package_uri(owner, where)
    member = _text(value, "name", where)
    if member != identity.member:
        raise PackageIndexError(f"{where} names the package {member}, not {owner}")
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
            if named.member != name:
                raise PackageIndexError(
                    f"{where}: dependency {name} names the package {uri}; a "
                    "package is depended on by its own name"
                )
            dependencies.append(
                IndexRequirement(
                    name=name,
                    minimum=parse_requirement(_text(item, "minimum", where)),
                    package=uri,
                    workspace=named.workspace,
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
        name=identity.member,
        workspace=identity.workspace,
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
        The record `parse_grant` reads back, of the collection for what the
        name is granted to.

    Raises
    ------
    PackageIndexError
        If the subject is neither a standalone package nor a workspace,
        or has another name.
    """
    kind = _check_grant(grant.name, grant.subject, "the grant")
    return {
        "$type": _GRANT_COLLECTIONS[kind],
        "name": grant.name,
        kind: grant.subject,
        "status": grant.status,
        "createdAt": record_time(created),
    }


def _check_grant(name: str, subject: str, where: str) -> GrantKind:
    """Refuse a grant of a name to anything but what bears it.

    Parameters
    ----------
    name : str
        The granted name.
    subject : str
        The granted AT-URI.
    where : str
        The record diagnostics name.

    Returns
    -------
    GrantKind
        What the name is granted to.

    Raises
    ------
    PackageIndexError
        If the subject is neither a standalone package nor a workspace,
        or has another name.
    """
    try:
        kind, named = _granted_subject(subject)
    except ValueError as error:
        raise PackageIndexError(f"{where}: {error}") from error
    if named != name:
        raise PackageIndexError(
            f"{where} grants {name} to {subject}; an index grants a {kind} its own name"
        )
    return kind


def parse_grant(value: JsonValue, *, where: str, kind: GrantKind) -> Grant:
    """Read a grant record.

    Parameters
    ----------
    value : JsonValue
        The record's value.
    where : str
        The record diagnostics name.
    kind : GrantKind
        What the record's collection grants names to.

    Returns
    -------
    Grant
        The grant.

    Raises
    ------
    PackageIndexError
        If the value is not a grant of that kind, its status is unknown, or
        it grants a name to a record of another name or to a package of a
        workspace.
    """
    if not isinstance(value, dict):
        raise PackageIndexError(f"{where}: a record value must be a JSON object")
    _check_type(value, _GRANT_COLLECTIONS[kind], where)
    name = _text(value, "name", where)
    subject = _text(value, kind, where)
    if _check_grant(name, subject, where) != kind:
        raise PackageIndexError(f"{where}: {subject} is not a {kind}'s AT-URI")
    try:
        status = grant_status(_text(value, "status", where))
    except ValueError as error:
        raise PackageIndexError(f"{where}: {error}") from error
    return Grant(name=name, subject=subject, status=status)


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

    def package(self, name: PackageName) -> PublishedPackage | None:
        """The package record of a name.

        Parameters
        ----------
        name : PackageName
            The package's name.

        Returns
        -------
        PublishedPackage | None
            The package, or ``None`` when the publisher has none of that
            name.
        """
        record = self.repository.get_record(PACKAGE_COLLECTION, name.key())
        if record is None:
            return None
        return parse_package_record(record, did=self.did)

    def versions(self, name: PackageName) -> tuple[Version, ...]:
        """Every published version of a package.

        Parameters
        ----------
        name : PackageName
            The package's name.

        Returns
        -------
        tuple[Version, ...]
            Its versions, ascending. A record whose key is not a version's
            is a version of no package.
        """
        found: list[Version] = []
        for rkey in self._records():
            try:
                package, text = split_version_key(rkey)
                version = Version.parse(text)
            except ValueError:
                continue
            if package == name:
                found.append(version)
        return tuple(sorted(found, key=Version.key))

    def available(self, name: PackageName) -> tuple[Version, ...]:
        """List the published versions of a package that are available to resolve.

        Parameters
        ----------
        name : PackageName
            The package's name.

        Returns
        -------
        tuple[Version, ...]
            The versions that are not yanked, ascending.
        """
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

    def _is_yanked(self, name: PackageName, version: Version) -> bool:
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

    def yank(self, name: PackageName, version: Version, *, yanked: bool) -> str:
        """Set one published version's availability.

        Parameters
        ----------
        name : PackageName
            The package's name.
        version : Version
            The version.
        yanked : bool
            Whether to withdraw it from new resolutions or to restore it.

        Returns
        -------
        str
            The status record's AT-URI.

        Raises
        ------
        PackageIndexError
            If the publisher has no such version, or cannot write the record.
        """
        published = self.version(name, version)
        key = record_key(name, version)
        value: JsonObject = {
            "$type": YANK_COLLECTION,
            "version": {"uri": published.uri, "cid": published.cid},
            "yanked": yanked,
            "createdAt": record_time(),
        }
        self.repository.put_record(YANK_COLLECTION, key, value)
        if self._yanks is not None:
            self._yanks[key] = value
        return f"{SCHEME}{self.did}/{YANK_COLLECTION}/{key}"

    def version(self, name: PackageName, version: Version) -> PublishedVersion:
        """One published version.

        Parameters
        ----------
        name : PackageName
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
        if entry.version != version:
            raise PackageIndexError(
                f"{uri} describes {entry.identity().render()} "
                f"{entry.version.render()}, not {name.render()} {version.render()}"
            )
        return PublishedVersion(entry=entry, uri=uri, cid=record.cid)

    def entry(self, name: PackageName, version: Version) -> IndexEntry:
        """The entry of one published version.

        Parameters
        ----------
        name : PackageName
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

        The package record of a member names its workspace's record, which is
        created first when the publisher has none.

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
        name = entry.identity()
        rkey = record_key(name, entry.version)
        uri = f"{SCHEME}{self.did}/{COLLECTION}/{rkey}"
        if rkey in self._records() or (
            self.repository.get_record(COLLECTION, rkey) is not None
        ):
            raise PackageIndexError(f"{uri} exists; a published version never changes")
        package = self.package(name)
        if package is None:
            workspace = (
                WorkspacePublisher(self.repository)
                .establish(name.workspace, entry.url)
                .uri
                if name.workspace
                else ""
            )
            try:
                created = self.repository.create_record(
                    PACKAGE_COLLECTION,
                    name.key(),
                    package_record(name, entry.url, workspace=workspace),
                )
            except PackageIndexError:
                package = self.package(name)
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
    """A package index: the names one atproto account grants to packages and workspaces.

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

    def _found(self, name: str, kind: GrantKind) -> Grant | None:
        """The index's grant of a name to one kind of record.

        Parameters
        ----------
        name : str
            The name.
        kind : GrantKind
            What it is granted to.

        Returns
        -------
        Grant | None
            The grant, or ``None`` when the index has none of that kind.

        Raises
        ------
        PackageIndexError
            If the grant record is malformed or has another name.
        """
        record = self.repository.get_record(_GRANT_COLLECTIONS[kind], name)
        return None if record is None else self._read(record, kind)

    def _read(self, record: StoredRecord, kind: GrantKind) -> Grant:
        """Read a grant record and check its key.

        Parameters
        ----------
        record : StoredRecord
            The record.
        kind : GrantKind
            What its collection grants names to.

        Returns
        -------
        Grant
            The grant.

        Raises
        ------
        PackageIndexError
            If the record is malformed or grants another name than its key.
        """
        where = (
            f"index {self.name} ({self.url}): {_GRANT_COLLECTIONS[kind]}/{record.rkey}"
        )
        grant = parse_grant(record.value, where=where, kind=kind)
        if grant.name != record.rkey:
            raise PackageIndexError(f"{where} grants {grant.name}, not {record.rkey}")
        return grant

    def held(self, name: str) -> Grant | None:
        """The index's grant of a name, to whatever it grants it to.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        Grant | None
            The grant, or ``None`` when the name is free.

        Raises
        ------
        PackageIndexError
            If the grant record is malformed or has another name.
        """
        for kind in _GRANT_COLLECTIONS:
            found = self._found(name, kind)
            if found is not None:
                return found
        return None

    def grant(self, name: str) -> Grant:
        """The index's grant of a name to a standalone package.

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
            If the index grants no package the name, saying so when a
            workspace has it, or its record is malformed.
        """
        grant = self._found(name, "package")
        if grant is not None:
            return grant
        if self._found(name, "workspace") is not None:
            raise PackageIndexError(
                f"index {self.name} ({self.url}) grants {name} to a workspace, not to "
                f"a package: name one of its members, {name}/<member>, or the whole "
                f"workspace with --workspace {name}"
            )
        raise PackageIndexError(f"index {self.name} ({self.url}) grants no {name}")

    def workspace_grant(self, name: str) -> Grant:
        """The index's grant of a name to a workspace.

        Parameters
        ----------
        name : str
            The workspace's name.

        Returns
        -------
        Grant
            The grant.

        Raises
        ------
        PackageIndexError
            If the index grants no workspace the name, saying so when a
            package has it, or its record is malformed.
        """
        grant = self._found(name, "workspace")
        if grant is not None:
            return grant
        if self._found(name, "package") is not None:
            raise PackageIndexError(
                f"index {self.name} ({self.url}) grants {name} to a standalone "
                "package, not to a workspace"
            )
        raise PackageIndexError(
            f"index {self.name} ({self.url}) grants no workspace {name}"
        )

    def grants(self) -> tuple[Grant, ...]:
        """List the index's grants to packages and to workspaces.

        Returns
        -------
        tuple[Grant, ...]
            The grants, by name.

        Raises
        ------
        PackageIndexError
            If a grant record is malformed.
        """
        grants = [
            self._read(record, kind)
            for kind, collection in _GRANT_COLLECTIONS.items()
            for record in self.repository.list_records(collection)
        ]
        return tuple(sorted(grants, key=lambda grant: grant.name))

    def put(self, grant: Grant) -> str:
        """Write a grant, replacing the index's grant of the same name and kind.

        Parameters
        ----------
        grant : Grant
            The grant.

        Returns
        -------
        str
            The grant record's AT-URI.

        Raises
        ------
        PackageIndexError
            If the grant is malformed, or the index grants the name to a
            record of the other kind.
        """
        value = grant_record(grant)
        kind = grant.kind()
        for other in _GRANT_COLLECTIONS:
            held = self._found(grant.name, other) if other != kind else None
            if held is not None:
                raise PackageIndexError(
                    f"index {self.name} ({self.url}) grants {grant.name} to the "
                    f"{other} {held.subject}; a name is granted to a package or to a "
                    "workspace, not to both"
                )
        collection = _GRANT_COLLECTIONS[kind]
        self.repository.put_record(collection, grant.name, value)
        return f"{SCHEME}{self.repository.did}/{collection}/{grant.name}"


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
    "GrantKind",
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
