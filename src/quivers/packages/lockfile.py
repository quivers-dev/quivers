"""The lockfile, ``qvr.lock``: every package of a build, pinned by content.

``qvr lock`` resolves a package's dependencies and writes the result beside
its manifest. The lockfile pins each package of the build to its version,
its source (a directory relative to the root package, a git commit, an index
entry, an atproto version record, or the builtin standard library), and the
content hashes of every module it provides:

* ``core``, the hash of the module's checked declarations
  (`quivers.qiec.content_hash`), which renaming, reformatting, and comments
  leave unchanged;
* ``interface``, the digest of the module's public interface
  (`ModuleInterface.digest`), which its names enter.

The lockfile also pins every data dependency a manifest's ``[data]`` table
declares, the root's under ``[[data]]`` and a dependency's under
``[[package.data]]``, by the BLAKE3 digest of its content: a file's bytes, or
the portable snapshot of a Layers collection (`LayersSnapshot`), which fixes
its records and the lexicon tree that interprets them.

A package published to atproto is locked by its package's AT-URI in DID form
and the CID of its version record, which a build checks, so a rewritten
record is refused. A package from a git index is locked by the index's
repository and, when it belongs to a workspace, the workspace's name. The
atproto facts resolution read are recorded too: each index grant
(``[[grant]]``) of a name to a package or a workspace, the workspace release
that lists each package reached through a workspace's grant (``[[listing]]``),
and each publisher handle's DID (``[[handle]]``), so a locked build resolves to
the same packages after a grant is repointed, a later workspace release
appears, or a handle moves. Each established succession resolution followed between two
publications of one package (``[[succession]]``) is recorded with the
records that established it, and each workspace release a ``[workspaces]``
dependency selected (``[[workspace]]``) with its member names, so a locked
build replays from the lockfile alone after a succession is revoked or a
later workspace release appears.

A fetched package's ``language`` is the language surface its files are written
at. When the running compiler's surface is a later one, the build reads the
package migrated to it (`quivers.packages.surface`): ``surface`` names that
surface, and the package's module hashes are those of the migrated modules.
The commit and the record's CID pin the published files as before, and the
migration is recomputed from them.

A build checks every pin before compiling anything, so a dependency whose
content moved under an unchanged version or commit is refused. The file is
a function of the manifest and the index alone: packages are sorted, paths
are relative to the root package, and nothing about the machine (cache
locations, times) enters it.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.packages.atnames import (
    GrantStatus,
    PackageName,
    grant_status,
    is_name,
    split_package_uri,
)
from quivers.packages.manifest import LOCKFILE_NAME, TomlValue
from quivers.packages.versions import Version, VersionError

LOCK_FORMAT = 6
"""The lockfile layout this module reads and writes."""

type DataKind = Literal["file", "layers"]
"""How a locked data dependency was read."""

type SourceKind = Literal["path", "git", "index", "atproto", "builtin"]
"""How a locked package was found."""


class LockfileError(ValueError):
    """A lockfile that cannot be read, or a build that disagrees with it.

    Its message says what is wrong, naming the package and module.
    """


class LockedModule(dx.Model):
    """The content hashes a lockfile pins for one module.

    Attributes
    ----------
    path : str
        The module's path.
    core : str
        The hash of its checked declarations.
    interface : str
        The digest of its public interface.
    """

    path: str
    core: str
    interface: str


class LockedData(dx.Model):
    """The content pin of one data dependency.

    Attributes
    ----------
    name : str
        The name the manifest's ``[data]`` table gives it.
    source : DataKind
        How it was read.
    location : str
        The file or Lairs dataset directory, relative to its package's
        directory.
    blake3 : str
        The BLAKE3 digest of its content: a file's bytes, or a Layers
        collection's portable snapshot.
    uri : str
        For ``layers``, the collection record's AT-URI.
    revision : str
        For ``layers``, the Lairs repository commit the records were read at.
    schema : str
        For ``layers``, the hash of the lexicon tree the records were
        validated against.
    records : int
        For ``layers``, the number of records in the snapshot.
    """

    name: str
    source: DataKind
    location: str
    blake3: str
    uri: str = ""
    revision: str = ""
    schema: str = ""
    records: int = 0


class LockedPackage(dx.Model):
    """One package of a locked build.

    Attributes
    ----------
    name : str
        The package's name.
    version : Version
        Its version.
    source : SourceKind
        How it was found.
    location : str
        The directory relative to the root package (``path``), the
        repository (``git``), the index's URL (``index``), or the
        package's AT-URI in DID form (``atproto``); empty for the builtin
        package.
    workspace : str
        For ``index``, the workspace the package belongs to, empty for a
        package of no workspace; empty for every other source (an AT-URI
        names the workspace itself).
    commit : str
        The git commit of its source, for ``git``, ``index``, and
        ``atproto``.
    revision : str
        For ``git``, the revision the manifest names (a tag, a branch, or
        a commit), which resolved to ``commit``.
    record : str
        For ``atproto``, the CID of the version record.
    language : str
        For a fetched package, the language surface its files are written at.
    surface : str
        For a fetched package written before the surface of the compiler that
        locked it, that compiler's surface: ``modules`` pins the package's
        modules as migrated to it. Empty for a package read as written.
    dependencies : tuple[str, ...]
        The names of the packages it depends on, sorted.
    modules : tuple[LockedModule, ...]
        Its modules' hashes, by path, as the build reads them.
    data : tuple[LockedData, ...]
        Its data dependencies' pins, by name.
    """

    name: str
    version: Version
    source: SourceKind
    location: str = ""
    commit: str = ""
    revision: str = ""
    record: str = ""
    language: str = ""
    surface: str = ""
    dependencies: tuple[str, ...] = ()
    modules: tuple[LockedModule, ...] = ()
    data: tuple[LockedData, ...] = ()
    workspace: str = ""

    def identity(self) -> PackageName:
        """The package's name, with the workspace its source names.

        Returns
        -------
        PackageName
            The name; without a workspace for a directory, a git repository,
            and the standard library.
        """
        if self.source == "atproto":
            return split_package_uri(self.location)[1]
        return PackageName(member=self.name, workspace=self.workspace)

    def module(self, path: str) -> LockedModule | None:
        """The pin of one module.

        Parameters
        ----------
        path : str
            The module's path.

        Returns
        -------
        LockedModule | None
            Its pin, or ``None`` when the package pins no such module.
        """
        for module in self.modules:
            if module.path == path:
                return module
        return None


class LockedIndex(dx.Model):
    """An index a locked build looked dependencies up in.

    Attributes
    ----------
    name : str
        The index's name in the root manifest.
    url : str
        Its repository.
    commit : str
        The commit of the index the build was resolved against.
    """

    name: str
    url: str
    commit: str


class LockedGrant(dx.Model):
    """An atproto index's grant of a name, as resolution read it.

    Attributes
    ----------
    index : str
        The index's URL, as the manifest that names it writes it.
    name : str
        The granted name: a package's own, or a workspace's.
    subject : str
        The AT-URI, in DID form, of the package or the workspace the index
        grants it to.
    status : GrantStatus
        The grant's status.
    """

    index: str
    name: str
    subject: str
    status: GrantStatus = "active"


class LockedListing(dx.Model):
    """The workspace release that lists a package reached through a workspace.

    A member of a workspace an index grants is official when a release of the
    workspace lists it.

    Attributes
    ----------
    package : str
        The package's AT-URI in DID form.
    release : str
        The workspace release record's AT-URI.
    record : str
        Its CID.
    """

    package: str
    release: str
    record: str


class LockedHandle(dx.Model):
    """A publisher's handle and the DID it resolved to.

    Attributes
    ----------
    handle : str
        The handle a manifest's package reference names.
    did : str
        Its DID when the build was locked.
    """

    handle: str
    did: str


class LockedEvidence(dx.Model):
    """One record that established a succession, pinned by CID.

    Attributes
    ----------
    kind : str
        What the record is: ``endorsement`` (a party's endorsement of the
        claim) or ``attestation`` (a trusted index standing for a party).
    uri : str
        The record's AT-URI.
    record : str
        Its CID.
    """

    kind: str
    uri: str
    record: str


class LockedSuccession(dx.Model):
    """An established succession resolution followed, as the lockfile pins it.

    The claim's carried releases and within-version pairs are not copied:
    the claim's CID pins them.

    Attributes
    ----------
    claim : str
        The succession claim's AT-URI.
    record : str
        The claim's CID.
    predecessor : str
        The predecessor publication's AT-URI.
    successor : str
        The successor publication's AT-URI.
    evidence : tuple[LockedEvidence, ...]
        The records that established it, by URI.
    """

    claim: str
    record: str
    predecessor: str
    successor: str
    evidence: tuple[LockedEvidence, ...] = ()


class LockedWorkspace(dx.Model):
    """A workspace release a ``[workspaces]`` dependency selected.

    Attributes
    ----------
    uri : str
        The workspace record's AT-URI in DID form.
    version : Version
        The selected release.
    record : str
        The CID of the release record.
    members : tuple[str, ...]
        The names of its members, sorted.
    """

    uri: str
    version: Version
    record: str
    members: tuple[str, ...] = ()


class Lockfile(dx.Model):
    """A resolved, pinned build.

    Attributes
    ----------
    root : str
        The root package's name.
    dependencies : tuple[str, ...]
        The root's direct dependencies, sorted.
    indexes : tuple[LockedIndex, ...]
        The indexes resolution read, by name.
    packages : tuple[LockedPackage, ...]
        Every package of the build except the root, by name.
    data : tuple[LockedData, ...]
        The root package's data dependencies' pins, by name.
    grants : tuple[LockedGrant, ...]
        The atproto index grants resolution read, by index and name.
    listings : tuple[LockedListing, ...]
        The release that lists each package reached through a workspace's
        grant, by package.
    handles : tuple[LockedHandle, ...]
        The publisher handles resolution resolved, by handle.
    features : tuple[str, ...] | None
        The root package's selected features, if it declares features.
    selective : bool
        Whether the selected releases can exceed the largest declared minima.
    successions : tuple[LockedSuccession, ...]
        The established successions resolution followed, by claim.
    workspaces : tuple[LockedWorkspace, ...]
        The workspace releases selected, by workspace URI.
    """

    root: str
    dependencies: tuple[str, ...] = ()
    indexes: tuple[LockedIndex, ...] = ()
    packages: tuple[LockedPackage, ...] = ()
    data: tuple[LockedData, ...] = ()
    grants: tuple[LockedGrant, ...] = ()
    handles: tuple[LockedHandle, ...] = ()
    features: tuple[str, ...] | None = None
    selective: bool = False
    successions: tuple[LockedSuccession, ...] = ()
    workspaces: tuple[LockedWorkspace, ...] = ()
    listings: tuple[LockedListing, ...] = ()

    def listing(self, package: str) -> LockedListing | None:
        """The locked listing of a package.

        Parameters
        ----------
        package : str
            The package's AT-URI in DID form.

        Returns
        -------
        LockedListing | None
            The listing, or ``None`` when the build reached the package
            through no workspace's grant.
        """
        for listing in self.listings:
            if listing.package == package:
                return listing
        return None

    def workspace(self, uri: str) -> LockedWorkspace | None:
        """The locked release of a workspace.

        Parameters
        ----------
        uri : str
            The workspace record's AT-URI in DID form.

        Returns
        -------
        LockedWorkspace | None
            The release, or ``None`` when the build selected none.
        """
        for workspace in self.workspaces:
            if workspace.uri == uri:
                return workspace
        return None

    def datum(self, name: str) -> LockedData | None:
        """The pin of one of the root package's data dependencies.

        Parameters
        ----------
        name : str
            The data's name.

        Returns
        -------
        LockedData | None
            The pin, or ``None`` when the root pins no data of that name.
        """
        for datum in self.data:
            if datum.name == name:
                return datum
        return None

    def package(self, name: str) -> LockedPackage | None:
        """The locked package of a name.

        Parameters
        ----------
        name : str
            A package name.

        Returns
        -------
        LockedPackage | None
            The package, or ``None`` when the build has none of that name.
        """
        for package in self.packages:
            if package.name == name:
                return package
        return None

    def grant(self, index: str, name: str) -> LockedGrant | None:
        """The locked grant of a name by an atproto index.

        Parameters
        ----------
        index : str
            The index's URL.
        name : str
            The name.

        Returns
        -------
        LockedGrant | None
            The grant, or ``None`` when resolution read no such grant.
        """
        for grant in self.grants:
            if grant.index == index and grant.name == name:
                return grant
        return None

    def did(self, handle: str) -> str | None:
        """The DID a publisher's handle resolved to.

        Parameters
        ----------
        handle : str
            The handle.

        Returns
        -------
        str | None
            The DID, or ``None`` when resolution resolved no such handle.
        """
        for item in self.handles:
            if item.handle == handle:
                return item.did
        return None

    def index(self, name: str) -> LockedIndex | None:
        """The locked commit of a named index.

        Parameters
        ----------
        name : str
            The index's name.

        Returns
        -------
        LockedIndex | None
            The index, or ``None`` when resolution read no such index.
        """
        for index in self.indexes:
            if index.name == name:
                return index
        return None


def _string(text: str) -> str:
    # A JSON string literal is a TOML basic string: both escape quotes,
    # backslashes, and control characters the same way.
    return json.dumps(text, ensure_ascii=True)


def _strings(items: tuple[str, ...]) -> str:
    return "[" + ", ".join(_string(item) for item in items) + "]"


def data_pin_lines(table: str, datum: LockedData) -> list[str]:
    """A data pin as the lines of a TOML array-of-tables entry.

    Parameters
    ----------
    table : str
        The array's table name, such as ``data`` or ``package.data``.
    datum : LockedData
        The pin.

    Returns
    -------
    list[str]
        The lines, starting with a blank line and the table header.
    """
    lines = [
        "",
        f"[[{table}]]",
        f"name = {_string(datum.name)}",
        f"source = {_string(datum.source)}",
        f"location = {_string(datum.location)}",
    ]
    if datum.source == "layers":
        lines.extend(
            [
                f"uri = {_string(datum.uri)}",
                f"revision = {_string(datum.revision)}",
                f"schema = {_string(datum.schema)}",
                f"records = {datum.records}",
            ]
        )
    lines.append(f"blake3 = {_string(datum.blake3)}")
    return lines


def render_lockfile(lock: Lockfile) -> str:
    """The lockfile as TOML text.

    Parameters
    ----------
    lock : Lockfile
        The lockfile.

    Returns
    -------
    str
        Deterministic TOML: the same lockfile always renders to the same
        bytes.
    """
    lines = [
        "# Written by `qvr lock` from qvr.toml and the package indexes; do not edit.",
        f"lock-version = {LOCK_FORMAT}",
        f"root = {_string(lock.root)}",
        f"dependencies = {_strings(lock.dependencies)}",
    ]
    if lock.selective:
        lines.append("selective = true")
    if lock.features is not None:
        lines.append(f"features = {_strings(lock.features)}")
    for index in sorted(lock.indexes, key=lambda item: item.name):
        lines.extend(
            [
                "",
                "[[index]]",
                f"name = {_string(index.name)}",
                f"url = {_string(index.url)}",
                f"commit = {_string(index.commit)}",
            ]
        )
    for grant in sorted(lock.grants, key=lambda item: (item.index, item.name)):
        lines.extend(
            [
                "",
                "[[grant]]",
                f"index = {_string(grant.index)}",
                f"name = {_string(grant.name)}",
                f"subject = {_string(grant.subject)}",
                f"status = {_string(grant.status)}",
            ]
        )
    for listing in sorted(lock.listings, key=lambda item: item.package):
        lines.extend(
            [
                "",
                "[[listing]]",
                f"package = {_string(listing.package)}",
                f"release = {_string(listing.release)}",
                f"record = {_string(listing.record)}",
            ]
        )
    for handle in sorted(lock.handles, key=lambda item: item.handle):
        lines.extend(
            [
                "",
                "[[handle]]",
                f"handle = {_string(handle.handle)}",
                f"did = {_string(handle.did)}",
            ]
        )
    for succession in sorted(lock.successions, key=lambda item: item.claim):
        lines.extend(
            [
                "",
                "[[succession]]",
                f"claim = {_string(succession.claim)}",
                f"record = {_string(succession.record)}",
                f"predecessor = {_string(succession.predecessor)}",
                f"successor = {_string(succession.successor)}",
            ]
        )
        for evidence in sorted(succession.evidence, key=lambda item: item.uri):
            lines.extend(
                [
                    "",
                    "[[succession.evidence]]",
                    f"kind = {_string(evidence.kind)}",
                    f"uri = {_string(evidence.uri)}",
                    f"record = {_string(evidence.record)}",
                ]
            )
    for workspace in sorted(lock.workspaces, key=lambda item: item.uri):
        lines.extend(
            [
                "",
                "[[workspace]]",
                f"uri = {_string(workspace.uri)}",
                f"version = {_string(workspace.version.render())}",
                f"record = {_string(workspace.record)}",
                f"members = {_strings(tuple(sorted(workspace.members)))}",
            ]
        )
    for datum in sorted(lock.data, key=lambda item: item.name):
        lines.extend(data_pin_lines("data", datum))
    for package in sorted(lock.packages, key=lambda item: item.name):
        lines.extend(
            [
                "",
                "[[package]]",
                f"name = {_string(package.name)}",
                f"version = {_string(package.version.render())}",
                f"source = {_string(package.source)}",
            ]
        )
        if package.location:
            lines.append(f"location = {_string(package.location)}")
        if package.workspace:
            lines.append(f"workspace = {_string(package.workspace)}")
        if package.commit:
            lines.append(f"commit = {_string(package.commit)}")
        if package.revision:
            lines.append(f"rev = {_string(package.revision)}")
        if package.record:
            lines.append(f"record = {_string(package.record)}")
        if package.language:
            lines.append(f"language = {_string(package.language)}")
        if package.surface:
            lines.append(f"surface = {_string(package.surface)}")
        lines.append(f"dependencies = {_strings(package.dependencies)}")
        for module in sorted(package.modules, key=lambda item: item.path):
            lines.extend(
                [
                    "",
                    "[[package.module]]",
                    f"path = {_string(module.path)}",
                    f"core = {_string(module.core)}",
                    f"interface = {_string(module.interface)}",
                ]
            )
        for datum in sorted(package.data, key=lambda item: item.name):
            lines.extend(data_pin_lines("package.data", datum))
    return "\n".join(lines) + "\n"


def _field(table: dict[str, TomlValue], key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str):
        raise LockfileError(f"{where}: {key} must be a string")
    return value


def _names(table: dict[str, TomlValue], key: str, where: str) -> tuple[str, ...]:
    value = table.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise LockfileError(f"{where}: {key} must be a list of names")
    return tuple(str(item) for item in value)


def _tables(
    document: dict[str, TomlValue], key: str, where: str
) -> list[dict[str, TomlValue]]:
    value = document.get(key, [])
    if not isinstance(value, list):
        raise LockfileError(f"{where}: {key} must be an array of tables")
    tables: list[dict[str, TomlValue]] = []
    for item in value:
        if not isinstance(item, dict):
            raise LockfileError(f"{where}: {key} must be an array of tables")
        tables.append(item)
    return tables


def read_data_pin(table: dict[str, TomlValue], where: str) -> LockedData:
    """Read one data pin from its TOML table.

    Parameters
    ----------
    table : dict[str, TomlValue]
        The table `data_pin_lines` wrote.
    where : str
        The file diagnostics name.

    Returns
    -------
    LockedData
        The pin.

    Raises
    ------
    LockfileError
        If the table is not a data pin.
    """
    name = _field(table, "name", f"{where}: data")
    here = f"{where}: data {name}"
    source = _field(table, "source", here)
    if source not in ("file", "layers"):
        raise LockfileError(f"{here}: source {source!r} is not a data source kind")
    location = _field(table, "location", here)
    blake3 = _field(table, "blake3", here)
    if source == "file":
        return LockedData(name=name, source=source, location=location, blake3=blake3)
    records = table.get("records")
    if not isinstance(records, int) or isinstance(records, bool) or records < 0:
        raise LockfileError(f"{here}: records must be a count")
    return LockedData(
        name=name,
        source=source,
        location=location,
        blake3=blake3,
        uri=_field(table, "uri", here),
        revision=_field(table, "revision", here),
        schema=_field(table, "schema", here),
        records=records,
    )


def parse_lockfile(text: str, *, where: str = LOCKFILE_NAME) -> Lockfile:
    """Read a lockfile from its text.

    Parameters
    ----------
    text : str
        The TOML text `render_lockfile` writes.
    where : str
        The file name diagnostics name.

    Returns
    -------
    Lockfile
        The lockfile.

    Raises
    ------
    LockfileError
        If the text is not a lockfile of layout `LOCK_FORMAT`.
    """
    try:
        document: dict[str, TomlValue] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise LockfileError(f"{where}: {error}") from error
    version = document.get("lock-version")
    if version != LOCK_FORMAT or isinstance(version, bool):
        raise LockfileError(
            f"{where}: lock-version is {version}, and this Quivers reads {LOCK_FORMAT}; "
            "run `qvr migrate --manifests` on the package to write its lockfile again"
        )
    grants: list[LockedGrant] = []
    for table in _tables(document, "grant", where):
        here = f"{where}: grant"
        try:
            known = grant_status(_field(table, "status", here))
        except ValueError as error:
            raise LockfileError(f"{here}: {error}") from error
        grants.append(
            LockedGrant(
                index=_field(table, "index", here),
                name=_field(table, "name", here),
                subject=_field(table, "subject", here),
                status=known,
            )
        )
    listings = tuple(
        LockedListing(
            package=_field(table, "package", f"{where}: listing"),
            release=_field(table, "release", f"{where}: listing"),
            record=_field(table, "record", f"{where}: listing"),
        )
        for table in _tables(document, "listing", where)
    )
    handles = tuple(
        LockedHandle(
            handle=_field(table, "handle", f"{where}: handle"),
            did=_field(table, "did", f"{where}: handle"),
        )
        for table in _tables(document, "handle", where)
    )
    indexes = tuple(
        LockedIndex(
            name=_field(table, "name", f"{where}: index"),
            url=_field(table, "url", f"{where}: index"),
            commit=_field(table, "commit", f"{where}: index"),
        )
        for table in _tables(document, "index", where)
    )
    packages: list[LockedPackage] = []
    for table in _tables(document, "package", where):
        name = _field(table, "name", f"{where}: package")
        here = f"{where}: package {name}"
        source = _field(table, "source", here)
        if source not in ("path", "git", "index", "atproto", "builtin"):
            raise LockfileError(f"{here}: source {source!r} is not a source kind")
        try:
            version = Version.parse(_field(table, "version", here))
        except VersionError as error:
            raise LockfileError(f"{here}: {error}") from error
        modules = tuple(
            LockedModule(
                path=_field(module, "path", here),
                core=_field(module, "core", here),
                interface=_field(module, "interface", here),
            )
            for module in _tables(table, "module", here)
        )
        location = table.get("location", "")
        commit = table.get("commit", "")
        revision = table.get("rev", "")
        record = table.get("record", "")
        language = table.get("language", "")
        surface = table.get("surface", "")
        workspace = table.get("workspace", "")
        if not isinstance(workspace, str) or (workspace and not is_name(workspace)):
            raise LockfileError(f"{here}: workspace must be a workspace's name")
        if workspace and source != "index":
            raise LockfileError(
                f"{here}: only a package from a git index records its workspace"
            )
        if not isinstance(location, str):
            raise LockfileError(f"{here}: location must be a string")
        if not isinstance(commit, str):
            raise LockfileError(f"{here}: commit must be a string")
        if not isinstance(revision, str):
            raise LockfileError(f"{here}: rev must be a string")
        if not isinstance(record, str):
            raise LockfileError(f"{here}: record must be a string")
        if not isinstance(language, str):
            raise LockfileError(f"{here}: language must be a string")
        if not isinstance(surface, str):
            raise LockfileError(f"{here}: surface must be a string")
        if (source == "atproto") != bool(record):
            raise LockfileError(
                f"{here}: an atproto package, and only one, records its version "
                "record's CID"
            )
        packages.append(
            LockedPackage(
                name=name,
                version=version,
                source=source,
                location=location,
                workspace=workspace,
                commit=commit,
                revision=revision,
                record=record,
                language=language,
                surface=surface,
                dependencies=_names(table, "dependencies", here),
                modules=modules,
                data=tuple(
                    read_data_pin(datum, here) for datum in _tables(table, "data", here)
                ),
            )
        )
    selective = document.get("selective", False)
    if not isinstance(selective, bool):
        raise LockfileError(f"{where}: selective must be a boolean")
    successions = tuple(
        _read_succession(table, f"{where}: succession")
        for table in _tables(document, "succession", where)
    )
    workspaces = tuple(
        _read_workspace(table, f"{where}: workspace")
        for table in _tables(document, "workspace", where)
    )
    return Lockfile(
        successions=successions,
        workspaces=workspaces,
        root=_field(document, "root", where),
        dependencies=_names(document, "dependencies", where),
        indexes=indexes,
        packages=tuple(packages),
        data=tuple(
            read_data_pin(datum, where) for datum in _tables(document, "data", where)
        ),
        grants=tuple(grants),
        listings=listings,
        handles=handles,
        selective=selective,
        features=_names(document, "features", where)
        if "features" in document
        else None,
    )


def _read_succession(table: dict[str, TomlValue], where: str) -> LockedSuccession:
    claim = _field(table, "claim", where)
    here = f"{where} {claim}"
    evidence = tuple(
        LockedEvidence(
            kind=_field(item, "kind", f"{here}: evidence"),
            uri=_field(item, "uri", f"{here}: evidence"),
            record=_field(item, "record", f"{here}: evidence"),
        )
        for item in _tables(table, "evidence", here)
    )
    return LockedSuccession(
        claim=claim,
        record=_field(table, "record", here),
        predecessor=_field(table, "predecessor", here),
        successor=_field(table, "successor", here),
        evidence=evidence,
    )


def _read_workspace(table: dict[str, TomlValue], where: str) -> LockedWorkspace:
    uri = _field(table, "uri", where)
    here = f"{where} {uri}"
    try:
        version = Version.parse(_field(table, "version", here))
    except VersionError as error:
        raise LockfileError(f"{here}: {error}") from error
    return LockedWorkspace(
        uri=uri,
        version=version,
        record=_field(table, "record", here),
        members=_names(table, "members", here),
    )


def read_lockfile(directory: Path) -> Lockfile | None:
    """The lockfile beside a manifest, if there is one.

    Parameters
    ----------
    directory : Path
        The root package's directory.

    Returns
    -------
    Lockfile | None
        The lockfile, or ``None`` when the package has not been locked.

    Raises
    ------
    LockfileError
        If the lockfile exists and is malformed.
    """
    path = directory / LOCKFILE_NAME
    if not path.is_file():
        return None
    return parse_lockfile(path.read_text(encoding="utf-8"), where=str(path))


__all__ = [
    "DataKind",
    "LOCK_FORMAT",
    "LockedData",
    "LockedEvidence",
    "LockedGrant",
    "LockedHandle",
    "LockedIndex",
    "LockedListing",
    "LockedModule",
    "LockedPackage",
    "LockedSuccession",
    "LockedWorkspace",
    "Lockfile",
    "LockfileError",
    "SourceKind",
    "parse_lockfile",
    "read_lockfile",
    "render_lockfile",
]
