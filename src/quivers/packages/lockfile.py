"""The lockfile, ``qvr.lock``: every package of a build, pinned by content.

``qvr lock`` resolves a package's dependencies and writes the result beside
its manifest. The lockfile pins each package of the build to its version,
its source (a directory relative to the root package, a git commit, an index
entry, or the builtin standard library), and the content hashes of every
module it provides:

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

from quivers.packages.manifest import LOCKFILE_NAME, TomlValue
from quivers.packages.versions import Version, VersionError

LOCK_FORMAT = 2
"""The newest lockfile layout this module reads and writes.

Layout 2 adds data pins. A lockfile with no data pins is written in layout 1,
which every reader understands; one with data pins is written in layout 2, so
a reader that predates data pins refuses it rather than skipping them.
"""

_READABLE_FORMATS = (1, 2)

type DataKind = Literal["file", "layers"]
"""How a locked data dependency was read."""

type SourceKind = Literal["path", "git", "index", "builtin"]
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
        repository (``git``), or the index's name (``index``); empty for
        the builtin package.
    commit : str
        The git commit of its source, for ``git`` and ``index``.
    revision : str
        For ``git``, the revision the manifest names (a tag, a branch, or
        a commit), which resolved to ``commit``.
    dependencies : tuple[str, ...]
        The names of the packages it depends on, sorted.
    modules : tuple[LockedModule, ...]
        Its modules' hashes, by path.
    data : tuple[LockedData, ...]
        Its data dependencies' pins, by name.
    """

    name: str
    version: Version
    source: SourceKind
    location: str = ""
    commit: str = ""
    revision: str = ""
    dependencies: tuple[str, ...] = ()
    modules: tuple[LockedModule, ...] = ()
    data: tuple[LockedData, ...] = ()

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
    """

    root: str
    dependencies: tuple[str, ...] = ()
    indexes: tuple[LockedIndex, ...] = ()
    packages: tuple[LockedPackage, ...] = ()
    data: tuple[LockedData, ...] = ()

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
    has_data = bool(lock.data) or any(package.data for package in lock.packages)
    lines = [
        "# Written by `qvr lock` from qvr.toml and the package indexes; do not edit.",
        f"lock-version = {LOCK_FORMAT if has_data else 1}",
        f"root = {_string(lock.root)}",
        f"dependencies = {_strings(lock.dependencies)}",
    ]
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
        if package.commit:
            lines.append(f"commit = {_string(package.commit)}")
        if package.revision:
            lines.append(f"rev = {_string(package.revision)}")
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
        If the text is not a lockfile of this layout.
    """
    try:
        document: dict[str, TomlValue] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise LockfileError(f"{where}: {error}") from error
    version = document.get("lock-version")
    if version not in _READABLE_FORMATS or isinstance(version, bool):
        raise LockfileError(
            f"{where}: lock-version must be one of "
            + ", ".join(str(item) for item in _READABLE_FORMATS)
            + "; run `qvr lock` to write the lockfile again"
        )
    if version == 1 and (
        "data" in document
        or any("data" in table for table in _tables(document, "package", where))
    ):
        raise LockfileError(
            f"{where}: a lock-version 1 lockfile pins no data; run `qvr lock` "
            "to write the lockfile again"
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
        if source not in ("path", "git", "index", "builtin"):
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
        if not all(isinstance(item, str) for item in (location, commit, revision)):
            raise LockfileError(f"{here}: location, commit, and rev must be strings")
        assert isinstance(location, str)
        assert isinstance(commit, str)
        assert isinstance(revision, str)
        packages.append(
            LockedPackage(
                name=name,
                version=version,
                source=source,
                location=location,
                commit=commit,
                revision=revision,
                dependencies=_names(table, "dependencies", here),
                modules=modules,
                data=tuple(
                    read_data_pin(datum, here) for datum in _tables(table, "data", here)
                ),
            )
        )
    return Lockfile(
        root=_field(document, "root", where),
        dependencies=_names(document, "dependencies", where),
        indexes=indexes,
        packages=tuple(packages),
        data=tuple(
            read_data_pin(datum, where) for datum in _tables(document, "data", where)
        ),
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
    "LockedIndex",
    "LockedModule",
    "LockedPackage",
    "Lockfile",
    "LockfileError",
    "SourceKind",
    "parse_lockfile",
    "read_lockfile",
    "render_lockfile",
]
