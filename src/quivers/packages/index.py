"""Package indexes: git repositories of package metadata.

An index needs no service. It is a git repository with one file per
published version, ``<name>/<version>.toml``::

    [package]
    name = "worlds"
    version = "1.2.0"
    git = "https://example.org/worlds.git"
    commit = "3f0c...e1"

    [dependencies]
    logic = "1.0.0"

    [[module]]
    path = "worlds.boolean"
    core = "9a1f..."
    interface = "51c0..."

    [[data]]
    name = "norms"
    source = "file"
    location = "data/norms.csv"
    blake3 = "7c2e..."

The entry says where the version's source is (a repository and a commit),
which packages of the same index it depends on (each with the minimum
version it was built against), the content hashes of the modules it
provides, and the pins of the data it declares, all of which every build
checks. Resolution reads an index at one
commit, which the lockfile records, so the same manifest and index commit
resolve to the same build anywhere.
"""

from __future__ import annotations

import json
import tomllib
from urllib.parse import urlsplit

import didactic.api as dx

from quivers.packages.git import GitCache
from quivers.packages.lockfile import (
    LockedData,
    LockedModule,
    LockfileError,
    data_pin_lines,
    read_data_pin,
)
from quivers.packages._runtime import constraint
from quivers.packages.manifest import ManifestError, TomlValue, package_subdir
from quivers.packages.versions import Version, VersionError, parse_requirement


class PackageIndexError(ValueError):
    """An index entry that is malformed or missing.

    Its message says what is wrong, naming the index and the entry.
    """


class IndexRequirement(dx.Model):
    """A dependency of a published version on another package.

    Attributes
    ----------
    name : str
        The package.
    minimum : Version
        The version it was built against.
    package : str
        For a version published as an atproto record, the depended-on
        package's AT-URI in DID form
        (`quivers.packages.atrepo.package_uri`); empty in a git index, whose
        versions depend on packages of the same index.
    """

    name: str
    minimum: Version
    package: str = ""


class IndexWorkspace(dx.Model):
    """A dependency of a published version on every member of a workspace.

    Attributes
    ----------
    workspace : str
        The workspace record's AT-URI in DID form.
    name : str
        The workspace's name.
    minimum : Version
        The workspace release it was built against.
    """

    workspace: str
    name: str
    minimum: Version


class IndexEntry(dx.Model):
    """One published version of a package.

    Attributes
    ----------
    name : str
        The package.
    version : Version
        The version.
    quivers : str
        Runtime version specifiers, or the empty string when unrestricted.
    language : str
        The language surface the version's modules are written at, or the
        empty string for an entry that names none.
    url : str
        The repository holding its source.
    commit : str
        The commit of that repository.
    dependencies : tuple[IndexRequirement, ...]
        Its dependencies, by name.
    modules : tuple[LockedModule, ...]
        The content hashes of the modules it provides, by path.
    data : tuple[LockedData, ...]
        The pins of the data its manifest's ``[data]`` table declares, by
        name, as they stand at its commit. A build checks them as it checks
        module hashes; they never constrain what a dependent pins.
    workspaces : tuple[IndexWorkspace, ...]
        For a version published as an atproto record, the workspaces it
        depends on, by AT-URI. ``dependencies`` also lists every member of
        each, with the version the selected workspace release pins as its
        minimum.
    """

    name: str
    version: Version
    url: str
    commit: str
    dependencies: tuple[IndexRequirement, ...] = ()
    workspaces: tuple[IndexWorkspace, ...] = ()
    modules: tuple[LockedModule, ...] = ()
    data: tuple[LockedData, ...] = ()
    documentation: str = ""
    subdir: str = ""
    quivers: str = ""
    language: str = ""


def documentation_url(url: str) -> str:
    """Validate an HTTPS documentation link that can be shown publicly."""
    try:
        parsed = urlsplit(url)
    except ValueError as error:
        raise PackageIndexError("documentation must be a public HTTPS URL") from error
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or any(char.isspace() for char in url)
    ):
        raise PackageIndexError("documentation must be a public HTTPS URL")
    return url


def entry_path(name: str, version: Version) -> str:
    """Where an entry lives in an index repository.

    Parameters
    ----------
    name : str
        The package.
    version : Version
        The version.

    Returns
    -------
    str
        ``<name>/<version>.toml``.
    """
    return f"{name}/{version.render()}.toml"


def _string(text: str) -> str:
    return json.dumps(text, ensure_ascii=True)


def render_entry(entry: IndexEntry) -> str:
    """An index entry as TOML text.

    Parameters
    ----------
    entry : IndexEntry
        The entry.

    Returns
    -------
    str
        The file `parse_entry` reads back.
    """
    lines = [
        "[package]",
        f"name = {_string(entry.name)}",
        f"version = {_string(entry.version.render())}",
        f"git = {_string(entry.url)}",
        f"commit = {_string(entry.commit)}",
    ]
    if entry.quivers:
        lines.append(f"quivers = {_string(entry.quivers)}")
    if entry.language:
        lines.append(f"language = {_string(entry.language)}")
    if entry.subdir:
        lines.append(f"subdir = {_string(entry.subdir)}")
    if entry.documentation:
        lines.append(f"documentation = {_string(entry.documentation)}")
    lines.extend(["", "[dependencies]"])
    for requirement in sorted(entry.dependencies, key=lambda item: item.name):
        lines.append(f"{requirement.name} = {_string(requirement.minimum.render())}")
    for module in sorted(entry.modules, key=lambda item: item.path):
        lines.extend(
            [
                "",
                "[[module]]",
                f"path = {_string(module.path)}",
                f"core = {_string(module.core)}",
                f"interface = {_string(module.interface)}",
            ]
        )
    for datum in sorted(entry.data, key=lambda item: item.name):
        lines.extend(data_pin_lines("data", datum))
    return "\n".join(lines) + "\n"


def _text(table: dict[str, TomlValue], key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str):
        raise PackageIndexError(f"{where}: {key} must be a string")
    return value


def parse_entry(text: str, *, where: str) -> IndexEntry:
    """Read an index entry.

    Parameters
    ----------
    text : str
        The entry's TOML text.
    where : str
        The index and path diagnostics name.

    Returns
    -------
    IndexEntry
        The entry.

    Raises
    ------
    PackageIndexError
        If the text is not an index entry.
    """
    try:
        document: dict[str, TomlValue] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise PackageIndexError(f"{where}: {error}") from error
    package = document.get("package")
    if not isinstance(package, dict):
        raise PackageIndexError(f"{where}: an index entry needs a [package] table")
    try:
        version = Version.parse(_text(package, "version", where))
        quivers = (
            constraint(_text(package, "quivers", where)) if "quivers" in package else ""
        )
    except VersionError as error:
        raise PackageIndexError(f"{where}: {error}") from error
    requirements: list[IndexRequirement] = []
    dependencies = document.get("dependencies", {})
    if not isinstance(dependencies, dict):
        raise PackageIndexError(f"{where}: [dependencies] must be a table")
    for name, value in sorted(dependencies.items()):
        if not isinstance(value, str):
            raise PackageIndexError(f"{where}: dependencies.{name} must be a version")
        try:
            minimum = parse_requirement(value)
        except VersionError as error:
            raise PackageIndexError(f"{where}: dependencies.{name}: {error}") from error
        requirements.append(IndexRequirement(name=name, minimum=minimum))
    modules_value = document.get("module", [])
    if not isinstance(modules_value, list):
        raise PackageIndexError(f"{where}: module must be an array of tables")
    modules: list[LockedModule] = []
    for item in modules_value:
        if not isinstance(item, dict):
            raise PackageIndexError(f"{where}: module must be an array of tables")
        modules.append(
            LockedModule(
                path=_text(item, "path", where),
                core=_text(item, "core", where),
                interface=_text(item, "interface", where),
            )
        )
    data_value = document.get("data", [])
    if not isinstance(data_value, list):
        raise PackageIndexError(f"{where}: data must be an array of tables")
    data: list[LockedData] = []
    for item in data_value:
        if not isinstance(item, dict):
            raise PackageIndexError(f"{where}: data must be an array of tables")
        try:
            data.append(read_data_pin(item, where))
        except LockfileError as error:
            raise PackageIndexError(str(error)) from error
    try:
        subdir = (
            package_subdir(_text(package, "subdir", where))
            if "subdir" in package
            else ""
        )
    except ManifestError as error:
        raise PackageIndexError(f"{where}: {error}") from error
    return IndexEntry(
        name=_text(package, "name", where),
        version=version,
        url=_text(package, "git", where),
        commit=_text(package, "commit", where),
        documentation=(
            documentation_url(_text(package, "documentation", where))
            if "documentation" in package
            else ""
        ),
        quivers=quivers,
        language=(_text(package, "language", where) if "language" in package else ""),
        subdir=subdir,
        dependencies=tuple(requirements),
        modules=tuple(modules),
        data=tuple(sorted(data, key=lambda item: item.name)),
    )


class PackageIndex:
    """An index repository read at one commit.

    Parameters
    ----------
    name : str
        The index's name in the root manifest.
    url : str
        The repository.
    commit : str
        The commit read.
    cache : GitCache
        The project cache holding its mirror.
    """

    def __init__(self, name: str, url: str, commit: str, cache: GitCache) -> None:
        self.name = name
        self.url = url
        self.commit = commit
        self.cache = cache
        self._files = cache.files(url, commit)

    @classmethod
    def open(
        cls, name: str, url: str, cache: GitCache, *, commit: str = ""
    ) -> PackageIndex:
        """Open an index at a commit, or at its default branch's head.

        Parameters
        ----------
        name : str
            The index's name.
        url : str
            Its repository.
        cache : GitCache
            The project cache.
        commit : str
            The commit to read, as a lockfile pins it; the newest commit of
            the default branch when empty.

        Returns
        -------
        PackageIndex
            The index.

        Raises
        ------
        GitError
            If the repository or the commit cannot be read.
        """
        resolved = cache.resolve(url, commit)
        return cls(name, url, resolved, cache)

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
        prefix = f"{package}/"
        for path in self._files:
            if not path.startswith(prefix) or not path.endswith(".toml"):
                continue
            stem = path[len(prefix) : -len(".toml")]
            try:
                found.append(Version.parse(stem))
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
        return tuple(
            sorted({path.split("/")[0] for path in self._files if "/" in path})
        )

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
            If the index does not list that version, or its entry
            disagrees with its path.
        """
        path = entry_path(package, version)
        where = f"index {self.name} ({self.url} at {self.commit[:12]}): {path}"
        text = self.cache.read(self.url, self.commit, path)
        if text is None:
            raise PackageIndexError(f"{where} does not exist")
        entry = parse_entry(text, where=where)
        if entry.name != package or entry.version != version:
            raise PackageIndexError(
                f"{where} describes {entry.name} {entry.version.render()}, not "
                f"{package} {version.render()}"
            )
        return entry


__all__ = [
    "IndexEntry",
    "PackageIndexError",
    "IndexRequirement",
    "IndexWorkspace",
    "PackageIndex",
    "entry_path",
    "parse_entry",
    "render_entry",
]
