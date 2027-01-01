"""Package indexes: git repositories of package metadata.

An index needs no service. It is a git repository with one file per
published version, ``<workspace>/<member>/<version>.toml``, or
``<name>/<version>.toml`` for a package of no workspace::

    [package]
    name = "worlds"
    workspace = "logics"
    version = "1.2.0"
    git = "https://example.org/worlds.git"
    commit = "3f0c...e1"

    [dependencies]
    frames = { version = "1.0.0", package = "logics/frames" }
    counts = "0.3.0"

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
version it was built against, and with its qualified name when it belongs to
a workspace), the content hashes of the modules it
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

from quivers.packages.atnames import (
    PackageName,
    is_name,
    parse_package_name,
)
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
        The package's member name, by which modules import it.
    minimum : Version
        The version it was built against.
    package : str
        For a version published as an atproto record, the depended-on
        package's AT-URI in DID form
        (`quivers.packages.atnames.package_uri`); empty in a git index, whose
        versions depend on packages of the same index.
    workspace : str
        The workspace the package belongs to; empty for a package of no
        workspace.
    """

    name: str
    minimum: Version
    package: str = ""
    workspace: str = ""

    def identity(self) -> PackageName:
        """The depended-on package's name, with its workspace.

        Returns
        -------
        PackageName
            The name.
        """
        return PackageName(member=self.name, workspace=self.workspace)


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
        The package's member name, the one its manifest declares.
    version : Version
        The version.
    workspace : str
        The workspace the package belongs to; empty for a package of no
        workspace.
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
    workspace: str = ""

    def identity(self) -> PackageName:
        """The package's name, with its workspace.

        Returns
        -------
        PackageName
            The name.
        """
        return PackageName(member=self.name, workspace=self.workspace)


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


def entry_path(name: PackageName, version: Version) -> str:
    """Where an entry lives in an index repository.

    Parameters
    ----------
    name : PackageName
        The package.
    version : Version
        The version.

    Returns
    -------
    str
        ``<workspace>/<member>/<version>.toml``, or
        ``<name>/<version>.toml`` for a package of no workspace.
    """
    return f"{name.render()}/{version.render()}.toml"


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
        *([f"workspace = {_string(entry.workspace)}"] if entry.workspace else []),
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
        minimum = _string(requirement.minimum.render())
        if requirement.workspace:
            package = _string(requirement.identity().render())
            lines.append(
                f"{requirement.name} = {{ version = {minimum}, package = {package} }}"
            )
        else:
            lines.append(f"{requirement.name} = {minimum}")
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


def _requirement(name: str, value: TomlValue, where: str) -> IndexRequirement:
    """Read one dependency of an index entry.

    Parameters
    ----------
    name : str
        Its key in ``[dependencies]``, the package's member name.
    value : TomlValue
        The minimum version, or a table of the version and the package's
        qualified name.
    where : str
        The index and path diagnostics name.

    Returns
    -------
    IndexRequirement
        The dependency.

    Raises
    ------
    PackageIndexError
        If the value is neither form, or the package has another name than
        its key.
    """
    here = f"{where}: dependencies.{name}"
    if isinstance(value, str):
        version, written = value, name
    elif isinstance(value, dict) and set(value) == {"version", "package"}:
        version, written = _text(value, "version", here), _text(value, "package", here)
    else:
        raise PackageIndexError(
            f"{here} must be a version, or a table of a version and a package"
        )
    try:
        package = parse_package_name(written)
        minimum = parse_requirement(version)
    except ValueError as error:
        raise PackageIndexError(f"{here}: {error}") from error
    if package.member != name:
        raise PackageIndexError(
            f"{here} names the package {package.render()}; a package is depended on "
            "by its own name"
        )
    return IndexRequirement(name=name, minimum=minimum, workspace=package.workspace)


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
    name = _text(package, "name", where)
    workspace = _text(package, "workspace", where) if "workspace" in package else ""
    if not is_name(name):
        raise PackageIndexError(f"{where}: {name!r} is not a package name")
    if "workspace" in package and not is_name(workspace):
        raise PackageIndexError(f"{where}: {workspace!r} is not a workspace name")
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
    for dependency, value in sorted(dependencies.items()):
        requirements.append(_requirement(dependency, value, where))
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
        name=name,
        workspace=workspace,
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

    def versions(self, package: PackageName) -> tuple[Version, ...]:
        """Every published version of a package.

        Parameters
        ----------
        package : PackageName
            The package.

        Returns
        -------
        tuple[Version, ...]
            Its versions, ascending.
        """
        found: list[Version] = []
        prefix = f"{package.render()}/"
        for path in self._files:
            if not path.startswith(prefix) or not path.endswith(".toml"):
                continue
            stem = path[len(prefix) : -len(".toml")]
            try:
                found.append(Version.parse(stem))
            except VersionError:
                continue
        return tuple(sorted(found, key=Version.key))

    def packages(self) -> tuple[PackageName, ...]:
        """Every package the index lists.

        Returns
        -------
        tuple[PackageName, ...]
            Their names, sorted as they render. A file that is not at the
            path of an entry lists nothing.
        """
        found: set[PackageName] = set()
        for path in self._files:
            directory, _, file = path.rpartition("/")
            try:
                Version.parse(file.removesuffix(".toml"))
                name = parse_package_name(directory)
            except ValueError:
                continue
            if file.endswith(".toml"):
                found.add(name)
        return tuple(sorted(found, key=PackageName.render))

    def entry(self, package: PackageName, version: Version) -> IndexEntry:
        """The entry of one published version.

        Parameters
        ----------
        package : PackageName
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
        if entry.identity() != package or entry.version != version:
            raise PackageIndexError(
                f"{where} describes {entry.identity().render()} "
                f"{entry.version.render()}, not {package.render()} {version.render()}"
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
