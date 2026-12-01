"""The package manifest, ``qvr.toml``.

A package is a directory with a ``qvr.toml`` manifest::

    [package]
    name = "discourse"
    version = "1.2.0"
    modules = ["discourse.score", "discourse.model"]
    source = "src"

    [holes]
    Worlds = { default = "worlds.boolean" }

    [links]
    Lexicon = "lexicon.core"

    [dependencies]
    worlds = { path = "../worlds" }
    lexicon = { git = "https://example.org/lexicon.git", rev = "v2.0.0" }
    grammar = { version = "1.4.0", index = "main" }

    [indexes]
    main = "https://example.org/qvr-index.git"

The package's name is the first segment of every module path it provides,
so the modules of two packages never share a path. ``modules`` lists the
modules other packages may import; the package's other modules are private
to it. ``holes`` lists the package's holes (declared in its modules with
``hole P : S``) and the module that fills each when a dependent links none.
``links`` fills holes for builds of this package. A dependency comes from a
directory (``path``), a git repository (``git``, at ``rev``: a commit, a tag,
or a branch), or a package index (``version``, the minimum version the
package was built against, looked up in one of ``indexes``).
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.dsl.modules.identity import parse_module_path
from quivers.packages.versions import Version, VersionError, parse_requirement

MANIFEST_NAME = "qvr.toml"
"""The manifest's file name."""

LOCKFILE_NAME = "qvr.lock"
"""The lockfile's file name, beside the manifest."""

_NAME = re.compile(r"[a-z_][a-z0-9_]*")

type TomlValue = str | int | float | bool | list[TomlValue] | dict[str, TomlValue]
"""A value of a parsed TOML document."""


class ManifestError(ValueError):
    """A manifest that does not describe a package.

    Parameters
    ----------
    message : str
        What is wrong, naming the file and the key.
    """


class DependencySource(dx.TaggedUnion, discriminator="kind"):
    """Where a dependency comes from."""


class PathSource(DependencySource):
    """A dependency found in a directory.

    Attributes
    ----------
    path : str
        The directory, relative to the depending package's directory, in
        POSIX spelling.
    """

    path: str
    kind: Literal["path"] = "path"


class GitSource(DependencySource):
    """A dependency found in a git repository.

    Attributes
    ----------
    url : str
        The repository, as ``git clone`` takes it.
    rev : str
        A commit, tag, or branch; the repository's default branch when
        empty.
    """

    url: str
    rev: str = ""
    kind: Literal["git"] = "git"


class IndexSource(DependencySource):
    """A dependency looked up in a package index.

    Attributes
    ----------
    index : str
        The index's name in the depending package's ``[indexes]``.
    minimum : Version
        The version the dependent was built against; any later version on
        its compatibility line satisfies it.
    """

    index: str
    minimum: Version
    kind: Literal["index"] = "index"


class Dependency(dx.Model):
    """One dependency of a package.

    Attributes
    ----------
    name : str
        The depended-on package's name.
    source : DependencySource
        Where it comes from.
    """

    name: str
    source: DependencySource


class HoleSpec(dx.Model):
    """A hole a package exposes.

    Attributes
    ----------
    path : str
        The hole's module path.
    default : str
        The module that fills it when no link does; empty for none.
    """

    path: str
    default: str = ""


class LinkSpec(dx.Model):
    """A hole a package fills for its own builds.

    Attributes
    ----------
    hole : str
        The hole's module path.
    module : str
        The filling module's path.
    """

    hole: str
    module: str


class IndexSpec(dx.Model):
    """A package index a manifest may look dependencies up in.

    Attributes
    ----------
    name : str
        The name dependencies refer to it by.
    url : str
        The index's git repository.
    """

    name: str
    url: str


class Manifest(dx.Model):
    """A parsed ``qvr.toml``.

    Attributes
    ----------
    name : str
        The package's name, the first segment of its module paths.
    version : Version
        The package's version.
    modules : tuple[str, ...]
        The modules dependents may import, sorted.
    source : str
        The directory below the package's directory that module paths are
        relative to (``.`` for the package's directory itself).
    holes : tuple[HoleSpec, ...]
        The holes the package exposes, by path.
    links : tuple[LinkSpec, ...]
        The links, by hole path.
    dependencies : tuple[Dependency, ...]
        The dependencies, by name.
    indexes : tuple[IndexSpec, ...]
        The indexes, by name.
    """

    name: str
    version: Version
    modules: tuple[str, ...] = ()
    source: str = "."
    holes: tuple[HoleSpec, ...] = ()
    links: tuple[LinkSpec, ...] = ()
    dependencies: tuple[Dependency, ...] = ()
    indexes: tuple[IndexSpec, ...] = ()

    def dependency(self, name: str) -> Dependency | None:
        """The dependency on a package.

        Parameters
        ----------
        name : str
            The package's name.

        Returns
        -------
        Dependency | None
            The dependency, or ``None`` when the package is not depended on.
        """
        for dependency in self.dependencies:
            if dependency.name == name:
                return dependency
        return None

    def index_url(self, name: str) -> str:
        """The repository of a named index.

        Parameters
        ----------
        name : str
            The index's name.

        Returns
        -------
        str
            Its repository.

        Raises
        ------
        ManifestError
            If the manifest declares no such index.
        """
        for index in self.indexes:
            if index.name == name:
                return index.url
        raise ManifestError(
            f"package {self.name} names the index {name!r}, which its [indexes] "
            "table does not declare"
        )

    def provides(self, module: tuple[str, ...]) -> bool:
        """Whether a module path is in this package's namespace.

        Parameters
        ----------
        module : tuple[str, ...]
            A module path's segments.

        Returns
        -------
        bool
            Whether its first segment is the package's name.
        """
        return bool(module) and module[0] == self.name


def _table(
    document: Mapping[str, TomlValue], key: str, where: str
) -> dict[str, TomlValue]:
    value = document.get(key, {})
    if not isinstance(value, dict):
        raise ManifestError(f"{where}: [{key}] must be a table")
    return value


def _string(table: Mapping[str, TomlValue], key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str):
        raise ManifestError(f"{where}: {key} must be a string")
    return value


def _refuse_unknown(
    table: Mapping[str, TomlValue], allowed: tuple[str, ...], where: str
) -> None:
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise ManifestError(
            f"{where}: unknown key{'s' if len(unknown) > 1 else ''} "
            + ", ".join(repr(key) for key in unknown)
            + "; the keys are "
            + ", ".join(allowed)
        )


def _module_path(text: str, where: str) -> str:
    try:
        parse_module_path(text)
    except ValueError as error:
        raise ManifestError(f"{where}: {error}") from error
    return text


def _dependency(name: str, value: TomlValue, where: str) -> Dependency:
    here = f"{where}: dependencies.{name}"
    if not _NAME.fullmatch(name):
        raise ManifestError(
            f"{here}: a package name is a lowercase identifier (letters, digits, "
            "underscores)"
        )
    if not isinstance(value, dict):
        raise ManifestError(
            f"{here} must be a table naming a path, a git repository, or an "
            'indexed version, e.g. {{ version = "1.0.0" }}'
        )
    kinds = [key for key in ("path", "git", "version") if key in value]
    if len(kinds) != 1:
        raise ManifestError(
            f"{here} must give exactly one of path, git, or version"
            + (f"; it gives {', '.join(kinds)}" if kinds else "")
        )
    kind = kinds[0]
    if kind == "path":
        _refuse_unknown(value, ("path",), here)
        path = _string(value, "path", here)
        return Dependency(name=name, source=PathSource(path=Path(path).as_posix()))
    if kind == "git":
        _refuse_unknown(value, ("git", "rev"), here)
        url = _string(value, "git", here)
        rev = _string(value, "rev", here) if "rev" in value else ""
        return Dependency(name=name, source=GitSource(url=url, rev=rev))
    _refuse_unknown(value, ("version", "index"), here)
    try:
        minimum = parse_requirement(_string(value, "version", here))
    except VersionError as error:
        raise ManifestError(f"{here}: {error}") from error
    index = _string(value, "index", here) if "index" in value else ""
    return Dependency(name=name, source=IndexSource(index=index, minimum=minimum))


def parse_manifest(text: str, *, where: str = MANIFEST_NAME) -> Manifest:
    """Read a manifest from its text.

    Parameters
    ----------
    text : str
        The TOML text.
    where : str
        The file name diagnostics name.

    Returns
    -------
    Manifest
        The manifest.

    Raises
    ------
    ManifestError
        If the text is not TOML, a key is unknown or mistyped, a name is not
        a package name, a module is outside the package's namespace, or a
        dependency names an undeclared index.
    """
    try:
        document: dict[str, TomlValue] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ManifestError(f"{where}: {error}") from error
    _refuse_unknown(
        document, ("package", "holes", "links", "dependencies", "indexes"), where
    )
    package = _table(document, "package", where)
    if not package:
        raise ManifestError(f"{where}: a manifest needs a [package] table")
    _refuse_unknown(
        package, ("name", "version", "modules", "source"), f"{where}: package"
    )
    name = _string(package, "name", f"{where}: package")
    if not _NAME.fullmatch(name):
        raise ManifestError(
            f"{where}: package.name {name!r} is not a package name: a lowercase "
            "identifier, the first segment of every module path the package "
            "provides"
        )
    try:
        version = Version.parse(_string(package, "version", f"{where}: package"))
    except VersionError as error:
        raise ManifestError(f"{where}: package.version: {error}") from error
    modules_value = package.get("modules", [])
    if not isinstance(modules_value, list) or not all(
        isinstance(item, str) for item in modules_value
    ):
        raise ManifestError(f"{where}: package.modules must be a list of module paths")
    modules: list[str] = []
    for item in modules_value:
        assert isinstance(item, str)
        path = _module_path(item, f"{where}: package.modules")
        if path.split(".")[0] != name:
            raise ManifestError(
                f"{where}: package.modules lists {path!r}, which is outside the "
                f"package's namespace: its modules are {name} and {name}.*"
            )
        if path in modules:
            raise ManifestError(f"{where}: package.modules lists {path!r} twice")
        modules.append(path)
    source = (
        _string(package, "source", f"{where}: package") if "source" in package else "."
    )
    if Path(source).is_absolute() or ".." in Path(source).parts:
        raise ManifestError(
            f"{where}: package.source {source!r} must be a directory inside the package"
        )
    holes: list[HoleSpec] = []
    for path, value in sorted(_table(document, "holes", where).items()):
        here = f"{where}: holes.{path}"
        _module_path(path, here)
        if not isinstance(value, dict):
            raise ManifestError(f'{here} must be a table, e.g. {{ default = "m" }}')
        _refuse_unknown(value, ("default",), here)
        default = _string(value, "default", here) if "default" in value else ""
        if default:
            _module_path(default, f"{here}.default")
        holes.append(HoleSpec(path=path, default=default))
    links: list[LinkSpec] = []
    for path, value in sorted(_table(document, "links", where).items()):
        here = f"{where}: links.{path}"
        _module_path(path, here)
        if not isinstance(value, str):
            raise ManifestError(f"{here} must be the filling module's path")
        links.append(LinkSpec(hole=path, module=_module_path(value, here)))
    indexes: list[IndexSpec] = []
    for index, value in sorted(_table(document, "indexes", where).items()):
        if not isinstance(value, str):
            raise ManifestError(
                f"{where}: indexes.{index} must be the index repository's URL"
            )
        indexes.append(IndexSpec(name=index, url=value))
    dependencies: list[Dependency] = []
    for dependency_name, value in sorted(
        _table(document, "dependencies", where).items()
    ):
        dependency = _dependency(dependency_name, value, where)
        if dependency_name == name:
            raise ManifestError(f"{where}: package {name} cannot depend on itself")
        origin = dependency.source
        if isinstance(origin, IndexSource):
            declared = tuple(index.name for index in indexes)
            if not origin.index:
                if len(declared) != 1:
                    raise ManifestError(
                        f"{where}: dependencies.{dependency_name} must name its "
                        'index (index = "..."): the manifest declares '
                        + (
                            "no [indexes]"
                            if not declared
                            else f"several: {', '.join(declared)}"
                        )
                    )
                dependency = dependency.with_(source=origin.with_(index=declared[0]))
            elif origin.index not in declared:
                raise ManifestError(
                    f"{where}: dependencies.{dependency_name} names the index "
                    f"{origin.index!r}, which [indexes] does not declare"
                )
        dependencies.append(dependency)
    return Manifest(
        name=name,
        version=version,
        modules=tuple(sorted(modules)),
        source=Path(source).as_posix(),
        holes=tuple(holes),
        links=tuple(links),
        dependencies=tuple(dependencies),
        indexes=tuple(indexes),
    )


def read_manifest(directory: Path) -> Manifest:
    """Read the manifest of a package directory.

    Parameters
    ----------
    directory : Path
        The package's directory.

    Returns
    -------
    Manifest
        Its manifest.

    Raises
    ------
    ManifestError
        If the directory has no manifest or the manifest is malformed.
    """
    path = directory / MANIFEST_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ManifestError(f"{directory} has no {MANIFEST_NAME}") from error
    except OSError as error:
        raise ManifestError(f"{path}: {error}") from error
    return parse_manifest(text, where=str(path))


def find_package_root(start: Path) -> Path | None:
    """The nearest directory at or above a path that holds a manifest.

    Parameters
    ----------
    start : Path
        A file or directory.

    Returns
    -------
    Path | None
        The package's directory, or ``None`` when no directory above has a
        ``qvr.toml``.
    """
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        if (directory / MANIFEST_NAME).is_file():
            return directory
    return None


__all__ = [
    "Dependency",
    "DependencySource",
    "GitSource",
    "HoleSpec",
    "IndexSource",
    "IndexSpec",
    "LOCKFILE_NAME",
    "LinkSpec",
    "MANIFEST_NAME",
    "Manifest",
    "ManifestError",
    "PathSource",
    "TomlValue",
    "find_package_root",
    "parse_manifest",
    "read_manifest",
]
