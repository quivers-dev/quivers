"""The package manifest, ``qvr.toml``.

A package is a directory with a ``qvr.toml`` manifest::

    [package]
    name = "discourse"
    version = "1.2.0"
    description = "Discourse scoring over possible worlds."
    modules = ["discourse.score", "discourse.model"]
    source = "src"
    examples = ["questions", "answers"]
    quivers = ">=0.91"

    [holes]
    Worlds = { default = "worlds.boolean" }

    [links]
    Lexicon = "lexicon.core"

    [dependencies]
    worlds = { path = "../worlds" }
    lexicon = { git = "https://example.org/lexicon.git", rev = "v2.0.0" }
    grammar = { version = "1.4.0", index = "main" }
    modal = { version = "1.0.0", index = "main", package = "logics/modal" }
    logic = { version = "1.0.0", package = "@alice.example/logics/logic" }

    [indexes]
    main = "https://example.org/qvr-index.git"

    [data]
    norms = { path = "data/norms.csv" }
    ewt = { layers = "at://did:plc:abc/pub.layers.corpus.corpus/ewt", path = "data/ewt" }

    [workspaces]
    grammars = { version = "0.1.0", workspace = "@quivers.dev/grammars" }

The package's name is the first segment of every module path it provides,
so the modules of two packages never share a path. ``modules`` lists the
modules other packages may import; the package's other modules are private
to it. ``description`` is a single line the package index shows, and
``examples`` lists, in the order a reader should take them, the literate
examples ``<source>/<name>/examples/<example>.qvr.md`` it links beside the
modules; a manifest that sets either requires `CATALOG_RELEASE` or later in
``quivers``, since earlier releases refuse the keys. ``holes`` lists the package's holes (declared in its modules with
``hole P : S``) and the module that fills each when a dependent links none.
``links`` fills holes for builds of this package. A dependency comes from a
directory (``path``), a git repository (``git``, at ``rev``: a commit, a tag,
or a branch), a package index (``version``, the minimum version the
package was built against, looked up in one of ``indexes``), or an atproto
publisher (``version`` and ``package``, whose reference begins with
``@<handle-or-did>/``; see `quivers.packages.atindex`). A package of a
workspace is named by ``package`` with its workspace, as
``<workspace>/<member>`` alone or after its publisher; the key of the entry is
always the member name, by which modules import it. An index is a git
repository, or an atproto account ``at://<handle-or-did>`` that grants names to
packages and workspaces.

``data`` lists the data the package ships beside its code. An entry with
only ``path`` is a file inside the package. An entry with ``layers`` is a
Layers collection: the record's AT-URI, in DID form, and ``path``, a local
Lairs dataset directory holding it (``lairs pull``), read at its complete
dataset pin or at the full commit ``revision`` names. ``qvr lock`` pins
each entry's content by its BLAKE3 digest.

``workspaces`` lists the published workspaces the package depends on, keyed
by a local label: ``version`` is the minimum workspace release, and
``workspace`` a reference ``@<handle-or-did>/<name>`` to the workspace its
publisher's repository holds. Resolution selects one release of each
workspace by minimal version selection and expands it into one requirement
per member, the member's pinned version being its minimum, so the package
depends on every member.

``workspace`` may also be a name alone, which the entry's ``index`` (chosen as
for a dependency) grants to a workspace.

A directory holding several packages may have a workspace manifest,
``qvr-workspace.toml``, naming the workspace and listing them::

    [workspace]
    name = "grammars"
    members = ["packages/grammar", "packages/ccg"]

    [workspaces]
    recordings = { version = "0.1.0", workspace = "@quivers.dev/recordings" }

``name`` is the first part of the members' published names, so a member
``ccg`` of this workspace is published as ``grammars/ccg``. A workspace
manifest that leaves it out builds and locks, and publishes nothing. Its
``[workspaces]`` table applies to every member, as if each member's manifest
declared it (`read_member_manifest`).
"""

from __future__ import annotations

import re
import tomllib
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

import didactic.api as dx

from quivers.dsl.modules.identity import parse_module_path
from quivers.packages._runtime import constraint, excludes_before
from quivers.packages.atnames import (
    NAME_RULE,
    SCHEME,
    PackageName,
    is_actor,
    is_name,
    parse_package_reference,
    parse_workspace_reference,
)
from quivers.packages.versions import Version, VersionError, parse_requirement

MANIFEST_NAME = "qvr.toml"
"""The manifest's file name."""

DEFAULT_INDEX_NAME = "default"
"""The name of the implicit registry or its manifest override."""

DEFAULT_INDEX_URL = "at://did:plc:f5ikyd5ukm7tugfwrqb5mbpq"
"""The Quivers package registry, pinned to the account's public DID."""

LOCKFILE_NAME = "qvr.lock"
"""The lockfile's file name, beside the manifest."""

WORKSPACE_MANIFEST_NAME = "qvr-workspace.toml"
"""The workspace manifest's file name, in the directory above its members."""

_RECORD_URI = re.compile(
    r"at://did:[a-z]+:[A-Za-z0-9._:%-]+"
    r"/[a-zA-Z][a-zA-Z0-9-]*(?:\.[a-zA-Z][a-zA-Z0-9-]*){2,}"
    r"/[A-Za-z0-9._:~-]{1,512}"
)
_COMMIT = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

DESCRIPTION_BYTES = 640
"""The most UTF-8 bytes of a package's description, in its manifest or record."""

EXAMPLES_LIMIT = 64
"""The most examples a package lists, in its manifest or record."""

EXAMPLE_NAME_BYTES = 128
"""The most bytes of one example's name."""

EXAMPLES_DIRECTORY = "examples"
"""The directory, under ``<source>/<name>``, that holds a package's examples."""

CATALOG_RELEASE = Version.parse("0.91.0")
"""The first Quivers release that reads ``package.description`` and
``package.examples``; earlier releases refuse a manifest that sets either."""

type TomlValue = str | int | float | bool | list[TomlValue] | dict[str, TomlValue]
"""A value of a parsed TOML document."""


class ManifestError(ValueError):
    """A manifest that does not describe a package.

    Its message says what is wrong, naming the file and the key.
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
    workspace : str
        The workspace the package belongs to; empty for a package of no
        workspace.
    """

    index: str
    minimum: Version
    workspace: str = ""
    kind: Literal["index"] = "index"


class PackageSource(DependencySource):
    """A dependency on a package its publisher's atproto repository holds.

    Attributes
    ----------
    publisher : str
        The publisher's DID or handle; ``qvr lock`` resolves a handle to a
        DID once and records the DID.
    minimum : Version
        The version the dependent was built against; any later version on
        its compatibility line satisfies it.
    workspace : str
        The workspace the package belongs to; empty for a package of no
        workspace.
    """

    publisher: str
    minimum: Version
    workspace: str = ""
    kind: Literal["package"] = "package"


class Dependency(dx.Model):
    """One dependency of a package.

    Attributes
    ----------
    name : str
        The depended-on package's member name, by which modules import it.
    source : DependencySource
        Where it comes from.
    """

    name: str
    source: DependencySource

    def identity(self) -> PackageName:
        """The depended-on package's name, with the workspace the source names.

        Returns
        -------
        PackageName
            The name; without a workspace for a directory or a git
            repository, whose package is identified by its place.
        """
        source = self.source
        workspace = (
            source.workspace if isinstance(source, IndexSource | PackageSource) else ""
        )
        return PackageName(member=self.name, workspace=workspace)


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
        The index's git repository, or ``at://<handle-or-did>`` for an
        atproto account that grants names to packages.
    """

    name: str
    url: str


class DataSource(dx.TaggedUnion, discriminator="kind"):
    """Where a package's data comes from."""


class FileData(DataSource):
    """A data file shipped inside the package.

    Attributes
    ----------
    path : str
        The file, relative to the package's directory, in POSIX spelling.
    """

    path: str
    kind: Literal["file"] = "file"


class LayersData(DataSource):
    """A Layers collection, read from a local Lairs dataset directory.

    Attributes
    ----------
    uri : str
        The AT-URI of the collection's record (a corpus, for a pulled
        dataset), in DID form.
    path : str
        The Lairs dataset directory, relative to the package's directory, in
        POSIX spelling.
    revision : str
        A full Lairs repository commit to read; the directory's complete
        dataset pin when empty.
    """

    uri: str
    path: str
    revision: str = ""
    kind: Literal["layers"] = "layers"


class DataSpec(dx.Model):
    """One data dependency of a package.

    Attributes
    ----------
    name : str
        The name the package refers to the data by.
    source : DataSource
        Where it comes from.
    """

    name: str
    source: DataSource


class WorkspaceDependency(dx.Model):
    """A dependency on every member of a published workspace.

    Attributes
    ----------
    label : str
        The key of the entry in the ``[workspaces]`` table, local to the
        manifest (a workspace may share its name with one of its members).
    publisher : str
        The workspace publisher's DID or handle; ``qvr lock`` resolves a
        handle to a DID once and records the DID. Empty when the entry names
        the workspace alone, and ``index`` then grants the name.
    name : str
        The workspace's name, the record key of its workspace record.
    minimum : Version
        The workspace release the dependent was built against; any later
        release on its compatibility line satisfies it.
    index : str
        For an entry without a publisher, the index's name in the depending
        package's ``[indexes]``; empty in a workspace manifest that leaves
        the choice to each member.
    """

    label: str
    publisher: str
    name: str
    minimum: Version
    index: str = ""

    def reference(self) -> str:
        """The workspace as a reference.

        Returns
        -------
        str
            ``@<publisher>/<name>``, or ``<name>`` for a name an index
            grants.
        """
        return f"@{self.publisher}/{self.name}" if self.publisher else self.name


class Feature(dx.Model):
    """A named selection of optional dependencies and modules."""

    name: str
    dependencies: tuple[str, ...] = ()
    modules: tuple[str, ...] = ()


class Manifest(dx.Model):
    """A parsed ``qvr.toml``.

    Attributes
    ----------
    name : str
        The package's name, the first segment of its module paths.
    version : Version
        The package's version.
    quivers : str
        Runtime version specifiers, or the empty string when unrestricted.
    language : str
        The language surface the package's modules are written at, a release
        of Quivers such as ``v0.97.0``, or the empty string when unstated.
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
    data : tuple[DataSpec, ...]
        The data dependencies, by name.
    features : tuple[Feature, ...]
        The declared features, by name.
    active_features : tuple[str, ...] | None
        The selected features of a projected manifest.
    disabled_modules : tuple[str, ...]
        Modules excluded by the feature selection.
    workspaces : tuple[WorkspaceDependency, ...]
        The workspace dependencies, by label.
    description : str
        The single-line description the package index shows, or the empty
        string when the manifest sets none.
    examples : tuple[str, ...] | None
        The literate examples, in reading order, each the name of
        ``<source>/<name>/examples/<example>.qvr.md``; ``None`` when the
        manifest lists none, so that the publisher's metadata record may.
    """

    name: str
    version: Version
    description: str = ""
    examples: tuple[str, ...] | None = None
    modules: tuple[str, ...] = ()
    source: str = "."
    holes: tuple[HoleSpec, ...] = ()
    links: tuple[LinkSpec, ...] = ()
    dependencies: tuple[Dependency, ...] = ()
    indexes: tuple[IndexSpec, ...] = ()
    data: tuple[DataSpec, ...] = ()
    workspaces: tuple[WorkspaceDependency, ...] = ()
    features: tuple[Feature, ...] = ()
    active_features: tuple[str, ...] | None = None
    disabled_modules: tuple[str, ...] = ()
    quivers: str = ""
    language: str = ""

    def select_features(self, names: tuple[str, ...] | None = None) -> Manifest:
        """Project the manifest to a feature selection, using defaults when omitted."""
        known = {feature.name: feature for feature in self.features}
        if names is None:
            names = ("default",) if "default" in known else ()
        unknown = sorted(set(names) - known.keys())
        if unknown:
            raise ManifestError(
                f"package {self.name} has no feature {', '.join(unknown)}"
            )
        if not known:
            return self
        enabled = tuple(known[name] for name in sorted(set(names)))
        dependencies = {
            name for feature in known.values() for name in feature.dependencies
        }
        dependencies.difference_update(
            name for feature in enabled for name in feature.dependencies
        )
        modules = {path for feature in known.values() for path in feature.modules}
        modules.difference_update(
            path for feature in enabled for path in feature.modules
        )
        return self.with_(
            active_features=tuple(feature.name for feature in enabled),
            disabled_modules=tuple(sorted(modules)),
            modules=tuple(path for path in self.modules if path not in modules),
            dependencies=tuple(
                dep for dep in self.dependencies if dep.name not in dependencies
            ),
        )

    def datum(self, name: str) -> DataSpec | None:
        """The data dependency of a name.

        Parameters
        ----------
        name : str
            The data's name.

        Returns
        -------
        DataSpec | None
            The data dependency, or ``None`` when the manifest declares none
            of that name.
        """
        for datum in self.data:
            if datum.name == name:
                return datum
        return None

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

    def workspace(self, label: str) -> WorkspaceDependency | None:
        """The workspace dependency of a label.

        Parameters
        ----------
        label : str
            The key of the entry in ``[workspaces]``.

        Returns
        -------
        WorkspaceDependency | None
            The dependency, or ``None`` when the manifest declares none of
            that label.
        """
        for workspace in self.workspaces:
            if workspace.label == label:
                return workspace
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
        if name == DEFAULT_INDEX_NAME:
            return DEFAULT_INDEX_URL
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


def single_line(text: str, *, limit: int) -> str:
    """Check a single line of plain text, as the index displays it.

    Parameters
    ----------
    text : str
        The text.
    limit : int
        The most UTF-8 bytes it may have.

    Returns
    -------
    str
        The text without surrounding whitespace.

    Raises
    ------
    ValueError
        If it is longer, or holds a control character or a line or paragraph
        separator.
    """
    if len(text.encode()) > limit or any(
        unicodedata.category(char) in ("Cc", "Zl", "Zp") for char in text
    ):
        raise ValueError(f"must be a single line of at most {limit} bytes")
    return text.strip()


def example_names(names: Sequence[str]) -> tuple[str, ...]:
    """Check a list of example names.

    Parameters
    ----------
    names : Sequence[str]
        The names, in reading order.

    Returns
    -------
    tuple[str, ...]
        The names, in the same order.

    Raises
    ------
    ValueError
        If there are more than `EXAMPLES_LIMIT`, one is not an identifier
        (letters, digits, and underscores, not starting with a digit) of at
        most `EXAMPLE_NAME_BYTES` bytes, or one repeats.
    """
    if len(names) > EXAMPLES_LIMIT:
        raise ValueError(f"lists more than {EXAMPLES_LIMIT} examples")
    seen: set[str] = set()
    for name in names:
        if not _IDENTIFIER.fullmatch(name) or len(name) > EXAMPLE_NAME_BYTES:
            raise ValueError(
                f"{name!r} is not an example name: an identifier of at most "
                f"{EXAMPLE_NAME_BYTES} letters, digits, and underscores, naming "
                f"{EXAMPLES_DIRECTORY}/<name>.qvr.md"
            )
        if name in seen:
            raise ValueError(f"lists {name!r} twice")
        seen.add(name)
    return tuple(names)


def _catalog(
    package: Mapping[str, TomlValue], quivers: str, where: str
) -> tuple[str, tuple[str, ...] | None]:
    """Read ``package.description`` and ``package.examples``."""
    description = ""
    if "description" in package:
        text = _string(package, "description", where)
        try:
            description = single_line(text, limit=DESCRIPTION_BYTES)
        except ValueError as error:
            raise ManifestError(f"{where}.description {error}") from error
        if not description:
            raise ManifestError(
                f"{where}.description is empty; omit the key to leave the "
                "description to the publisher's metadata record"
            )
    examples: tuple[str, ...] | None = None
    if "examples" in package:
        value = package["examples"]
        if not isinstance(value, list) or not all(
            isinstance(item, str) for item in value
        ):
            raise ManifestError(f"{where}.examples must be a list of example names")
        try:
            examples = example_names([item for item in value if isinstance(item, str)])
        except ValueError as error:
            raise ManifestError(f"{where}.examples {error}") from error
    keys = [key for key in ("description", "examples") if key in package]
    if keys and not excludes_before(quivers, CATALOG_RELEASE):
        floor = f"{CATALOG_RELEASE.major}.{CATALOG_RELEASE.minor}"
        raise ManifestError(
            f"{where}.{keys[0]} needs package.quivers to require Quivers "
            f"{CATALOG_RELEASE.render()} or later (for instance quivers = "
            f'">={floor}"), since earlier releases refuse the key and the '
            "constraint lets them say so"
        )
    return description, examples


def _module_path(text: str, where: str) -> str:
    try:
        parse_module_path(text)
    except ValueError as error:
        raise ManifestError(f"{where}: {error}") from error
    return text


def _dependency(name: str, value: TomlValue, where: str) -> Dependency:
    here = f"{where}: dependencies.{name}"
    if not is_name(name):
        raise ManifestError(f"{here}: {name!r} is not a package name: {NAME_RULE}")
    if isinstance(value, str):
        value = {"version": value}
    if not isinstance(value, dict):
        raise ManifestError(
            f"{here} must be a table naming a path, a git repository, or a "
            "version from an index or a publisher, e.g. "
            '{ version = "1.0.0", index = "main" }'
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
    _refuse_unknown(value, ("version", "index", "package"), here)
    try:
        minimum = parse_requirement(_string(value, "version", here))
    except VersionError as error:
        raise ManifestError(f"{here}: {error}") from error
    workspace = ""
    if "package" in value:
        try:
            publisher, named = parse_package_reference(_string(value, "package", here))
        except ValueError as error:
            raise ManifestError(f"{here}.package: {error}") from error
        if publisher and "index" in value:
            raise ManifestError(
                f"{here} gives both an index and a publisher: a package is looked up "
                f"in an index as {named.render()} or named by its publisher, not both"
            )
        if named.member != name:
            raise ManifestError(
                f"{here}.package names the package {named.render()}; a dependency is named "
                "by its package's own name, the first segment of its module paths"
            )
        workspace = named.workspace
        if publisher:
            return Dependency(
                name=name,
                source=PackageSource(
                    publisher=publisher, minimum=minimum, workspace=workspace
                ),
            )
    index = _string(value, "index", here) if "index" in value else ""
    return Dependency(
        name=name,
        source=IndexSource(index=index, minimum=minimum, workspace=workspace),
    )


def _workspace_dependency(
    label: str, value: TomlValue, where: str
) -> WorkspaceDependency:
    here = f"{where}: workspaces.{label}"
    if not is_name(label):
        raise ManifestError(
            f"{here}: a workspace label is a lowercase identifier (letters, digits, "
            "underscores)"
        )
    if not isinstance(value, dict):
        raise ManifestError(
            f"{here} must be a table naming a workspace and its minimum release, "
            'e.g. { version = "0.1.0", workspace = "@quivers.dev/grammars" }'
        )
    _refuse_unknown(value, ("version", "index", "workspace"), here)
    for key in ("version", "workspace"):
        if key not in value:
            raise ManifestError(f"{here} must give {key}")
    try:
        minimum = parse_requirement(_string(value, "version", here))
    except VersionError as error:
        raise ManifestError(f"{here}: {error}") from error
    try:
        publisher, name = parse_workspace_reference(_string(value, "workspace", here))
    except ValueError as error:
        raise ManifestError(f"{here}.workspace: {error}") from error
    if publisher and "index" in value:
        raise ManifestError(
            f"{here} gives both an index and a publisher: a workspace is looked up in "
            f"an index as {name} or named by its publisher, not both"
        )
    index = _string(value, "index", here) if "index" in value else ""
    return WorkspaceDependency(
        label=label, publisher=publisher, name=name, minimum=minimum, index=index
    )


def _workspace_dependencies(
    document: Mapping[str, TomlValue], where: str
) -> tuple[WorkspaceDependency, ...]:
    return tuple(
        _workspace_dependency(label, value, where)
        for label, value in sorted(_table(document, "workspaces", where).items())
    )


def _declared_index(index: str, indexes: Sequence[IndexSpec], *, where: str) -> str:
    """The index a reference without a publisher is looked up in.

    Parameters
    ----------
    index : str
        The index the reference names, or empty for the manifest's own choice.
    indexes : Sequence[IndexSpec]
        The indexes the manifest declares.
    where : str
        The entry diagnostics name.

    Returns
    -------
    str
        The index's name.

    Raises
    ------
    ManifestError
        If the named index is not declared, or none is named and the manifest
        declares several.
    """
    declared = tuple(item.name for item in indexes)
    if not index:
        return implicit_index(declared, where=where)
    if index not in (*declared, DEFAULT_INDEX_NAME):
        raise ManifestError(
            f"{where} names the index {index!r}, which [indexes] does not declare"
        )
    return index


def _indexed_workspace(
    workspace: WorkspaceDependency, indexes: Sequence[IndexSpec], where: str
) -> WorkspaceDependency:
    """A workspace dependency with the index that grants its name settled.

    Parameters
    ----------
    workspace : WorkspaceDependency
        The dependency as its table writes it.
    indexes : Sequence[IndexSpec]
        The indexes the package's manifest declares.
    where : str
        The file diagnostics name.

    Returns
    -------
    WorkspaceDependency
        The dependency, unchanged when it names its publisher.

    Raises
    ------
    ManifestError
        If the index is undeclared or ambiguous.
    """
    if workspace.publisher:
        return workspace
    return workspace.with_(
        index=_declared_index(
            workspace.index, indexes, where=f"{where}: workspaces.{workspace.label}"
        )
    )


def _inside(path: str, where: str) -> str:
    if not path or Path(path).is_absolute() or ".." in Path(path).parts:
        raise ManifestError(f"{where}: {path!r} must be a path inside the package")
    return Path(path).as_posix()


def _data(name: str, value: TomlValue, where: str) -> DataSpec:
    here = f"{where}: data.{name}"
    if not is_name(name):
        raise ManifestError(
            f"{here}: a data name is a lowercase identifier (letters, digits, "
            "underscores)"
        )
    if not isinstance(value, dict):
        raise ManifestError(
            f"{here} must be a table naming a file or a Layers collection, e.g. "
            '{ path = "data/norms.csv" }'
        )
    if "layers" not in value:
        _refuse_unknown(value, ("path",), here)
        path = _inside(_string(value, "path", here), f"{here}.path")
        return DataSpec(name=name, source=FileData(path=path))
    _refuse_unknown(value, ("layers", "path", "revision"), here)
    uri = _string(value, "layers", here)
    if not _RECORD_URI.fullmatch(uri):
        raise ManifestError(
            f"{here}.layers: {uri!r} is not a record AT-URI in DID form "
            "(at://did:.../<collection>/<rkey>)"
        )
    if "path" not in value:
        raise ManifestError(
            f"{here} must give path, the Lairs dataset directory holding "
            f"{uri} (lairs pull writes one)"
        )
    path = _inside(_string(value, "path", here), f"{here}.path")
    revision = _string(value, "revision", here) if "revision" in value else ""
    if revision and not _COMMIT.fullmatch(revision):
        raise ManifestError(
            f"{here}.revision must be a full Lairs commit ID (64 hexadecimal digits)"
        )
    return DataSpec(name=name, source=LayersData(uri=uri, path=path, revision=revision))


def package_subdir(path: str) -> str:
    """Normalize a package subdirectory that stays within a repository."""
    posix = PurePosixPath(path)
    if (
        posix.is_absolute()
        or ".." in posix.parts
        or PureWindowsPath(path).drive
        or "\\" in path
    ):
        raise ManifestError(
            "the package subdirectory must be relative to the repository root"
        )
    return posix.as_posix() if posix.parts else ""


def package_directory(repository: Path, subdir: str) -> Path:
    """Resolve a package subdirectory without following links out of the checkout."""
    root = repository.resolve()
    directory = (root / package_subdir(subdir)).resolve()
    if not directory.is_relative_to(root):
        raise ManifestError("the package subdirectory resolves outside its repository")
    return directory


def implicit_index(names: tuple[str, ...], *, where: str) -> str:
    """Choose a registry for an unqualified version.

    A declared default takes precedence. A sole declared index also serves
    as the default.
    """
    if not names or DEFAULT_INDEX_NAME in names:
        return DEFAULT_INDEX_NAME
    if len(names) == 1:
        return names[0]
    raise ManifestError(
        f'{where} must name its index (index = "..."): the manifest declares '
        f"several: {', '.join(names)}"
    )


def _feature_names(value: TomlValue, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ManifestError(f"{where} must be a list of strings")
    return tuple(sorted({item for item in value if isinstance(item, str)}))


def _features(
    features: Mapping[str, TomlValue], package: str, dependencies: set[str], where: str
) -> tuple[Feature, ...]:
    parsed: list[Feature] = []
    for name, value in sorted(features.items()):
        here = f"{where}: features.{name}"
        if not is_name(name):
            raise ManifestError(f"{here}: a feature name is a lowercase identifier")
        if isinstance(value, list):
            value = {"dependencies": value}
        if not isinstance(value, dict):
            raise ManifestError(f"{here} must be a list of dependencies or a table")
        _refuse_unknown(value, ("dependencies", "modules"), here)
        names = _feature_names(value.get("dependencies", []), f"{here}.dependencies")
        unknown = sorted(set(names) - dependencies)
        if unknown:
            raise ManifestError(
                f"{here} names undeclared dependencies: {', '.join(unknown)}"
            )
        modules = _feature_names(value.get("modules", []), f"{here}.modules")
        for module in modules:
            if _module_path(module, here).split(".")[0] != package:
                raise ManifestError(
                    f"{here} names module {module} outside package {package}"
                )
        parsed.append(Feature(name=name, dependencies=names, modules=modules))
    return tuple(parsed)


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
        a package name, a module is outside the package's namespace, a
        dependency names an undeclared index, the description is not one
        nonempty line of at most `DESCRIPTION_BYTES` bytes, an example name
        is not an identifier or repeats, or the manifest sets a description
        or examples without requiring `CATALOG_RELEASE` in ``quivers``.
    """
    try:
        document: dict[str, TomlValue] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ManifestError(f"{where}: {error}") from error
    _refuse_unknown(
        document,
        (
            "package",
            "holes",
            "links",
            "dependencies",
            "indexes",
            "data",
            "features",
            "workspaces",
        ),
        where,
    )
    package = _table(document, "package", where)
    if not package:
        raise ManifestError(f"{where}: a manifest needs a [package] table")
    _refuse_unknown(
        package,
        (
            "name",
            "version",
            "description",
            "modules",
            "source",
            "examples",
            "quivers",
            "language",
        ),
        f"{where}: package",
    )
    try:
        quivers = (
            constraint(_string(package, "quivers", f"{where}: package"))
            if "quivers" in package
            else ""
        )
    except VersionError as error:
        raise ManifestError(f"{where}: package.quivers: {error}") from error
    description, examples = _catalog(package, quivers, f"{where}: package")
    name = _string(package, "name", f"{where}: package")
    if not is_name(name):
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
        if value.startswith(SCHEME) and not is_actor(value[len(SCHEME) :].rstrip("/")):
            raise ManifestError(
                f"{where}: indexes.{index} = {value!r}: an atproto index is "
                "at://<handle-or-did>, naming the index's account alone"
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
            index = _declared_index(
                origin.index, indexes, where=f"{where}: dependencies.{dependency_name}"
            )
            dependency = dependency.with_(source=origin.with_(index=index))
        dependencies.append(dependency)
    data = tuple(
        _data(data_name, value, where)
        for data_name, value in sorted(_table(document, "data", where).items())
    )
    return Manifest(
        name=name,
        version=version,
        quivers=quivers,
        language=(
            _string(package, "language", f"{where}: package")
            if "language" in package
            else ""
        ),
        description=description,
        examples=examples,
        modules=tuple(sorted(modules)),
        source=Path(source).as_posix(),
        holes=tuple(holes),
        links=tuple(links),
        dependencies=tuple(dependencies),
        indexes=tuple(indexes),
        data=data,
        workspaces=tuple(
            _indexed_workspace(workspace, tuple(indexes), where)
            for workspace in _workspace_dependencies(document, where)
        ),
        features=_features(
            _table(document, "features", where),
            name,
            {dependency.name for dependency in dependencies},
            where,
        ),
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


class WorkspaceManifest(dx.Model):
    """A parsed ``qvr-workspace.toml``.

    Attributes
    ----------
    name : str
        The workspace's name, the first part of its members' published names;
        empty for a workspace that publishes nothing.
    members : tuple[str, ...]
        The member package directories, relative to the workspace's
        directory, as written.
    workspaces : tuple[WorkspaceDependency, ...]
        The workspace dependencies every member declares, by label.
    """

    members: tuple[str, ...]
    workspaces: tuple[WorkspaceDependency, ...] = ()
    name: str = ""


def parse_workspace_manifest(
    text: str, *, where: str = WORKSPACE_MANIFEST_NAME
) -> WorkspaceManifest:
    """Read a workspace manifest from its text.

    Parameters
    ----------
    text : str
        The TOML text.
    where : str
        The file name diagnostics name.

    Returns
    -------
    WorkspaceManifest
        The workspace manifest.

    Raises
    ------
    ManifestError
        If the text is not TOML, a key is unknown, ``name`` is not a name,
        ``members`` is not a nonempty list of directories, or a
        ``[workspaces]`` entry is malformed.
    """
    try:
        document: dict[str, TomlValue] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ManifestError(f"{where}: {error}") from error
    _refuse_unknown(document, ("workspace", "workspaces"), where)
    table = _table(document, "workspace", where)
    _refuse_unknown(table, ("name", "members"), f"{where}: workspace")
    name = _string(table, "name", f"{where}: workspace") if "name" in table else ""
    if "name" in table and not is_name(name):
        raise ManifestError(
            f"{where}: workspace.name {name!r} is not a workspace name: {NAME_RULE}"
        )
    members = table.get("members")
    if (
        not isinstance(members, list)
        or not members
        or not all(isinstance(member, str) and member for member in members)
    ):
        raise ManifestError(
            f"{where}: workspace.members must be a nonempty list of directories"
        )
    return WorkspaceManifest(
        name=name,
        members=tuple(str(member) for member in members),
        workspaces=_workspace_dependencies(document, where),
    )


def read_workspace_manifest(root: Path) -> WorkspaceManifest:
    """Read the workspace manifest of a directory.

    Parameters
    ----------
    root : Path
        The directory holding ``qvr-workspace.toml``.

    Returns
    -------
    WorkspaceManifest
        Its workspace manifest.

    Raises
    ------
    ManifestError
        If the directory has no workspace manifest or it is malformed.
    """
    path = root / WORKSPACE_MANIFEST_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ManifestError(f"{path}: {error}") from error
    return parse_workspace_manifest(text, where=str(path))


def find_workspace_root(start: Path) -> Path | None:
    """The nearest directory at or above a path that holds a workspace manifest.

    Parameters
    ----------
    start : Path
        A file or directory.

    Returns
    -------
    Path | None
        The workspace's directory, or ``None`` when no directory above has a
        ``qvr-workspace.toml``.
    """
    current = start.resolve()
    return next(
        (
            root
            for root in (current, *current.parents)
            if (root / WORKSPACE_MANIFEST_NAME).is_file()
        ),
        None,
    )


def member_workspace_root(directory: Path) -> Path | None:
    """The directory of the workspace a package is a member of.

    Parameters
    ----------
    directory : Path
        The package's directory.

    Returns
    -------
    Path | None
        The directory of the nearest workspace manifest at or above the
        package when it lists the package's directory among its members;
        ``None`` otherwise.

    Raises
    ------
    ManifestError
        If that workspace manifest is malformed.
    """
    root = find_workspace_root(directory)
    if root is None:
        return None
    resolved = directory.resolve()
    members = read_workspace_manifest(root).members
    return (
        root if any((root / name).resolve() == resolved for name in members) else None
    )


def _granted_reference(workspace: WorkspaceDependency) -> str:
    """A workspace dependency's reference, with the index that grants its name.

    Parameters
    ----------
    workspace : WorkspaceDependency
        The dependency.

    Returns
    -------
    str
        ``@<publisher>/<name>``, or ``<name> (index <index>)``.
    """
    reference = workspace.reference()
    return f"{reference} (index {workspace.index})" if workspace.index else reference


def inherit_workspaces(
    manifest: Manifest, inherited: tuple[WorkspaceDependency, ...], *, where: str
) -> Manifest:
    """Add a workspace manifest's workspace dependencies to a member's manifest.

    A label the member also declares must name the same workspace; the two
    entries are then one requirement on its larger minimum, which minimal
    version selection would select anyway.

    Parameters
    ----------
    manifest : Manifest
        The member's own manifest.
    inherited : tuple[WorkspaceDependency, ...]
        The workspace manifest's ``[workspaces]`` entries.
    where : str
        The workspace manifest's file, for diagnostics.

    Returns
    -------
    Manifest
        The manifest with every inherited entry.

    Raises
    ------
    ManifestError
        If a label names two workspaces, or two minima on different
        compatibility lines.
    """
    merged = {workspace.label: workspace for workspace in manifest.workspaces}
    for entry in inherited:
        workspace = _indexed_workspace(entry, manifest.indexes, where)
        own = merged.get(workspace.label)
        if own is None:
            merged[workspace.label] = workspace
            continue
        here = f"{where}: workspaces.{workspace.label}"
        if (own.reference(), own.index) != (workspace.reference(), workspace.index):
            raise ManifestError(
                f"{here} names {_granted_reference(workspace)}, but package "
                f"{manifest.name} gives the label to {_granted_reference(own)}"
            )
        if not own.minimum.compatible(workspace.minimum):
            raise ManifestError(
                f"{here} requires {workspace.minimum.render_line()} of "
                f"{workspace.reference()}, but package {manifest.name} requires "
                f"{own.minimum.render_line()}"
            )
        if workspace.minimum.key() > own.minimum.key():
            merged[workspace.label] = own.with_(minimum=workspace.minimum)
    return manifest.with_(workspaces=tuple(merged[label] for label in sorted(merged)))


def read_member_manifest(directory: Path) -> Manifest:
    """Read a package's manifest with what its workspace manifest adds.

    The nearest ``qvr-workspace.toml`` at or above the package applies when
    it lists the package's directory among its members; its
    ``[workspaces]`` entries then join the package's own
    (`inherit_workspaces`). Any other package reads as `read_manifest`
    reads it.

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
        If either manifest is malformed.
    """
    return with_member_workspaces(read_manifest(directory), directory)


def with_member_workspaces(manifest: Manifest, directory: Path) -> Manifest:
    """Add what a package's workspace manifest adds to its parsed manifest.

    Parameters
    ----------
    manifest : Manifest
        The package's own manifest, as parsed.
    directory : Path
        The package's directory.

    Returns
    -------
    Manifest
        The manifest with the ``[workspaces]`` entries of the nearest
        ``qvr-workspace.toml`` listing the directory as a member, or the
        manifest itself when there is none.

    Raises
    ------
    ManifestError
        If the workspace manifest is malformed or conflicts with the
        package's own entries.
    """
    root = member_workspace_root(directory)
    inherited = () if root is None else read_workspace_manifest(root).workspaces
    if root is None or not inherited:
        return manifest
    return inherit_workspaces(
        manifest, inherited, where=str(root / WORKSPACE_MANIFEST_NAME)
    )


__all__ = [
    "CATALOG_RELEASE",
    "DESCRIPTION_BYTES",
    "DataSource",
    "DataSpec",
    "Dependency",
    "DependencySource",
    "EXAMPLES_DIRECTORY",
    "EXAMPLES_LIMIT",
    "EXAMPLE_NAME_BYTES",
    "FileData",
    "GitSource",
    "HoleSpec",
    "IndexSource",
    "IndexSpec",
    "LOCKFILE_NAME",
    "LayersData",
    "LinkSpec",
    "MANIFEST_NAME",
    "Manifest",
    "ManifestError",
    "PackageSource",
    "PathSource",
    "TomlValue",
    "WORKSPACE_MANIFEST_NAME",
    "WorkspaceDependency",
    "WorkspaceManifest",
    "example_names",
    "find_package_root",
    "find_workspace_root",
    "inherit_workspaces",
    "parse_manifest",
    "parse_workspace_manifest",
    "read_manifest",
    "read_member_manifest",
    "read_workspace_manifest",
    "single_line",
    "with_member_workspaces",
]
