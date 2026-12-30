"""Read the dependencies of a build at the running compiler's language surface.

A fetched package is the source its author wrote, at the surface of the
Quivers release they wrote it with. A build reads it at the running
compiler's surface: `read_package` migrates its modules over the hops
``qvr migrate`` runs, and gives the package at the directory that holds the
migrated copy. The fetched files are never written.

The surface a package is written at (`written_surface`) is a function of what
the package states. A version record or a manifest that has a ``language``
field names it. A package that has none is written at the earliest surface its
``quivers`` constraint admits, the one surface its author declared it valid
at. A package that states neither has no surface to read it at, and is
refused.

This rule holds for every package fetched from outside the project: a git
dependency, a version of a git index, and a version published as an atproto
record. A path dependency is source being developed beside the root package,
so it is read as written, and ``qvr migrate`` moves it.

A copy has the modules a dependent can read: those the package exposes or
fills a hole with, and those they import. Its other modules, such as its
examples, are left out.

The migrated copy is a function of the package's files, the surface they are
written at, the compiler that migrates them, and the dependencies they are
read with. The compiler is Quivers and what it requires
(`quivers.incremental.engine.compiler_identity`): environments that differ in
the packages of its extras share a copy, and a migration that asks for
ArcWeight fails. The digest of these is its key in the user's cache
(``$XDG_CACHE_HOME/quivers/surfaces``, or ``~/.cache/quivers/surfaces``), or in
the directory ``$QVR_SURFACE_DIR`` names, so every project that uses the package
shares one copy. A process whose code may differ from that compiler
(`quivers._engine_files`) makes a copy of its own.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from collections.abc import Callable
from contextvars import Context
from pathlib import Path
from typing import TYPE_CHECKING

import didactic.api as dx
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion
from packaging.version import Version as ReleaseNumber

from quivers._atomic import exclusive_file_lock
from quivers._engine_files import store_usable
from quivers._grammar_manifest import SCHEMA_COMMITS
from quivers._lazy import lazy_module
from quivers.core.relations.engine.arcweight_backend import without_arcweight
from quivers.dsl.compiler import CompileError
from quivers.dsl.literate.tangle import read_module_text
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.modules.loader import MODULE_SUFFIXES
from quivers.dsl.parser import ParseError
from quivers.dsl.parser._registry import ParseTree
from quivers.dsl.parser.scopes import analyze_names
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.packages.lockfile import LockedModule
from quivers.packages.resolve import Edge, Resolution, ResolutionError
from quivers.packages.sources import Package
from quivers.qiec.content_hash import CoreJson, content_digest, tagged_digest

if TYPE_CHECKING:
    from quivers.cli import migrate as _migrate
    from quivers.cli import migrations as _migrations
    from quivers.incremental import engine as _engine
else:
    _migrate = lazy_module("quivers.cli.migrate")
    _migrations = lazy_module("quivers.cli.migrations")
    _engine = lazy_module("quivers.incremental.engine")

SURFACE_DIRECTORY_VARIABLE = "QVR_SURFACE_DIR"
"""The variable that names the directory of the migrated copies."""

FETCHED_SOURCES = ("git", "index", "atproto")
"""The kinds of package a build fetches from outside the project."""

_UNRELEASED = "unreleased:"
_TREE = "tree"
_PINS = "pins.json"

_contents: dict[str, str] = {}
"""The digest of each fetched package's modules, by directory: a fetched
commit's files never change."""

_reads: dict[str, SurfaceCopy] = {}
"""The migrated copies this process has read, by key."""

_at_surface: set[Path] = set()
"""The package directories whose files are at the running surface, as this
process has read them."""


class SurfaceError(ResolutionError):
    """A fetched package that cannot be read at the running surface.

    Its message names the package and, for a refusal of one module, the
    module's file.
    """


class SurfaceCopy(dx.Model):
    """A fetched package's modules at the running surface.

    Attributes
    ----------
    directory : str
        The package's directory in the migrated copy.
    modules : tuple[LockedModule, ...]
        The hashes of its exposed modules as the running compiler reads the
        copy, no hole linked.
    """

    directory: str
    modules: tuple[LockedModule, ...] = ()


class _CopyPins(dx.Model):
    """The hashes stored beside a migrated copy."""

    modules: tuple[LockedModule, ...]


def running_surface() -> str:
    """The name of the running compiler's surface.

    Returns
    -------
    str
        The release that names it: the last release of the migration chain
        when no hop leads from it to the current grammar. A compiler whose
        surface no release names yet, as in a development checkout, is named
        by its grammar's schema commit.
    """
    release, head = _migrations.CHAIN[-2:]
    if not crosses_hop(release):
        return release
    return f"{_UNRELEASED}{SCHEMA_COMMITS[head][:16]}"


def require_released_surface() -> None:
    """Refuse to publish from a compiler whose surface no release names.

    A record states the surface its modules are written at, and only the
    compiler that has an unreleased surface could read them.

    Raises
    ------
    SurfaceError
        If the running compiler's surface has no release's name.
    """
    surface = running_surface()
    if surface.startswith(_UNRELEASED):
        raise SurfaceError(
            f"this Quivers reads the QVR surface {surface}, which no release names, "
            "so no installed Quivers could read what it publishes; publish with a "
            "released Quivers (--dry-run shows the entry without publishing it)"
        )


def crosses_hop(surface: str) -> bool:
    """Whether a source written at a surface must be migrated to be read.

    Parameters
    ----------
    surface : str
        A release of the migration chain, or `running_surface`'s name.

    Returns
    -------
    bool
        Whether some hop from the surface to the running one is not the
        identity.
    """
    if surface.startswith(_UNRELEASED):
        return False
    chain = _migrations.CHAIN
    start = chain.index(surface)
    return any(
        pair not in _migrations.IDENTITY_PAIRS
        for pair in zip(chain[start:], chain[start + 1 :])
    )


def _releases() -> dict[str, ReleaseNumber]:
    """The releases of the migration chain, oldest first, with their numbers.

    The chain also has revisions between two releases, which no published
    source is written at.
    """
    return {
        name: ReleaseNumber(name)
        for name in _migrations.CHAIN[:-1]
        if name.startswith("v")
    }


def _lower_bound(constraint: str) -> ReleaseNumber | None:
    """The version a constraint bounds the admitted releases from below by.

    Parameters
    ----------
    constraint : str
        A constraint on the Quivers version, possibly empty.

    Returns
    -------
    ReleaseNumber | None
        The greatest of its specifiers' lower bounds, or ``None`` when no
        specifier gives one.
    """
    bounds: list[ReleaseNumber] = []
    for specifier in SpecifierSet(constraint):
        if specifier.operator not in (">=", ">", "~=", "==", "==="):
            continue
        try:
            bounds.append(ReleaseNumber(specifier.version.removesuffix(".*")))
        except InvalidVersion:
            continue
    return max(bounds, default=None)


def written_surface(package: Package) -> str:
    """The surface a fetched package's modules are written at.

    Parameters
    ----------
    package : Package
        A package fetched from outside the project.

    Returns
    -------
    str
        The surface its version record or manifest names; else the one of the
        earliest release its ``quivers`` constraint admits, which is the last
        release of the migration chain not after the constraint's lower bound.

    Raises
    ------
    SurfaceError
        If it names a surface the running compiler does not have, or names
        none and its constraint has no lower bound in the migration chain.
    """
    releases = _releases()
    named = package.language
    if named:
        if named in releases or named == running_surface():
            return named
        raise SurfaceError(
            f"{package.describe()} is written at the QVR surface {named}, which this "
            f"Quivers does not have (its own is {running_surface()}); upgrade Quivers"
        )
    constraint = package.manifest.quivers
    bound = _lower_bound(constraint)
    admitted = (
        [name for name, number in releases.items() if number <= bound]
        if bound is not None
        else []
    )
    if not admitted:
        stated = (
            f"its constraint quivers = {constraint!r} has no lower bound"
            if constraint
            else "its manifest has neither `language` nor a `quivers` constraint"
        )
        raise SurfaceError(
            f"{package.describe()} does not say which QVR surface it is written at: "
            f"{stated}. Its owner must publish a version whose [package] table sets "
            "`language`, or `quivers` with a lower bound"
        )
    return admitted[-1]


def _files_by_module(package: Package) -> dict[str, tuple[Path, ...]]:
    """The files that give each module of a package, by dotted path."""
    root = package.module_root()
    placed: dict[str, tuple[Path, ...]] = {}
    for module in package.module_paths():
        *parents, stem = module.split(".")
        candidates = (
            root.joinpath(*parents, stem + suffix) for suffix in MODULE_SUFFIXES
        )
        placed[module] = tuple(file for file in candidates if file.is_file())
    return placed


def module_files(package: Package) -> dict[Path, bytes]:
    """The files of a package's modules.

    Parameters
    ----------
    package : Package
        The package.

    Returns
    -------
    dict[Path, bytes]
        The bytes of each module's file, in module order.
    """
    return {
        file: file.read_bytes()
        for files in _files_by_module(package).values()
        for file in files
    }


def _readable(package: Package, written: str) -> dict[Path, bytes]:
    """The files of the modules a build that depends on a package can read.

    Parameters
    ----------
    package : Package
        The fetched package.
    written : str
        The surface it is written at.

    Returns
    -------
    dict[Path, bytes]
        The bytes of the file of each module it exposes or fills a hole with
        by default, and of each of its modules these import or link, directly
        or not. No dependent may import another, such as an example.

    Raises
    ------
    SurfaceError
        If one of them does not parse at ``written``.
    """
    placed = _files_by_module(package)
    pending = [
        *package.manifest.modules,
        *(hole.default for hole in package.manifest.holes if hole.default),
    ]
    found: dict[Path, bytes] = {}
    while pending:
        for file in placed.pop(pending.pop(), ()):
            found[file] = file.read_bytes()
            source = read_module_text(file).encode("utf-8")
            try:
                schema = _migrations.parse_validated_source(written, source)
            except _migrations.MigrationError as error:
                stated = (
                    f"names the surface {written}"
                    if package.language
                    else f"requires quivers = {package.manifest.quivers!r}, whose "
                    f"earliest surface is {written}"
                )
                raise SurfaceError(
                    f"{file}: {package.describe()} {stated}, and this module does "
                    f"not parse there: {error}"
                ) from error
            names = analyze_names(ParseTree(schema, source))
            pending.extend(record.path for record in names.imports)
            pending.extend(record.module for record in names.links)
    return {file: found[file] for file in sorted(found)}


def _content(package: Package) -> str:
    """The digest of a package's modules: their paths and bytes."""
    found = _contents.get(package.directory)
    if found is not None and package.source in FETCHED_SOURCES:
        return found
    directory = Path(package.directory)
    digest = tagged_digest(
        "surface-modules",
        [
            [file.relative_to(directory).as_posix(), content_digest(data)]
            for file, data in module_files(package).items()
        ],
    )
    _contents[package.directory] = digest
    return digest


def _needed(package: Package, resolution: Resolution) -> tuple[Package, ...]:
    """The packages a package depends on, directly or not, by name."""
    found: dict[str, Package] = {}
    pending = list(resolution.dependencies_of(package.name))
    while pending:
        name = pending.pop()
        dependency = resolution.package(name)
        if name in found or dependency is None:
            continue
        found[name] = dependency
        pending.extend(resolution.dependencies_of(name))
    return tuple(found[name] for name in sorted(found))


def _copy_key(package: Package, written: str, dependencies: tuple[Package, ...]) -> str:
    """The digest of what determines a package's migrated copy."""

    def described(item: Package) -> CoreJson:
        fetched = item.source in FETCHED_SOURCES
        return [
            item.name,
            item.version.render(),
            item.commit,
            item.record,
            written_surface(item) if fetched else "",
            "" if item.source == "builtin" else _content(item),
        ]

    return tagged_digest(
        "surface-copy",
        {
            "package": described(package),
            "written": written,
            "read": running_surface(),
            "compiler": _engine.compiler_identity(),
            "dependencies": [described(item) for item in dependencies],
        },
    )


_OWN = uuid.uuid4().hex
"""What marks a copy that only this process may read."""


def _store() -> Path:
    """The directory of the migrated copies: the one named, or the user's."""
    named = os.environ.get(SURFACE_DIRECTORY_VARIABLE)
    if named:
        return Path(named)
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "quivers" / "surfaces"


def at_running_surface(file: Path) -> bool:
    """Whether a file belongs to a package this process read at its surface.

    Parameters
    ----------
    file : Path
        A module's file.

    Returns
    -------
    bool
        Whether the file lies in the directory `read_package` gave for a
        fetched package.
    """
    return not _at_surface.isdisjoint(file.resolve(strict=False).parents)


def read_copy(
    package: Package,
    resolution: Resolution,
    pins: Callable[[Resolution], tuple[LockedModule, ...]],
) -> SurfaceCopy | None:
    """A fetched package's copy at the running surface, migrated once.

    Parameters
    ----------
    package : Package
        A package of the build.
    resolution : Resolution
        The build. Only the package's own dependencies are read from it, so
        the copy does not depend on what imports the package.
    pins : Callable[[Resolution], tuple[LockedModule, ...]]
        Checks the exposed modules of a build's root and gives their hashes.

    Returns
    -------
    SurfaceCopy | None
        The migrated copy, or ``None`` for a package read as written: one of
        the project's own, or one written at the running surface.

    Raises
    ------
    SurfaceError
        If the package names no surface, a module does not parse at the
        surface it is written at, a hop refuses a module, or the migrated
        modules do not check.
    """
    if package.source not in FETCHED_SOURCES:
        return None
    written = written_surface(package)
    if not crosses_hop(written):
        _at_surface.add(Path(package.directory).resolve())
        return None
    dependencies = _needed(package, resolution)
    key = _copy_key(package, written, dependencies)
    found = _reads.get(key)
    if found is None:
        for dependency in dependencies:
            read_copy(dependency, resolution, pins)
        store = _store()
        store.mkdir(parents=True, exist_ok=True)
        with exclusive_file_lock(store / f"{key}.lock"):
            target = store / key
            if target.is_dir() and not store_usable("read surface-copy"):
                target = store / f"{key}-{_OWN}"
            if not target.is_dir():
                # A new context: what the reader observes and records of its
                # own check does not include the making of a copy.
                Context().run(
                    without_arcweight()(_migrate_copy),
                    package,
                    written,
                    dependencies,
                    resolution,
                    target,
                    pins,
                )
                if not target.name.endswith(_OWN) and not store_usable(
                    "write surface-copy"
                ):
                    target = target.rename(store / f"{key}-{_OWN}")
        relative = Path(package.directory).relative_to(package.checkout)
        found = SurfaceCopy(
            directory=str(target / _TREE / relative),
            modules=_CopyPins.model_validate_json(
                (target / _PINS).read_text(encoding="utf-8")
            ).modules,
        )
        _reads[key] = found
    _at_surface.add(Path(found.directory).resolve())
    return found


def _migrate_copy(
    package: Package,
    written: str,
    dependencies: tuple[Package, ...],
    resolution: Resolution,
    target: Path,
    pins: Callable[[Resolution], tuple[LockedModule, ...]],
) -> None:
    """Write a package's migrated copy and the hashes of its modules.

    Parameters
    ----------
    package : Package
        The fetched package.
    written : str
        The surface it is written at.
    dependencies : tuple[Package, ...]
        The packages it needs, each already read at the running surface.
    resolution : Resolution
        The build that selected them.
    target : Path
        The copy's directory, which appears only once it is complete.
    pins : Callable[[Resolution], tuple[LockedModule, ...]]
        Checks the exposed modules of a build's root and gives their hashes.

    Raises
    ------
    SurfaceError
        If a module does not parse at ``written``, a hop refuses one, or the
        migrated modules do not check.
    """
    sources = _readable(package, written)
    build = Resolution(
        root=package.with_(source="path", location=""),
        packages=dependencies,
        edges=tuple(
            Edge(package=item.name, dependencies=resolution.dependencies_of(item.name))
            for item in (package, *dependencies)
        ),
    )
    try:
        migrated = _migrate.migrate_package(sources, build, written)
    except _migrations.MigrationError as error:
        file = (
            error.path
            if isinstance(error, _migrations.FileMigrationError)
            else package.directory
        )
        raise SurfaceError(
            f"{file}: {package.describe()} is written at the QVR surface {written} and "
            f"does not migrate to {running_surface()}: {error}"
        ) from error
    checkout = Path(package.checkout)
    staging = Path(tempfile.mkdtemp(prefix=".migrate-", dir=target.parent))
    try:
        tree = staging / _TREE
        shutil.copytree(checkout, tree, symlinks=True)
        for file in module_files(package).keys() - sources.keys():
            (tree / file.relative_to(checkout)).unlink()
        for file, data in migrated.items():
            (tree / file.relative_to(checkout)).write_bytes(data)
        directory = tree / Path(package.directory).relative_to(checkout)
        try:
            modules = pins(build.with_(root=build.root.with_(directory=str(directory))))
        except (
            CompileError,
            ModuleError,
            ParseError,
            QiecDiagnosticError,
        ) as error:
            raise SurfaceError(
                f"{package.describe()} is written at the QVR surface {written}, and its "
                f"modules do not check once migrated to {running_surface()}: "
                + str(error).replace(str(directory), package.directory)
            ) from error
        (staging / _PINS).write_text(
            _CopyPins(modules=modules).model_dump_json(), encoding="utf-8"
        )
        staging.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


__all__ = [
    "SurfaceError",
]
