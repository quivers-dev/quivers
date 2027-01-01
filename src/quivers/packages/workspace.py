"""Building a package and its dependencies.

A `Workspace` is a root package (the directory holding ``qvr.toml``) and the
build its manifest resolves to. It provides:

* `PackageLoader`, which finds a module path in the package whose name is
  its first segment, so every module of the build is found without search
  roots;
* the visibility rule: a module imports the modules of its own package, and
  the *exposed* modules of the packages its package depends on; any other
  import is refused, naming the import;
* the link set: every package's default links, overridden by the root
  manifest's ``[links]``;
* `Workspace.lock`, which resolves the manifest afresh, checks every module
  of every package, and writes ``qvr.lock`` with each module's content
  hashes;
* `Workspace.build`, which resolves against the lockfile, can build
  offline once its pins are cached, refuses a lockfile the manifest has moved
  away from, refuses any module whose hashes differ from their pins, refuses
  any data dependency whose content differs from its pin, and checks every
  module of the root package;
* `Workspace.data`, which reads the bytes of one of the root package's data
  dependencies, verified against the lockfile.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import didactic.api as dx

from quivers.dsl.literate.tangle import module_stem
from quivers.dsl.modules.loader import MODULE_SUFFIXES
from quivers.dsl.modules import (
    ChainLoader,
    FileSystemLoader,
    MappingLoader,
    ModuleLoader,
    FlatProgram,
    HoleModule,
    ModuleGraph,
    ModuleInterface,
    ModuleSource,
    SourceLocation,
    SourceModule,
    interpret,
    load_graph,
    module_display,
    parse_module_path,
)
from quivers._atomic import atomic_output, exclusive_file_lock
from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.dsl import check_flat_program
from quivers.packages.data import (
    DataError,
    check_data,
    pin_data,
    read_data,
    stale_data,
)
from quivers.packages.git import GitCache
from quivers.packages.lockfile import (
    LockedData,
    LockedModule,
    LockedPackage,
    Lockfile,
    read_lockfile,
    render_lockfile,
)
from quivers.packages.manifest import (
    LOCKFILE_NAME,
    MANIFEST_NAME,
    DataSpec,
    Manifest,
    ManifestError,
    find_package_root,
    parse_manifest,
    read_manifest,
    with_member_workspaces,
)
from quivers.packages.atindex import PublishedVersion, Publisher
from quivers.packages.atworkspace import PublishedWorkspaceRelease
from quivers.packages.lineage import Succession, lineage_of, lineages
from quivers.packages.atnames import split_package_uri
from quivers.packages.index import IndexEntry, PackageIndex
from quivers.packages.resolve import (
    Edge,
    Resolution,
    ResolutionError,
    Resolver,
    SiblingPackage,
    UnlistedVersion,
    check_runtime,
)
from quivers.packages.release_cache import (
    load_cached_versions,
    load_cached_successions,
    load_cached_workspaces,
    store_cached_versions,
    store_cached_successions,
    store_cached_workspaces,
)
from quivers.packages.surface import (
    FETCHED_SOURCES,
    crosses_hop,
    read_copy,
    running_surface,
    written_surface,
)
from quivers.packages.versions import Version
from quivers.dsl.modules.loader import STANDARD_LIBRARY_ROOT
from quivers.packages.sources import (
    Package,
    PackageSources,
    standard_library,
)
from quivers.qiec.content_hash import module_hashes, tagged_digest
from quivers.qiec.module import QiecModule
from quivers.qiec.names import split_module


if TYPE_CHECKING:
    from quivers.packages._checked_pins import LockCheck

type PackageErrorCode = Literal[
    "package-module-private",
    "package-not-a-dependency",
    "package-module-outside",
    "package-hole-unlisted",
    "package-hole-unknown",
    "package-link-conflict",
    "package-pin-mismatch",
    "package-lock-stale",
    "package-module-missing",
    "package-data-unreadable",
    "package-data-mismatch",
]
"""The codes a package diagnostic carries."""


class PackageError(ValueError):
    """A build that violates a package rule or disagrees with its pins.

    Parameters
    ----------
    code : PackageErrorCode
        The stable code.
    message : str
        What is wrong.
    location : SourceLocation | None
        Where, when the refusal points at source.
    """

    def __init__(
        self,
        code: PackageErrorCode,
        message: str,
        location: SourceLocation | None = None,
    ) -> None:
        self.code: PackageErrorCode = code
        self.message = message
        self.location = location
        prefix = f"{location.render()}: " if location is not None else ""
        super().__init__(f"{prefix}error[{code}]: {message}")


class PackageLoader:
    """Find a module in the package its path's first segment names.

    Parameters
    ----------
    packages : Iterable[Package]
        Every package of the build.
    read : Callable[[Package], Package]
        Gives a package at the directory its modules are read from, called
        when a module of the package is first found.
    """

    def __init__(
        self, packages: Iterable[Package], read: Callable[[Package], Package]
    ) -> None:
        self.packages = {package.name: package for package in packages}
        self._read = read
        self._loaders: dict[str, FileSystemLoader] = {}

    def find(self, path: tuple[str, ...]) -> tuple[ModuleSource, ...]:
        """The source of a module path, from its package.

        Parameters
        ----------
        path : tuple[str, ...]
            The module path's segments.

        Returns
        -------
        tuple[ModuleSource, ...]
            The module's source, or nothing when no package of the build
            provides it.

        Raises
        ------
        SurfaceError
            If the package is fetched and cannot be read at the running
            compiler's language surface.
        """
        package = self.package_of(path)
        if package is None or not package.contains_module(path):
            return ()
        loader = self._loaders.get(package.name)
        if loader is None:
            loader = FileSystemLoader((self._read(package).module_root(),))
            self._loaders[package.name] = loader
        return loader.find(path)

    def available(self) -> tuple[str, ...]:
        """Every module the build's packages provide.

        Returns
        -------
        tuple[str, ...]
            The dotted paths, sorted.
        """
        return tuple(
            sorted(
                path
                for package in self.packages.values()
                for path in package.module_paths()
            )
        )

    def package_of(self, path: tuple[str, ...]) -> Package | None:
        """The package providing a module path.

        Parameters
        ----------
        path : tuple[str, ...]
            The module path's segments.

        Returns
        -------
        Package | None
            The package named by its first segment, if the build has one.
        """
        return self.packages.get(path[0]) if path else None


class BuiltModule(ValueModel):
    """One module of a package, checked.

    Attributes
    ----------
    path : str
        The module's path.
    package : str
        Its package's name.
    interface : ModuleInterface
        Its public interface.
    core : str
        The hash of its checked declarations.
    qiec : QiecModule | None
        The checked core of its flat program (or, for a module that needs
        unfilled holes, of its checking program); ``None`` for a module
        that declares nothing with a core form (only signatures, say).
    flat : FlatProgram
        Its flat program.
    holes : tuple[str, ...]
        The holes its graph has that modules of its own package declare.
    """

    path: str
    package: str
    interface: ModuleInterface
    core: str
    holes: tuple[str, ...] = ()
    qiec: QiecModule | None = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    flat: FlatProgram = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def pin(self) -> LockedModule:
        """The module's pin.

        Returns
        -------
        LockedModule
            Its path and hashes.
        """
        return LockedModule(
            path=self.path, core=self.core, interface=self.interface.digest()
        )


def module_core_hash(module: QiecModule | None) -> str:
    """The hash of a root module's own checked declarations.

    The root's declarations are the ones with bare names in its flat
    program; each enters by its declaration kind and content hash, so
    renaming, reformatting, and comments leave the hash unchanged.

    Parameters
    ----------
    module : QiecModule | None
        The checked core of a flat program; ``None`` for a module with no
        core declarations, which hashes as the empty set.

    Returns
    -------
    str
        The digest.
    """
    if module is None:
        return tagged_digest("package-module", [])
    own = sorted(
        f"{declaration.kind}:{declaration.hash}"
        for declaration in module_hashes(module).declarations
        if split_module(declaration.name)[0] is None
    )
    return tagged_digest("package-module", list(own))


class Workspace:
    """A root package and its build.

    Parameters
    ----------
    root : Path
        The root package's directory.
    cache : GitCache | None
        The git cache; the project's own (`GitCache.for_package`) when
        omitted.
    standard_library_root : Path
        Where the standard library's modules are.
    root_entry : IndexEntry | None
        The record of the root package when it is a published release, whose
        requirements then come from the record (`Resolver`).
    """

    def __init__(
        self,
        root: Path,
        *,
        cache: GitCache | None = None,
        standard_library_root: Path = STANDARD_LIBRARY_ROOT,
        root_entry: IndexEntry | None = None,
    ) -> None:
        self.root = root.resolve()
        self.root_entry = root_entry
        self.cache = cache if cache is not None else GitCache.for_package(self.root)
        self.sources = PackageSources(self.root, self.cache)
        self.standard_library_root = standard_library_root

    @classmethod
    def discover(
        cls,
        start: Path,
        *,
        cache: GitCache | None = None,
        standard_library_root: Path = STANDARD_LIBRARY_ROOT,
    ) -> Workspace:
        """The workspace of the package containing a path.

        Parameters
        ----------
        start : Path
            A file or directory inside the package.
        cache : GitCache | None
            The git cache, as for the constructor.
        standard_library_root : Path
            Where the standard library's modules are.

        Returns
        -------
        Workspace
            The workspace.

        Raises
        ------
        ManifestError
            If no directory at or above ``start`` has a ``qvr.toml``.
        """
        root = find_package_root(start)
        if root is None:
            raise ManifestError(
                f"no qvr.toml at or above {start}: a package is a directory with a "
                "qvr.toml manifest"
            )
        return cls(root, cache=cache, standard_library_root=standard_library_root)

    # -- resolution -----------------------------------------------------------

    def resolve(
        self,
        *,
        locked: Lockfile | None = None,
        features: tuple[str, ...] | None = None,
        prior: Lockfile | None = None,
        members: Mapping[str, SiblingPackage] | None = None,
    ) -> Resolution:
        """Resolve the root manifest.

        Parameters
        ----------
        locked : Lockfile | None
            A lockfile whose index commits, git commits, and features to use.
        features : tuple[str, ...] | None
            The enabled features when locking. Uses the manifest defaults
            when omitted.
        prior : Lockfile | None
            The lockfile being replaced, whose release of a within-version
            pair a fresh resolution keeps.
        members : Mapping[str, SiblingPackage] | None
            Packages, by member name, that supply a published dependency they
            satisfy in place of its release (`Resolver`).

        Returns
        -------
        Resolution
            The build.

        Raises
        ------
        ResolutionError
            If no build satisfies the requirements.
        """
        return Resolver(
            self.sources,
            locked=locked,
            prior=prior,
            features=features,
            members=members,
            standard_library_root=self.standard_library_root,
            root_entry=self.root_entry,
        ).resolve()

    def locked_build(self, locked: Lockfile) -> Resolution:
        """The build a lockfile records, read from the lockfile alone.

        The manifest is not consulted beyond the root package itself: each
        package is materialized from its pinned source (a directory, a git
        commit, the index entry at the locked index commit, the atproto
        version record of the locked CID, or the standard library), so the
        build migrated *from* stays reachable after the manifest has moved
        on.

        Parameters
        ----------
        locked : Lockfile
            The lockfile.

        Returns
        -------
        Resolution
            The locked build.

        Raises
        ------
        PackageError
            If a locked package no longer has the version the lockfile
            records, or a published entry or record changed under its pin.
        GitError
            If a pinned commit cannot be read.
        """
        root = self.sources.root_package(locked.features)
        check_runtime(root.manifest)
        packages: list[Package] = []
        for pinned in locked.packages:
            if pinned.source == "builtin":
                package = standard_library(self.standard_library_root)
            elif pinned.source == "path":
                package = self.sources.directory(self.root / pinned.location)
            elif pinned.source == "git":
                package = self.sources.git(
                    pinned.location, pinned.commit, revision=pinned.revision
                )
            elif pinned.source == "atproto":
                package = self._locked_record(pinned)
            else:
                index_record = next(
                    (item for item in locked.indexes if item.url == pinned.location),
                    None,
                )
                if index_record is None:
                    raise PackageError(
                        "package-lock-stale",
                        f"qvr.lock pins {pinned.identity().render()} from the index "
                        f"{pinned.location}, "
                        "which it records no commit of",
                    )
                index = PackageIndex.open(
                    index_record.name,
                    index_record.url,
                    self.cache,
                    commit=index_record.commit,
                )
                entry = index.entry(pinned.identity(), pinned.version)
                check_runtime(entry)
                if pinned.commit and entry.commit != pinned.commit:
                    raise PackageError(
                        "package-lock-stale",
                        f"qvr.lock pins {pinned.identity().render()} "
                        f"{pinned.version.render()} at "
                        f"{pinned.commit[:12]}, but the index {pinned.location} now "
                        f"lists it at {entry.commit[:12]}",
                    )
                if entry.data != pinned.data:
                    raise PackageError(
                        "package-lock-stale",
                        f"qvr.lock pins the data of {pinned.identity().render()} "
                        f"{pinned.version.render()} as {_data_summary(pinned.data)}, "
                        f"but the index {pinned.location} now publishes "
                        f"{_data_summary(entry.data)}",
                    )
                package = self.sources.git(
                    entry.url, entry.commit, source="index", subdir=entry.subdir
                )
                package = package.with_(
                    location=pinned.location,
                    workspace=pinned.workspace,
                    published=entry.modules,
                    published_data=entry.data,
                    language=entry.language or package.language,
                )
            if package.version != pinned.version:
                raise PackageError(
                    "package-lock-stale",
                    f"qvr.lock pins {pinned.identity().render()} "
                    f"{pinned.version.render()}, but its "
                    f"source now holds {package.describe()}",
                )
            check_runtime(package.manifest)
            packages.append(package)
        edges = [Edge(package=root.name, dependencies=locked.dependencies)]
        edges.extend(
            Edge(package=pinned.name, dependencies=pinned.dependencies)
            for pinned in locked.packages
        )
        return Resolution(
            root=root,
            packages=tuple(sorted(packages, key=lambda item: item.name)),
            edges=tuple(sorted(edges, key=lambda item: item.package)),
            indexes=locked.indexes,
            grants=locked.grants,
            listings=locked.listings,
            handles=locked.handles,
        )

    def _locked_record(self, pinned: LockedPackage) -> Package:
        """A locked atproto package, from the version record its CID pins.

        Parameters
        ----------
        pinned : LockedPackage
            The locked package, whose location is its package's AT-URI.

        Returns
        -------
        Package
            The package at the commit the record names.

        Raises
        ------
        PackageError
            If the version record's CID or commit is not the one the
            lockfile pins.
        """
        did, name = split_package_uri(pinned.location)
        published = Publisher.open(did).version(name, pinned.version)
        if published.cid != pinned.record:
            raise PackageError(
                "package-lock-stale",
                f"qvr.lock pins {published.uri} as the record {pinned.record}, but "
                f"it is now {published.cid}: a published version never changes",
            )
        entry = published.entry
        check_runtime(entry)
        if entry.commit != pinned.commit:
            raise PackageError(
                "package-lock-stale",
                f"qvr.lock pins {pinned.identity().render()} "
                f"{pinned.version.render()} at "
                f"{pinned.commit[:12]}, but {published.uri} names "
                f"{entry.commit[:12]}",
            )
        package = self.sources.git(
            entry.url, entry.commit, source="atproto", subdir=entry.subdir
        )
        return package.with_(
            location=pinned.location,
            published=entry.modules,
            published_data=entry.data,
            record=published.cid,
            language=entry.language or package.language,
        )

    def loader(self, resolution: Resolution) -> PackageLoader:
        """The loader of a resolved build.

        Parameters
        ----------
        resolution : Resolution
            The build.

        Returns
        -------
        PackageLoader
            Finds every module of every package.
        """
        return PackageLoader(
            resolution.all_packages(),
            lambda package: self.read_package(package, resolution),
        )

    def read_package(self, package: Package, resolution: Resolution) -> Package:
        """A package at the directory its modules are read from.

        Parameters
        ----------
        package : Package
            A package of the build.
        resolution : Resolution
            The build.

        Returns
        -------
        Package
            The package itself when its modules are read as written, or the
            package at its copy migrated to the running compiler's language
            surface (`quivers.packages.surface`).

        Raises
        ------
        SurfaceError
            If the package is fetched and cannot be read at that surface.
        """
        copy = read_copy(package, resolution, self._exposed_pins)
        return package if copy is None else package.with_(directory=copy.directory)

    def _exposed_pins(self, build: Resolution) -> tuple[LockedModule, ...]:
        """The hashes of the exposed modules of a build's root."""
        root = Workspace(
            Path(build.root.directory),
            cache=self.cache,
            standard_library_root=self.standard_library_root,
        )
        return tuple(
            root.build_module(path, build).pin() for path in build.root.manifest.modules
        )

    def links(self, resolution: Resolution) -> dict[str, str]:
        """The links of a build: default links, then the root's own.

        Parameters
        ----------
        resolution : Resolution
            The build.

        Returns
        -------
        dict[str, str]
            Hole path to filling module.

        Raises
        ------
        PackageError
            If two packages give one hole different defaults and the root
            does not link it.
        """
        own = {link.hole: link.module for link in resolution.root.manifest.links}
        defaults: dict[str, tuple[str, str]] = {}
        for package in resolution.all_packages():
            for hole in package.manifest.holes:
                if not hole.default or hole.path in own:
                    continue
                prior = defaults.get(hole.path)
                if prior is not None and prior[0] != hole.default:
                    raise PackageError(
                        "package-link-conflict",
                        f"packages {prior[1]} and {package.identity().render()} give the "
                        f"hole "
                        f"{hole.path} different defaults ({prior[0]} and "
                        f"{hole.default}); link it in [links] of "
                        f"{resolution.root.name}",
                    )
                defaults.setdefault(
                    hole.path, (hole.default, package.identity().render())
                )
        merged = {path: module for path, (module, _package) in defaults.items()}
        merged.update(own)
        return dict(sorted(merged.items()))

    # -- loading --------------------------------------------------------------

    def load(
        self,
        module: str,
        resolution: Resolution,
        *,
        extra_links: Mapping[str, str] | None = None,
        overlay: Mapping[str, str] | None = None,
        overlay_labels: Mapping[str, str] | None = None,
    ) -> ModuleGraph:
        """Load the module graph rooted at one module of the build.

        Parameters
        ----------
        module : str
            The root module's path.
        resolution : Resolution
            The build.
        extra_links : Mapping[str, str] | None
            Links beyond the build's (an experiment's), which win.
        overlay : Mapping[str, str] | None
            Module texts, by path, read instead of the packages' files (an
            editor's buffers, a migration's output).
        overlay_labels : Mapping[str, str] | None
            The label of an overlaid module, by path: the file its places
            are reported in. A module without one is labelled by its path.

        Returns
        -------
        ModuleGraph
            The checked graph, linked with the build's links for the holes
            it has.

        Raises
        ------
        PackageError
            If no package provides the module, or an import or link
            crosses a package boundary the rules forbid.
        ModuleError
            If the graph does not load or resolve.
        """
        loader = self.loader(resolution)
        finder: ModuleLoader = (
            ChainLoader(
                (
                    MappingLoader(
                        dict(overlay), label="<overlay>", labels=overlay_labels
                    ),
                    loader,
                )
            )
            if overlay
            else loader
        )
        path = parse_module_path(module)
        found = finder.find(path)
        if not found:
            raise PackageError(
                "package-module-missing",
                f"no package of the build provides module {module}",
            )
        source = found[0]
        unlinked = load_graph(source, finder)
        links = dict(self.links(resolution))
        links.update(extra_links or {})
        # Link only the holes some module imports: a hole a module merely
        # declares is needed by no code of this graph.
        holes = {
            ".".join(resolved.module.path)
            for checked in unlinked.checked.values()
            for resolved in checked.imports
            if isinstance(resolved.module, HoleModule)
        }
        relevant = {hole: filler for hole, filler in links.items() if hole in holes}
        graph = load_graph(source, finder, links=relevant) if relevant else unlinked
        self._check_visibility(graph, resolution, loader)
        return graph

    def _check_visibility(
        self, graph: ModuleGraph, resolution: Resolution, loader: PackageLoader
    ) -> None:
        for identity, checked in graph.checked.items():
            if not isinstance(identity, SourceModule):
                continue
            importer = loader.package_of(identity.path)
            if importer is None:
                continue
            for resolved in checked.imports:
                target = resolved.module
                if not isinstance(target, SourceModule):
                    continue
                location = SourceLocation(
                    file=checked.source.label,
                    line=resolved.record.line,
                    column=resolved.record.column,
                )
                self._check_reach(importer, target, resolution, loader, location)
        for hole, link in graph.links.items():
            filler = link.filler
            if not isinstance(filler, SourceModule) or not isinstance(hole, HoleModule):
                continue
            declaring = link.location.file
            owner = next(
                (
                    loader.package_of(identity.path)
                    for identity, checked in graph.checked.items()
                    if isinstance(identity, SourceModule)
                    and checked.source.label == declaring
                ),
                None,
            )
            self._check_reach(
                owner or resolution.root, filler, resolution, loader, link.location
            )

    @staticmethod
    def _check_reach(
        importer: Package,
        target: SourceModule,
        resolution: Resolution,
        loader: PackageLoader,
        location: SourceLocation,
    ) -> None:
        provider = loader.package_of(target.path)
        dotted = module_display(target)
        if provider is None or provider.name == importer.name:
            return
        if provider.name not in resolution.dependencies_of(importer.name):
            raise PackageError(
                "package-not-a-dependency",
                f"module {dotted} belongs to package {provider.identity().render()}, which "
                f"package "
                f"{importer.name} does not depend on; add it to [dependencies] of "
                f"{importer.name}",
                location,
            )
        if dotted not in provider.manifest.modules:
            exposed = ", ".join(provider.manifest.modules) or "none"
            raise PackageError(
                "package-module-private",
                f"module {dotted} is private to package "
                f"{provider.identity().render()}; it exposes "
                f"{exposed}",
                location,
            )

    # -- checking -------------------------------------------------------------

    def build_module(
        self,
        module: str,
        resolution: Resolution,
        *,
        extra_links: Mapping[str, str] | None = None,
        overlay: Mapping[str, str] | None = None,
    ) -> BuiltModule:
        """Check one module of the build as a root.

        Parameters
        ----------
        module : str
            The module's path.
        resolution : Resolution
            The build.
        extra_links : Mapping[str, str] | None
            Links beyond the build's.
        overlay : Mapping[str, str] | None
            Module texts read instead of the packages' files.

        Returns
        -------
        BuiltModule
            The checked module and its hashes. A module that needs holes no
            link fills is hashed by its checking program, which checks it
            against the holes' signatures.

        Raises
        ------
        PackageError
            If an import crosses a package boundary the rules forbid.
        ModuleError
            If the graph does not load or resolve.
        CompileError
            If the module does not compile.
        """
        graph = self.load(module, resolution, extra_links=extra_links, overlay=overlay)
        flat = interpret(graph)
        loader = self.loader(resolution)
        provider = loader.package_of(parse_module_path(module))
        name = provider.name if provider is not None else ""
        checked = self._check_core(module, graph, flat)
        return BuiltModule(
            path=module,
            package=name,
            interface=graph.checked[graph.root].interface,
            core=module_core_hash(checked),
            qiec=checked,
            flat=flat,
            holes=self._module_holes(name, graph),
        )

    @staticmethod
    def _check_core(
        module: str, graph: ModuleGraph, flat: FlatProgram
    ) -> QiecModule | None:
        label = graph.loaded[graph.root].source.label
        # A module that needs holes no link fills checks against the holes'
        # signatures alone; its checking program is its core.
        return check_flat_program(flat, module_name=module, file_path=label).core

    @staticmethod
    def _module_holes(name: str, graph: ModuleGraph) -> tuple[str, ...]:
        return tuple(
            sorted(
                ".".join(hole.path)
                for hole, declaration in graph.holes.items()
                if isinstance(declaration.module, SourceModule)
                and declaration.module.path[:1] == (name,)
            )
        )

    def _pin_reader(self, resolution: Resolution) -> Callable[[str], LockCheck]:
        """Reuse only dependency core hashes, after loading the current graph."""
        from quivers.packages._checked_pins import CheckedPins, LockCheck

        pins = CheckedPins(self.root)
        loader = self.loader(resolution)

        def read(path: str) -> LockCheck:
            package = loader.package_of(parse_module_path(path))
            if package is None or package.name == resolution.root.name:
                built = self.build_module(path, resolution)
                return LockCheck(built.holes, built.pin())
            graph = self.load(path, resolution)
            flat = interpret(graph)
            interface = graph.checked[graph.root].interface.digest()
            core = pins.core(
                path,
                graph,
                flat,
                interface,
                package.manifest.active_features or (),
                resolution.root.manifest.active_features or (),
                lambda: module_core_hash(self._check_core(path, graph, flat)),
            )
            return LockCheck(
                self._module_holes(package.name, graph),
                LockedModule(path=path, core=core, interface=interface),
            )

        return read

    def build_package(
        self, package: Package, resolution: Resolution
    ) -> tuple[BuiltModule, ...]:
        """Check the modules of one package that the build pins.

        The root package's every module is checked; a dependency's exposed
        modules are (its private modules are checked through them).

        Parameters
        ----------
        package : Package
            A package of the build.
        resolution : Resolution
            The build.

        Returns
        -------
        tuple[BuiltModule, ...]
            The checked modules, by path.

        Raises
        ------
        PackageError
            If an exposed module does not exist or a hole is unlisted.
        ModuleError
            If a module does not load or resolve.
        CompileError
            If a module does not compile.
        """
        built = tuple(
            self.build_module(path, resolution)
            for path in self._package_modules(package, resolution)
        )
        self._check_holes(package, {hole for module in built for hole in module.holes})
        return built

    @staticmethod
    def _package_modules(package: Package, resolution: Resolution) -> tuple[str, ...]:
        available = package.module_paths()
        for exposed in package.manifest.modules:
            if exposed not in available:
                raise PackageError(
                    "package-module-missing",
                    f"package {package.identity().render()} exposes {exposed}, which is no file "
                    f"below {package.module_root()}",
                )
        return (
            available
            if package.name == resolution.root.name
            else package.manifest.modules
        )

    def pinned_modules(
        self, package: Package, resolution: Resolution
    ) -> tuple[BuiltModule, ...]:
        """The checked modules a lockfile pins for one dependency.

        The standard library ships with quivers, so its version (the
        release it ships with) identifies its content: it is not checked
        or pinned module by module. Every other dependency's exposed
        modules are.

        Parameters
        ----------
        package : Package
            A dependency of the build.
        resolution : Resolution
            The build.

        Returns
        -------
        tuple[BuiltModule, ...]
            Its pinned modules, by path.

        Raises
        ------
        PackageError
            If a module violates a package rule.
        ModuleError
            If a module does not load or resolve.
        CompileError
            If a module does not compile.
        """
        if package.source == "builtin":
            return ()
        return self.build_package(package, resolution)

    @staticmethod
    def _check_holes(package: Package, declared: set[str]) -> None:
        listed = {hole.path for hole in package.manifest.holes}
        for path in sorted(declared - listed):
            raise PackageError(
                "package-hole-unlisted",
                f"package {package.identity().render()} declares the hole {path}, which [holes] of "
                "its manifest does not list; list it, with its default link if it "
                "has one",
            )
        for path in sorted(listed - declared):
            raise PackageError(
                "package-hole-unknown",
                f"package {package.identity().render()} lists the hole {path} in [holes], but none "
                "of its modules declares it",
            )

    # -- locking and building -------------------------------------------------

    def lock(
        self,
        *,
        features: tuple[str, ...] | None = None,
        check: bool = True,
        jobs: int = 1,
    ) -> Lockfile:
        """Resolve the manifest afresh, check the packages, and pin them and their data.

        Every module of the root package and every module a dependency
        exposes is checked as `quivers.dsl.check_flat_program` checks it,
        so a package whose own source does not load does not lock.

        Parameters
        ----------
        features : tuple[str, ...] | None
            The enabled features, or `None` to use the package defaults.
        check : bool
            Also check the modules of registered releases against the pins
            their version records publish, instead of taking those pins.
        jobs : int
            The most worker processes that check modules at once.

        Returns
        -------
        Lockfile
            The lockfile, also written beside the manifest.

        Raises
        ------
        ResolutionError
            If no build satisfies the requirements.
        PackageError
            If a module violates a package rule, or an indexed version's
            modules differ from the hashes its index entry publishes.
        ModuleError
            If a module does not load or resolve.
        CompileError
            If a module does not compile.
        """
        lockfile = self.plan_lock(features=features, check=check, jobs=jobs)
        self.write_lock(lockfile)
        return lockfile

    def plan_lock(
        self,
        *,
        features: tuple[str, ...] | None = None,
        check: bool = True,
        jobs: int = 1,
    ) -> Lockfile:
        """Prepare the lock `lock` would write, with the same options.

        A within-version pair keeps the release the current lockfile pins.
        """
        prior = read_lockfile(self.root)
        return self._lockfile(
            self.resolve(features=features, prior=prior), check=check, jobs=jobs
        )

    def _lock_guard(self) -> Path:
        directory = self.root / ".qvr"
        directory.mkdir(exist_ok=True)
        return directory / "lockfile.lock"

    def write_lock(self, lockfile: Lockfile) -> None:
        """Write a verified lock beside the manifest."""
        with exclusive_file_lock(self._lock_guard()):
            self._write_lock(lockfile)

    def _write_lock(self, lockfile: Lockfile) -> None:
        with atomic_output(self.root / LOCKFILE_NAME, source_mode=0o644) as file:
            file.write_text(render_lockfile(lockfile), encoding="utf-8")

    def edit_dependencies(
        self,
        edit: Callable[[str], str],
        *,
        relock: bool = True,
        adding: bool = False,
        jobs: int = 1,
    ) -> Lockfile | None:
        """Prepare the edited manifest and checked lock before replacing either.

        ``jobs`` sets the maximum number of worker processes when relocking.
        """
        with exclusive_file_lock(self._lock_guard()):
            path = self.root / MANIFEST_NAME
            original = path.read_bytes()
            text = edit(original.decode("utf-8"))
            manifest = with_member_workspaces(
                parse_manifest(text, where=str(path)), self.root
            )
            locked = read_lockfile(self.root) if relock else None
            updated = (
                self._lockfile(
                    self._resolve_edit(manifest, locked, adding=adding), jobs=jobs
                )
                if relock
                else None
            )
            with atomic_output(path) as output:
                output.write_bytes(text.encode("utf-8"))
            try:
                if updated is not None:
                    self._write_lock(updated)
            except OSError:
                with atomic_output(path) as output:
                    output.write_bytes(original)
                raise
            return updated

    def relock(self, preferences: Lockfile, *, jobs: int = 1) -> Lockfile:
        """Write the lockfile of the manifest as it stands, preferring a build.

        Parameters
        ----------
        preferences : Lockfile
            The versions and git commits to keep where the manifest still
            admits them. Nothing else it holds is read.
        jobs : int
            Maximum number of worker processes for module checks.

        Returns
        -------
        Lockfile
            The lockfile, also written beside the manifest.

        Raises
        ------
        ResolutionError
            If the manifest does not resolve.
        """
        with exclusive_file_lock(self._lock_guard()):
            manifest = with_member_workspaces(read_manifest(self.root), self.root)
            resolution = self._resolve_kept(manifest, preferences, adding=False)
            lockfile = self._lockfile(resolution, jobs=jobs)
            self._write_lock(lockfile)
            return lockfile

    def _resolve_edit(
        self, manifest: Manifest, locked: Lockfile | None, *, adding: bool
    ) -> Resolution:
        resolution = self._resolve_kept(manifest, locked, adding=adding)
        if locked is not None:
            self._check_retained_sources(locked, resolution)
        return resolution

    def _resolve_kept(
        self, manifest: Manifest, locked: Lockfile | None, *, adding: bool
    ) -> Resolution:
        """Resolve a manifest, keeping as many locked selections as it admits.

        Parameters
        ----------
        manifest : Manifest
            The manifest.
        locked : Lockfile | None
            The selections to keep.
        adding : bool
            Whether an index may be read anew for a version its locked
            commit does not list.

        Returns
        -------
        Resolution
            The build.

        Raises
        ------
        ResolutionError
            If the manifest does not resolve.
        """
        sources = PackageSources(self.root, self.cache, root_manifest=manifest)

        refreshed: set[str] = set()

        def resolve(keep: frozenset[str] | None) -> Resolution:
            while True:
                resolver = Resolver(
                    sources,
                    locked=locked,
                    preserve=True,
                    fresh_indexes=frozenset(refreshed),
                    keep=keep,
                    standard_library_root=self.standard_library_root,
                    root_entry=self.root_entry,
                )
                try:
                    return resolver.resolve()
                except UnlistedVersion as error:
                    if (
                        not adding
                        or locked is None
                        or error.index_url in refreshed
                        or not any(
                            index.url == error.index_url for index in locked.indexes
                        )
                    ):
                        raise
                    refreshed.add(error.index_url)

        try:
            resolution = resolve(None)
        except ResolutionError:
            if locked is None:
                raise
            # First solve the edited graph, then retain as many of its compatible pins as possible.
            retained: frozenset[str] = frozenset()
            resolution = resolve(retained)
            for package in locked.packages:
                if package.source not in ("index", "atproto"):
                    continue
                trial = retained | {package.name}
                try:
                    resolution = resolve(trial)
                except ResolutionError:
                    continue
                retained = trial
        return resolution

    def update(self, name: str, *, dry_run: bool = False, jobs: int = 1) -> Lockfile:
        """Update one locked dependency, holding compatible selections for other packages.

        Parameters
        ----------
        name : str
            The locked package to update.
        dry_run : bool
            Prepare the update without writing it.
        jobs : int
            Maximum number of worker processes for module checks.

        Returns
        -------
        Lockfile
            The updated lockfile, also written beside the manifest.
        """
        with exclusive_file_lock(self._lock_guard()):
            return self._update(name, dry_run=dry_run, jobs=jobs)

    def _update(self, name: str, *, dry_run: bool, jobs: int) -> Lockfile:
        locked = read_lockfile(self.root)
        if locked is None:
            raise ResolutionError("Run qvr lock before qvr update.")
        target = locked.package(name)
        if target is None:
            raise ResolutionError(f"{name} is not a locked dependency")
        if target.source in ("builtin", "path"):
            raise ResolutionError(
                f"{name} comes from a {target.source} source and cannot be updated"
            )
        preferences = frozenset(
            pin.name for pin in locked.packages if pin.source in ("index", "atproto")
        ) - {name}
        index_commit = (
            self.cache.resolve(target.location, "") if target.source == "index" else ""
        )
        upper: Version | None = None
        while True:
            resolver = self._updating(locked, name, preferences, upper, index_commit)
            try:
                resolution = resolver.resolve()
                break
            except ResolutionError as conflict:
                candidates = resolver.candidates.copy()
                resolver = self._updating(
                    locked, name, frozenset(), upper, index_commit
                )
                try:
                    resolution = resolver.resolve()
                except ResolutionError:
                    candidates.update(resolver.candidates)
                    older = [
                        v for v in candidates if upper is None or v.key() < upper.key()
                    ]
                    if not older:
                        raise conflict from None
                    if upper is None:
                        older.remove(max(older, key=Version.key))
                    upper = max(older, key=Version.key) if older else target.version
                    continue
                kept: frozenset[str] = frozenset()
                for preference in sorted(preferences):
                    trial = kept | {preference}
                    try:
                        resolution = self._updating(
                            locked, name, trial, upper, index_commit
                        ).resolve()
                    except ResolutionError:
                        continue
                    kept = trial
                break
        selected = resolution.package(name)
        if selected is None:
            raise ResolutionError(
                f"{name} is no longer in the dependency graph. Run qvr lock."
            )
        crossed = lineage_of(target.location, lineages(resolution.successions))
        if selected.source != target.source or not (
            selected.location == target.location
            or (target.source == "atproto" and crossed.holds(selected.location))
        ):
            raise ResolutionError(f"The source of {name} changed. Run qvr lock.")
        if selected.version.key() < target.version.key():
            raise ResolutionError(
                f"no compatible update for {name} {target.version.render()}"
            )
        self._check_retained_sources(locked, resolution, replacing=name)
        updated = self._lockfile(resolution, jobs=jobs).with_(selective=True)
        if not dry_run:
            self._write_lock(updated)
        return updated

    @staticmethod
    def _check_retained_sources(
        locked: Lockfile, resolution: Resolution, *, replacing: str = ""
    ) -> None:
        for package in resolution.packages:
            old = locked.package(package.name)
            if (
                package.name != replacing
                and old is not None
                and (package.source, package.location, package.version)
                == (old.source, old.location, old.version)
                and (package.commit, package.record) != (old.commit, old.record)
            ):
                raise ResolutionError(
                    f"the published source of {package.identity().render()} "
                    f"{package.version.render()} "
                    "changed under its lockfile pin"
                )

    def _updating(
        self,
        locked: Lockfile,
        name: str,
        keep: frozenset[str],
        upper: Version | None,
        index_commit: str,
    ) -> Resolver:
        return Resolver(
            self.sources,
            locked=locked,
            refresh=name,
            keep=keep,
            upper=upper,
            index_commit=index_commit,
            standard_library_root=self.standard_library_root,
            root_entry=self.root_entry,
        )

    def _lockfile(
        self, resolution: Resolution, *, check: bool = True, jobs: int = 1
    ) -> Lockfile:
        if jobs < 1:
            raise ValueError("jobs must be at least one")
        root = resolution.root
        # Link overrides can change the checked core of a published module.
        linked_defaults = bool(self.links(resolution))
        linked = not check and linked_defaults
        published = {
            package.name
            for package in resolution.packages
            if package.source in ("index", "atproto")
        }
        migrated = {
            package.name: copy
            for package in resolution.packages
            if (copy := read_copy(package, resolution, self._exposed_pins)) is not None
        }
        reuse = published if not (check or linked) else set()
        # A migrated copy's hashes were taken with no hole linked.
        settled = set(migrated) if not linked_defaults else set()
        work = tuple(
            module
            for package in resolution.packages
            if package.source != "builtin"
            and package.name not in (settled if package.name in migrated else reuse)
            for module in package.manifest.modules
        )
        if jobs > 1:
            work += root.module_paths()
        workers: AbstractContextManager[Callable[[str], LockCheck]]
        if jobs > 1 and len(work) > 1:
            from quivers.packages._lock_workers import lock_workers

            workers = lock_workers(self, resolution, work, jobs)
        else:
            workers = nullcontext(self._pin_reader(resolution))
        with workers as read:
            packages: list[LockedPackage] = []
            for package in resolution.packages:
                authority = (
                    f"index {package.location} publishes"
                    if package.source == "index"
                    else f"{package.location} publishes"
                )
                if package.name in migrated:
                    # The published hashes are of the modules as written, which
                    # the record's CID and the commit pin; the lock pins the
                    # modules as the build reads them.
                    pins = (
                        migrated[package.name].modules
                        if package.name in settled
                        else self._checked_pins(package, resolution, read)
                    )
                elif package.name in reuse:
                    modules = self._package_modules(package, resolution)
                    pins = _published_pins(package, modules, authority)
                else:
                    pins = self._checked_pins(package, resolution, read)
                data = _pin_package_data(package)
                if package.name in published:
                    if package.name not in reuse and package.name not in migrated:
                        _compare_pins(package, package.published, pins, authority)
                    _compare_data_pins(package, package.published_data, data, authority)
                packages.append(
                    LockedPackage(
                        name=package.name,
                        version=package.version,
                        source=package.source,
                        location=package.location,
                        workspace=package.workspace,
                        commit=package.commit,
                        revision=package.revision,
                        record=package.record,
                        language=(
                            written_surface(package)
                            if package.source in FETCHED_SOURCES
                            else ""
                        ),
                        surface=(running_surface() if package.name in migrated else ""),
                        dependencies=resolution.dependencies_of(package.name),
                        modules=pins,
                        data=data,
                    )
                )
            data = _pin_package_data(root)
            # the root package's own modules are checked by every lock, as
            # its dependencies' are, so a package locks only if it loads
            self._checked_pins(root, resolution, read)
        return Lockfile(
            root=resolution.root.name,
            dependencies=resolution.dependencies_of(resolution.root.name),
            indexes=resolution.indexes,
            packages=tuple(packages),
            data=data,
            grants=resolution.grants,
            listings=resolution.listings,
            handles=resolution.handles,
            features=resolution.root.manifest.active_features,
            selective=resolution.selective,
            workspaces=resolution.locked_workspaces(),
            successions=resolution.locked_successions(),
        )

    def _checked_pins(
        self,
        package: Package,
        resolution: Resolution,
        read: Callable[[str], LockCheck],
    ) -> tuple[LockedModule, ...]:
        if package.source == "builtin":
            return ()
        checked = tuple(
            read(path) for path in self._package_modules(package, resolution)
        )
        self._check_holes(
            package, {hole for module in checked for hole in module.holes}
        )
        return tuple(module.pin for module in checked)

    def require_lock(self) -> Lockfile:
        """Read the current lockfile or diagnose a missing file."""
        locked = read_lockfile(self.root)
        if locked is None:
            raise PackageError(
                "package-lock-stale",
                f"{self.root / LOCKFILE_NAME} does not exist. To build, run `qvr lock` first.",
            )
        return locked

    def fetch(self) -> Lockfile:
        """Cache the sources and release records needed to replay a lock.

        A package written before the running compiler's language surface is
        migrated here, so a later build reads its cached copy.

        Returns
        -------
        Lockfile
            The lockfile.

        Raises
        ------
        PackageError
            If the package has no lockfile or the manifest has moved away
            from it.
        ResolutionError
            If a pinned release cannot be read, or a fetched package cannot
            be read at the running compiler's surface.
        """
        locked = self.require_lock()
        resolver = Resolver(
            self.sources,
            locked=locked,
            strict_pins=True,
            standard_library_root=self.standard_library_root,
            root_entry=self.root_entry,
        )
        resolution = resolver.resolve()
        self._check_against(locked, resolution)
        for package in resolution.packages:
            self.read_package(package, resolution)
        store_cached_versions(self.cache.directory, locked, resolver.versions_read)
        store_cached_workspaces(self.cache.directory, locked, resolver.workspaces_read)
        store_cached_successions(
            self.cache.directory, locked, resolver.successions_read
        )
        return locked

    def build(
        self, *, offline: bool = False
    ) -> tuple[Lockfile, tuple[BuiltModule, ...]]:
        """Build the root package against its lockfile.

        Parameters
        ----------
        offline : bool
            Replay the lock using only locally cached inputs.

        Returns
        -------
        tuple[Lockfile, tuple[BuiltModule, ...]]
            The lockfile and the root package's checked modules.

        Raises
        ------
        PackageError
            If the package has no lockfile, the manifest has moved away
            from it (``package-lock-stale``), or a module's hashes differ
            from its pins (``package-pin-mismatch``).
        ResolutionError
            If no build satisfies the requirements.
        ModuleError
            If a module does not load or resolve.
        CompileError
            If a module does not compile.
        """
        locked = self.require_lock()
        if offline:
            resolution = _offline_resolution(
                self,
                locked,
                load_cached_versions(self.cache.directory, locked),
                load_cached_workspaces(self.cache.directory, locked),
                load_cached_successions(self.cache.directory, locked),
            )
        else:
            resolution = self.resolve(locked=locked)
            self._check_against(locked, resolution)
        read = self._pin_reader(resolution)
        for package in resolution.packages:
            pinned = locked.package(package.name)
            assert pinned is not None
            pins = self._checked_pins(package, resolution, read)
            _compare_pins(package, pinned.modules, pins, "qvr.lock pins")
            _check_package_data(package, pinned.data)
        _check_package_data(resolution.root, locked.data)
        return locked, self.build_package(resolution.root, resolution)

    def data_pin(self, name: str) -> tuple[DataSpec, LockedData]:
        """Look up one of the root package's data dependencies and its pin.

        Reads no data: the pin is what ``qvr.lock`` records for the entry
        as ``qvr.toml`` declares it.

        Parameters
        ----------
        name : str
            The name the root manifest's ``[data]`` table gives it.

        Returns
        -------
        tuple[DataSpec, LockedData]
            The manifest's entry and the lockfile's pin for it.

        Raises
        ------
        PackageError
            If the manifest declares no such data
            (``package-data-unreadable``), or the package has no lockfile
            or the lockfile does not pin the entry as the manifest declares
            it (``package-lock-stale``).
        """
        root = self.sources.root_package()
        spec = root.manifest.datum(name)
        if spec is None:
            declared = ", ".join(item.name for item in root.manifest.data) or "none"
            raise PackageError(
                "package-data-unreadable",
                f"package {root.name} declares no data {name!r} in its [data] "
                f"table (it declares {declared})",
            )
        locked = read_lockfile(self.root)
        pin = locked.datum(name) if locked is not None else None
        if pin is None or stale_data((spec,), (pin,), root.name):
            raise PackageError(
                "package-lock-stale",
                f"qvr.lock does not pin data {name} as qvr.toml declares it; run "
                "`qvr lock` first",
            )
        return spec, pin

    def data(self, name: str) -> bytes:
        """Read one of the root package's data dependencies.

        Parameters
        ----------
        name : str
            The name the root manifest's ``[data]`` table gives it.

        Returns
        -------
        bytes
            The content the lockfile pins, verified: a file's bytes, or a
            Layers collection's portable snapshot, which
            ``LayersSnapshot.from_bytes(content, digest=pin.blake3)`` opens.

        Raises
        ------
        PackageError
            As `data_pin`, or if the content cannot be read or differs
            from its pin (``package-data-unreadable``,
            ``package-data-mismatch``).
        """
        spec, pin = self.data_pin(name)
        root = self.sources.root_package()
        try:
            return read_data(pin, spec, Path(root.directory), root.name)
        except DataError as error:
            raise PackageError(error.code, error.message) from error

    def _check_against(self, locked: Lockfile, resolution: Resolution) -> None:
        stale: list[str] = []
        if locked.root != resolution.root.name:
            stale.append(
                f"the root package is {resolution.root.name}, not {locked.root}"
            )
        if locked.features != resolution.root.manifest.active_features:
            stale.append("the root package's selected features changed")
        if locked.dependencies != resolution.dependencies_of(resolution.root.name):
            stale.append("the root package's dependencies changed")
        stale.extend(
            stale_data(resolution.root.manifest.data, locked.data, resolution.root.name)
        )
        for grant in resolution.grants:
            if grant not in locked.grants:
                stale.append(
                    f"{grant.index} grants {grant.name} to {grant.subject}, which the "
                    "lockfile does not record"
                )
        for listing in resolution.listings:
            if listing not in locked.listings:
                stale.append(
                    f"{listing.release} (record {listing.record}) lists "
                    f"{listing.package}, which the lockfile does not record"
                )
        resolved = resolution.locked_workspaces()
        for release in locked.workspaces:
            if all(item.uri != release.uri for item in resolved):
                stale.append(f"workspace {release.uri} is no longer part of the build")
        for release in resolved:
            if release not in locked.workspaces:
                stale.append(
                    f"workspace {release.uri} resolves to release "
                    f"{release.version.render()} (record {release.record}), which the "
                    "lockfile does not record"
                )
        crossed = resolution.locked_successions()
        for succession in locked.successions:
            if all(item.claim != succession.claim for item in crossed):
                stale.append(
                    f"the build no longer relies on the succession {succession.claim} "
                    f"from {succession.predecessor} to {succession.successor}"
                )
        for succession in crossed:
            if succession not in locked.successions:
                stale.append(
                    f"the build relies on the succession {succession.claim} (record "
                    f"{succession.record}) from {succession.predecessor} to "
                    f"{succession.successor}, which the lockfile does not record"
                )
        for handle in resolution.handles:
            if handle not in locked.handles:
                stale.append(
                    f"the handle {handle.handle} resolves to {handle.did}, which the "
                    "lockfile does not record"
                )
        names = {package.name for package in resolution.packages}
        for package in locked.packages:
            if package.name not in names:
                stale.append(
                    f"{package.identity().render()} is no longer part of the build"
                )
        for package in resolution.packages:
            pinned = locked.package(package.name)
            if pinned is None:
                stale.append(f"{package.identity().render()} is new to the build")
                continue
            current = (
                package.version,
                package.source,
                package.location,
                package.workspace,
                package.commit,
                package.record,
                resolution.dependencies_of(package.name),
            )
            recorded = (
                pinned.version,
                pinned.source,
                pinned.location,
                pinned.workspace,
                pinned.commit,
                pinned.record,
                pinned.dependencies,
            )
            if current != recorded:
                stale.append(
                    f"{package.name} resolves to {package.describe()}, but the "
                    f"lockfile has {pinned.identity().render()} "
                    f"{pinned.version.render()}"
                    + (f" at {pinned.commit[:12]}" if pinned.commit else "")
                )
                continue
            stale.extend(stale_data(package.manifest.data, pinned.data, package.name))
            if package.source in FETCHED_SOURCES:
                stale.extend(_stale_surface(package, pinned))
        if stale:
            raise PackageError(
                "package-lock-stale",
                "the lockfile does not match the manifest: "
                + "; ".join(stale)
                + "; run `qvr lock` to resolve again",
            )


def _stale_surface(package: Package, pinned: LockedPackage) -> tuple[str, ...]:
    """How the surface a lockfile pins a package's modules at is out of date.

    Parameters
    ----------
    package : Package
        A fetched package of the build.
    pinned : LockedPackage
        Its entry in the lockfile.

    Returns
    -------
    tuple[str, ...]
        One line when the running compiler reads the package's modules at
        another surface than the entry pins them at; else nothing.
    """
    written = written_surface(package)
    surface = running_surface() if crosses_hop(written) else ""
    if pinned.surface == surface and pinned.language in ("", written):
        return ()
    return (
        f"the modules of {package.identity().render()} are pinned as read at the QVR surface "
        f"{pinned.surface or pinned.language or written}, and this Quivers reads them "
        f"at {surface or written}",
    )


def _pin_package_data(package: Package) -> tuple[LockedData, ...]:
    try:
        return tuple(
            pin_data(spec, Path(package.directory)) for spec in package.manifest.data
        )
    except DataError as error:
        raise PackageError(
            error.code, f"{package.describe()}: {error.message}"
        ) from error


def _check_package_data(package: Package, pins: tuple[LockedData, ...]) -> None:
    by_name = {pin.name: pin for pin in pins}
    for spec in package.manifest.data:
        try:
            check_data(by_name[spec.name], spec, Path(package.directory), package.name)
        except DataError as error:
            raise PackageError(error.code, error.message) from error


def _published_pins(
    package: Package, modules: tuple[str, ...], authority: str
) -> tuple[LockedModule, ...]:
    """Use a published version's hashes after checking its manifest's module set."""
    pins: dict[str, LockedModule] = {}
    for pin in package.published:
        if pins.setdefault(pin.path, pin) != pin:
            raise PackageError(
                "package-pin-mismatch",
                f"{authority} conflicting hashes for module {pin.path} of {package.describe()}",
            )
        for field, digest in (("core", pin.core), ("interface", pin.interface)):
            if len(digest) != 64 or any(
                char not in "0123456789abcdef" for char in digest
            ):
                raise PackageError(
                    "package-pin-mismatch",
                    f"{authority} an invalid {field} hash for module {pin.path} of {package.describe()}",
                )
    declared = set(modules)
    for path in sorted(pins.keys() - declared):
        raise PackageError(
            "package-pin-mismatch",
            f"{authority} module {path} of {package.describe()}, which the package no longer provides",
        )
    missing = sorted(declared - pins.keys())
    if missing:
        raise PackageError(
            "package-pin-mismatch",
            f"{package.describe()} provides {', '.join(missing)}, which {authority} no hash for",
        )
    return tuple(pins[path] for path in modules)


def _compare_pins(
    package: Package,
    expected: tuple[LockedModule, ...],
    actual: tuple[LockedModule, ...],
    authority: str,
) -> None:
    by_path = {module.path: module for module in actual}
    for pin in expected:
        found = by_path.get(pin.path)
        if found is None:
            raise PackageError(
                "package-pin-mismatch",
                f"{authority} module {pin.path} of {package.describe()}, which the "
                "package no longer provides",
            )
        for field in ("core", "interface"):
            want = getattr(pin, field)
            have = getattr(found, field)
            if want != have:
                raise PackageError(
                    "package-pin-mismatch",
                    f"{authority} {field} hash {want[:16]} for module {pin.path} of "
                    f"{package.describe()}, but its source has {have[:16]}: the "
                    "content changed under a pinned source",
                )
    extra = sorted(set(by_path) - {pin.path for pin in expected})
    if extra:
        raise PackageError(
            "package-pin-mismatch",
            f"{package.describe()} provides {', '.join(extra)}, which {authority} "
            "no hash for",
        )


def _data_summary(pins: tuple[LockedData, ...]) -> str:
    """Data pins in one phrase, for diagnostics.

    Parameters
    ----------
    pins : tuple[LockedData, ...]
        The pins.

    Returns
    -------
    str
        Each pin's name and the start of its digest, or ``no data``.
    """
    if not pins:
        return "no data"
    return ", ".join(
        f"{pin.name} at {pin.blake3[:12]}"
        for pin in sorted(pins, key=lambda item: item.name)
    )


def _pin_text(pin: LockedData) -> str:
    """One data pin, for diagnostics.

    Parameters
    ----------
    pin : LockedData
        The pin.

    Returns
    -------
    str
        Its location and digest, and for a Layers collection its URI,
        revision, and record count.
    """
    text = f"{pin.source} {pin.location} at {pin.blake3[:16]}"
    if pin.source == "layers":
        text += f" ({pin.uri} at {pin.revision[:12]}, {pin.records} records)"
    return text


def _compare_data_pins(
    package: Package,
    expected: tuple[LockedData, ...],
    actual: tuple[LockedData, ...],
    authority: str,
) -> None:
    """Refuse data pins that differ from the ones an authority records.

    Parameters
    ----------
    package : Package
        The package the pins belong to.
    expected : tuple[LockedData, ...]
        The pins the authority records.
    actual : tuple[LockedData, ...]
        The pins of the package's source.
    authority : str
        Who records ``expected``, as the start of a clause (``index main
        publishes``).

    Raises
    ------
    PackageError
        ``package-data-mismatch`` if a name is missing on either side or a
        pin differs.
    """
    by_name = {pin.name: pin for pin in actual}
    for pin in expected:
        found = by_name.get(pin.name)
        if found is None:
            raise PackageError(
                "package-data-mismatch",
                f"{authority} data {pin.name} of {package.describe()}, which the "
                "package no longer declares",
            )
        if found != pin:
            raise PackageError(
                "package-data-mismatch",
                f"{authority} data {pin.name} of {package.describe()} as "
                f"{_pin_text(pin)}, but its source pins {_pin_text(found)}: the "
                "data changed under a published version",
            )
    extra = sorted(set(by_name) - {pin.name for pin in expected})
    if extra:
        raise PackageError(
            "package-data-mismatch",
            f"{package.describe()} declares data {', '.join(extra)}, which "
            f"{authority} no pin for",
        )


def package_module_of(file: str | Path) -> tuple[Workspace, str] | None:
    """The package a module file belongs to, and the file's module path.

    A ``.qvr`` or ``.qvr.md`` file belongs to the nearest ``qvr.toml``
    when its path below the package's source directory begins with the
    package's name: ``coins/model.qvr`` below a package named
    ``coins`` whose ``source`` is ``.`` is the module ``coins.model``.

    Parameters
    ----------
    file : str | Path
        The file.

    Returns
    -------
    tuple[Workspace, str] | None
        The package's workspace and the module path, or ``None`` when no
        manifest is above the file or the file lies outside the package's
        namespace.

    Raises
    ------
    ManifestError
        If the nearest manifest is malformed.
    """
    path = Path(file).resolve()
    if not path.name.endswith(MODULE_SUFFIXES):
        return None
    directory = find_package_root(path)
    if directory is None:
        return None
    workspace = Workspace(directory)
    package = workspace.sources.root_package()
    module_root = package.module_root().resolve()
    if not path.is_relative_to(module_root):
        return None
    relative = path.relative_to(module_root)
    parts = (*relative.parts[:-1], module_stem(relative))
    if not parts or parts[0] != package.name:
        return None
    return workspace, ".".join(parts)


def _offline_resolution(
    workspace: Workspace,
    locked: Lockfile,
    versions: Mapping[str, PublishedVersion],
    workspaces: Mapping[str, PublishedWorkspaceRelease],
    successions: Mapping[str, Succession],
) -> Resolution:
    """Match the manifest to the fetched snapshot without resolving live names."""
    cache = GitCache(workspace.cache.directory, offline=True)
    resolver = Resolver(
        PackageSources(workspace.root, cache),
        locked=locked,
        strict_pins=True,
        cached_versions=versions,
        cached_workspaces=workspaces,
        cached_successions=successions,
        standard_library_root=workspace.standard_library_root,
        root_entry=workspace.root_entry,
    )
    resolution = resolver.resolve()
    workspace._check_against(locked, resolution)
    return resolution


_STANDING_BUILDS: ContextVar[Mapping[Path, Resolution]] = ContextVar(
    "quivers_standing_builds", default=MappingProxyType({})
)
"""The builds that stand for the ones `package_build` resolves, by root."""


@contextmanager
def standing_build(build: Resolution) -> Iterator[None]:
    """Read a package's modules in a given build within the scope.

    Parameters
    ----------
    build : Resolution
        The build `package_build` gives for its root's directory.

    Yields
    ------
    None
        Control, with the build standing.
    """
    root = Path(build.root.directory).resolve()
    token = _STANDING_BUILDS.set(
        MappingProxyType({**_STANDING_BUILDS.get(), root: build})
    )
    try:
        yield
    finally:
        _STANDING_BUILDS.reset(token)


def package_build(
    workspace: Workspace, *, members: Mapping[str, SiblingPackage] | None = None
) -> Resolution:
    """The build a package's modules are read in.

    Parameters
    ----------
    workspace : Workspace
        The package's workspace.
    members : Mapping[str, SiblingPackage] | None
        Packages, by member name, that supply a published dependency they
        satisfy when the manifest is resolved. A lockfile already
        records where each package comes from, so it is read as written.

    Returns
    -------
    Resolution
        The build a `standing_build` scope gives its root; else the one its
        ``qvr.lock`` records, or the one its manifest resolves to when it
        has no lockfile.

    Raises
    ------
    LockfileError
        If the lockfile is malformed.
    PackageError
        If a locked package no longer has the version the lockfile records.
    ResolutionError
        If no build satisfies the manifest's requirements.
    """
    standing = _STANDING_BUILDS.get().get(workspace.root)
    if standing is not None:
        return standing
    locked = read_lockfile(workspace.root)
    if locked is None:
        return workspace.resolve(members=members)
    if any(package.source == "atproto" for package in locked.packages):
        versions = load_cached_versions(workspace.cache.directory, locked)
        if versions:
            return _offline_resolution(
                workspace,
                locked,
                versions,
                load_cached_workspaces(workspace.cache.directory, locked),
                load_cached_successions(workspace.cache.directory, locked),
            )
    return workspace.locked_build(locked)


def load_package_file(
    file: str | Path, *, links: Mapping[str, str] | None = None
) -> ModuleGraph | None:
    """The module graph rooted at a file, read in its package's build.

    Parameters
    ----------
    file : str | Path
        The root module's file.
    links : Mapping[str, str] | None
        Links beyond the build's (an experiment's), which win.

    Returns
    -------
    ModuleGraph | None
        The checked graph, or ``None`` when the file is no module of a
        package (`package_module_of`).

    Raises
    ------
    ManifestError
        If the package's manifest is malformed.
    PackageError
        If an import or link crosses a package boundary the rules forbid,
        or the lockfile does not match the packages.
    ModuleError
        If the graph does not load or resolve.
    """
    found = package_module_of(file)
    if found is None:
        return None
    workspace, module = found
    return workspace.load(module, package_build(workspace), extra_links=links)


__all__ = [
    "BuiltModule",
    "PackageError",
    "PackageErrorCode",
    "PackageLoader",
    "Workspace",
    "load_package_file",
    "module_core_hash",
    "package_build",
    "package_module_of",
]
