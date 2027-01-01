"""Packages on disk and where they come from.

A `Package` is a manifest and the directory its modules live in, together
with how it was found: a directory named by a path dependency, a commit of a
git repository, an index entry (which names a repository and a commit), or
the standard library that ships with quivers. `PackageSources` materializes
each kind, reading git repositories through the project cache.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

import didactic.api as dx

from quivers.dsl.literate.tangle import module_stem
from quivers.dsl.modules.identity import parse_module_path
from quivers.dsl.modules.loader import (
    MODULE_SUFFIXES,
    STANDARD_LIBRARY_NAME,
    STANDARD_LIBRARY_ROOT,
)
from quivers.packages.atnames import PackageName, split_package_uri
from quivers.packages._runtime import runtime_version
from quivers.packages.git import GitCache
from quivers.packages.lockfile import LockedData, LockedModule, SourceKind
from quivers.packages.manifest import (
    MANIFEST_NAME,
    WORKSPACE_MANIFEST_NAME,
    Manifest,
    ManifestError,
    inherit_workspaces,
    parse_manifest,
    parse_workspace_manifest,
    package_directory,
    read_member_manifest,
)
from quivers.packages.versions import Version


class Package(dx.Model):
    """A package's manifest and the place its modules are.

    Attributes
    ----------
    manifest : Manifest
        Its manifest.
    directory : str
        Its directory, absolute.
    source : SourceKind
        How it was found.
    location : str
        For a path dependency, the directory relative to the root package;
        for a git dependency, the repository; for an indexed one, the
        index's repository; for an atproto one, the package's AT-URI in DID
        form; empty for the root and the standard library.
    commit : str
        The commit of its source, for ``git``, ``index``, and ``atproto``.
    revision : str
        For ``git``, the revision the depending manifest names.
    implicit : bool
        Whether every package depends on it without saying so (the
        standard library).
    published : tuple[LockedModule, ...]
        For an indexed or atproto version, the module hashes its entry
        publishes.
    published_data : tuple[LockedData, ...]
        For an indexed or atproto version, the data pins its entry
        publishes.
    record : str
        For an atproto version, the CID of its version record.
    checkout : str
        For a fetched package, the extracted commit its directory lies in,
        absolute.
    language : str
        The language surface its version record names, or else its manifest;
        empty when neither names one.
    workspace : str
        For an indexed version, the workspace it belongs to in the index;
        empty for a standalone package and for every other source.
    """

    manifest: Manifest
    directory: str
    source: SourceKind
    location: str = ""
    commit: str = ""
    revision: str = ""
    implicit: bool = False
    published: tuple[LockedModule, ...] = ()
    published_data: tuple[LockedData, ...] = ()
    record: str = ""
    checkout: str = ""
    language: str = ""
    workspace: str = ""

    def identity(self) -> PackageName:
        """The package's name, with the workspace its source names.

        Returns
        -------
        PackageName
            The name; without a workspace for the root, a directory, a git
            repository, and the standard library.
        """
        if self.source == "atproto":
            return split_package_uri(self.location)[1]
        return PackageName(member=self.name, workspace=self.workspace)

    @property
    def name(self) -> str:
        """The package's name.

        Returns
        -------
        str
            ``manifest.name``.
        """
        return self.manifest.name

    @property
    def version(self) -> Version:
        """The package's version.

        Returns
        -------
        Version
            ``manifest.version``.
        """
        return self.manifest.version

    def module_root(self) -> Path:
        """The directory module paths of this package are relative to.

        Returns
        -------
        Path
            ``<directory>/<manifest.source>``.
        """
        return Path(self.directory) / self.manifest.source

    def contains_module(self, path: tuple[str, ...]) -> bool:
        """Whether a path belongs to this package before checking its source file.

        A nested manifest starts its own project, even under this package's
        namespace directory.
        """
        if not path or path[0] != self.name:
            return False
        directory = self.module_root()
        for name in path[:-1]:
            directory /= name
            if (directory / MANIFEST_NAME).is_file():
                return False
        return ".".join(path) not in self.manifest.disabled_modules

    def module_paths(self) -> tuple[str, ...]:
        """Every QVR and literate QVR module in the package namespace.

        Returns
        -------
        tuple[str, ...]
            The dotted module paths, sorted.
        """
        root = self.module_root()
        namespace = root / self.name
        found: set[str] = set()
        candidates = [root / (self.name + suffix) for suffix in MODULE_SUFFIXES]
        if namespace.is_dir():
            for directory, children, names in namespace.walk():
                if MANIFEST_NAME in names and (directory / MANIFEST_NAME).is_file():
                    children.clear()
                    continue
                candidates.extend(
                    directory / name for name in names if name.endswith(MODULE_SUFFIXES)
                )

        for file in candidates:
            if not file.is_file():
                continue
            relative = file.relative_to(root)
            dotted = ".".join((*relative.parts[:-1], module_stem(relative)))
            try:
                parse_module_path(dotted)
            except ValueError:
                continue
            if dotted not in self.manifest.disabled_modules:
                found.add(dotted)
        return tuple(sorted(found))

    def describe(self) -> str:
        """The package as diagnostics name it.

        Returns
        -------
        str
            ``name version`` with the package's qualified name and, for a
            dependency, where it came from.
        """
        text = f"{self.identity().render()} {self.version.render()}"
        if self.source == "path":
            return f"{text} (path {self.location})"
        if self.source == "git":
            return f"{text} (git {self.location} at {self.commit[:12]})"
        if self.source == "index":
            return f"{text} (index {self.location})"
        if self.source == "atproto":
            return f"{text} ({self.location})"
        if self.source == "builtin":
            return f"{text} (the standard library)"
        return text


def standard_library(root: Path = STANDARD_LIBRARY_ROOT) -> Package:
    """The standard library, the package every package depends on.

    Its version is the version of quivers it ships with, and every module
    below ``std/`` is exposed.

    Parameters
    ----------
    root : Path
        The directory its ``std`` modules live in.

    Returns
    -------
    Package
        The package.
    """
    manifest = Manifest(
        name=STANDARD_LIBRARY_NAME,
        version=runtime_version(),
    )
    package = Package(
        manifest=manifest,
        directory=str(root.resolve()),
        source="builtin",
        implicit=True,
    )
    return package.with_(manifest=manifest.with_(modules=package.module_paths()))


class PackageSources:
    """Materialize packages from their sources.

    Parameters
    ----------
    root : Path
        The root package's directory, which path dependencies are recorded
        relative to.
    cache : GitCache
        The project's git cache.
    """

    def __init__(
        self, root: Path, cache: GitCache, *, root_manifest: Manifest | None = None
    ) -> None:
        self.root = root.resolve()
        self.cache = cache
        self.root_manifest = root_manifest

    def root_package(self, features: tuple[str, ...] | None = None) -> Package:
        """The root package.

        Returns
        -------
        Package
            The package whose manifest is in the root directory.

        Raises
        ------
        ManifestError
            If its manifest is missing or malformed.
        """
        return Package(
            manifest=(
                self.root_manifest or read_member_manifest(self.root)
            ).select_features(features),
            directory=str(self.root),
            source="path",
        )

    def directory(self, directory: Path) -> Package:
        """The package in a directory, as a path dependency.

        Parameters
        ----------
        directory : Path
            The package's directory.

        Returns
        -------
        Package
            The package, located relative to the root package.

        Raises
        ------
        ManifestError
            If the directory has no manifest or it is malformed.
        """
        resolved = directory.resolve()
        relative = Path(_relative(resolved, self.root))
        return Package(
            manifest=read_member_manifest(resolved).select_features(),
            directory=str(resolved),
            source="path",
            location=relative.as_posix(),
        )

    def git_manifest(self, url: str, commit: str) -> Manifest:
        """The manifest at a commit of a repository, without extracting it.

        Parameters
        ----------
        url : str
            The repository.
        commit : str
            The commit.

        Returns
        -------
        Manifest
            The manifest at the repository's top.

        Raises
        ------
        ManifestError
            If the commit has no manifest or it is malformed.
        GitError
            If the commit cannot be read.
        """
        text = self.cache.read(url, commit, MANIFEST_NAME)
        where = f"{url} at {commit[:12]}: {MANIFEST_NAME}"
        if text is None:
            raise ManifestError(f"{where} does not exist: the repository is no package")
        manifest = parse_manifest(text, where=where)
        workspace_text = self.cache.read(url, commit, WORKSPACE_MANIFEST_NAME)
        if workspace_text is not None:
            here = f"{url} at {commit[:12]}: {WORKSPACE_MANIFEST_NAME}"
            workspace = parse_workspace_manifest(workspace_text, where=here)
            if any(
                PurePosixPath(member).as_posix() == "." for member in workspace.members
            ):
                manifest = inherit_workspaces(
                    manifest, workspace.workspaces, where=here
                )
        return manifest.select_features()

    def git(
        self,
        url: str,
        commit: str,
        *,
        source: SourceKind = "git",
        revision: str = "",
        subdir: str = "",
    ) -> Package:
        """The package at a commit of a repository, extracted into the cache.

        Parameters
        ----------
        url : str
            The repository.
        commit : str
            The commit.
        source : SourceKind
            ``git`` for a git dependency, ``index`` for an indexed version,
            ``atproto`` for a version published as an atproto record.
        revision : str
            The revision the depending manifest names.

        Returns
        -------
        Package
            The package.

        Raises
        ------
        ManifestError
            If the commit has no manifest or it is malformed.
        GitError
            If the commit cannot be read.
        """
        checkout = self.cache.checkout(url, commit)
        directory = package_directory(checkout, subdir)
        manifest = read_member_manifest(directory).select_features()
        return Package(
            manifest=manifest,
            directory=str(directory),
            source=source,
            location=url,
            commit=commit,
            revision=revision,
            checkout=str(checkout.resolve()),
            language=manifest.language,
        )


def _relative(path: Path, start: Path) -> str:
    try:
        return path.relative_to(start).as_posix() or "."
    except ValueError:
        return Path(os.path.relpath(path, start)).as_posix()


__all__ = [
    "Package",
    "PackageSources",
    "standard_library",
]
