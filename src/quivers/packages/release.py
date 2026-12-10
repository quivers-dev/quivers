"""Releasing package versions: interfaces, version bumps, lenses, publishing.

`package_version_interface` checks a package's exposed modules and computes
its semantic interface. `previous_version` finds the version to compare
against: a directory, or a git revision of the repository holding the
package (extracted into the project cache). `bump` diffs the two
interfaces and, when the change is breaking, writes the dependency lens
into the package's ``lenses/`` directory, where `qvr migrate --dependency`
finds it in the new version's source. `publish` adds a version to an index
repository, refusing a version that understates its change from the newest
version the index already lists; `publish_record` does the same for an
atproto index, writing the version as a record in the publisher's
repository.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import didactic.api as dx

from quivers.packages.atindex import (
    AnyIndex,
    AtprotoIndex,
    connect_owned_repository,
    same_index,
)
from quivers.packages.atrepo import RecordRepository
from quivers.packages.bump import InterfaceDiff, diff_interfaces
from quivers.packages.data import DataError, pin_data
from quivers.packages.git import GitCache, GitError, run_git, same_repository
from quivers.packages.index import (
    IndexEntry,
    IndexRequirement,
    PackageIndex,
    entry_path,
    render_entry,
)
from quivers.packages.interface import PackageInterface, package_interface
from quivers.packages.lenses import DependencyLens
from quivers.packages.manifest import (
    MANIFEST_NAME,
    IndexSource,
    ManifestError,
    read_manifest,
)
from quivers.packages.resolve import Resolution
from quivers.packages.versions import Version
from quivers.packages.workspace import BuiltModule, Workspace

LENS_DIRECTORY = "lenses"
"""Where a package keeps the lenses its breaking releases emit."""

_VERSION_LINE = re.compile(r'(?m)^(\s*version\s*=\s*")([^"]*)(")')


class ReleaseError(ValueError):
    """A release that cannot be made.

    Its message says what prevents it.
    """


class VersionInterface(dx.Model):
    """A package version's interface and the modules it was computed from.

    Attributes
    ----------
    interface : PackageInterface
        The interface.
    modules : tuple[BuiltModule, ...]
        Its exposed modules, checked.
    """

    interface: PackageInterface
    modules: tuple[BuiltModule, ...] = ()


def lens_file(package: str, old: Version, new: Version) -> str:
    """The file name a lens between two versions is emitted under.

    Parameters
    ----------
    package : str
        The package.
    old, new : Version
        The versions.

    Returns
    -------
    str
        ``<package>-<old>-to-<new>.json``.
    """
    return f"{package}-{old.render()}-to-{new.render()}.json"


def package_version_interface(directory: Path, cache: GitCache) -> VersionInterface:
    """Check a package's exposed modules and compute its interface.

    Parameters
    ----------
    directory : Path
        The package's directory.
    cache : GitCache
        The cache its git and indexed dependencies are read through.

    Returns
    -------
    VersionInterface
        The interface and the checked modules.

    Raises
    ------
    ManifestError
        If the manifest is malformed.
    ResolutionError
        If its dependencies do not resolve.
    PackageError
        If a module violates a package rule.
    ModuleError
        If a module does not load or resolve.
    CompileError
        If a module does not compile.
    """
    workspace = Workspace(directory, cache=cache)
    resolution = workspace.resolve()
    return _interface(workspace, resolution)


def _interface(workspace: Workspace, resolution: Resolution) -> VersionInterface:
    root = resolution.root
    built = workspace.build_package(root, resolution)
    exposed = tuple(module for module in built if module.path in root.manifest.modules)
    return VersionInterface(
        interface=package_interface(root.name, root.version, exposed),
        modules=exposed,
    )


def repository_of(directory: Path) -> tuple[Path, str]:
    """The git repository holding a directory, and the directory's place in it.

    Parameters
    ----------
    directory : Path
        A directory inside a git working tree.

    Returns
    -------
    tuple[Path, str]
        The working tree's top and the directory relative to it (POSIX).

    Raises
    ------
    GitError
        If the directory is in no git working tree.
    """
    top = Path(
        run_git(["rev-parse", "--show-toplevel"], cwd=directory).decode("utf-8").strip()
    )
    relative = directory.resolve().relative_to(top.resolve()).as_posix()
    return top, relative


def previous_version(directory: Path, against: str, cache: GitCache) -> Path:
    """The directory of the package version to compare against.

    Parameters
    ----------
    directory : Path
        The package's current directory.
    against : str
        A directory holding the previous version, or a git revision (a tag
        such as ``v1.2.0``, a branch, a commit) of the repository holding
        the package.
    cache : GitCache
        Where a revision is extracted.

    Returns
    -------
    Path
        The previous version's package directory.

    Raises
    ------
    GitError
        If ``against`` is no directory and names no revision of the
        package's repository.
    ReleaseError
        If the revision has no manifest at the package's place.
    """
    candidate = Path(against)
    if candidate.is_dir():
        return candidate.resolve()
    top, relative = repository_of(directory)
    url = top.resolve().as_uri()
    commit = cache.resolve(url, against)
    tree = cache.checkout(url, commit)
    package = tree / relative
    if not (package / MANIFEST_NAME).is_file():
        raise ReleaseError(
            f"{against} ({commit[:12]}) of {top} has no {MANIFEST_NAME} at "
            f"{relative}: the package did not exist there"
        )
    return package


def bump(
    directory: Path,
    against: Path,
    cache: GitCache,
    *,
    proposed: Version | None = None,
    write: bool = False,
    emit_lens: bool = True,
) -> InterfaceDiff:
    """Diff a package against a previous version and check its version.

    Parameters
    ----------
    directory : Path
        The package's directory.
    against : Path
        The previous version's directory.
    cache : GitCache
        The project cache.
    proposed : Version | None
        The version to publish; the manifest's version when it differs
        from the previous one.
    write : bool
        Write the required version into the manifest when the manifest
        still has the previous version.
    emit_lens : bool
        Write the dependency lens of a breaking change into ``lenses/``.

    Returns
    -------
    InterfaceDiff
        The classified changes.

    Raises
    ------
    BumpError
        If the proposed version understates the change.
    ReleaseError
        If the previous version is another package.
    """
    old = package_version_interface(against, cache).interface
    new = package_version_interface(directory, cache).interface
    if old.package != new.package:
        raise ReleaseError(f"{against} holds package {old.package}, not {new.package}")
    diff = diff_interfaces(old, new)
    manifest_version = new.version
    candidate = proposed
    if candidate is None and manifest_version != old.version:
        candidate = manifest_version
    if candidate is not None:
        diff.check(candidate)
    elif write and diff.level != "none":
        set_manifest_version(directory, diff.required())
        candidate = diff.required()
    if emit_lens and diff.level == "major":
        target = candidate if candidate is not None else diff.required()
        lens = diff.lens.with_(new_version=target)
        folder = directory / LENS_DIRECTORY
        folder.mkdir(exist_ok=True)
        (folder / lens_file(new.package, old.version, target)).write_text(
            lens.to_json() + "\n", encoding="utf-8"
        )
    return diff


def set_manifest_version(directory: Path, version: Version) -> None:
    """Rewrite the version in a manifest, leaving the rest of it as written.

    Parameters
    ----------
    directory : Path
        The package's directory.
    version : Version
        The new version.

    Raises
    ------
    ManifestError
        If the manifest has no version line in its [package] table.
    """
    path = directory / MANIFEST_NAME
    text = path.read_text(encoding="utf-8")
    package_start = text.find("[package]")
    following = text.find("\n[", package_start + 1)
    end = len(text) if following < 0 else following
    section = text[package_start:end]
    match = _VERSION_LINE.search(section)
    if package_start < 0 or match is None:
        raise ManifestError(f"{path}: [package] has no version line to rewrite")
    updated = section[: match.start(2)] + version.render() + section[match.end(2) :]
    path.write_text(text[:package_start] + updated + text[end:], encoding="utf-8")
    read_manifest(directory)


def _publishable_entry(
    url: str,
    revision: str,
    cache: GitCache,
    *,
    index_url: str,
    index: AnyIndex | None,
    same_index: Callable[[str], bool],
) -> IndexEntry:
    """Check a package version against an index and build its entry.

    Parameters
    ----------
    url : str
        The package's repository.
    revision : str
        The commit, tag, or branch to publish.
    cache : GitCache
        The project cache.
    index_url : str
        The index's URL, for diagnostics.
    index : AnyIndex | None
        The index as it stands; ``None`` when it lists nothing yet.
    same_index : Callable[[str], bool]
        Whether a dependency's index URL names this index.

    Returns
    -------
    IndexEntry
        The entry to publish, with the pins of its data.

    Raises
    ------
    ReleaseError
        If the package depends on another index or another kind of
        source, the index already lists the version, or its data cannot be
        read.
    BumpError
        If the version understates its change from the newest earlier one.
    """
    commit = cache.resolve(url, revision)
    directory = cache.checkout(url, commit)
    manifest = read_manifest(directory)
    for dependency in manifest.dependencies:
        source = dependency.source
        if not isinstance(source, IndexSource):
            raise ReleaseError(
                f"{manifest.name} depends on {dependency.name} through "
                f"{source.kind}; a published package depends only on packages of "
                "its index, so every dependent can resolve it"
            )
        if not same_index(manifest.index_url(source.index)):
            raise ReleaseError(
                f"{manifest.name} depends on {dependency.name} from "
                f"{manifest.index_url(source.index)}, not from this index "
                f"({index_url})"
            )
    current = Workspace(directory, cache=cache)
    resolution = current.resolve()
    built = _interface(current, resolution)
    versions = index.versions(manifest.name) if index is not None else ()
    if manifest.version in versions:
        raise ReleaseError(
            f"the index already lists {manifest.name} {manifest.version.render()}; "
            "a published version never changes"
        )
    earlier = [
        version for version in versions if version.key() < manifest.version.key()
    ]
    if earlier and index is not None:
        previous = index.entry(manifest.name, earlier[-1])
        old_directory = cache.checkout(previous.url, previous.commit)
        old = package_version_interface(old_directory, cache).interface
        diff_interfaces(old, built.interface).check(manifest.version)
    try:
        data = [pin_data(spec, directory) for spec in manifest.data]
    except DataError as error:
        raise ReleaseError(
            f"{manifest.name} {manifest.version.render()} at {commit[:12]}: "
            f"{error.message}"
        ) from error
    return IndexEntry(
        name=manifest.name,
        version=manifest.version,
        url=url,
        commit=commit,
        dependencies=tuple(
            IndexRequirement(name=dependency.name, minimum=dependency.source.minimum)
            for dependency in manifest.dependencies
            if isinstance(dependency.source, IndexSource)
        ),
        modules=tuple(module.pin() for module in built.modules),
        data=tuple(sorted(data, key=lambda item: item.name)),
    )


def publish(
    index_checkout: Path,
    url: str,
    revision: str,
    cache: GitCache,
) -> IndexEntry:
    """Add a package version to an index.

    The version is read from a commit of its repository, so what is
    published is exactly what dependents will fetch. Its modules are
    checked and pinned, and so is the data its ``[data]`` table declares;
    its interface is compared with the newest version the index lists, and
    a version that understates the change, or that the index already
    lists, is refused. The entry is written into the index checkout and
    committed there; pushing it is left to the caller.

    Parameters
    ----------
    index_checkout : Path
        A git working tree of the index repository.
    url : str
        The package's repository.
    revision : str
        The commit, tag, or branch to publish.
    cache : GitCache
        The project cache.

    Returns
    -------
    IndexEntry
        The published entry.

    Raises
    ------
    ReleaseError
        If the package depends on anything but packages of this index, the
        version is already published, or its data cannot be read.
    BumpError
        If the version understates its change.
    GitError
        If a repository cannot be read or the commit cannot be made.
    """
    index_url = (
        run_git(["config", "--get", "remote.origin.url"], cwd=index_checkout)
        .decode("utf-8")
        .strip()
    )
    local = (
        PackageIndex(
            "publishing",
            index_checkout.resolve().as_uri(),
            run_git(["rev-parse", "HEAD"], cwd=index_checkout).decode("ascii").strip(),
            GitCache(cache.directory),
        )
        if _has_commits(index_checkout)
        else None
    )
    entry = _publishable_entry(
        url,
        revision,
        cache,
        index_url=index_url,
        index=local,
        same_index=lambda other: same_repository(other, index_url),
    )
    target = index_checkout / entry_path(entry.name, entry.version)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_entry(entry), encoding="utf-8")
    relative = target.relative_to(index_checkout).as_posix()
    run_git(["add", "--", relative], cwd=index_checkout)
    run_git(
        [
            "commit",
            "--quiet",
            "-m",
            f"publish {entry.name} {entry.version.render()}",
            "--",
            relative,
        ],
        cwd=index_checkout,
    )
    return entry


def publish_record(
    index_url: str,
    url: str,
    revision: str,
    cache: GitCache,
    *,
    repository: RecordRepository | None = None,
) -> tuple[IndexEntry, str]:
    """Publish a package version as a record in an atproto index.

    The checks are `publish`'s: the version is read from a commit of its
    repository, its modules are pinned, its interface is compared with the
    newest version the index lists, and a version already listed is
    refused. The entry is written as a new record of
    `quivers.packages.atindex.COLLECTION` in the publisher's repository,
    keyed ``<name>:<version>``.

    Parameters
    ----------
    index_url : str
        The index, ``at://<did-or-handle>``.
    url : str
        The package's repository.
    revision : str
        The commit, tag, or branch to publish.
    cache : GitCache
        The project cache.
    repository : RecordRepository | None
        The repository to write; the signed-in account's
        (`quivers.packages.atindex.connect_owned_repository`) when ``None``.

    Returns
    -------
    tuple[IndexEntry, str]
        The published entry and its record's AT-URI.

    Raises
    ------
    ReleaseError
        If the package depends on anything but packages of this index, the
        version is already published, or its data cannot be read.
    BumpError
        If the version understates its change.
    PackageIndexError
        If the account cannot write the repository.
    """
    target = (
        repository if repository is not None else connect_owned_repository(index_url)
    )
    index = AtprotoIndex.open("publishing", index_url, repository=target)
    entry = _publishable_entry(
        url,
        revision,
        cache,
        index_url=index_url,
        index=index,
        same_index=lambda other: same_index(other, index_url, target),
    )
    return entry, index.create(entry)


def _has_commits(checkout: Path) -> bool:
    try:
        run_git(["rev-parse", "--verify", "--quiet", "HEAD"], cwd=checkout)
    except GitError:
        return False
    return True


def read_emitted_lens(
    directory: Path, package: str, old: Version, new: Version
) -> DependencyLens | None:
    """The lens a package version emitted for its move from an older one.

    Parameters
    ----------
    directory : Path
        The new version's package directory.
    package : str
        The package.
    old, new : Version
        The versions.

    Returns
    -------
    DependencyLens | None
        The emitted lens, or ``None`` when the version emitted none.
    """
    path = directory / LENS_DIRECTORY / lens_file(package, old, new)
    if not path.is_file():
        return None
    return DependencyLens.from_json(path.read_text(encoding="utf-8"))


__all__ = [
    "LENS_DIRECTORY",
    "ReleaseError",
    "VersionInterface",
    "bump",
    "lens_file",
    "package_version_interface",
    "previous_version",
    "publish",
    "publish_record",
    "read_emitted_lens",
    "repository_of",
    "set_manifest_version",
]
