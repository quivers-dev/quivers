"""Releasing package versions: interfaces, version bumps, lenses, publishing.

`package_version_interface` checks a package's exposed modules and computes
its semantic interface. `previous_version` finds the version to compare
against: a directory, or a git revision of the repository holding the
package (extracted into the project cache). `bump` diffs the two
interfaces and, when the change is breaking, writes the dependency lens
into the package's ``lenses/`` directory, where `qvr migrate --dependency`
finds it in the new version's source. `publish` adds a version to an index
repository, refusing a version that understates its change from the newest
version the index already lists; `publish_record` does the same in the
publisher's own atproto repository, writing the version as a record of its
package. `grant` writes an atproto index's grant of a name to a published
package.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote, urlsplit

import didactic.api as dx

from quivers.dsl.modules import ModuleGraph
from quivers.packages.atindex import (
    AtprotoIndex,
    Grant,
    PublishedVersion,
    Publisher,
    record_key,
    connect_owned_repository,
)
from quivers.packages.atnames import (
    SCHEME,
    GrantStatus,
    COLLECTION,
    is_did,
    PackageName,
    package_uri,
    parse_package_reference,
    split_package_uri,
)
from quivers.packages.atrepo import RecordRepository, is_atproto_index
from quivers.packages.atworkspace import WorkspacePublisher, workspace_uri
from quivers.packages.bump import InterfaceDiff, diff_interfaces
from quivers.packages.data import DataError, pin_data
from quivers.packages.git import GitCache, GitError, run_git, same_repository
from quivers.packages.index import (
    IndexEntry,
    IndexRequirement,
    IndexWorkspace,
    PackageIndex,
    documentation_url,
    entry_path,
    render_entry,
)
from quivers.packages.interface import PackageInterface, package_interface
from quivers.packages.lenses import DependencyLens
from quivers.packages.atlineage import ProvenanceView, successions, trust_set
from quivers.packages.lineage import (
    LineageError,
    LineageReleases,
    content_differences,
    did_of,
    lineage_of,
    lineage_releases,
    lineages,
)
from quivers.packages.manifest import (
    MANIFEST_NAME,
    Dependency,
    IndexSource,
    Manifest,
    ManifestError,
    PackageSource,
    read_manifest,
    package_directory,
    package_subdir,
    with_member_workspaces,
)
from quivers.packages.resolve import Resolution, expansion_gaps
from quivers.packages.sources import Package, PackageSources
from quivers.packages.surface import running_surface
from quivers.packages.versions import Version, VersionError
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


def read_fetched(package: Package, cache: GitCache) -> Package:
    """A fetched package at the running compiler's language surface.

    Parameters
    ----------
    package : Package
        The package, at a commit in the cache.
    cache : GitCache
        The cache its git and indexed dependencies are read through.

    Returns
    -------
    Package
        The package at the directory its modules are read from, in the build
        its own manifest resolves to.

    Raises
    ------
    ManifestError
        If its manifest is malformed.
    ResolutionError
        If its dependencies do not resolve, or it cannot be read at that
        surface.
    """
    workspace = Workspace(Path(package.directory), cache=cache)
    return workspace.read_package(package, workspace.resolve())


def fetched_directory(
    url: str, commit: str, subdir: str, cache: GitCache, *, language: str = ""
) -> Path:
    """The directory a package at a commit of a repository is read from.

    Parameters
    ----------
    url : str
        The repository.
    commit : str
        The commit.
    subdir : str
        The package's directory in the repository.
    cache : GitCache
        Where the commit is fetched and extracted.
    language : str
        The language surface the package's version record names, if any.

    Returns
    -------
    Path
        The package's directory, its modules at the running compiler's
        language surface.

    Raises
    ------
    GitError
        If the commit cannot be fetched.
    ManifestError
        If its manifest is malformed.
    ResolutionError
        If its dependencies do not resolve, or it cannot be read at that
        surface.
    """
    package = PackageSources(cache.directory, cache).git(url, commit, subdir=subdir)
    package = package.with_(language=language or package.language)
    return Path(read_fetched(package, cache).directory)


def _interface(workspace: Workspace, resolution: Resolution) -> VersionInterface:
    root = resolution.root
    built = workspace.build_package(root, resolution)
    exposed = tuple(module for module in built if module.path in root.manifest.modules)
    checked = {module.path: module for module in built}

    def load(path: str) -> ModuleGraph:
        return workspace.load(path, resolution)

    def build(path: str) -> BuiltModule:
        found = checked.get(path)
        if found is None:
            found = workspace.build_module(path, resolution)
            checked[path] = found
        return found

    return VersionInterface(
        interface=package_interface(
            root.name, root.version, exposed, load=load, build=build
        ),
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


class ComparisonError(ReleaseError):
    """A version to compare against that cannot be found.

    Parameters
    ----------
    code : str
        What failed: ``bump-reference-malformed``, ``bump-version-unpublished``,
        ``bump-package-absent``, or ``bump-package-ambiguous``.
    message : str
        What was looked for and where.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _published_directory(
    publisher: Publisher, name: PackageName, version: Version, cache: GitCache
) -> Path:
    """The source of a published version, read through its version record.

    Parameters
    ----------
    publisher : Publisher
        The publisher's repository.
    name : PackageName
        The package.
    version : Version
        The version.
    cache : GitCache
        Where the version's commit is extracted.

    Returns
    -------
    Path
        The package directory at the record's ``git``, ``commit``, and
        ``subdir``, its modules at the running compiler's surface.

    Raises
    ------
    ComparisonError
        If the publisher publishes no such version
        (``bump-version-unpublished``).
    """
    published = publisher.versions(name)
    if version not in published:
        listed = ", ".join(item.render() for item in published) or "none"
        raise ComparisonError(
            "bump-version-unpublished",
            f"{SCHEME}{publisher.did} publishes no {name.render()} "
            f"{version.render()} (its published versions of {name.render()}: {listed})",
        )
    entry = publisher.entry(name, version)
    return fetched_directory(
        entry.url, entry.commit, entry.subdir, cache, language=entry.language
    )


def _manifests_named(tree: Path, name: str) -> tuple[Path, ...]:
    """Every package directory of a checked-out tree whose manifest names a package.

    Parameters
    ----------
    tree : Path
        A checked-out commit.
    name : str
        The package's name.

    Returns
    -------
    tuple[Path, ...]
        The directories, sorted, whose ``qvr.toml`` declares ``name``.
        Manifests that do not parse declare no package and are not counted.
    """
    found: list[Path] = []
    for manifest in sorted(tree.rglob(MANIFEST_NAME)):
        relative = manifest.relative_to(tree).parts
        if any(part.startswith(".") for part in relative[:-1]):
            continue
        try:
            declared = read_manifest(manifest.parent).name
        except ManifestError:
            continue
        if declared == name:
            found.append(manifest.parent)
    return tuple(found)


def previous_version(
    directory: Path,
    against: str,
    cache: GitCache,
    *,
    publisher: Callable[[str | None], Publisher] | None = None,
) -> Path:
    """The directory of the package version to compare against.

    ``against`` is read as, in order:

    1. a directory holding the previous version;
    2. a published release, ``@<handle-or-did>/<name>@<version>``, read
       through its version record's ``git``, ``commit``, and ``subdir``;
    3. a version number, ``<version>``: the package's own release of that
       version from the signed-in publisher (the account ``qvr publish``
       writes to), read the same way;
    4. a git revision (a tag such as ``v1.2.0`` or ``grammar/v0.3.0``, a
       branch, a commit) of the repository holding the package. The
       package is the one at its current place in the repository when the
       manifest there names it, and otherwise the one directory of the
       revision whose manifest names it, so a revision at which the package
       lived elsewhere in the repository (at its root, say) compares too.

    Parameters
    ----------
    directory : Path
        The package's current directory.
    against : str
        The previous version, in one of the forms above.
    cache : GitCache
        Where a revision is extracted.
    publisher : Callable[[str | None], Publisher] | None
        Reaches a publisher by handle or DID, or the signed-in publisher for
        ``None``; reads the network through
        `quivers.packages.atindex` when omitted.

    Returns
    -------
    Path
        The previous version's package directory.

    Raises
    ------
    ComparisonError
        If a release reference is malformed (``bump-reference-malformed``),
        the version is not published (``bump-version-unpublished``), or the
        revision has no package of the name (``bump-package-absent``) or
        several (``bump-package-ambiguous``).
    GitError
        If ``against`` is no directory, release, or version and names no
        revision of the package's repository.
    PackageIndexError
        If the publisher cannot be reached.
    """
    candidate = Path(against)
    if candidate.is_dir():
        return candidate.resolve()
    reach = publisher if publisher is not None else _reach_publisher
    name = read_manifest(directory).name
    if against.startswith("@"):
        reference, at, text = against.rpartition("@")
        try:
            if not at or not reference:
                raise ValueError("no @<version> after the package")
            actor, named = parse_package_reference(reference)
            version = Version.parse(text)
        except (ValueError, VersionError) as error:
            raise ComparisonError(
                "bump-reference-malformed",
                f"{against} is not a release @<handle-or-did>/<name>@<version>: "
                f"{error}",
            ) from error
        return _published_directory(reach(actor), named, version, cache)
    try:
        version = Version.parse(against)
    except VersionError:
        return _revision_directory(directory, against, name, cache)
    return _published_directory(reach(None), PackageName(member=name), version, cache)


def _reach_publisher(actor: str | None) -> Publisher:
    """A publisher by handle or DID, or the signed-in publisher for ``None``."""
    if actor is None:
        return Publisher(connect_owned_repository(None))
    return Publisher.open(actor)


def _revision_directory(
    directory: Path, against: str, name: str, cache: GitCache
) -> Path:
    """The package's directory at a git revision of its repository.

    Parameters
    ----------
    directory : Path
        The package's current directory.
    against : str
        A revision of the repository holding it.
    name : str
        The package's name.
    cache : GitCache
        Where the revision is extracted.

    Returns
    -------
    Path
        The directory at its current place when the manifest there names
        the package, else the one directory whose manifest does.

    Raises
    ------
    ComparisonError
        If no directory, or several, of the revision hold the package.
    GitError
        If the revision does not exist.
    """
    top, relative = repository_of(directory)
    url = top.resolve().as_uri()
    commit = cache.resolve(url, against)
    tree = cache.checkout(url, commit)
    found = _manifests_named(tree, name)
    same_place = tree / relative
    if same_place in found:
        return fetched_directory(url, commit, relative, cache)
    where = f"{against} ({commit[:12]}) of {top}"
    if not found:
        raise ComparisonError(
            "bump-package-absent",
            f"{where} has no {MANIFEST_NAME} declaring package {name}: the package "
            "did not exist there; compare against a published version "
            f"(@<publisher>/{name}@<version>) or a directory instead",
        )
    if len(found) == 1:
        return fetched_directory(
            url, commit, found[0].relative_to(tree).as_posix(), cache
        )
    places = ", ".join(sorted(path.relative_to(tree).as_posix() for path in found))
    raise ComparisonError(
        "bump-package-ambiguous",
        f"{where} has several packages named {name} ({places}); compare "
        f"against a published version (@<publisher>/{name}@<version>) or a "
        "directory instead",
    )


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
    check: Callable[[Manifest, Dependency], None],
    pin: Callable[[Package], str],
    versions: Callable[[PackageName], tuple[Version, ...]],
    earlier: Callable[[PackageName, Version], IndexEntry],
    listed: str,
    documentation: str = "",
    subdir: str = "",
    verify_remote: bool = False,
    workspaces: bool = False,
    lineage: str = "",
    republish: PublishedVersion | None = None,
) -> IndexEntry:
    """Check a package version against where it is published and build its entry.

    Parameters
    ----------
    url : str
        The package's repository.
    revision : str
        The commit, tag, or branch to publish.
    cache : GitCache
        The project cache.
    check : Callable[[Manifest, Dependency], None]
        Refuses, with `ReleaseError`, a dependency the published version
        cannot carry.
    pin : Callable[[Package], str]
        The package AT-URI an entry's requirement records for a resolved
        dependency (empty for a git index).
    versions : Callable[[str], tuple[Version, ...]]
        The versions of a package already published there.
    earlier : Callable[[str, Version], IndexEntry]
        The entry of a version already published there.
    listed : str
        How a refusal names an already-published version, such as ``the
        index already lists``.
    workspaces : bool
        Whether the entry may depend on workspaces (an atproto record): it
        then records each in ``workspaces`` and lists every member of the
        workspace release at its minimum in ``dependencies``.
    lineage : str
        For an atproto record, the publisher's DID: the version is then
        compared with, and must not collide with, the versions of the
        lineage of the publisher's publication of its name.
    republish : PublishedVersion | None
        A release of another publication this version republishes: the
        version may then take its number, and must be content-identical to
        it.

    Returns
    -------
    IndexEntry
        The entry to publish, with the pins of its data.

    Raises
    ------
    ReleaseError
        If a dependency cannot be published, the version is already
        published or is a version of the lineage it is not republishing,
        its data cannot be read, it depends on a workspace where workspaces
        cannot be depended on, or it differs from the release it
        republishes.
    BumpError
        If the version understates its change from the newest earlier one.
    """
    subdir = package_subdir(subdir)
    commit = cache.resolve(url, revision)
    if verify_remote:
        mirror = cache.fetch(url)
        refs = run_git(
            ["for-each-ref", "--contains", commit, "--count=1", "--format=%(refname)"],
            cwd=mirror,
        )
        if not refs:
            raise ReleaseError(
                f"no advertised ref of {url} contains {commit}. Push the source first."
            )
    directory = package_directory(cache.checkout(url, commit), subdir)
    manifest = with_member_workspaces(
        read_manifest(directory), directory
    ).select_features()
    if manifest.workspaces and not workspaces:
        raise ReleaseError(
            f"{manifest.name} uses workspace "
            f"{manifest.workspaces[0].reference()}; a version in a git index "
            "depends only on packages of its index"
        )
    docs = (
        documentation_url(documentation)
        if documentation
        else _hosted_readme(url, commit, directory, subdir)
    )
    for dependency in manifest.dependencies:
        check(manifest, dependency)
    current = Workspace(directory, cache=cache)
    resolution = current.resolve()
    built = _interface(current, resolution)
    name = PackageName(member=manifest.name)
    if manifest.version in versions(name):
        raise ReleaseError(
            f"{listed} {manifest.name} {manifest.version.render()}; a published "
            "version never changes"
        )
    history = _lineage_history(lineage, manifest) if lineage else None
    published = (
        tuple(item.version for item in history.versions)
        if history is not None
        else versions(name)
    )
    if republish is not None:
        if (republish.entry.name, republish.entry.version) != (
            manifest.name,
            manifest.version,
        ):
            raise ReleaseError(
                f"{republish.uri} is {republish.entry.name} "
                f"{republish.entry.version.render()}, not {manifest.name} "
                f"{manifest.version.render()}; a republished release keeps its "
                "name and version"
            )
    elif history is not None and manifest.version in published:
        found = history.version(manifest.version)
        assert found is not None
        raise ReleaseError(
            f"{manifest.name} {manifest.version.render()} is already a version of "
            f"the package ({found.release.uri}); republish it with --republish "
            f"@{did_of(found.release.uri)}/{manifest.name}@"
            f"{manifest.version.render()} when the content is identical"
        )
    before = [
        version for version in published if version.key() < manifest.version.key()
    ]
    if before:
        previous = (
            earlier(name, before[-1])
            if history is None
            else _lineage_entry(history, before[-1])
        )
        old_directory = fetched_directory(
            previous.url,
            previous.commit,
            previous.subdir,
            cache,
            language=previous.language,
        )
        old = package_version_interface(old_directory, cache).interface
        diff_interfaces(old, built.interface).check(manifest.version)
    entry = _built_entry(
        manifest, resolution, built, url, commit, subdir, documentation=docs, pin=pin
    )
    if republish is not None:
        crossed = lineages(resolution.successions)
        differences = content_differences(
            entry, republish.entry, lambda uri: lineage_of(uri, crossed).head
        )
        if differences:
            raise ReleaseError(
                f"{manifest.name} {manifest.version.render()} at {commit[:12]} is not "
                f"the content of {republish.uri}: " + "; ".join(differences)
            )
    return entry


def _lineage_entry(history: LineageReleases, version: Version) -> IndexEntry:
    found = history.version(version)
    assert found is not None
    return found.release.entry


def _lineage_history(did: str, manifest: Manifest) -> LineageReleases | None:
    """The versions of the lineage a publisher's publication of a name is in.

    Parameters
    ----------
    did : str
        The publisher's DID.
    manifest : Manifest
        The manifest being published, whose ``[indexes]`` give the trust set.

    Returns
    -------
    LineageReleases | None
        The lineage's versions, or ``None`` when no established succession
        joins the publication to another.

    Raises
    ------
    ReleaseError
        If the successions or the lineage's releases do not hold.
    """
    view = ProvenanceView()
    trust = trust_set(manifest, view)
    heads: dict[str, str] = {}

    def head(uri: str) -> str:
        if uri not in heads:
            heads[uri] = lineage_of(uri, lineages(successions(uri, view, trust))).head
        return heads[uri]

    publication = package_uri(did, PackageName(member=manifest.name))
    try:
        found = lineage_of(publication, lineages(successions(publication, view, trust)))
        if len(found.publications) < 2:
            return None
        return lineage_releases(
            found,
            {item: view.releases(item) for item in found.publications},
            head,
        )
    except LineageError as error:
        raise ReleaseError(str(error)) from error


def content_entry(
    url: str,
    commit: str,
    subdir: str,
    cache: GitCache,
    *,
    pin: Callable[[Package], str],
) -> IndexEntry:
    """The entry a package directory at one commit would publish.

    The entry is built as `publish_record` builds one, without checking
    where it would be published, so its content (module, data, and
    dependency pins) can be compared with a release published elsewhere.

    Parameters
    ----------
    url : str
        The repository.
    commit : str
        The commit.
    subdir : str
        The package's directory in the repository.
    cache : GitCache
        The project cache.
    pin : Callable[[Package], str]
        The package AT-URI a requirement records for a resolved dependency.

    Returns
    -------
    IndexEntry
        The entry, without documentation.

    Raises
    ------
    ReleaseError
        If its data cannot be read or a workspace member it uses is not in
        its build.
    """
    subdir = package_subdir(subdir)
    directory = package_directory(cache.checkout(url, commit), subdir)
    manifest = with_member_workspaces(
        read_manifest(directory), directory
    ).select_features()
    current = Workspace(directory, cache=cache)
    resolution = current.resolve()
    built = _interface(current, resolution)
    return _built_entry(manifest, resolution, built, url, commit, subdir, pin=pin)


def release_content_differences(
    entry: IndexEntry, url: str, commit: str, subdir: str, cache: GitCache
) -> tuple[str, ...]:
    """How a published release differs in content from a package directory.

    The directory's entry is built with `content_entry` and compared with
    `content_differences`: module pins, data pins, the Quivers constraint,
    and the dependencies by name, minimum, and lineage. A dependency's
    lineage is read from the successions established for the directory's
    trusted indexes, so a release naming a predecessor's publication equals
    one naming its successor's.

    Parameters
    ----------
    entry : IndexEntry
        The published release.
    url : str
        The directory's repository.
    commit : str
        The commit.
    subdir : str
        The package's directory in the repository.
    cache : GitCache
        The project cache.

    Returns
    -------
    tuple[str, ...]
        One line per difference; empty when the release is the content the
        directory would publish.

    Raises
    ------
    ReleaseError
        If the directory cannot be built.
    """
    built = content_entry(url, commit, subdir, cache, pin=record_pin)
    directory = package_directory(cache.checkout(url, commit), package_subdir(subdir))
    view = ProvenanceView()
    trust = trust_set(read_manifest(directory), view)

    def lineage_key(uri: str) -> str:
        if not uri.startswith(SCHEME):
            return uri
        return lineage_of(uri, lineages(successions(uri, view, trust))).head

    return content_differences(built, entry, lineage_key)


def _built_entry(
    manifest: Manifest,
    resolution: Resolution,
    built: VersionInterface,
    url: str,
    commit: str,
    subdir: str,
    *,
    pin: Callable[[Package], str],
    documentation: str = "",
) -> IndexEntry:
    """Build an entry from a resolved and checked package.

    A dependency reached through a lineage the build crosses is recorded by
    the lineage's head publication.

    Parameters
    ----------
    manifest : Manifest
        The package's manifest, its features selected.
    resolution : Resolution
        Its build.
    built : VersionInterface
        Its modules and interface.
    url, commit, subdir : str
        Where it is published from.
    pin : Callable[[Package], str]
        The package AT-URI a requirement records for a resolved dependency.
    documentation : str
        Its documentation URL.

    Returns
    -------
    IndexEntry
        The entry.

    Raises
    ------
    ReleaseError
        If its data cannot be read, a workspace member it uses is not in
        its build, or its manifest names another language surface than the
        running compiler's.
    """
    directory = Path(resolution.root.directory)
    crossed = lineages(resolution.successions)
    surface = running_surface()
    if manifest.language not in ("", surface):
        raise ReleaseError(
            f"{manifest.name} {manifest.version.render()} at {commit[:12]} names the "
            f"QVR surface {manifest.language} in package.language, and this Quivers "
            f"reads and publishes its modules at {surface}; migrate them with "
            "`qvr migrate` and name that surface"
        )

    def head_pin(package: Package) -> str:
        found = pin(package)
        return lineage_of(found, crossed).head if found else found

    try:
        data = [pin_data(spec, directory) for spec in manifest.data]
    except DataError as error:
        raise ReleaseError(
            f"{manifest.name} {manifest.version.render()} at {commit[:12]}: "
            f"{error.message}"
        ) from error
    requirements: list[IndexRequirement] = []
    for dependency in manifest.dependencies:
        source = dependency.source
        resolved = resolution.package(dependency.name)
        assert isinstance(source, IndexSource | PackageSource) and resolved is not None
        package = head_pin(resolved)
        requirements.append(
            IndexRequirement(
                name=dependency.name,
                minimum=source.minimum,
                package=package,
                workspace=_workspace_of(package),
            )
        )
    used, requirements = _expand_workspaces(
        manifest, resolution, requirements, head_pin
    )
    return IndexEntry(
        name=manifest.name,
        version=manifest.version,
        quivers=manifest.quivers,
        language=surface,
        url=url,
        commit=commit,
        documentation=documentation,
        subdir=subdir,
        dependencies=tuple(sorted(requirements, key=lambda item: item.name)),
        workspaces=used,
        modules=tuple(module.pin() for module in built.modules),
        data=tuple(sorted(data, key=lambda item: item.name)),
    )


def _workspace_of(package: str) -> str:
    """The workspace of the package an index requirement names.

    Parameters
    ----------
    package : str
        The package's AT-URI, or empty for a package of a git index.

    Returns
    -------
    str
        The workspace's name; empty for a package of no workspace.
    """
    return split_package_uri(package)[1].workspace if package else ""


def _expand_workspaces(
    manifest: Manifest,
    resolution: Resolution,
    requirements: list[IndexRequirement],
    pin: Callable[[Package], str],
) -> tuple[tuple[IndexWorkspace, ...], list[IndexRequirement]]:
    """Record a version's workspaces and list every member they pin.

    Each workspace is recorded by its AT-URI and the minimum the manifest
    names; every member the workspace release at that minimum pins joins
    the dependencies with its pinned version as minimum, or raises the
    minimum of an explicit dependency on it, so a reader that ignores the
    ``workspaces`` field resolves the same build.

    Parameters
    ----------
    manifest : Manifest
        The published version's manifest.
    resolution : Resolution
        Its resolved build.
    requirements : list[IndexRequirement]
        The dependencies its ``[dependencies]`` table names.
    pin : Callable[[Package], str]
        The package AT-URI a requirement records for a resolved package.

    Returns
    -------
    tuple[tuple[IndexWorkspace, ...], list[IndexRequirement]]
        The workspaces, by URI, and the dependencies with the expansion.

    Raises
    ------
    ReleaseError
        If an explicit dependency on a member names another compatibility
        line than the workspace pins, or a member is not in the build.
    """
    handles = {handle.handle: handle.did for handle in resolution.handles}
    listed = {requirement.name: requirement for requirement in requirements}
    used: list[IndexWorkspace] = []
    for workspace in manifest.workspaces:
        did = (
            workspace.publisher
            if is_did(workspace.publisher)
            else handles[workspace.publisher]
        )
        uri = workspace_uri(did, workspace.name)
        used.append(
            IndexWorkspace(
                workspace=uri, name=workspace.name, minimum=workspace.minimum
            )
        )
        release = WorkspacePublisher(Publisher.open(did).repository).release(
            workspace.name, workspace.minimum
        )
        for member in release.members:
            resolved = resolution.package(member.name)
            if resolved is None:
                raise ReleaseError(
                    f"{manifest.name} uses workspace {workspace.name} "
                    f"{workspace.minimum.render()}, whose member {member.name} is not "
                    "in its build"
                )
            explicit = listed.get(member.name)
            if explicit is None:
                package = pin(resolved)
                listed[member.name] = IndexRequirement(
                    name=member.name,
                    minimum=member.version,
                    package=package,
                    workspace=_workspace_of(package),
                )
                continue
            if not explicit.minimum.compatible(member.version):
                raise ReleaseError(
                    f"{manifest.name} depends on {member.name} "
                    f"{explicit.minimum.render_line()}, but workspace {workspace.name} "
                    f"{workspace.minimum.render()} pins {member.version.render()}"
                )
            if member.version.key() > explicit.minimum.key():
                listed[member.name] = explicit.with_(minimum=member.version)
        gaps = expansion_gaps(tuple(listed.values()), release)
        assert not gaps, gaps
    return (
        tuple(sorted(used, key=lambda item: item.workspace)),
        list(listed.values()),
    )


def _hosted_readme(url: str, commit: str, directory: Path, subdir: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc not in ("github.com", "tangled.org")
        or parsed.query
        or parsed.fragment
    ):
        return ""
    for path in sorted(directory.iterdir()):
        if (
            path.name.casefold() == "readme.md"
            and path.is_file()
            and not path.is_symlink()
        ):
            file = quote(f"{subdir}/{path.name}" if subdir else path.name)
            return f"{url.rstrip('/').removesuffix('.git')}/blob/{commit}/{file}"
    return ""


def publication_source(
    directory: Path, url: str, revision: str | None, subdir: str | None
) -> tuple[str, str, str]:
    """Find the publication source, defaulting to git's origin and local HEAD."""
    if not url:
        top, relative = repository_of(directory)
        url = run_git(["remote", "get-url", "origin"], cwd=top).decode().strip()
        subdir = relative if subdir is None else subdir
        if ":" not in url:
            url = (top / url).resolve().as_uri()
        for host in ("github.com", "tangled.org"):
            prefix = f"git@{host}:"
            if url.startswith(prefix):
                url = f"https://{host}/{url.removeprefix(prefix)}"
                break
        if revision is None:
            revision = run_git(["rev-parse", "HEAD"], cwd=top).decode("ascii").strip()
    if "://" in url:
        parsed = urlsplit(url)
        if parsed.password is not None or (
            parsed.scheme in ("http", "https")
            and (parsed.username is not None or parsed.query or parsed.fragment)
        ):
            raise ReleaseError(
                "publish with a Git URL that contains no credentials or query string"
            )
    return url, revision or "", package_subdir(subdir or "")


def _git_dependency(index_url: str) -> Callable[[Manifest, Dependency], None]:
    """The dependency check of a git index: packages of the same index only."""

    def check(manifest: Manifest, dependency: Dependency) -> None:
        source = dependency.source
        if not isinstance(source, IndexSource):
            raise ReleaseError(
                f"{manifest.name} depends on {dependency.name} through "
                f"{source.kind}; a version in a git index depends only on packages "
                "of its index, so every dependent can resolve it"
            )
        other = manifest.index_url(source.index)
        if not same_repository(other, index_url):
            raise ReleaseError(
                f"{manifest.name} depends on {dependency.name} from {other}, not "
                f"from this index ({index_url})"
            )

    return check


def _record_dependency(manifest: Manifest, dependency: Dependency) -> None:
    """The dependency check of an atproto record: atproto packages only.

    Parameters
    ----------
    manifest : Manifest
        The published version's manifest.
    dependency : Dependency
        One of its dependencies.

    Raises
    ------
    ReleaseError
        If the dependency is not an atproto package, reached through an
        atproto index or named by its publisher.
    """
    source = dependency.source
    if isinstance(source, PackageSource):
        return
    if isinstance(source, IndexSource):
        url = manifest.index_url(source.index)
        if is_atproto_index(url):
            return
        raise ReleaseError(
            f"{manifest.name} depends on {dependency.name} from the git index "
            f"{url}; a version published as an atproto record names each "
            "dependency by its package's AT-URI, so it depends only on atproto "
            "packages"
        )
    raise ReleaseError(
        f"{manifest.name} depends on {dependency.name} through {source.kind}; a "
        "published version depends only on published packages, so every "
        "dependent can resolve it"
    )


def record_pin(package: Package) -> str:
    """The AT-URI a version record names a resolved dependency by.

    Parameters
    ----------
    package : Package
        The resolved dependency, an atproto package.

    Returns
    -------
    str
        Its package's AT-URI in DID form.
    """
    assert package.source == "atproto"
    return package.location


def publish(
    index_checkout: Path,
    url: str,
    revision: str,
    cache: GitCache,
    *,
    documentation: str = "",
    subdir: str = "",
    dry_run: bool = False,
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

    documentation : str
        A version-specific HTTPS documentation URL, if provided.
    subdir : str
        The package's directory within the repository, empty for its root.
    dry_run : bool
        Validate the release and the remote ref without writing its entry.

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
        check=_git_dependency(index_url),
        pin=lambda _package: "",
        versions=lambda name: local.versions(name) if local is not None else (),
        earlier=lambda name, version: _listed_entry(local, name, version),
        listed="the index already lists",
        documentation=documentation,
        subdir=subdir,
        verify_remote=dry_run,
    )
    if dry_run:
        return entry
    target = index_checkout / entry_path(entry.identity(), entry.version)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_entry(entry), encoding="utf-8")
    relative = target.relative_to(index_checkout).as_posix()
    run_git(["add", "--", relative], cwd=index_checkout)
    run_git(
        [
            "commit",
            "--quiet",
            "-m",
            f"publish {entry.identity().render()} {entry.version.render()}",
            "--",
            relative,
        ],
        cwd=index_checkout,
    )
    return entry


def _listed_entry(
    index: PackageIndex | None, name: PackageName, version: Version
) -> IndexEntry:
    assert index is not None
    return index.entry(name, version)


def publish_record(
    publisher_url: str | None,
    url: str,
    revision: str,
    cache: GitCache,
    *,
    repository: RecordRepository | None = None,
    documentation: str = "",
    subdir: str = "",
    dry_run: bool = False,
    republish: PublishedVersion | None = None,
) -> tuple[IndexEntry, str]:
    """Publish a package version as a record in its publisher's repository.

    The checks are `publish`'s: the version is read from a commit of its
    repository, its modules are pinned, its interface is compared with the
    newest version the publisher has published, and a version already
    published is refused. Each dependency is recorded by its package's
    AT-URI in DID form, as resolution found it through an atproto index's
    grant or the manifest's package reference. The version is written as a
    new record of `quivers.packages.atnames.COLLECTION`, keyed
    ``<name>:<version>``, after the package's record
    (`quivers.packages.atnames.PACKAGE_COLLECTION`) when the publisher has
    none yet.

    Parameters
    ----------
    publisher_url : str
        The publisher's account, ``at://<did-or-handle>``.
    url : str
        The package's repository.
    revision : str
        The commit, tag, or branch to publish.
    cache : GitCache
        The project cache.
    repository : RecordRepository | None
        The repository to write; the signed-in account's
        (`quivers.packages.atindex.connect_owned_repository`) when ``None``.

    documentation : str
        A version-specific HTTPS documentation URL, if provided.
    subdir : str
        The package's directory within the repository, empty for its root.
    dry_run : bool
        Validate the release and the remote ref without writing its entry.
    republish : PublishedVersion | None
        A release of another publication this version republishes, as the
        successor's side of a within-version pair: the version takes its
        number and must be content-identical to it.

    Returns
    -------
    tuple[IndexEntry, str]
        The published entry and its record's AT-URI.

    Raises
    ------
    ReleaseError
        If the package depends on anything but atproto packages, the version
        is already published, or its data cannot be read.
    BumpError
        If the version understates its change.
    PackageIndexError
        If the account cannot write the repository.
    """
    target = (
        repository
        if repository is not None
        else connect_owned_repository(publisher_url)
    )
    publisher = Publisher(target)
    entry = _publishable_entry(
        url,
        revision,
        cache,
        check=_record_dependency,
        pin=record_pin,
        versions=publisher.versions,
        earlier=publisher.entry,
        listed=f"{SCHEME}{publisher.did} already publishes",
        documentation=documentation,
        subdir=subdir,
        verify_remote=dry_run,
        workspaces=True,
        lineage=publisher.did,
        republish=republish,
    )
    if dry_run:
        return (
            entry,
            f"{SCHEME}{publisher.did}/{COLLECTION}/{record_key(entry.identity(), entry.version)}",
        )
    return entry, publisher.publish(entry).uri


def grant(
    index_url: str,
    reference: str,
    *,
    status: GrantStatus = "active",
    repository: RecordRepository | None = None,
) -> tuple[Grant, str]:
    """Grant a published package its name in an atproto index.

    The grant is written under the package's own name, replacing any grant
    of that name, so an index repoints a name (``transferred``) or marks it
    ``deprecated`` by granting it again.

    Parameters
    ----------
    index_url : str
        The index's account, ``at://<did-or-handle>``.
    reference : str
        The package, ``@<handle-or-did>/<name>``.
    status : GrantStatus
        The grant's status.
    repository : RecordRepository | None
        The index's repository to write; the signed-in account's
        (`quivers.packages.atindex.connect_owned_repository`) when ``None``.

    Returns
    -------
    tuple[Grant, str]
        The grant and its record's AT-URI.

    Raises
    ------
    ReleaseError
        If the reference is malformed, or its publisher has no package
        record of that name.
    PackageIndexError
        If the publisher cannot be reached or the account cannot write the
        index's repository.
    """
    try:
        actor, name = parse_package_reference(reference)
    except ValueError as error:
        raise ReleaseError(str(error)) from error
    if not actor:
        raise ReleaseError(
            f"{reference} names no publisher: write @<handle-or-did>/{reference}"
        )
    publisher = Publisher.open(actor)
    package = publisher.package(name)
    if package is None or not publisher.versions(name):
        raise ReleaseError(
            f"{reference} is not published: publish a version of "
            f"{package_uri(publisher.did, name)} first"
        )
    target = (
        repository if repository is not None else connect_owned_repository(index_url)
    )
    index = AtprotoIndex("granting", index_url, target)
    record = Grant(name=name.member, subject=package.uri, status=status)
    return record, index.put(record)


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
    "ComparisonError",
    "LENS_DIRECTORY",
    "ReleaseError",
    "VersionInterface",
    "bump",
    "content_entry",
    "grant",
    "lens_file",
    "package_version_interface",
    "previous_version",
    "publish",
    "publish_record",
    "read_emitted_lens",
    "record_pin",
    "release_content_differences",
    "repository_of",
    "set_manifest_version",
]
