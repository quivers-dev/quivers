"""Dependency resolution by minimal version selection.

Every requirement on an indexed package names the minimum version its
dependent was built against. Resolution walks the requirement graph from the
root package, visiting every version any requirement names together with that
version's own requirements, and selects for each package the *largest
minimum* any visited requirement names [@cox2018minimal]. There is no search
and no backtracking: the selection is a function of the manifests and the
index, so it is the same on every machine and never moves to a newer version
on its own.

A package published to atproto is identified by its package's AT-URI in DID
form, whether a manifest reaches it through an index's grant or names it by
its publisher (`quivers.packages.atindex`). Each grant read and each
publisher handle resolved is a fact the lockfile records, so a locked build
resolves to the same packages after a grant is repointed or a handle moves.
Two requirements on one name that resolve to different packages, such as
``worlds`` from two publishers, are refused, since a build has one package
of each name.

A manifest's ``[workspaces]`` table depends on published workspaces. A
workspace release is a node of the requirement graph like a package
version: requirements on one workspace select the largest minimum on one
compatibility line, and each visited release requires every member it pins,
with the pinned version as the member's minimum. The members of the selected
release count as dependencies of every package that uses the workspace.

A package from a directory, a git commit, or the standard library is pinned:
its version is the one its manifest says, every requirement on it must name
that same source, and every indexed requirement on it must be satisfied by
that version. Two requirements on one package that no single version
satisfies (two compatibility lines, a pinned version older than a requirement,
two different sources) are refused with an explanation in the style of
PubGrub [@pubgrub2018solver]: a chain of "because" steps from the two
conflicting requirements up to the root.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import didactic.api as dx

from quivers.packages._runtime import compatible, runtime_version
from quivers.packages.atindex import (
    AtprotoIndex,
    PublishedVersion,
    Publisher,
    record_key,
)
from quivers.packages.atnames import (
    COLLECTION,
    SCHEME,
    is_did,
    package_uri,
    split_package_uri,
)
from quivers.packages.atrepo import is_atproto_index
from quivers.packages.atworkspace import (
    PublishedWorkspaceRelease,
    WorkspacePublisher,
    split_workspace_uri,
    workspace_uri,
)
from quivers.packages.git import GitCache
from quivers.packages.index import (
    IndexEntry,
    IndexRequirement,
    IndexWorkspace,
    PackageIndex,
    PackageIndexError,
)
from quivers.packages.lockfile import (
    LockedGrant,
    LockedHandle,
    LockedIndex,
    LockedWorkspace,
    Lockfile,
)
from quivers.packages.manifest import (
    GitSource,
    IndexSource,
    Manifest,
    PackageSource,
    PathSource,
)
from quivers.packages.sources import (
    Package,
    PackageSources,
    standard_library,
)
from quivers.dsl.modules.loader import STANDARD_LIBRARY_NAME, STANDARD_LIBRARY_ROOT
from quivers.packages.versions import Version


class ResolutionError(ValueError):
    """Requirements no build satisfies.

    Its message says the explanation, one derivation step per line.
    """


def check_runtime(package: Manifest | IndexEntry) -> None:
    """Check the selected package against the standard library of this build."""
    if not compatible(package.quivers):
        raise ResolutionError(
            f"{package.name} {package.version.render()} requires Quivers {package.quivers}, "
            f"but this build uses Quivers {runtime_version().render()}"
        )


class UnlistedVersion(ResolutionError):
    """A requirement names a version absent from the selected git index."""

    def __init__(self, index_url: str, message: str) -> None:
        super().__init__(message)
        self.index_url = index_url


class Origin(dx.Model):
    """Where one requirement says a package comes from.

    Attributes
    ----------
    kind : str
        ``path``, ``git``, ``index``, ``atproto``, ``builtin``, or
        ``workspace``.
    location : str
        The absolute directory, the repository, the index's repository,
        the package's AT-URI in DID form, or the workspace's AT-URI in DID
        form.
    commit : str
        The git commit, for ``git``.
    """

    kind: str
    location: str = ""
    commit: str = ""

    def pinned(self) -> bool:
        """Whether this origin fixes one version.

        Returns
        -------
        bool
            True for a directory, a git commit, and the standard library;
            false for a version looked up in an index or a publisher's
            repository, and for a workspace release.
        """
        return self.kind not in ("index", "atproto", "workspace")


class Node(dx.Model):
    """A package at one version, as the requirement graph visits it.

    Attributes
    ----------
    name : str
        The package.
    version : Version
        Its version.
    origin : Origin
        Where it comes from.
    """

    name: str
    version: Version
    origin: Origin

    def describe(self) -> str:
        """The node as explanations name it.

        Returns
        -------
        str
            ``name version``, or ``workspace name version`` for a
            workspace release.
        """
        text = f"{self.name} {self.version.render()}"
        return f"workspace {text}" if self.origin.kind == "workspace" else text


class Requirement(dx.Model):
    """One dependency edge of the requirement graph.

    Attributes
    ----------
    dependent : Node | None
        The package that requires; ``None`` for the root.
    name : str
        The package required.
    origin : Origin
        Where the dependent says it comes from.
    minimum : Version | None
        For an indexed requirement, the minimum version.
    written : str
        The requirement as explanations name it (``worlds 1.x from 1.2.0``,
        ``worlds from path ../worlds``).
    """

    dependent: Node | None = None
    name: str
    origin: Origin
    minimum: Version | None = None
    written: str


class Edge(dx.Model):
    """The dependencies of one package of a resolved build.

    Attributes
    ----------
    package : str
        The package.
    dependencies : tuple[str, ...]
        The packages it depends on, sorted.
    """

    package: str
    dependencies: tuple[str, ...] = ()


class Resolution(dx.Model):
    """A resolved build.

    Attributes
    ----------
    root : Package
        The root package.
    packages : tuple[Package, ...]
        Every other package of the build, by name.
    edges : tuple[Edge, ...]
        Each package's dependencies after selection.
    indexes : tuple[LockedIndex, ...]
        The git index commits read, by name.
    grants : tuple[LockedGrant, ...]
        The atproto index grants read, by index and name.
    handles : tuple[LockedHandle, ...]
        The publisher handles resolved, by handle.
    workspaces : tuple[PublishedWorkspaceRelease, ...]
        The selected release of each workspace a ``[workspaces]`` table or
        a published version depends on, by workspace URI.
    selective : bool
        Whether selections were retained from a lockfile or raised by an
        update, so they can exceed the largest declared minima.
    """

    root: Package
    packages: tuple[Package, ...] = ()
    edges: tuple[Edge, ...] = ()
    indexes: tuple[LockedIndex, ...] = ()
    grants: tuple[LockedGrant, ...] = ()
    handles: tuple[LockedHandle, ...] = ()
    workspaces: tuple[PublishedWorkspaceRelease, ...] = ()
    selective: bool = False

    def locked_workspaces(self) -> tuple[LockedWorkspace, ...]:
        """The selected workspace releases as a lockfile pins them.

        Returns
        -------
        tuple[LockedWorkspace, ...]
            One pin per workspace, by URI.
        """
        return tuple(
            LockedWorkspace(
                uri=release.workspace,
                version=release.version,
                record=release.cid,
                members=tuple(member.name for member in release.members),
            )
            for release in sorted(self.workspaces, key=lambda item: item.workspace)
        )

    def package(self, name: str) -> Package | None:
        """The selected package of a name, the root included.

        Parameters
        ----------
        name : str
            A package name.

        Returns
        -------
        Package | None
            The package, or ``None`` when the build has none.
        """
        if name == self.root.name:
            return self.root
        for package in self.packages:
            if package.name == name:
                return package
        return None

    def dependencies_of(self, name: str) -> tuple[str, ...]:
        """The packages one package depends on, the implicit ones included.

        Parameters
        ----------
        name : str
            A package of the build.

        Returns
        -------
        tuple[str, ...]
            Their names, sorted.
        """
        for edge in self.edges:
            if edge.package == name:
                return edge.dependencies
        return ()

    def all_packages(self) -> tuple[Package, ...]:
        """The root and every dependency.

        Returns
        -------
        tuple[Package, ...]
            The root first, then the rest by name.
        """
        return (self.root, *self.packages)


def _requirement_text(
    name: str, origin: Origin, minimum: Version | None, root: Path
) -> str:
    if origin.kind == "workspace":
        assert minimum is not None
        return f"workspace {name} {minimum.render_line()} from {minimum.render()}"
    if minimum is not None:
        return f"{name} {minimum.render_line()} from {minimum.render()}"
    if origin.kind == "path":
        return f"{name} from path {_relative(Path(origin.location), root)}"
    if origin.kind == "git":
        return f"{name} from git {origin.location} at {origin.commit[:12]}"
    return f"{name} from the standard library"


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix() or "."
    except ValueError:
        return path.as_posix()


def _chain(
    requirement: Requirement, by_node: Mapping[str, Requirement]
) -> list[Requirement]:
    """The requirements from the root down to one requirement."""
    chain = [requirement]
    seen: set[str] = set()
    current = requirement
    while current.dependent is not None:
        key = _node_key(current.dependent)
        if key in seen:
            break
        seen.add(key)
        parent = by_node.get(key)
        if parent is None:
            break
        chain.append(parent)
        current = parent
    chain.reverse()
    return chain


def _node_key(node: Node) -> str:
    return f"{node.name}@{node.version.render()}@{node.origin.kind}:{node.origin.location}:{node.origin.commit}"


def _who(requirement: Requirement, root: str) -> str:
    return root if requirement.dependent is None else requirement.dependent.describe()


def _verb(requirement: Requirement) -> str:
    """How an explanation says a dependent requires what it requires."""
    if requirement.dependent is not None and requirement.dependent.origin.kind == (
        "workspace"
    ):
        return "pins"
    if requirement.origin.kind == "workspace":
        return "uses"
    return "depends on"


def _lift(
    steps: list[tuple[str, Requirement]],
    who: dict[str, str],
    root: str,
    lines: list[str],
    describe: str,
) -> None:
    """Lift an incompatibility one dependency edge at a time to the root."""
    if not steps:
        lines.append("So version solving failed.")
        return
    for position, (side, step) in enumerate(steps):
        parent = root if step.dependent is None else step.dependent.describe()
        who[side] = parent
        if position == len(steps) - 1:
            lines.append(
                f"So, because {parent} {_verb(step)} {step.written}, version "
                "solving failed."
            )
            return
        lines.append(
            f"And because {parent} {_verb(step)} {step.written}, "
            + describe.format(**who)
            + "."
        )


def explain_conflict(
    left: Requirement,
    right: Requirement,
    reason: str,
    by_node: Mapping[str, Requirement],
    root: str,
) -> str:
    """Explain two requirements no single version satisfies.

    The explanation derives an incompatibility from the two requirements
    and lifts it, one dependency edge at a time, until both sides are the
    root, as PubGrub reports a failure.

    Parameters
    ----------
    left, right : Requirement
        The conflicting requirements.
    reason : str
        Why no version satisfies both.
    by_node : Mapping[str, Requirement]
        The requirement that first reached each visited node.
    root : str
        The root package's name.

    Returns
    -------
    str
        The explanation, one step per line.
    """
    who = {"left": _who(left, root), "right": _who(right, root)}
    lines = [
        f"Because {who['left']} {_verb(left)} {left.written}",
        f"  and {who['right']} {_verb(right)} {right.written},",
    ]
    if who["left"] == who["right"]:
        lines.append(f"  {who['left']} cannot be satisfied ({reason}).")
    else:
        lines.append(f"  {who['left']} is incompatible with {who['right']} ({reason}).")
    steps = [("left", step) for step in reversed(_chain(left, by_node)[:-1])]
    steps.extend(("right", step) for step in reversed(_chain(right, by_node)[:-1]))
    _lift(steps, who, root, lines, "{left} is incompatible with {right}")
    return "\n".join(lines)


def explain_missing(
    requirement: Requirement,
    reason: str,
    by_node: Mapping[str, Requirement],
    root: str,
) -> str:
    """Explain a requirement nothing satisfies.

    Parameters
    ----------
    requirement : Requirement
        The requirement.
    reason : str
        Why nothing satisfies it.
    by_node : Mapping[str, Requirement]
        The requirement that first reached each visited node.
    root : str
        The root package's name.

    Returns
    -------
    str
        The explanation, one step per line.
    """
    who = {"left": _who(requirement, root)}
    lines = [
        f"Because {who['left']} {_verb(requirement)} {requirement.written}",
        f"  and {reason},",
        f"  {who['left']} is forbidden.",
    ]
    steps = [("left", step) for step in reversed(_chain(requirement, by_node)[:-1])]
    _lift(steps, who, root, lines, "{left} is forbidden")
    return "\n".join(lines)


class Resolver:
    """Resolve a root package's requirements by minimal version selection.

    Parameters
    ----------
    sources : PackageSources
        Materializes packages.
    locked : Lockfile | None
        A lockfile whose index and git commits, grants, and handles to read
        instead of the newest ones, so a locked build resolves to the same
        build.
    standard_library_root : Path
        Where the standard library's modules are.
    """

    def __init__(
        self,
        sources: PackageSources,
        *,
        locked: Lockfile | None = None,
        refresh: str = "",
        keep: frozenset[str] | None = None,
        upper: Version | None = None,
        index_commit: str = "",
        preserve: bool = False,
        fresh_indexes: frozenset[str] = frozenset(),
        strict_pins: bool = False,
        cached_versions: Mapping[str, PublishedVersion] | None = None,
        cached_workspaces: Mapping[str, PublishedWorkspaceRelease] | None = None,
        features: tuple[str, ...] | None = None,
        standard_library_root: Path = STANDARD_LIBRARY_ROOT,
    ) -> None:
        self.sources = sources
        self.cache: GitCache = sources.cache
        self.locked = locked
        self.refresh = refresh
        self.keep = keep
        self.upper = upper
        self.index_commit = index_commit
        self.preserve = preserve
        self.fresh_indexes = fresh_indexes
        self.strict_pins = strict_pins
        self.cached_versions = cached_versions
        self.cached_workspaces = cached_workspaces
        self.versions_read: dict[str, PublishedVersion] = {}
        self.workspaces_read: dict[str, PublishedWorkspaceRelease] = {}
        self._workspace_publishers: dict[str, WorkspacePublisher] = {}
        self.features = locked.features if locked is not None else features
        self.candidates: set[Version] = set()
        target = locked.package(refresh) if locked is not None else None
        self._fresh_index = (
            target.location if target is not None and target.source == "index" else ""
        )
        self.standard_library_root = standard_library_root
        self._indexes: dict[str, PackageIndex] = {}
        self._index_names: dict[str, str] = {}
        self._atproto_indexes: dict[str, AtprotoIndex] = {}
        self._publishers: dict[str, Publisher] = {}
        self._grants: dict[tuple[str, str], LockedGrant] = {}
        self._handles: dict[str, str] = {}
        self._git_manifests: dict[tuple[str, str], Manifest] = {}
        self._git_commits: dict[tuple[str, str], str] = {}
        self._git_revisions: dict[tuple[str, str], str] = {}

    # -- sources --------------------------------------------------------------

    def _index(self, name: str, url: str) -> PackageIndex:
        index = self._indexes.get(url)
        if index is not None:
            return index
        commit = self.index_commit if url == self._fresh_index else ""
        if (
            self.locked is not None
            and url != self._fresh_index
            and url not in self.fresh_indexes
        ):
            for locked in self.locked.indexes:
                if locked.url == url:
                    commit = locked.commit
        if not commit and self.strict_pins:
            raise ResolutionError(
                f"qvr.lock has no commit for the index {url}. Run qvr lock online."
            )
        index = PackageIndex.open(name, url, self.cache, commit=commit)
        self._indexes[url] = index
        self._index_names.setdefault(url, name)
        return index

    def _publisher(self, did: str) -> Publisher:
        found = self._publishers.get(did)
        if found is None:
            found = Publisher.open(did)
            self._publishers[did] = found
        return found

    def _published(self, did: str, name: str, version: Version) -> PublishedVersion:
        uri = f"{SCHEME}{did}/{COLLECTION}/{record_key(name, version)}"
        if self.cached_versions is not None:
            cached = self.cached_versions.get(uri)
            if cached is None:
                raise ResolutionError(
                    f"{uri} is missing from the release cache. Run qvr fetch online."
                )
            return cached
        if uri not in self.versions_read:
            self.versions_read[uri] = self._publisher(did).version(name, version)
        return self.versions_read[uri]

    def _workspace_publisher(self, did: str) -> WorkspacePublisher:
        found = self._workspace_publishers.get(did)
        if found is None:
            found = WorkspacePublisher(self._publisher(did).repository)
            self._workspace_publishers[did] = found
        return found

    def _workspace_release(
        self, uri: str, version: Version
    ) -> PublishedWorkspaceRelease:
        """One release of a workspace, read once, or from the release cache."""
        did, name = split_workspace_uri(uri)
        key = f"{uri}@{version.render()}"
        if self.cached_workspaces is not None:
            cached = self.cached_workspaces.get(key)
            if cached is None:
                raise ResolutionError(
                    f"workspace {name} {version.render()} ({uri}) is missing from "
                    "the release cache. Run qvr fetch online."
                )
            return cached
        if key not in self.workspaces_read:
            self.workspaces_read[key] = self._workspace_publisher(did).release(
                name, version
            )
        return self.workspaces_read[key]

    def _workspace_versions(self, uri: str) -> tuple[Version, ...]:
        did, name = split_workspace_uri(uri)
        return self._workspace_publisher(did).versions(name)

    def _did(self, actor: str) -> str:
        """The DID of a publisher a manifest names by DID or handle."""
        if is_did(actor):
            return actor
        did = self._handles.get(actor)
        if did is None:
            did = self.locked.did(actor) if self.locked is not None else None
        if did is None:
            if self.strict_pins:
                raise ResolutionError(
                    f"qvr.lock has no DID pin for {actor}. Run qvr lock online."
                )
            publisher = Publisher.open(actor)
            did = publisher.did
            self._publishers.setdefault(did, publisher)
        self._handles[actor] = did
        return did

    def _granted(self, index: str, url: str, name: str, who: str) -> str:
        """The package an atproto index grants a name to."""
        key = (url, name)
        grant = self._grants.get(key)
        if grant is None and self.locked is not None:
            grant = self.locked.grant(url, name)
        if grant is None:
            if self.strict_pins:
                raise ResolutionError(
                    f"qvr.lock has no grant for {name} from {url}. Run qvr lock online."
                )
            opened = self._atproto_indexes.get(url)
            if opened is None:
                opened = AtprotoIndex.open(index, url)
                self._atproto_indexes[url] = opened
            try:
                found = opened.grant(name)
            except PackageIndexError as error:
                raise ResolutionError(
                    f"{who} depends on {name}, but {error}"
                ) from error
            grant = LockedGrant(
                index=url, name=name, package=found.package, status=found.status
            )
        self._grants[key] = grant
        return grant.package

    def _git_commit(self, name: str, url: str, rev: str) -> str:
        key = (url, rev)
        found = self._git_commits.get(key)
        if found is not None:
            return found
        commit = ""
        if self.locked is not None and name != self.refresh:
            for package in self.locked.packages:
                if (
                    package.source == "git"
                    and package.location == url
                    and package.revision == rev
                ):
                    commit = package.commit
        if not commit:
            if self.strict_pins:
                raise ResolutionError(
                    f"qvr.lock has no git pin for {name} at {url}. Run qvr lock online."
                )
            commit = self.cache.resolve(url, rev)
        self._git_commits[key] = commit
        self._git_revisions.setdefault((url, commit), rev)
        return commit

    def _git_manifest(self, url: str, commit: str) -> Manifest:
        key = (url, commit)
        found = self._git_manifests.get(key)
        if found is None:
            found = self.sources.git_manifest(url, commit)
            self._git_manifests[key] = found
        return found

    # -- the requirement graph -------------------------------------------------

    def _requirements(
        self, manifest: Manifest, directory: Path | None, dependent: Node | None
    ) -> list[Requirement]:
        """The requirements one manifest states, the standard library's included."""
        found: list[Requirement] = []
        for dependency in manifest.dependencies:
            source = dependency.source
            minimum: Version | None = None
            if isinstance(source, PathSource):
                if directory is None:
                    raise ResolutionError(
                        f"{_who_text(dependent, manifest)} depends on {dependency.name} "
                        f"from path {source.path}, but it is not in a directory: a "
                        "package from a git repository or an index depends on other "
                        "packages through git or an index"
                    )
                origin = Origin(
                    kind="path",
                    location=str((directory / source.path).resolve()),
                )
            elif isinstance(source, GitSource):
                origin = Origin(
                    kind="git",
                    location=source.url,
                    commit=self._git_commit(dependency.name, source.url, source.rev),
                )
            elif isinstance(source, IndexSource):
                url = manifest.index_url(source.index)
                if is_atproto_index(url):
                    origin = Origin(
                        kind="atproto",
                        location=self._granted(
                            source.index,
                            url,
                            dependency.name,
                            _who_text(dependent, manifest),
                        ),
                    )
                else:
                    self._index(source.index, url)
                    origin = Origin(kind="index", location=url)
                minimum = source.minimum
            elif isinstance(source, PackageSource):
                origin = Origin(
                    kind="atproto",
                    location=package_uri(self._did(source.publisher), dependency.name),
                )
                minimum = source.minimum
            else:
                raise ResolutionError(f"unknown dependency source {source!r}")
            found.append(
                Requirement(
                    dependent=dependent,
                    name=dependency.name,
                    origin=origin,
                    minimum=minimum,
                    written=_requirement_text(
                        dependency.name, origin, minimum, self.sources.root
                    ),
                )
            )
        for workspace in manifest.workspaces:
            found.append(
                self._workspace_requirement(
                    dependent,
                    workspace.name,
                    workspace_uri(self._did(workspace.publisher), workspace.name),
                    workspace.minimum,
                )
            )
        if dependent is None or dependent.name != STANDARD_LIBRARY_NAME:
            if manifest.dependency(STANDARD_LIBRARY_NAME) is None:
                origin = Origin(kind="builtin")
                found.append(
                    Requirement(
                        dependent=dependent,
                        name=STANDARD_LIBRARY_NAME,
                        origin=origin,
                        written=_requirement_text(
                            STANDARD_LIBRARY_NAME, origin, None, self.sources.root
                        ),
                    )
                )
        return found

    def _workspace_requirement(
        self, dependent: Node | None, name: str, uri: str, minimum: Version
    ) -> Requirement:
        origin = Origin(kind="workspace", location=uri)
        return Requirement(
            dependent=dependent,
            name=name,
            origin=origin,
            minimum=minimum,
            written=_requirement_text(name, origin, minimum, self.sources.root),
        )

    def resolve(self) -> Resolution:
        """Resolve the root package's build.

        Returns
        -------
        Resolution
            Every selected package, its dependencies, and the index commits
            read.

        Raises
        ------
        ResolutionError
            If no build satisfies the requirements, with the explanation.
        ManifestError
            If a manifest is malformed.
        GitError
            If a repository cannot be read.
        """
        root = self.sources.root_package(self.features)
        check_runtime(root.manifest)
        if root.manifest.dependency(STANDARD_LIBRARY_NAME) is not None:
            raise ResolutionError(
                f"package {root.name} names {STANDARD_LIBRARY_NAME} as a dependency; the "
                "standard library ships with quivers and every package depends on it"
            )
        by_node: dict[str, Requirement] = {}
        visited: list[tuple[Requirement, Node]] = []
        pending = self._requirements(root.manifest, Path(root.directory), None)
        selective = False
        while True:
            while pending:
                requirement = pending.pop(0)
                node, manifest, directory = self._visit(requirement, by_node)
                visited.append((requirement, node))
                key = _node_key(node)
                preferred = self._preferred_version(requirement, node)
                if preferred is not None:
                    selective = True
                    pending.append(requirement.with_(minimum=preferred))
                if key not in by_node:
                    by_node[key] = requirement
                    pending.extend(self._node_requirements(node, manifest, directory))
            selected = self._select(visited, by_node, root.name)
            workspaces = self._select_workspaces(visited, by_node, root.name)
            if self.locked is not None and not (self.refresh or self.preserve):
                break
            pending = self._replace_yanked(selected, visited)
            if not pending:
                break
            selective = True
        return self._materialize(root, selected, workspaces, visited).with_(
            selective=selective
        )

    def _replace_yanked(
        self,
        selected: Mapping[str, tuple[Origin, Version]],
        visited: list[tuple[Requirement, Node]],
    ) -> list[Requirement]:
        pending: list[Requirement] = []
        for name, (origin, version) in selected.items():
            if (
                origin.kind != "atproto"
                or name == self.refresh
                or self._retains_pin(name, origin, version)
            ):
                continue
            did, _name = split_package_uri(origin.location)
            available = self._publisher(did).available(name)
            if version in available:
                continue
            replacement = next(
                (
                    newer
                    for newer in available
                    if version.compatible(newer) and newer.key() > version.key()
                ),
                None,
            )
            if replacement is not None:
                lower = next(
                    requirement
                    for requirement, node in visited
                    if node.name == name
                    and node.origin == origin
                    and node.version == version
                )
                pending.append(lower.with_(minimum=replacement))
        return pending

    def _preferred_version(
        self, requirement: Requirement, node: Node
    ) -> Version | None:
        minimum = requirement.minimum
        if self.locked is None or minimum is None or node.origin.pinned():
            return None
        if node.origin.kind == "workspace":
            release = self.locked.workspace(node.origin.location)
            if (
                (self.refresh or self.preserve or self.locked.selective)
                and release is not None
                and self.keep is None
                and minimum.compatible(release.version)
                and minimum.key() < release.version.key()
            ):
                return release.version
            return None
        pinned = self.locked.package(node.name)
        if node.name == self.refresh:
            if node.origin.kind == "atproto":
                did, _name = split_package_uri(node.origin.location)
                versions = self._publisher(did).available(node.name)
            else:
                versions = self._indexes[node.origin.location].versions(node.name)
            candidates = [
                version
                for version in versions
                if minimum.compatible(version)
                and version.key() > minimum.key()
                and (self.upper is None or version.key() <= self.upper.key())
            ]
            self.candidates.update(candidates)
            return candidates[-1] if candidates else None
        if (
            (self.refresh or self.preserve or self.locked.selective)
            and pinned is not None
            and (pinned.source, pinned.location)
            == (node.origin.kind, node.origin.location)
            and (self.keep is None or node.name in self.keep)
            and minimum.compatible(pinned.version)
            and minimum.key() < pinned.version.key()
        ):
            return pinned.version
        return None

    def _visit(
        self, requirement: Requirement, by_node: Mapping[str, Requirement]
    ) -> tuple[Node, Manifest | None, Path | None]:
        origin = requirement.origin
        if origin.kind == "workspace":
            minimum = requirement.minimum
            assert minimum is not None
            versions = (
                self._workspace_versions(origin.location)
                if self.cached_workspaces is None
                else (minimum,)
            )
            if minimum not in versions:
                published = ", ".join(version.render() for version in versions)
                raise ResolutionError(
                    explain_missing(
                        requirement,
                        f"{origin.location} has no release {minimum.render()} "
                        + (
                            f"(it has {published})"
                            if published
                            else "(it publishes no release)"
                        ),
                        by_node,
                        self.sources.root_package().name,
                    )
                )
            self._workspace_release(origin.location, minimum)
            node = Node(name=requirement.name, version=minimum, origin=origin)
            return node, None, None
        if origin.kind == "builtin":
            package = standard_library(self.standard_library_root)
            node = Node(name=package.name, version=package.version, origin=origin)
            return node, package.manifest, Path(package.directory)
        if origin.kind == "path":
            directory = Path(origin.location)
            package = self.sources.directory(directory)
            node = Node(name=package.name, version=package.version, origin=origin)
            self._check_name(requirement, package.name, by_node)
            return node, package.manifest, directory
        if origin.kind == "git":
            manifest = self._git_manifest(origin.location, origin.commit)
            node = Node(name=manifest.name, version=manifest.version, origin=origin)
            self._check_name(requirement, manifest.name, by_node)
            return node, manifest, None
        minimum = requirement.minimum
        assert minimum is not None
        if origin.kind == "atproto":
            did, _name = split_package_uri(origin.location)
            versions = (
                self._publisher(did).versions(requirement.name)
                if self.cached_versions is None
                else (minimum,)
            )
            if minimum not in versions:
                published = ", ".join(version.render() for version in versions)
                raise ResolutionError(
                    explain_missing(
                        requirement,
                        f"{origin.location} has no version {minimum.render()} "
                        + (
                            f"(it has {published})"
                            if published
                            else "(it publishes no version)"
                        ),
                        by_node,
                        self.sources.root_package().name,
                    )
                )
            entry = self._published(did, requirement.name, minimum).entry
            node = Node(name=entry.name, version=entry.version, origin=origin)
            return node, _entry_manifest(entry), None
        index = self._indexes[origin.location]
        versions = index.versions(requirement.name)
        if minimum not in versions:
            published = ", ".join(version.render() for version in versions)
            raise UnlistedVersion(
                origin.location,
                explain_missing(
                    requirement,
                    f"index {index.name} has no {requirement.name} {minimum.render()} "
                    + (
                        f"(it has {published})"
                        if published
                        else f"(it lists no version of {requirement.name})"
                    ),
                    by_node,
                    self.sources.root_package().name,
                ),
            )
        entry = index.entry(requirement.name, minimum)
        node = Node(name=entry.name, version=entry.version, origin=origin)
        return node, _entry_manifest(entry), None

    def _check_name(
        self, requirement: Requirement, found: str, by_node: Mapping[str, Requirement]
    ) -> None:
        if found != requirement.name:
            raise ResolutionError(
                explain_missing(
                    requirement,
                    f"the package found there is named {found}, not {requirement.name}",
                    by_node,
                    self.sources.root_package().name,
                )
            )

    def _node_requirements(
        self, node: Node, manifest: Manifest | None, directory: Path | None
    ) -> list[Requirement]:
        if node.origin.kind == "workspace":
            release = self._workspace_release(node.origin.location, node.version)
            members: list[Requirement] = []
            for member in release.members:
                origin = Origin(kind="atproto", location=member.package)
                members.append(
                    Requirement(
                        dependent=node,
                        name=member.name,
                        origin=origin,
                        minimum=member.version,
                        written=_requirement_text(
                            member.name, origin, member.version, self.sources.root
                        ),
                    )
                )
            return members
        if node.origin.kind in ("index", "atproto"):
            if node.origin.kind == "atproto":
                did, _name = split_package_uri(node.origin.location)
                entry = self._published(did, node.name, node.version).entry
            else:
                entry = self._indexes[node.origin.location].entry(
                    node.name, node.version
                )
            found: list[Requirement] = []
            for dependency in entry.dependencies:
                origin = (
                    Origin(kind="atproto", location=dependency.package)
                    if node.origin.kind == "atproto"
                    else Origin(kind="index", location=node.origin.location)
                )
                found.append(
                    Requirement(
                        dependent=node,
                        name=dependency.name,
                        origin=origin,
                        minimum=dependency.minimum,
                        written=_requirement_text(
                            dependency.name,
                            origin,
                            dependency.minimum,
                            self.sources.root,
                        ),
                    )
                )
            for workspace in entry.workspaces:
                self._check_expansion(node, entry.dependencies, workspace)
                found.append(
                    self._workspace_requirement(
                        node, workspace.name, workspace.workspace, workspace.minimum
                    )
                )
            if node.name != STANDARD_LIBRARY_NAME:
                origin = Origin(kind="builtin")
                found.append(
                    Requirement(
                        dependent=node,
                        name=STANDARD_LIBRARY_NAME,
                        origin=origin,
                        written=_requirement_text(
                            STANDARD_LIBRARY_NAME, origin, None, self.sources.root
                        ),
                    )
                )
            return found
        assert manifest is not None
        return self._requirements(manifest, directory, node)

    def _check_expansion(
        self,
        node: Node,
        dependencies: tuple[IndexRequirement, ...],
        workspace: IndexWorkspace,
    ) -> None:
        """Refuse a published version whose dependencies omit a workspace member."""
        release = self._workspace_release(workspace.workspace, workspace.minimum)
        missing = expansion_gaps(dependencies, release)
        if missing:
            raise ResolutionError(
                f"{node.describe()} ({node.origin.location}) uses workspace "
                f"{workspace.name} {workspace.minimum.render()} but its dependencies "
                "omit "
                + "; ".join(missing)
                + ": a version that uses a workspace lists every member it pins"
            )

    def _select(
        self,
        visited: list[tuple[Requirement, Node]],
        by_node: Mapping[str, Requirement],
        root: str,
    ) -> dict[str, tuple[Origin, Version]]:
        grouped: dict[str, list[Requirement]] = {}
        reached: dict[int, Node] = {}
        for requirement, node in visited:
            if requirement.origin.kind == "workspace":
                continue
            grouped.setdefault(requirement.name, []).append(requirement)
            reached[id(requirement)] = node
        selected: dict[str, tuple[Origin, Version]] = {}
        for name in sorted(grouped):
            group = grouped[name]
            if name == root:
                raise ResolutionError(
                    explain_missing(
                        group[0],
                        f"{name} is the package being built",
                        by_node,
                        root,
                    )
                )
            pinned = [item for item in group if item.origin.pinned()]
            for item in pinned[1:]:
                if item.origin != pinned[0].origin:
                    raise ResolutionError(
                        explain_conflict(
                            pinned[0],
                            item,
                            f"{name} cannot come from two sources",
                            by_node,
                            root,
                        )
                    )
            indexed = [item for item in group if not item.origin.pinned()]
            for item in indexed[1:]:
                if item.origin != indexed[0].origin:
                    raise ResolutionError(
                        explain_conflict(
                            indexed[0],
                            item,
                            _two_origins(name, indexed[0].origin, item.origin),
                            by_node,
                            root,
                        )
                    )
            if pinned:
                origin = pinned[0].origin
                version = reached[id(pinned[0])].version
                for item in indexed:
                    assert item.minimum is not None
                    if not item.minimum.compatible(version) or (
                        item.minimum.key() > version.key()
                    ):
                        raise ResolutionError(
                            explain_conflict(
                                pinned[0],
                                item,
                                f"{pinned[0].written} is {name} {version.render()}, "
                                f"which does not satisfy {item.written}",
                                by_node,
                                root,
                            )
                        )
                selected[name] = (origin, version)
                continue
            lines: dict[tuple[int, ...], Requirement] = {}
            for item in indexed:
                assert item.minimum is not None
                line = item.minimum.line()
                other = next((lines[key] for key in sorted(lines) if key != line), None)
                if other is not None:
                    assert other.minimum is not None
                    raise ResolutionError(
                        explain_conflict(
                            other,
                            item,
                            f"no version of {name} is on both "
                            f"{other.minimum.render_line()} and "
                            f"{item.minimum.render_line()}",
                            by_node,
                            root,
                        )
                    )
                lines.setdefault(line, item)
            chosen = max(
                indexed,
                key=lambda item: item.minimum.key() if item.minimum else (0, 0, 0),
            )
            assert chosen.minimum is not None
            selected[name] = (chosen.origin, chosen.minimum)
        return selected

    def _select_workspaces(
        self,
        visited: list[tuple[Requirement, Node]],
        by_node: Mapping[str, Requirement],
        root: str,
    ) -> dict[str, tuple[Origin, Version]]:
        """Select one release per workspace: the largest minimum on one line."""
        grouped: dict[str, list[Requirement]] = {}
        for requirement, _node in visited:
            if requirement.origin.kind == "workspace":
                grouped.setdefault(requirement.origin.location, []).append(requirement)
        selected: dict[str, tuple[Origin, Version]] = {}
        for key in sorted(grouped):
            group = grouped[key]
            first = group[0]
            for item in group[1:]:
                assert item.minimum is not None and first.minimum is not None
                if not first.minimum.compatible(item.minimum):
                    raise ResolutionError(
                        explain_conflict(
                            first,
                            item,
                            f"no release of workspace {item.name} is on both "
                            f"{first.minimum.render_line()} and "
                            f"{item.minimum.render_line()}",
                            by_node,
                            root,
                        )
                    )
            chosen = max(
                group,
                key=lambda item: item.minimum.key() if item.minimum else (0, 0, 0),
            )
            assert chosen.minimum is not None
            selected[key] = (chosen.origin, chosen.minimum)
        return selected

    def _retains_pin(self, name: str, origin: Origin, version: Version) -> bool:
        pinned = self.locked.package(name) if self.locked is not None else None
        return (
            pinned is not None
            and name != self.refresh
            and (pinned.source, pinned.location, pinned.version)
            == (origin.kind, origin.location, version)
        )

    def _materialize(
        self,
        root: Package,
        selected: Mapping[str, tuple[Origin, Version]],
        workspaces: Mapping[str, tuple[Origin, Version]],
        visited: list[tuple[Requirement, Node]],
    ) -> Resolution:
        releases: dict[str, PublishedWorkspaceRelease] = {}
        for key, (origin, version) in sorted(workspaces.items()):
            release = self._workspace_release(origin.location, version)
            locked = self.locked.workspace(key) if self.locked is not None else None
            if self.strict_pins and (
                locked is None
                or locked.version != version
                or locked.record != release.cid
            ):
                raise ResolutionError(
                    f"qvr.lock does not select workspace {release.name} "
                    f"{version.render()} ({release.uri}, record {release.cid}). Run "
                    "qvr lock online."
                )
            releases[key] = release
        packages: dict[str, Package] = {}
        for name, (origin, version) in sorted(selected.items()):
            pinned = self.locked.package(name) if self.locked is not None else None
            if self.strict_pins and (
                pinned is None
                or pinned.version != version
                or origin.kind != pinned.source
                or (origin.kind != "path" and origin.location != pinned.location)
            ):
                raise ResolutionError(
                    f"qvr.lock does not select {name} {version.render()}. Run qvr lock online."
                )
            if origin.kind == "builtin":
                package = standard_library(self.standard_library_root)
            elif origin.kind == "path":
                package = self.sources.directory(Path(origin.location))
            elif origin.kind == "git":
                package = self.sources.git(
                    origin.location,
                    origin.commit,
                    revision=self._git_revisions.get(
                        (origin.location, origin.commit), ""
                    ),
                )
            elif origin.kind == "atproto":
                did, _name = split_package_uri(origin.location)
                if not self._retains_pin(
                    name, origin, version
                ) and version not in self._publisher(did).available(name):
                    raise ResolutionError(
                        f"{name} {version.render()} from {origin.location} is yanked. "
                        "Choose an available version."
                    )
                published = self._published(did, name, version)
                entry = published.entry
                check_runtime(entry)
                if (
                    self.strict_pins
                    and pinned is not None
                    and (
                        published.cid != pinned.record or entry.commit != pinned.commit
                    )
                ):
                    raise ResolutionError(
                        f"{published.uri} disagrees with its CID or commit in qvr.lock."
                    )
                package = self.sources.git(
                    entry.url, entry.commit, source="atproto", subdir=entry.subdir
                )
                if package.name != name or package.version != version:
                    raise ResolutionError(
                        f"{published.uri} names {entry.url} {entry.commit[:12]}, whose "
                        f"manifest is {package.name} {package.version.render()}"
                    )
                package = package.with_(
                    location=origin.location,
                    published=entry.modules,
                    published_data=entry.data,
                    record=published.cid,
                )
            else:
                index = self._indexes[origin.location]
                entry = index.entry(name, version)
                check_runtime(entry)
                if (
                    self.strict_pins
                    and pinned is not None
                    and entry.commit != pinned.commit
                ):
                    raise ResolutionError(
                        f"the index entry for {name} disagrees with its commit in qvr.lock."
                    )
                package = self.sources.git(
                    entry.url, entry.commit, source="index", subdir=entry.subdir
                )
                if package.name != name or package.version != version:
                    raise ResolutionError(
                        f"index {index.name} lists {name} {version.render()} at "
                        f"{entry.url} {entry.commit[:12]}, whose manifest is "
                        f"{package.name} {package.version.render()}"
                    )
                package = package.with_(
                    location=origin.location,
                    published=entry.modules,
                    published_data=entry.data,
                )
            check_runtime(package.manifest)
            packages[name] = package
        edges: dict[str, set[str]] = {root.name: set()}
        for requirement, _node in visited:
            dependent = requirement.dependent
            if dependent is None:
                owner = root.name
            elif dependent.origin.kind == "workspace":
                # A workspace's members are dependencies of the packages that
                # use it, through the requirement on the workspace.
                continue
            else:
                origin, version = selected[dependent.name]
                if dependent.version != version or dependent.origin != origin:
                    continue
                owner = dependent.name
            used = edges.setdefault(owner, set())
            if requirement.origin.kind == "workspace":
                release = releases[requirement.origin.location]
                used.update(member.name for member in release.members)
            else:
                used.add(requirement.name)
        indexes = tuple(
            LockedIndex(
                name=self._index_names[url],
                url=url,
                commit=index.commit,
            )
            for url, index in sorted(self._indexes.items())
        )
        grants = tuple(self._grants[key] for key in sorted(self._grants))
        handles = tuple(
            LockedHandle(handle=handle, did=did)
            for handle, did in sorted(self._handles.items())
        )
        return Resolution(
            root=root,
            packages=tuple(packages[name] for name in sorted(packages)),
            edges=tuple(
                Edge(package=name, dependencies=tuple(sorted(edges.get(name, set()))))
                for name in sorted({root.name, *packages})
            ),
            indexes=indexes,
            grants=grants,
            handles=handles,
            workspaces=tuple(releases[key] for key in sorted(releases)),
        )


def expansion_gaps(
    dependencies: tuple[IndexRequirement, ...], release: PublishedWorkspaceRelease
) -> list[str]:
    """The members of a workspace release a version's dependencies do not cover.

    A version that uses a workspace lists each member the release pins among
    its dependencies, with a minimum at least the pinned version and on its
    compatibility line, so readers that ignore the ``workspaces`` field
    resolve the same build.

    Parameters
    ----------
    dependencies : tuple[IndexRequirement, ...]
        The version's dependencies.
    release : PublishedWorkspaceRelease
        The workspace release at the minimum the version names.

    Returns
    -------
    list[str]
        One description per member not covered, empty when every member is.
    """
    listed = {dependency.name: dependency for dependency in dependencies}
    gaps: list[str] = []
    for member in release.members:
        dependency = listed.get(member.name)
        if dependency is None:
            gaps.append(f"{member.name} (pinned at {member.version.render()})")
        elif not member.version.compatible(dependency.minimum) or (
            dependency.minimum.key() < member.version.key()
        ):
            gaps.append(
                f"{member.name} {member.version.render()} (it lists "
                f"{dependency.minimum.render()})"
            )
    return gaps


def _origin_text(origin: Origin) -> str:
    if origin.kind == "index":
        return f"index {origin.location}"
    return origin.location


def _two_origins(name: str, left: Origin, right: Origin) -> str:
    """Why two unpinned requirements on one name cannot share a version."""
    if left.kind == right.kind == "atproto":
        return (
            f"{name} resolves to two packages, {left.location} and "
            f"{right.location}, and a build has one package named {name}"
        )
    return (
        f"{name} cannot come from both {_origin_text(left)} and {_origin_text(right)}"
    )


def _who_text(dependent: Node | None, manifest: Manifest) -> str:
    return manifest.name if dependent is None else dependent.describe()


def _entry_manifest(entry: IndexEntry) -> Manifest:
    return Manifest(name=entry.name, version=entry.version, quivers=entry.quivers)


__all__ = [
    "Edge",
    "Node",
    "Origin",
    "Requirement",
    "Resolution",
    "ResolutionError",
    "Resolver",
    "expansion_gaps",
    "explain_conflict",
    "explain_missing",
]
