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
Two requirements on one member name that resolve to different packages, such
as ``worlds`` from two publishers or two workspaces, are refused, since a build
has one package of each member name.

A member of a workspace an index grants is official when a release of that
workspace, or of the one its established successions lead to, lists it. The
release that lists it (the newest, unless the lockfile pins another that still
does) is a fact the lockfile records.

A root that is itself a published release takes its requirements from its
record, as every other published package does, so it resolves as its dependents
resolve it.

Publications that established successions join are one package, a
lineage (`quivers.packages.lineage`): a requirement on any publication of
a lineage reaches the lineage's versions, requirements on two of its
publications select one version, and the selected version comes from the
successor's release of a within-version pair unless the lockfile pins the
other. A version a predecessor published after the succession, and so
outside the lineage, is refused, as is a version two publications of a
lineage both publish without a pair. An atproto requirement's origin is the
lineage's head publication. A strict replay reads lineages only from the
lockfile's ``[[succession]]`` entries.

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

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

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
    PACKAGE_COLLECTION,
    SCHEME,
    WORKSPACE_COLLECTION,
    PackageName,
    is_did,
    package_uri,
    split_package_uri,
)
from quivers.packages.atlineage import (
    ProvenanceView,
    read_succession,
    successions,
    trust_set,
)
from quivers.packages.atrepo import is_atproto_index
from quivers.packages.atworkspace import (
    PublishedWorkspaceRelease,
    WorkspacePublisher,
    official_listing,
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
from quivers.packages.lineage import (
    Evidence,
    Lineage,
    LineageError,
    LineageReleases,
    LineageVersion,
    StrongRef,
    Succession,
    collection_of,
    did_of,
    lineage_of,
    lineage_releases,
    lineages,
    publication_of,
)
from quivers.packages.lockfile import (
    LockedEvidence,
    LockedGrant,
    LockedHandle,
    LockedIndex,
    LockedListing,
    LockedPackage,
    LockedSuccession,
    LockedWorkspace,
    Lockfile,
)
from quivers.packages.manifest import (
    Dependency,
    GitSource,
    IndexSource,
    Manifest,
    PackageSource,
    PathSource,
    WorkspaceDependency,
)
from quivers.packages.official import other_publications, package_grant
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
        name = (
            package.identity().render()
            if isinstance(package, IndexEntry)
            else package.name
        )
        raise ResolutionError(
            f"{name} {package.version.render()} requires Quivers {package.quivers}, "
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
        the package publication the requirement names (its package AT-URI
        in DID form), or the workspace's AT-URI in DID form.
    commit : str
        The git commit, for ``git``.
    lineage : str
        For ``atproto``, the head publication of the lineage that holds
        ``location`` (``location`` itself when no established succession
        joins it to another publication); empty otherwise.
    workspace : str
        For ``index``, the workspace the package belongs to, empty for a
        standalone package; empty for every other kind.
    """

    kind: str
    location: str = ""
    commit: str = ""
    lineage: str = ""
    workspace: str = ""

    def identity(self, name: str) -> PackageName:
        """The qualified name of the package this origin reaches.

        Parameters
        ----------
        name : str
            The package's member name.

        Returns
        -------
        PackageName
            The name, with the workspace a publication or an index names.
        """
        if self.kind == "atproto":
            return split_package_uri(self.location)[1]
        return PackageName(member=name, workspace=self.workspace)

    def package(self) -> str:
        """The package this origin reaches, as a key.

        Requirements naming two publications of one lineage reach one
        package, so for ``atproto`` the key is the lineage head.

        Returns
        -------
        str
            ``kind:place:commit:workspace``, where the place is the lineage
            head for ``atproto`` and the location otherwise.
        """
        place = self.lineage if self.kind == "atproto" else self.location
        return f"{self.kind}:{place}:{self.commit}:{self.workspace}"

    def reaches(self, other: Origin) -> bool:
        """Whether two origins reach one package.

        Parameters
        ----------
        other : Origin
            The other origin.

        Returns
        -------
        bool
            True when their `package` keys are equal.
        """
        return self.package() == other.package()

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
            ``name version`` with the package's qualified name, or
            ``workspace name version`` for a workspace release.
        """
        version = self.version.render()
        if self.origin.kind == "workspace":
            return f"workspace {self.name} {version}"
        return f"{self.origin.identity(self.name).render()} {version}"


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


class SiblingPackage(dx.Model):
    """A member of the root's own workspace, read from its directory.

    Parameters
    ----------
    directory : str
        The package's directory.
    workspace : str
        The workspace's name; empty for a workspace that publishes nothing.
    publishers : tuple[str, ...]
        The DID and handle the workspace is published by; empty when its
        sources name no publisher.
    """

    directory: str
    workspace: str = ""
    publishers: tuple[str, ...] = ()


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
    listings : tuple[LockedListing, ...]
        The release that lists each package reached through a workspace's
        grant, by package.
    handles : tuple[LockedHandle, ...]
        The publisher handles resolved, by handle.
    workspaces : tuple[PublishedWorkspaceRelease, ...]
        The selected release of each workspace a ``[workspaces]`` table or
        a published version depends on, by workspace URI.
    successions : tuple[Succession, ...]
        The successions of every lineage the build relies on (one whose
        requirements or selected release span two of its publications), and
        those followed from a granted workspace, by claim URI.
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
    successions: tuple[Succession, ...] = ()
    selective: bool = False
    listings: tuple[LockedListing, ...] = ()

    def workspace_of(self, manifest: Manifest, workspace: WorkspaceDependency) -> str:
        """The workspace an entry of the root's ``[workspaces]`` resolved to.

        Parameters
        ----------
        manifest : Manifest
            The root's manifest.
        workspace : WorkspaceDependency
            The entry.

        Returns
        -------
        str
            The workspace's AT-URI in DID form.

        Raises
        ------
        ResolutionError
            If the build resolved no such entry.
        """
        if workspace.publisher:
            if is_did(workspace.publisher):
                return workspace_uri(workspace.publisher, workspace.name)
            for handle in self.handles:
                if handle.handle == workspace.publisher:
                    return workspace_uri(handle.did, workspace.name)
        else:
            url = manifest.index_url(workspace.index)
            steps = {step.predecessor: step.successor for step in self.successions}
            for grant in self.grants:
                if (grant.index, grant.name) == (url, workspace.name):
                    current = grant.subject
                    while current in steps:
                        current = steps.pop(current)
                    return current
        raise ResolutionError(
            f"the build of {self.root.name} resolved no workspace "
            f"{workspace.reference()}"
        )

    def locked_successions(self) -> tuple[LockedSuccession, ...]:
        """The successions the build relies on as a lockfile pins them.

        Returns
        -------
        tuple[LockedSuccession, ...]
            One entry per claim, by claim URI.
        """
        return tuple(
            LockedSuccession(
                claim=succession.claim.uri,
                record=succession.claim.cid,
                predecessor=succession.predecessor,
                successor=succession.successor,
                evidence=tuple(
                    LockedEvidence(kind=item.kind, uri=item.uri, record=item.cid)
                    for item in sorted(succession.evidence, key=lambda item: item.uri)
                ),
            )
            for succession in sorted(self.successions, key=lambda item: item.claim.uri)
        )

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
        qualified = origin.identity(name).render()
        return f"{qualified} {minimum.render_line()} from {minimum.render()}"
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
    return f"{node.name}@{node.version.render()}@{node.origin.package()}"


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


class SuccessionReader(Protocol):
    """Where a resolver reads successions from.

    The network reader returns the successions established with respect to
    the build's trusted indexes; a strict replay reads the claims its
    lockfile pins.
    """

    def successions(self, publication: str) -> tuple[Succession, ...]:
        """Established successions into and out of one publication.

        Parameters
        ----------
        publication : str
            A package AT-URI in DID form.

        Returns
        -------
        tuple[Succession, ...]
            The successions with it as predecessor or successor.
        """
        ...

    def claim(self, uri: str) -> Succession:
        """The succession one claim record states, without its evidence.

        Parameters
        ----------
        uri : str
            The claim's AT-URI.

        Returns
        -------
        Succession
            The claim's succession, with no evidence.
        """
        ...


class NetworkSuccessions:
    """The successions established now, with respect to a build's trust set.

    Parameters
    ----------
    view : ProvenanceView
        The provenance records read, cached per account.
    trust : frozenset[str]
        The DIDs of the indexes whose attestations stand for a party.
    """

    def __init__(self, view: ProvenanceView, trust: frozenset[str]) -> None:
        self.view = view
        self.trust = trust

    def successions(self, publication: str) -> tuple[Succession, ...]:
        """Established successions of the lineage through one publication.

        Parameters
        ----------
        publication : str
            A package AT-URI in DID form.

        Returns
        -------
        tuple[Succession, ...]
            The established successions, with their evidence.
        """
        return successions(publication, self.view, self.trust)

    def claim(self, uri: str) -> Succession:
        """The succession one claim record states.

        Parameters
        ----------
        uri : str
            The claim's AT-URI.

        Returns
        -------
        Succession
            Its succession, with no evidence.
        """
        return read_succession(self.view, uri)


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
    prior : Lockfile | None
        The lockfile a fresh lock replaces (``locked`` when omitted): of a
        within-version pair, the release it pins is kept.
    members : Mapping[str, SiblingPackage] | None
        Packages, by member name, that supply a published dependency on them
        when the package there satisfies its requirement: the other members
        of the root's workspace, read from their sources instead of their
        releases. None when every published dependency is read from its
        release.
    root_entry : IndexEntry | None
        The record of the root when it is a published release, whose
        requirements then come from the record; None for a root whose
        manifest states them.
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
        cached_successions: Mapping[str, Succession] | None = None,
        prior: Lockfile | None = None,
        features: tuple[str, ...] | None = None,
        members: Mapping[str, SiblingPackage] | None = None,
        root_entry: IndexEntry | None = None,
        standard_library_root: Path = STANDARD_LIBRARY_ROOT,
    ) -> None:
        self.sources = sources
        self.members = dict(members or {})
        self.root_entry = root_entry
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
        self.cached_successions = cached_successions
        self.prior = prior if prior is not None else locked
        self.versions_read: dict[str, PublishedVersion] = {}
        self.successions_read: dict[str, Succession] = {}
        self._lineages: dict[str, Lineage] = {}
        self._lineage_releases: dict[str, LineageReleases] = {}
        self._named: dict[str, set[str]] = {}
        self._reader: SuccessionReader | None = None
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
        self._listings: dict[str, LockedListing] = {}
        self._workspace_steps: dict[str, Succession] = {}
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

    def _published(
        self, did: str, name: PackageName, version: Version
    ) -> PublishedVersion:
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

    # -- lineages ---------------------------------------------------------------

    def _succession_reader(self) -> SuccessionReader:
        if self._reader is None:
            view = ProvenanceView()
            manifest = self.sources.root_package(self.features).manifest
            self._reader = NetworkSuccessions(
                view, frozenset(trust_set(manifest, view))
            )
        return self._reader

    def _successions_of(self, publication: str) -> tuple[Succession, ...]:
        """The successions into and out of a publication this build reads.

        A strict replay reads the claims of the lockfile's ``[[succession]]``
        entries, from the release cache offline, each checked against its
        pinned CID and given the lockfile's evidence; otherwise the reader
        returns those established now.
        """
        if not self.strict_pins:
            return self._succession_reader().successions(publication)
        assert self.locked is not None
        found: list[Succession] = []
        for entry in self.locked.successions:
            if publication not in (entry.predecessor, entry.successor):
                continue
            if self.cached_successions is not None:
                claim = self.cached_successions.get(entry.claim)
                if claim is None:
                    raise ResolutionError(
                        f"the succession {entry.claim} is missing from the release "
                        "cache. Run qvr fetch online."
                    )
            else:
                claim = self._succession_reader().claim(entry.claim)
            if (
                claim.claim.cid != entry.record
                or claim.predecessor != entry.predecessor
                or claim.successor != entry.successor
            ):
                raise ResolutionError(
                    f"the succession {entry.claim} disagrees with its CID or "
                    "publications in qvr.lock. Run qvr lock online."
                )
            found.append(claim.with_(evidence=_pinned_evidence(entry)))
        return tuple(found)

    def _lineage(self, publication: str) -> Lineage:
        """The lineage of a package publication, its successions read once."""
        found = self._lineages.get(publication)
        if found is not None:
            return found
        claims: dict[str, Succession] = {}
        seen = {publication}
        frontier = [publication]
        while frontier:
            current = frontier.pop()
            for succession in self._successions_of(current):
                claims[succession.claim.uri] = succession
                for end in (succession.predecessor, succession.successor):
                    if end not in seen:
                        seen.add(end)
                        frontier.append(end)
        try:
            found = lineage_of(publication, lineages(claims.values()))
        except LineageError as error:
            raise ResolutionError(str(error)) from error
        for member in found.publications:
            self._lineages[member] = found
        for succession in found.successions:
            self.successions_read[succession.claim.uri] = succession
        return found

    def _atproto_origin(self, publication: str) -> Origin:
        """The origin of a requirement naming a package publication."""
        head = self._lineage(publication).head
        self._named.setdefault(head, set()).add(publication)
        return Origin(kind="atproto", location=publication, lineage=head)

    def _publication_releases(self, publication: str) -> tuple[PublishedVersion, ...]:
        did, name = split_package_uri(publication)
        if self.cached_versions is not None:
            return tuple(
                release
                for release in self.cached_versions.values()
                if publication_of(release) == publication
            )
        return tuple(
            self._published(did, name, version)
            for version in self._publisher(did).versions(name)
        )

    def _releases(self, head: str) -> LineageReleases | None:
        """The versions of a lineage of two or more publications, checked."""
        lineage = self._lineage(head)
        if len(lineage.publications) == 1:
            return None
        found = self._lineage_releases.get(head)
        if found is None:
            try:
                found = lineage_releases(
                    lineage,
                    {
                        publication: self._publication_releases(publication)
                        for publication in lineage.publications
                    },
                    lambda uri: self._lineage(uri).head,
                )
            except LineageError as error:
                raise ResolutionError(str(error)) from error
            self._lineage_releases[head] = found
        return found

    def _lineage_versions(self, head: str) -> tuple[Version, ...]:
        """Every version of a lineage, ascending."""
        found = self._releases(head)
        if found is not None:
            return tuple(item.version for item in found.versions)
        did, name = split_package_uri(head)
        return self._publisher(did).versions(name)

    def _lineage_available(self, head: str) -> tuple[Version, ...]:
        """The versions of a lineage whose releases are not yanked."""
        found = self._releases(head)
        if found is None:
            did, name = split_package_uri(head)
            return self._publisher(did).available(name)
        return tuple(
            item.version
            for item in found.versions
            if self._is_available(publication_of(item.release), item.version)
        )

    def _is_available(self, publication: str, version: Version) -> bool:
        """Whether a publication has a version and has not yanked it.

        Parameters
        ----------
        publication : str
            The package record's AT-URI.
        version : Version
            The version.

        Returns
        -------
        bool
            Whether a new resolution may select it.
        """
        did, name = split_package_uri(publication)
        return version in self._publisher(did).available(name)

    def _lineage_version(self, head: str, version: Version) -> LineageVersion:
        """One version of a lineage: its default release and any alternate."""
        found = self._releases(head)
        if found is None:
            did, name = split_package_uri(head)
            return LineageVersion(
                version=version, release=self._published(did, name, version)
            )
        item = found.version(version)
        assert item is not None, (head, version)
        return item

    def _orphan_text(self, head: str, version: Version) -> str | None:
        """Why a version outside a lineage is not one of its versions."""
        found = self._releases(head)
        orphan = found.orphan(version) if found is not None else None
        if found is None or orphan is None:
            return None
        publication = publication_of(orphan)
        succession = next(
            item
            for item in found.lineage.successions
            if item.predecessor == publication
        )
        return (
            f"{orphan.entry.name} {version.render()} was published by {publication} "
            f"after it endorsed the succession to {succession.successor}; it is not "
            "a version of the package"
        )

    def _same_lineage(self, publication: str, head: str) -> bool:
        return self._lineage(publication).head == head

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

    def _grant(
        self, index: str, url: str, name: str, who: str, collection: str
    ) -> LockedGrant:
        """An atproto index's grant of a name, read once or from the lockfile.

        Parameters
        ----------
        index : str
            The index's name in the dependent's manifest.
        url : str
            Its URL.
        name : str
            The name.
        who : str
            The dependent, as refusals name it.
        collection : str
            The collection of the record the name must be granted to.

        Returns
        -------
        LockedGrant
            The grant.

        Raises
        ------
        ResolutionError
            If the index grants no such record the name, or a strict replay
            has no pin of the grant.
        """
        key = (url, name)
        grant = self._grants.get(key)
        if grant is None and self.locked is not None:
            grant = self.locked.grant(url, name)
        if grant is None or collection_of(grant.subject) != collection:
            if self.strict_pins:
                raise ResolutionError(
                    f"qvr.lock has no grant for {name} from {url}. Run qvr lock online."
                )
            opened = self._atproto_indexes.get(url)
            if opened is None:
                opened = AtprotoIndex.open(index, url)
                self._atproto_indexes[url] = opened
            try:
                found = (
                    package_grant(opened, name)
                    if collection == PACKAGE_COLLECTION
                    else opened.workspace_grant(name)
                )
            except PackageIndexError as error:
                raise ResolutionError(
                    f"{who} depends on {name}, but {error}"
                ) from error
            grant = LockedGrant(
                index=url, name=name, subject=found.subject, status=found.status
            )
        self._grants[key] = grant
        return grant

    def _granted(self, index: str, url: str, name: PackageName, who: str) -> str:
        """The package an atproto index makes official under a name.

        Parameters
        ----------
        index : str
            The index's name in the dependent's manifest.
        url : str
            Its URL.
        name : PackageName
            The package's name.
        who : str
            The dependent, as refusals name it.

        Returns
        -------
        str
            The package's AT-URI: the granted one for a package of no
            workspace, else the member of the granted workspace.

        Raises
        ------
        ResolutionError
            If the index grants no such package or workspace, or no release
            of the workspace lists the member.
        """
        if not name.workspace:
            return self._grant(index, url, name.member, who, PACKAGE_COLLECTION).subject
        head = self._workspace_head(
            self._grant(index, url, name.workspace, who, WORKSPACE_COLLECTION)
        )
        did, workspace = split_workspace_uri(head)
        package = package_uri(did, name.with_(workspace=workspace))
        if package not in self._listings:
            self._listings[package] = self._listing(package, name.render(), who)
        return package

    def _listing(self, package: str, name: str, who: str) -> LockedListing:
        """The workspace release that makes a member official.

        Parameters
        ----------
        package : str
            The member's AT-URI.
        name : str
            The name a dependent gives it.
        who : str
            The dependent, as refusals name it.

        Returns
        -------
        LockedListing
            The one the lockfile pins; for a fresh lock, the one the replaced
            lockfile pins while it is live and lists the member, else the
            newest release that lists it.

        Raises
        ------
        ResolutionError
            If no release lists the member, or a strict replay has no pin of
            the listing.
        """
        pinned = self.locked.listing(package) if self.locked is not None else None
        if pinned is not None:
            return pinned
        if self.strict_pins:
            raise ResolutionError(
                f"qvr.lock has no workspace release listing {package}. Run qvr lock "
                "online."
            )
        did, identity = split_package_uri(package)
        publisher = self._workspace_publisher(did)
        kept = self.prior.listing(package) if self.prior is not None else None
        try:
            release = next(
                (
                    item
                    for item in publisher.listings(identity.workspace, identity.member)
                    if kept is not None
                    and (item.uri, item.cid) == (kept.release, kept.record)
                ),
                None,
            ) or official_listing(publisher, identity.workspace, identity.member)
        except PackageIndexError as error:
            raise ResolutionError(f"{who} depends on {name}, but {error}") from error
        return LockedListing(package=package, release=release.uri, record=release.cid)

    def _workspace_head(self, grant: LockedGrant) -> str:
        """The publication of a granted workspace, its successions followed.

        The successions followed from a grant the lockfile pins are those the
        lockfile records, so a workspace that moves after a build was locked
        does not move the build.

        Parameters
        ----------
        grant : LockedGrant
            The grant of the workspace's name.

        Returns
        -------
        str
            The workspace's AT-URI.
        """
        current = grant.subject
        if self.locked is not None and grant in self.locked.grants:
            steps = {
                entry.predecessor: _pinned_succession(entry)
                for entry in self.locked.successions
            }
        else:
            steps = {
                step.predecessor: step for step in self._lineage(current).successions
            }
        while (step := steps.pop(current, None)) is not None:
            self._workspace_steps[step.claim.uri] = step
            current = step.successor
        return current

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
            member = self._member_origin(dependency)
            if member is not None:
                origin = member
            elif isinstance(source, PathSource):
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
                    origin = self._atproto_origin(
                        self._granted(
                            source.index,
                            url,
                            dependency.identity(),
                            _who_text(dependent, manifest),
                        )
                    )
                else:
                    self._index(source.index, url)
                    origin = Origin(
                        kind="index", location=url, workspace=source.workspace
                    )
                minimum = source.minimum
            elif isinstance(source, PackageSource):
                origin = self._atproto_origin(
                    package_uri(self._did(source.publisher), dependency.identity())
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
                    self._workspace_dependency(
                        manifest, workspace, _who_text(dependent, manifest)
                    ),
                    workspace.minimum,
                )
            )
        if dependent is None or dependent.name != STANDARD_LIBRARY_NAME:
            if manifest.dependency(STANDARD_LIBRARY_NAME) is None:
                found.append(self._standard_requirement(dependent))
        return found

    def _standard_requirement(self, dependent: Node | None) -> Requirement:
        """The requirement every package has on the standard library.

        Parameters
        ----------
        dependent : Node | None
            The package; ``None`` for the root.

        Returns
        -------
        Requirement
            The requirement.
        """
        origin = Origin(kind="builtin")
        return Requirement(
            dependent=dependent,
            name=STANDARD_LIBRARY_NAME,
            origin=origin,
            written=_requirement_text(
                STANDARD_LIBRARY_NAME, origin, None, self.sources.root
            ),
        )

    def _workspace_dependency(
        self, manifest: Manifest, workspace: WorkspaceDependency, who: str
    ) -> str:
        """The workspace a ``[workspaces]`` entry names.

        Parameters
        ----------
        manifest : Manifest
            The manifest stating it.
        workspace : WorkspaceDependency
            The entry.
        who : str
            The dependent, as refusals name it.

        Returns
        -------
        str
            The workspace's AT-URI in DID form.

        Raises
        ------
        ResolutionError
            If the entry names no publisher and its index is a git repository
            or grants no workspace the name.
        """
        if workspace.publisher:
            return workspace_uri(self._did(workspace.publisher), workspace.name)
        url = manifest.index_url(workspace.index)
        if not is_atproto_index(url):
            raise ResolutionError(
                f"{who} uses the workspace {workspace.name} from the git index {url}, "
                "which lists packages and no workspace releases: name the workspace's "
                f"publisher, @<handle-or-did>/{workspace.name}"
            )
        return self._workspace_head(
            self._grant(workspace.index, url, workspace.name, who, WORKSPACE_COLLECTION)
        )

    def _member_origin(self, dependency: Dependency) -> Origin | None:
        """The member directory that supplies a published dependency.

        Parameters
        ----------
        dependency : Dependency
            A dependency a manifest states.

        Returns
        -------
        Origin | None
            The directory of the member of that name, when the dependency is
            a published one that names the member's workspace and, where it
            names a publisher, the workspace's, and the member's version
            satisfies its minimum; otherwise None, and the dependency keeps
            its own source.

        Raises
        ------
        ManifestError
            If the member's manifest is malformed.
        """
        sibling = self.members.get(dependency.name)
        source = dependency.source
        if (
            sibling is None
            or not isinstance(source, IndexSource | PackageSource)
            or source.workspace != sibling.workspace
            or (
                isinstance(source, PackageSource)
                and not self._published_by(sibling, source.publisher)
            )
        ):
            return None
        directory = Path(sibling.directory)
        version = self.sources.directory(directory).version
        if (
            not source.minimum.compatible(version)
            or version.key() < source.minimum.key()
        ):
            return None
        return Origin(kind="path", location=str(directory.resolve()))

    def _published_by(self, sibling: SiblingPackage, publisher: str) -> bool:
        """Whether a publisher is the one a sibling's workspace is published by.

        Parameters
        ----------
        sibling : SiblingPackage
            The sibling.
        publisher : str
            The handle or DID a dependency names.

        Returns
        -------
        bool
            Whether they are one account; true when the workspace's sources
            name no publisher.
        """
        known = sibling.publishers
        if not known or publisher in known:
            return True
        if is_did(publisher) and any(is_did(actor) for actor in known):
            return False
        return self._did(publisher) in {self._did(actor) for actor in known}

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
        pending = self._root_requirements(root)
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

    def _root_requirements(self, root: Package) -> list[Requirement]:
        """The requirements of the root, from its record or its manifest.

        Parameters
        ----------
        root : Package
            The root package.

        Returns
        -------
        list[Requirement]
            The requirements.

        Raises
        ------
        ResolutionError
            If the record is another package's or version's, or names a
            dependency without its publication.
        """
        entry = self.root_entry
        if entry is None:
            return self._requirements(root.manifest, Path(root.directory), None)
        if (entry.name, entry.version) != (root.name, root.version):
            raise ResolutionError(
                f"the record of {entry.identity().render()} {entry.version.render()} "
                f"is not of the package in {root.directory}, {root.name} "
                f"{root.version.render()}"
            )
        for dependency in entry.dependencies:
            if not dependency.package:
                raise ResolutionError(
                    f"the entry of {entry.identity().render()} "
                    f"{entry.version.render()} names no publication of its dependency "
                    f"{dependency.identity().render()}; only a version published as "
                    "an atproto record resolves from its record"
                )
        return self._entry_requirements(
            entry,
            None,
            lambda dependency: self._atproto_origin(dependency.package),
            f"{entry.identity().render()} {entry.version.render()}",
        )

    def _entry_requirements(
        self,
        entry: IndexEntry,
        dependent: Node | None,
        origin_of: Callable[[IndexRequirement], Origin],
        who: str,
    ) -> list[Requirement]:
        """The requirements a published version's entry states.

        Parameters
        ----------
        entry : IndexEntry
            The entry.
        dependent : Node | None
            The version; ``None`` when it is the root.
        origin_of : Callable[[IndexRequirement], Origin]
            Where each dependency comes from.
        who : str
            The version, as refusals name it.

        Returns
        -------
        list[Requirement]
            The requirements, the standard library's included.

        Raises
        ------
        ResolutionError
            If the version's dependencies omit a member of a workspace it
            uses.
        """
        found: list[Requirement] = []
        for dependency in entry.dependencies:
            origin = origin_of(dependency)
            found.append(
                Requirement(
                    dependent=dependent,
                    name=dependency.name,
                    origin=origin,
                    minimum=dependency.minimum,
                    written=_requirement_text(
                        dependency.name, origin, dependency.minimum, self.sources.root
                    ),
                )
            )
        for workspace in entry.workspaces:
            self._check_expansion(who, entry.dependencies, workspace)
            found.append(
                self._workspace_requirement(
                    dependent, workspace.name, workspace.workspace, workspace.minimum
                )
            )
        if entry.name != STANDARD_LIBRARY_NAME:
            found.append(self._standard_requirement(dependent))
        return found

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
            available = self._lineage_available(origin.lineage)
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
                    and node.origin.reaches(origin)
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
                versions = self._lineage_available(node.origin.lineage)
            else:
                versions = self._indexes[node.origin.location].versions(
                    node.origin.identity(node.name)
                )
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
            and self._same_origin(pinned, node.origin)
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
            versions = (
                self._lineage_versions(origin.lineage)
                if self.cached_versions is None
                else (minimum,)
            )
            if minimum not in versions:
                published = ", ".join(version.render() for version in versions)
                orphan = self._orphan_text(origin.lineage, minimum)
                raise ResolutionError(
                    explain_missing(
                        requirement,
                        orphan
                        or f"{origin.location} has no version {minimum.render()} "
                        + (
                            f"(it has {published})"
                            if published
                            else self._no_version(origin.location)
                        ),
                        by_node,
                        self.sources.root_package().name,
                    )
                )
            entry = self._lineage_version(origin.lineage, minimum).release.entry
            node = Node(name=entry.name, version=entry.version, origin=origin)
            return node, _entry_manifest(entry), None
        index = self._indexes[origin.location]
        identity = origin.identity(requirement.name)
        versions = index.versions(identity)
        if minimum not in versions:
            published = ", ".join(version.render() for version in versions)
            raise UnlistedVersion(
                origin.location,
                explain_missing(
                    requirement,
                    f"index {index.name} has no {identity.render()} {minimum.render()} "
                    + (
                        f"(it has {published})"
                        if published
                        else f"(it lists no version of {identity.render()})"
                    ),
                    by_node,
                    self.sources.root_package().name,
                ),
            )
        entry = index.entry(identity, minimum)
        node = Node(name=entry.name, version=entry.version, origin=origin)
        return node, _entry_manifest(entry), None

    def _no_version(self, publication: str) -> str:
        """What an explanation says of a publication without versions.

        Parameters
        ----------
        publication : str
            The package's AT-URI.

        Returns
        -------
        str
            A parenthesis, naming what else its account publishes that the
            reference may mean.
        """
        did, name = split_package_uri(publication)
        other = other_publications(self._publisher(did), name)
        return (
            f"(it publishes no version; {other})"
            if other
            else ("(it publishes no version)")
        )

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
                origin = self._atproto_origin(member.package)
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
                entry = self._lineage_version(
                    node.origin.lineage, node.version
                ).release.entry
            else:
                entry = self._indexes[node.origin.location].entry(
                    node.origin.identity(node.name), node.version
                )
            return self._entry_requirements(
                entry,
                node,
                lambda dependency: (
                    self._atproto_origin(dependency.package)
                    if node.origin.kind == "atproto"
                    else Origin(
                        kind="index",
                        location=node.origin.location,
                        workspace=dependency.workspace,
                    )
                ),
                f"{node.describe()} ({node.origin.location})",
            )
        assert manifest is not None
        return self._requirements(manifest, directory, node)

    def _check_expansion(
        self,
        who: str,
        dependencies: tuple[IndexRequirement, ...],
        workspace: IndexWorkspace,
    ) -> None:
        """Refuse a published version whose dependencies omit a workspace member.

        Parameters
        ----------
        who : str
            The version, as the refusal names it.
        dependencies : tuple[IndexRequirement, ...]
            Its dependencies.
        workspace : IndexWorkspace
            A workspace it uses.

        Raises
        ------
        ResolutionError
            If a member the workspace release pins is not among them.
        """
        release = self._workspace_release(workspace.workspace, workspace.minimum)
        missing = expansion_gaps(dependencies, release)
        if missing:
            raise ResolutionError(
                f"{who} uses workspace "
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
                if not item.origin.reaches(pinned[0].origin):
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
                if not item.origin.reaches(indexed[0].origin):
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
            and pinned.version == version
            and self._same_origin(pinned, origin)
        )

    def _same_origin(self, pinned: LockedPackage, origin: Origin) -> bool:
        """Whether a locked package comes from a requirement's origin.

        A locked atproto location is the publication of the release used,
        which is the origin when it belongs to the origin's lineage.

        Parameters
        ----------
        pinned : LockedPackage
            The locked package.
        origin : Origin
            The requirement's origin.

        Returns
        -------
        bool
            Whether they agree.
        """
        if pinned.source != origin.kind:
            return False
        if pinned.source == "atproto":
            return self._same_lineage(pinned.location, origin.lineage)
        return (pinned.location, pinned.workspace) == (
            origin.location,
            origin.workspace,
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
        reached: dict[str, str] = {}
        for name, (origin, version) in sorted(selected.items()):
            pinned = self.locked.package(name) if self.locked is not None else None
            if self.strict_pins and (
                pinned is None
                or pinned.version != version
                or (origin.kind != "path" and not self._same_origin(pinned, origin))
                or origin.kind != pinned.source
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
                item = self._lineage_version(origin.lineage, version)
                published = item.release
                kept = self.prior.package(name) if self.prior is not None else None
                if (
                    item.alternate is not None
                    and kept is not None
                    and kept.record == item.alternate.cid
                ):
                    published = item.alternate
                publication = publication_of(published)
                reached[origin.lineage] = publication
                if not self._retains_pin(
                    name, origin, version
                ) and not self._is_available(publication, version):
                    raise ResolutionError(
                        f"{name} {version.render()} from {publication} is yanked. "
                        "Choose an available version."
                    )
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
                    location=publication,
                    published=entry.modules,
                    published_data=entry.data,
                    language=entry.language or package.language,
                    record=published.cid,
                )
            else:
                index = self._indexes[origin.location]
                entry = index.entry(origin.identity(name), version)
                check_runtime(entry)
                if (
                    self.strict_pins
                    and pinned is not None
                    and entry.commit != pinned.commit
                ):
                    raise ResolutionError(
                        f"the index entry for {origin.identity(name).render()} "
                        "disagrees with its commit in qvr.lock."
                    )
                package = self.sources.git(
                    entry.url, entry.commit, source="index", subdir=entry.subdir
                )
                if package.name != name or package.version != version:
                    raise ResolutionError(
                        f"index {index.name} lists {origin.identity(name).render()} "
                        f"{version.render()} at "
                        f"{entry.url} {entry.commit[:12]}, whose manifest is "
                        f"{package.name} {package.version.render()}"
                    )
                package = package.with_(
                    location=origin.location,
                    workspace=origin.workspace,
                    published=entry.modules,
                    published_data=entry.data,
                    language=entry.language or package.language,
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
                if dependent.version != version or not dependent.origin.reaches(origin):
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
            listings=tuple(self._listings[key] for key in sorted(self._listings)),
            handles=handles,
            workspaces=tuple(releases[key] for key in sorted(releases)),
            successions=self._relied_successions(reached),
        )

    def _relied_successions(self, used: Mapping[str, str]) -> tuple[Succession, ...]:
        """The successions of each lineage the build crosses.

        A build relies on a lineage when its requirements name, or its
        selected release comes from, two or more of its publications, or when
        it reached a member through a granted workspace that moved.
        """
        found = dict(self._workspace_steps)
        for head, publication in used.items():
            spanned = self._named.get(head, set()) | {publication}
            if len(spanned) < 2:
                continue
            for succession in self._lineage(head).successions:
                found[succession.claim.uri] = succession
        return tuple(found[key] for key in sorted(found))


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


def _pinned_succession(entry: LockedSuccession) -> Succession:
    """A succession a lockfile pins, as its publications and evidence.

    Parameters
    ----------
    entry : LockedSuccession
        The lockfile's entry.

    Returns
    -------
    Succession
        The succession, without the releases its claim carries.
    """
    return Succession(
        claim=StrongRef(uri=entry.claim, cid=entry.record),
        predecessor=entry.predecessor,
        successor=entry.successor,
        evidence=_pinned_evidence(entry),
    )


def _pinned_evidence(entry: LockedSuccession) -> tuple[Evidence, ...]:
    """The evidence a lockfile pins for a succession.

    Parameters
    ----------
    entry : LockedSuccession
        The lockfile's entry.

    Returns
    -------
    tuple[Evidence, ...]
        The evidence, each standing for the predecessor's account.
    """
    return tuple(
        Evidence(
            kind="endorsement" if item.kind == "endorsement" else "attestation",
            uri=item.uri,
            cid=item.record,
            party=did_of(entry.predecessor),
        )
        for item in entry.evidence
    )


def _origin_text(origin: Origin) -> str:
    if origin.kind == "index":
        return f"index {origin.location}"
    return origin.location


def _two_origins(name: str, left: Origin, right: Origin) -> str:
    """Why two unpinned requirements on one member name cannot share a version.

    Parameters
    ----------
    name : str
        The member name.
    left, right : Origin
        Where the two requirements say the package comes from.

    Returns
    -------
    str
        The reason, giving the qualified name of each package.
    """
    joined = (
        ", and no established succession joins them"
        if left.kind == right.kind == "atproto"
        else ""
    )
    return (
        f"{name} resolves to two packages, {left.identity(name).render()} "
        f"({_origin_text(left)}) and {right.identity(name).render()} "
        f"({_origin_text(right)}){joined}; a build has one package named {name}"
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
    "NetworkSuccessions",
    "Resolver",
    "SiblingPackage",
    "SuccessionReader",
    "expansion_gaps",
    "explain_conflict",
    "explain_missing",
]
