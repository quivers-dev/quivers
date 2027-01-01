"""Migrating a dependent across established derivations.

``qvr migrate --derivation URI [--derivation URI]... [--to PACKAGE]...``
moves a package's own modules and run records from the releases of its
dependencies that a derivation took apart (or merged, or renamed) to the
releases the derivation produced:

1. each derivation must be *established* (every source party endorsed it,
   or a trusted index attests for it); successive derivations are composed
   in order (`quivers.packages.derivation_lens.compose`);
2. the lockfile names the source releases the dependent is locked to: an
   atproto dependency by its version record's URI and CID, any other by its
   version and module pins, which must equal the release record's;
3. every place the dependent's modules name a symbol of those releases is a
   use; the target releases its uses may map to are built from their
   records, and the composite is restricted to the uses
   (`quivers.packages.derivation_lens.restrict`), with every endpoint
   checked against its build;
4. the manifest gains the target packages some use maps to (by name when
   an index in ``[indexes]`` grants it to that publication, by publisher
   reference otherwise) and loses each source package no remaining use
   needs; the edited manifest is resolved without writing it, and that
   build must select exactly the target releases;
5. the restriction's lens (`DependencyLens.from_relation`) migrates the
   modules and run records as a version change does
   (`quivers.packages.migration`): names, module paths, and split imports
   are rewritten, a module in which a new name would be captured is
   refused, and site identities carry run records across.

Nothing is written until `DerivationMigration.write`; ``qvr lock`` stays the
user's step.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

import didactic.api as dx

from quivers.packages.atlineage import ProvenanceView, trust_set
from quivers.packages.atprovenance import derivation_establishment, read_derivation
from quivers.packages.atindex import AtprotoIndex, Publisher, record_key
from quivers.packages.atnames import (
    COLLECTION,
    SCHEME,
    PackageName,
    package_uri,
    split_package_uri,
    split_version_key,
)
from quivers.packages.atworkspace import WorkspacePublisher, workspace_uri
from quivers.packages.lineage import rkey_of
from quivers.packages.derivation_lens import (
    ComposedDerivation,
    DerivationDrop,
    DerivationMigrationError,
    DerivationPair,
    DerivationRelease,
    DerivationStep,
    DerivationSymbol,
    ManifestEdit,
    Restriction,
    TargetDependency,
    compose,
    endpoint_label,
    plan_manifest_edit,
    restrict,
    restricted_lens,
)
from quivers.packages.index import IndexEntry, PackageIndexError
from quivers.packages.interface import InterfaceSymbol, PackageInterface
from quivers.packages.lenses import DependencyLens
from quivers.packages.lockfile import Lockfile, read_lockfile
from quivers.packages.manifest import (
    MANIFEST_NAME,
    Manifest,
    parse_manifest,
    with_member_workspaces,
)
from quivers.packages.migration import (
    DependencyMigration,
    DependencyMigrationError,
    DependencyMigrator,
    MigratedFile,
    SiteReport,
    module_uses,
)
from quivers.packages.provenance import ClaimRelease, Derivation, Symbol
from quivers.packages.release import package_version_interface, released_directory
from quivers.packages.resolve import Resolution, Resolver
from quivers.packages.sources import Package, PackageSources
from quivers.packages.versions import Version
from quivers.packages.workspace import Workspace


class DerivationRecords(Protocol):
    """Where a migration reads established derivations."""

    def established_step(self, uri: str) -> DerivationStep:
        """The derivation at a URI, if it is established.

        Parameters
        ----------
        uri : str
            The derivation record's AT-URI.

        Returns
        -------
        DerivationStep
            Its relation and drops.

        Raises
        ------
        DerivationMigrationError
            With ``migration-not-established`` when the claim is not
            established for the dependent's trust set.
        """
        ...


def _release(release: ClaimRelease) -> DerivationRelease:
    return DerivationRelease(
        uri=release.ref.uri,
        cid=release.ref.cid,
        name=release.name,
        version=Version.parse(release.version),
    )


def derivation_step(claim: Derivation) -> DerivationStep:
    """A derivation claim as a relation between release symbols.

    Parameters
    ----------
    claim : Derivation
        The claim, as the provenance core reads it.

    Returns
    -------
    DerivationStep
        Its relation and drops, each symbol with its release.

    Raises
    ------
    DerivationMigrationError
        With ``migration-inconsistent`` when a symbol names a release index
        the claim does not have.
    """
    sources = tuple(_release(release) for release in claim.sources)
    targets = tuple(_release(release) for release in claim.targets)

    def symbol(
        recorded: Symbol, releases: tuple[DerivationRelease, ...]
    ) -> DerivationSymbol:
        if not 0 <= recorded.release < len(releases):
            raise DerivationMigrationError(
                "migration-inconsistent",
                f"the derivation {claim.claim.uri} records {recorded.path} in release "
                f"{recorded.release}, which it does not list",
            )
        return DerivationSymbol(
            release=releases[recorded.release],
            path=recorded.path,
            kind=recorded.kind,
            identity=recorded.identity,
            body=recorded.body,
        )

    return DerivationStep(
        claim=claim.claim.uri,
        sources=sources,
        targets=targets,
        pairs=tuple(
            DerivationPair(
                source=symbol(pair.source, sources),
                target=symbol(pair.target, targets),
            )
            for pair in claim.pairs
        ),
        dropped=tuple(
            DerivationDrop(
                symbol=symbol(drop.symbol, sources),
                reason=drop.reason,
                superseded_by=tuple(
                    symbol(item, targets) for item in drop.superseded_by
                ),
            )
            for drop in claim.dropped
        ),
    )


class NetworkDerivations:
    """Established derivations read from their publishers.

    A derivation is used only when it is established for the dependent's
    trust set (`quivers.packages.atlineage.trust_set`: the atproto indexes
    of its ``[indexes]``, and the default registry when a dependency
    resolves through it), checked at record level with every other
    established claim about its sources.

    Parameters
    ----------
    manifest : Manifest
        The dependent's manifest.
    view : ProvenanceView | None
        The records; a fresh view of the network when omitted.
    """

    def __init__(self, manifest: Manifest, view: ProvenanceView | None = None) -> None:
        self.view = view if view is not None else ProvenanceView()
        self.trust = trust_set(manifest, self.view)

    def established_step(self, uri: str) -> DerivationStep:
        """The derivation at a URI, if it is established.

        Parameters
        ----------
        uri : str
            The derivation record's AT-URI.

        Returns
        -------
        DerivationStep
            Its relation and drops.

        Raises
        ------
        DerivationMigrationError
            With ``migration-not-established`` when the record cannot be
            read or the claim is claimed, disputed, revoked, or
            inconsistent.
        """
        try:
            establishment = derivation_establishment(self.view, uri, self.trust)
            claim = read_derivation(self.view, uri)
        except PackageIndexError as error:
            raise DerivationMigrationError(
                "migration-not-established", f"the derivation {uri}: {error}"
            ) from error
        if not establishment.established:
            detail = [f"the derivation {uri} is {establishment.state}"]
            if establishment.missing:
                detail.append(
                    "no endorsement or trusted attestation from "
                    + ", ".join(establishment.missing)
                )
            detail.extend(problem.render() for problem in establishment.problems)
            raise DerivationMigrationError(
                "migration-not-established",
                "; ".join(detail)
                + "; a migration follows only established derivations",
            )
        return derivation_step(claim)


def derivation_records(workspace: Workspace) -> DerivationRecords:
    """Where a dependent reads established derivations: the network.

    Parameters
    ----------
    workspace : Workspace
        The dependent.

    Returns
    -------
    DerivationRecords
        The reader, trusting the dependent's indexes.
    """
    return NetworkDerivations(workspace.sources.root_package().manifest)


def _publisher_of(release: DerivationRelease) -> str:
    return release.uri.removeprefix(SCHEME).split("/", 1)[0]


def _package_of(release: DerivationRelease) -> PackageName:
    """The package a related release is a version of.

    Parameters
    ----------
    release : DerivationRelease
        The release.

    Returns
    -------
    PackageName
        The name its record key spells.
    """
    return split_version_key(rkey_of(release.uri))[0]


def _version_uri(package: Package) -> str:
    did, name = split_package_uri(package.location)
    return f"{SCHEME}{did}/{COLLECTION}/{record_key(name, package.version)}"


def release_entry(release: DerivationRelease) -> IndexEntry:
    """The version record of a related release, checked against its pin.

    Parameters
    ----------
    release : DerivationRelease
        The release.

    Returns
    -------
    IndexEntry
        Its entry.

    Raises
    ------
    DerivationMigrationError
        With ``migration-inconsistent`` when the record is not the one the
        derivation pins.
    PackageIndexError
        If the record cannot be read.
    """
    published = Publisher.open(_publisher_of(release)).version(
        _package_of(release), release.version
    )
    if (published.uri, published.cid) != (release.uri, release.cid):
        raise DerivationMigrationError(
            "migration-inconsistent",
            f"the derivation names {release.uri} as the record {release.cid}, but "
            f"{published.uri} is the record {published.cid}: a published version "
            "never changes",
        )
    return published.entry


def release_interface(
    workspace: Workspace, release: DerivationRelease
) -> PackageInterface:
    """Build a related release from its record and compute its interface.

    Parameters
    ----------
    workspace : Workspace
        The dependent, whose cache the release is read through.
    release : DerivationRelease
        The release.

    Returns
    -------
    PackageInterface
        Its interface.

    Raises
    ------
    DerivationMigrationError
        With ``migration-inconsistent`` when the record or its build is not
        the release the derivation names.
    """
    entry = release_entry(release)
    directory = released_directory(entry, workspace.cache)
    interface = package_version_interface(
        directory, workspace.cache, entry=entry
    ).interface
    if (interface.package, interface.version) != (release.name, release.version):
        raise DerivationMigrationError(
            "migration-inconsistent",
            f"{release.uri} builds {interface.package} "
            f"{interface.version.render()}, not {release.describe()}",
        )
    return interface


class LockedSource(dx.Model):
    """A source release the dependent is locked to.

    Attributes
    ----------
    release : DerivationRelease
        The release, as the derivation names it.
    directory : str
        Where the locked build reads its modules from.
    """

    release: DerivationRelease
    directory: str


def locked_sources(
    workspace: Workspace,
    composed: ComposedDerivation,
    build: Resolution,
    locked: Lockfile,
) -> tuple[LockedSource, ...]:
    """The composite's source releases a locked build holds.

    An atproto package is the release when its version record's URI and CID
    are the release's; a package of another source is the release when its
    version is the release's and its locked module pins equal the release
    record's.

    Parameters
    ----------
    workspace : Workspace
        The dependent.
    composed : ComposedDerivation
        The derivations, composed.
    build : Resolution
        The dependent's locked build.
    locked : Lockfile
        Its lockfile.

    Returns
    -------
    tuple[LockedSource, ...]
        Each source release the build holds.

    Raises
    ------
    DerivationMigrationError
        With ``migration-source-unlocked`` when the build holds none of
        them, or holds another release of a source's package.
    """
    found: list[LockedSource] = []
    elsewhere: list[str] = []
    for release in composed.sources:
        package = build.package(release.name)
        if package is None:
            continue
        if package.source == "atproto":
            same = (_version_uri(package), package.record) == (
                release.uri,
                release.cid,
            )
        else:
            pinned = locked.package(release.name)
            same = (
                pinned is not None
                and package.version == release.version
                and set(pinned.modules) == set(release_entry(release).modules)
            )
        if not same:
            elsewhere.append(
                f"{package.describe()}, where the derivation takes "
                f"{release.describe()} ({release.uri})"
            )
            continue
        read = workspace.read_package(package, build)
        found.append(LockedSource(release=release, directory=read.directory))
    if elsewhere:
        raise DerivationMigrationError(
            "migration-source-unlocked",
            "the locked build holds another release than the derivation's source: "
            + "; ".join(elsewhere)
            + "; move the dependency to the source release and lock first",
        )
    if not found:
        raise DerivationMigrationError(
            "migration-source-unlocked",
            "the locked build holds none of the derivation's sources ("
            + ", ".join(release.describe() for release in composed.sources)
            + ")",
        )
    return tuple(found)


def granting_index(manifest: Manifest, release: DerivationRelease) -> str:
    """An index of the manifest that grants a release's name to its publication.

    Parameters
    ----------
    manifest : Manifest
        The dependent's manifest.
    release : DerivationRelease
        The release.

    Returns
    -------
    str
        The first such index's name in ``[indexes]``, or empty when none
        grants it (actively) to that publication or to its workspace.
    """
    for spec in manifest.indexes:
        if not spec.url.startswith(SCHEME):
            continue
        try:
            granted = _grants(AtprotoIndex.open(spec.name, spec.url), release)
        except PackageIndexError:
            continue
        if granted:
            return spec.name
    return ""


def _grants(index: AtprotoIndex, release: DerivationRelease) -> bool:
    """Whether an index makes a release's package official.

    Parameters
    ----------
    index : AtprotoIndex
        The index.
    release : DerivationRelease
        The release.

    Returns
    -------
    bool
        Whether its active grant names the package, or names the workspace
        whose releases list it.

    Raises
    ------
    PackageIndexError
        If the index grants no such name, or a record cannot be read.
    """
    did, name = _publisher_of(release), _package_of(release)
    if not name.workspace:
        grant = index.grant(name.member)
        return grant.status == "active" and grant.subject == package_uri(did, name)
    grant = index.workspace_grant(name.workspace)
    return (
        grant.status == "active"
        and grant.subject == workspace_uri(did, name.workspace)
        and bool(
            WorkspacePublisher(Publisher.open(did).repository).listings(
                name.workspace, name.member
            )
        )
    )


def _source_modules(composed: ComposedDerivation) -> tuple[str, ...]:
    return tuple(release.name for release in composed.sources)


def _imported_names(
    workspace: Workspace, build: Resolution, module: str, packages: tuple[str, ...]
) -> set[str]:
    """The source symbols a module names in import selections and ``hiding`` lists."""
    graph = workspace.load(module, build)
    names: set[str] = set()
    for statement in graph.loaded[graph.root].names.imports:
        if statement.path.split(".", 1)[0] not in packages:
            continue
        for item in (*(statement.items or ()), *statement.hidden):
            names.add(f"{statement.path}.{item.name}")
    return names


class DerivationMigration(dx.Model):
    """The outcome of migrating a dependent across derivations.

    Attributes
    ----------
    claims : tuple[str, ...]
        The derivations, in order.
    manifest : MigratedFile
        The edited ``qvr.toml``.
    edit : ManifestEdit
        What the manifest edit does.
    migration : DependencyMigration
        The migrated modules and run records, and every unmigratable place.
    """

    claims: tuple[str, ...]
    manifest: MigratedFile
    edit: ManifestEdit
    migration: DependencyMigration

    @property
    def unmigratable(self) -> tuple[SiteReport, ...]:
        """Every place no lens reaches.

        Returns
        -------
        tuple[SiteReport, ...]
            The places, by file.
        """
        return self.migration.unmigratable

    def write(self) -> tuple[str, ...]:
        """Write the manifest and every migrated file that changed.

        Returns
        -------
        tuple[str, ...]
            The paths written.
        """
        written = list(self.migration.write())
        if self.manifest.changed:
            Path(self.manifest.path).write_bytes(self.manifest.text.encode("utf-8"))
            written.insert(0, self.manifest.path)
        return tuple(written)


class DerivationMigrator:
    """Migrate one package across established derivations of its dependencies.

    Parameters
    ----------
    workspace : Workspace
        The dependent package.
    steps : Sequence[DerivationStep]
        The established derivations, in order.
    prefer : Iterable[str]
        Target packages the dependent chooses (``--to``) when a used symbol
        has several images, each by its qualified name or its member name.

    Raises
    ------
    DerivationMigrationError
        With ``migration-source-unlocked``, ``migration-inconsistent``,
        ``migration-target-unknown``, ``migration-ambiguous``, or
        ``migration-target-version`` when the migration cannot be decided.
    DependencyMigrationError
        If the package has no lockfile.
    """

    def __init__(
        self,
        workspace: Workspace,
        steps: Sequence[DerivationStep],
        *,
        prefer: Iterable[str] = (),
    ) -> None:
        self.workspace = workspace
        locked = read_lockfile(workspace.root)
        if locked is None:
            raise DependencyMigrationError(
                f"{workspace.root} has no qvr.lock: the lockfile records the releases "
                "migrated from; lock the package before migrating"
            )
        self.composed = compose(steps)
        self.old_build = workspace.locked_build(locked)
        manifest = self.old_build.root.manifest
        targets = {release.name: release for release in self.composed.targets}
        wholes = {
            _package_of(release).render(): name for name, release in targets.items()
        }
        asked = tuple(sorted(set(prefer)))
        unknown = [name for name in asked if name not in targets and name not in wholes]
        if unknown:
            raise DerivationMigrationError(
                "migration-target-unknown",
                f"--to names {', '.join(unknown)}, which "
                + ("is" if len(unknown) == 1 else "are")
                + " not among the targets ("
                + ", ".join(sorted(wholes))
                + ")",
            )
        self.sources = locked_sources(workspace, self.composed, self.old_build, locked)
        self.old_interfaces = tuple(
            package_version_interface(Path(source.directory), workspace.cache).interface
            for source in self.sources
        )
        used = self._used()
        source_symbols: dict[str, InterfaceSymbol] = {
            symbol.path: symbol
            for interface in self.old_interfaces
            for symbol in interface.symbols
        }
        candidates = {
            pair.target.release.uri: pair.target.release
            for pair in self.composed.pairs
            if pair.source.path in used
        }
        built = {
            uri: release_interface(workspace, release)
            for uri, release in sorted(candidates.items())
        }
        target_symbols = {
            (uri, symbol.path): symbol
            for uri, interface in built.items()
            for symbol in interface.symbols
        }
        depended = {dependency.name for dependency in manifest.dependencies}
        self.restriction: Restriction = restrict(
            self.composed,
            used,
            source_symbols,
            target_symbols,
            endpoint_label,
            prefer={wholes.get(name, name) for name in asked}
            | (depended & set(targets)),
        )
        if self.restriction.ambiguous:
            raise DerivationMigrationError(
                "migration-ambiguous",
                "; ".join(
                    f"{item.source} has an image in each of " + ", ".join(item.targets)
                    for item in self.restriction.ambiguous
                )
                + "; choose the target packages with --to",
            )
        used_targets = {
            release.uri: release
            for release in self.composed.targets
            if release.name in self.restriction.packages()
        }
        self.new_interfaces = tuple(built[uri] for uri in sorted(used_targets))
        unmigratable = set(self.restriction.reasons())
        stuck = self._kept_sources(
            module for module, named in self.module_uses.items() if named & unmigratable
        )
        self.targets = tuple(used_targets.values())
        self.edit = plan_manifest_edit(
            manifest,
            (
                TargetDependency(
                    name=release.name,
                    version=release.version,
                    publisher=_publisher_of(release),
                    workspace=_package_of(release).workspace,
                    index=granting_index(manifest, release),
                )
                for release in used_targets.values()
            ),
            (
                source.release.name
                for source in self.sources
                if source.release.name not in stuck
            ),
        )
        path = workspace.root / MANIFEST_NAME
        self.manifest_path = path
        self.manifest_text = path.read_bytes().decode("utf-8")
        self.edited_text = self.edit.apply(self.manifest_text, where=str(path))
        edited = with_member_workspaces(
            parse_manifest(self.edited_text, where=str(path)), workspace.root
        )
        self.new_build = Resolver(
            PackageSources(workspace.root, workspace.cache, root_manifest=edited),
            locked=locked,
            preserve=True,
            standard_library_root=workspace.standard_library_root,
        ).resolve()
        for release in used_targets.values():
            package = self.new_build.package(release.name)
            if (
                package is None
                or package.source != "atproto"
                or (
                    _version_uri(package),
                    package.record,
                )
                != (release.uri, release.cid)
            ):
                selected = "nothing" if package is None else package.describe()
                raise DerivationMigrationError(
                    "migration-target-version",
                    f"the edited manifest's build selects {selected} for "
                    f"{release.name}, but the derivation's target is "
                    f"{release.describe()} ({release.uri}); migrate across the "
                    "derivation with a build at the target release, then upgrade "
                    "with --dependency",
                )
        self.label = (
            ", ".join(interface.package for interface in self.old_interfaces)
            + ".."
            + ", ".join(interface.package for interface in self.new_interfaces)
        )
        self.lens: DependencyLens = restricted_lens(
            self.restriction, self.old_interfaces, self.new_interfaces, self.label
        )

    def _used(self) -> set[str]:
        """Every source symbol the dependent's modules name, recording each module's."""
        packages = _source_modules(self.composed)
        known = {
            symbol.path
            for interface in self.old_interfaces
            for symbol in interface.symbols
        }
        self.module_uses: dict[str, set[str]] = {}
        self.module_files: dict[str, str] = {}
        for module in self.old_build.root.module_paths():
            graph = self.workspace.load(module, self.old_build)
            source = graph.loaded[graph.root].source
            self.module_files[str(source.file or source.label)] = module
            named: set[str] = set()
            for interface in self.old_interfaces:
                uses, _places = module_uses(graph, interface)
                named.update(use.symbol for use in uses)
            named.update(
                _imported_names(self.workspace, self.old_build, module, packages)
            )
            self.module_uses[module] = named & known
        return set().union(*self.module_uses.values())

    def _kept_sources(self, stuck_modules: Iterable[str]) -> set[str]:
        """The source packages that modules left on their sources still name."""
        return {
            path.split(".", 1)[0]
            for module in stuck_modules
            for path in self.module_uses.get(module, set())
        }

    def migrate(self, records: Iterable[Path] = ()) -> DerivationMigration:
        """Migrate the package's modules, the given run records, and its manifest.

        Parameters
        ----------
        records : Iterable[Path]
            Run records (``qvr run --json`` output) of the package's
            programs.

        Returns
        -------
        DerivationMigration
            The edited manifest, the migrated texts, and every unmigratable
            place with the derivation's reason.

        Raises
        ------
        DependencyMigrationError
            If a record is not a run record of one of the package's
            programs.
        MigrationError
            If a rewritten module does not parse.
        PackageError
            If a migrated name would be captured.
        """
        migrator = DependencyMigrator.from_sides(
            self.workspace,
            ", ".join(release.describe() for release in self.targets),
            self.old_build,
            self.new_build,
            self.old_interfaces,
            self.new_interfaces,
            self.lens,
            self.restriction.reasons(),
        )
        migration = migrator.migrate(records)
        left = self._kept_sources(
            self.module_files[report.file]
            for report in migration.unmigratable
            if report.file in self.module_files
        )
        edit, text = self.edit, self.edited_text
        if left & set(edit.removed):
            # A module an import rewrite could not reach stays on its sources.
            edit = edit.with_(
                removed=tuple(name for name in edit.removed if name not in left)
            )
            text = edit.apply(self.manifest_text, where=str(self.manifest_path))
        return DerivationMigration(
            claims=self.composed.claims,
            manifest=MigratedFile(
                path=str(self.manifest_path),
                text=text,
                changed=text != self.manifest_text,
            ),
            edit=edit,
            migration=migration,
        )


__all__ = [
    "DerivationMigration",
    "DerivationMigrator",
    "DerivationRecords",
    "LockedSource",
    "NetworkDerivations",
    "derivation_records",
    "derivation_step",
    "granting_index",
    "locked_sources",
    "release_entry",
    "migration_release_interface",
]


migration_release_interface = release_interface
"""Build the interface used by a dependency migration."""
