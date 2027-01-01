"""A derivation between packages as a lens for one dependent.

A derivation relates the exported symbols of source releases to those of
target releases (`quivers.packages.provenance`). For a dependent package
locked to some of the sources, the derivation is a lens when it is
restricted to

* the source symbols of the releases the dependent is locked to, and
* the target symbols of the target packages the dependent will depend on,

keeping only the pairs a dependent can follow without changing what it
means: pairs labeled ``same`` or ``renamed`` (equal kind, identity, and
body) and pairs labeled ``adapted`` whose change is at most ``minor`` (the
change any compatible upgrade brings). The restriction must be
*functional on the symbols the dependent uses*: each used source symbol has
exactly one image. A used symbol duplicated into several chosen targets is
ambiguous until the dependent says which target it depends on; a used
symbol that the derivation drops, leaves unaccounted, or adapts with a
major change has no image, and each such use is reported with the
derivation's reason.

Successive derivations compose as relations
([relational composition](https://en.wikipedia.org/wiki/Composition_of_relations)):
a step relates the symbols of its own sources and leaves every other
symbol where it is, and the label of each composite pair is recomputed from
its two endpoints, so only the first sources and the last targets need to
be built.

This module is pure: it computes compositions, restrictions, and manifest
edits from values. `quivers.packages.derivation_migration` reads the
records, builds the endpoints, and rewrites the dependent.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from typing import Literal

import didactic.api as dx
import tomlkit
from tomlkit.exceptions import TOMLKitError

from quivers.packages.atnames import PackageName, split_version_key
from quivers.packages.bump import symbol_change_level
from quivers.packages.interface import InterfaceSymbol, PackageInterface
from quivers.packages.lenses import DependencyLens
from quivers.packages.lineage import rkey_of
from quivers.packages.manifest import (
    IndexSource,
    Manifest,
    ManifestError,
    PackageSource,
    parse_manifest,
)
from quivers.packages.project import dependency_edit
from quivers.packages.provenance import Export, Relation, label
from quivers.packages.versions import CHANGE_LEVELS, ChangeLevel, Version

type DerivationMigrationCode = Literal[
    "migration-ambiguous",
    "migration-not-established",
    "migration-source-unlocked",
    "migration-inconsistent",
    "migration-target-unknown",
    "migration-target-version",
]
"""The codes a derivation migration refusal carries."""

FOLLOWABLE_LEVEL: ChangeLevel = "minor"

"""The largest change of an ``adapted`` pair a dependent follows."""


class DerivationMigrationError(ValueError):
    """A derivation migration that cannot start or cannot be decided.

    Parameters
    ----------
    code : DerivationMigrationCode
        The stable code.
    message : str
        What is wrong.
    """

    def __init__(self, code: DerivationMigrationCode, message: str) -> None:
        self.code: DerivationMigrationCode = code
        self.message = message
        super().__init__(f"error[{code}]: {message}")


class DerivationRelease(dx.Model):
    """A release a derivation relates, by strong reference.

    Attributes
    ----------
    uri : str
        The version record's AT-URI.
    cid : str
        The record's CID.
    name : str
        The package's name.
    version : Version
        The release's version.
    """

    uri: str
    cid: str
    name: str
    version: Version

    def describe(self) -> str:
        """The release as messages name it.

        Returns
        -------
        str
            ``name version`` with the package's qualified name.
        """
        name, _version = split_version_key(rkey_of(self.uri))
        return f"{name.render()} {self.version.render()}"


class DerivationSymbol(dx.Model):
    """An exported symbol of a related release, as the record states it.

    Attributes
    ----------
    release : DerivationRelease
        Its release.
    path : str
        Its path.
    kind : str
        Its kind.
    identity : str
        Its rename-stable identity.
    body : str
        Its content hash.
    """

    release: DerivationRelease
    path: str
    kind: str
    identity: str
    body: str

    def key(self) -> tuple[str, str, str]:
        """Where the symbol is: its release, path, and kind.

        Returns
        -------
        tuple[str, str, str]
            The release's URI, the path, and the kind.
        """
        return (self.release.uri, self.path, self.kind)


class DerivationPair(dx.Model):
    """A pair of a derivation's relation.

    Attributes
    ----------
    source : DerivationSymbol
        The source symbol.
    target : DerivationSymbol
        The target symbol.
    """

    source: DerivationSymbol
    target: DerivationSymbol


class DerivationDrop(dx.Model):
    """A source symbol a derivation drops.

    Attributes
    ----------
    symbol : DerivationSymbol
        The symbol.
    reason : str
        The derivation's reason.
    superseded_by : tuple[DerivationSymbol, ...]
        Target symbols that take over its role without being derived
        from it.
    """

    symbol: DerivationSymbol
    reason: str
    superseded_by: tuple[DerivationSymbol, ...] = ()


class DerivationStep(dx.Model):
    """One established derivation, as a relation with its drops.

    Attributes
    ----------
    claim : str
        The derivation record's AT-URI.
    sources : tuple[DerivationRelease, ...]
        Its source releases.
    targets : tuple[DerivationRelease, ...]
        Its target releases.
    pairs : tuple[DerivationPair, ...]
        Its relation.
    dropped : tuple[DerivationDrop, ...]
        Its dropped source symbols.
    """

    claim: str
    sources: tuple[DerivationRelease, ...]
    targets: tuple[DerivationRelease, ...]
    pairs: tuple[DerivationPair, ...] = ()
    dropped: tuple[DerivationDrop, ...] = ()


class LostSymbol(dx.Model):
    """A source symbol a composite relates to nothing, with the reason.

    Attributes
    ----------
    symbol : DerivationSymbol
        The first-source symbol.
    reason : str
        The reason of the step where its last image was lost.
    """

    symbol: DerivationSymbol
    reason: str


class ComposedDerivation(dx.Model):
    """Successive derivations composed into one relation.

    Attributes
    ----------
    claims : tuple[str, ...]
        The derivations, in order.
    sources : tuple[DerivationRelease, ...]
        The releases whose symbols enter the composite: every source of a
        step that no earlier step produced.
    targets : tuple[DerivationRelease, ...]
        The releases the composite's symbols land in: every target of a
        step that no later step consumes.
    pairs : tuple[DerivationPair, ...]
        The composite relation, from first-source symbols to last-target
        symbols.
    lost : tuple[LostSymbol, ...]
        The first-source symbols the composite relates to nothing, each
        with the reason of the step where it was lost.
    """

    claims: tuple[str, ...]
    sources: tuple[DerivationRelease, ...]
    targets: tuple[DerivationRelease, ...]
    pairs: tuple[DerivationPair, ...] = ()
    lost: tuple[LostSymbol, ...] = ()

    def source(self, name: str) -> DerivationRelease | None:
        """The source release of a package.

        Parameters
        ----------
        name : str
            The package's name.

        Returns
        -------
        DerivationRelease | None
            Its release, or ``None`` when no source is of that package.
        """
        for release in self.sources:
            if release.name == name:
                return release
        return None


def _drop_reason(claim: str, drop: DerivationDrop) -> str:
    reason = f"dropped in the derivation {claim}: {drop.reason}"
    if drop.superseded_by:
        reason += " (superseded by " + ", ".join(
            symbol.path for symbol in drop.superseded_by
        )
        reason += ")"
    return reason


def _check_recorded(
    found: dict[tuple[str, str, str], DerivationSymbol],
    symbol: DerivationSymbol,
    claim: str,
) -> None:
    previous = found.setdefault(symbol.key(), symbol)
    if (previous.identity, previous.body) != (symbol.identity, symbol.body):
        raise DerivationMigrationError(
            "migration-inconsistent",
            f"the derivation {claim} records {symbol.path} of "
            f"{symbol.release.describe()} with identity {symbol.identity[:12]}, "
            f"another record has {previous.identity[:12]}: the derivations do not "
            "describe one release",
        )


def compose(steps: Sequence[DerivationStep]) -> ComposedDerivation:
    """Compose successive derivations into one relation.

    The symbols are carried through the steps in order. A step maps each
    symbol of one of its source releases to its images (several for a
    duplication), loses it when the step drops it or relates it to nothing,
    and leaves every symbol of another release where it is. Symbols of a
    source release no earlier step produced enter the composite there.

    Parameters
    ----------
    steps : Sequence[DerivationStep]
        The derivations, in the order they were made.

    Returns
    -------
    ComposedDerivation
        The composite relation and the symbols it loses.

    Raises
    ------
    DerivationMigrationError
        With ``migration-inconsistent`` when no step is given, when two
        steps record one symbol with different identities, or when a step
        consumes a release that an earlier step already consumed.
    """
    if not steps:
        raise DerivationMigrationError(
            "migration-inconsistent", "a migration needs at least one derivation"
        )
    recorded: dict[tuple[str, str, str], DerivationSymbol] = {}
    entering: dict[str, DerivationRelease] = {}
    produced: dict[str, DerivationRelease] = {}
    consumed: set[str] = set()
    # Each first-source symbol, keyed by where it is, and its current images.
    current: dict[tuple[str, str, str], tuple[DerivationSymbol, ...]] = {}
    origins: dict[tuple[str, str, str], DerivationSymbol] = {}
    lost: dict[tuple[str, str, str], str] = {}
    for step in steps:
        for pair in step.pairs:
            _check_recorded(recorded, pair.source, step.claim)
            _check_recorded(recorded, pair.target, step.claim)
        for drop in step.dropped:
            _check_recorded(recorded, drop.symbol, step.claim)
        sources = {release.uri for release in step.sources}
        for release in step.sources:
            if release.uri in consumed:
                raise DerivationMigrationError(
                    "migration-inconsistent",
                    f"{release.describe()} is a source of two of the derivations; "
                    "successive derivations each take their sources from the "
                    "releases the earlier ones produced",
                )
            consumed.add(release.uri)
            if release.uri not in produced:
                entering[release.uri] = release
        # Symbols of a release entering here start as their own images.
        for symbol in (pair.source for pair in step.pairs):
            if symbol.release.uri in entering and symbol.release.uri not in produced:
                origins.setdefault(symbol.key(), symbol)
                current.setdefault(symbol.key(), (symbol,))
        for drop in step.dropped:
            symbol = drop.symbol
            if symbol.release.uri in entering and symbol.release.uri not in produced:
                origins.setdefault(symbol.key(), symbol)
                current.setdefault(symbol.key(), (symbol,))
        images: dict[tuple[str, str, str], list[DerivationSymbol]] = {}
        for pair in step.pairs:
            images.setdefault(pair.source.key(), []).append(pair.target)
        drops = {drop.symbol.key(): drop for drop in step.dropped}
        for origin, held in list(current.items()):
            moved: list[DerivationSymbol] = []
            reason = ""
            for symbol in held:
                if symbol.release.uri not in sources:
                    moved.append(symbol)
                    continue
                targets = images.get(symbol.key())
                if targets:
                    moved.extend(targets)
                    continue
                drop = drops.get(symbol.key())
                reason = (
                    _drop_reason(step.claim, drop)
                    if drop is not None
                    else f"the derivation {step.claim} does not account for "
                    f"{symbol.path} of {symbol.release.describe()}"
                )
            unique = {symbol.key(): symbol for symbol in moved}
            current[origin] = tuple(unique[key] for key in sorted(unique))
            if not unique and origin not in lost:
                lost[origin] = reason
        for release in step.targets:
            produced[release.uri] = release
    targets = {uri: release for uri, release in produced.items() if uri not in consumed}
    pairs = [
        DerivationPair(source=origins[origin], target=target)
        for origin in sorted(current)
        for target in current[origin]
        if target.release.uri in targets
    ]
    return ComposedDerivation(
        claims=tuple(step.claim for step in steps),
        sources=tuple(entering[uri] for uri in sorted(entering)),
        targets=tuple(targets[uri] for uri in sorted(targets)),
        pairs=tuple(pairs),
        lost=tuple(
            LostSymbol(symbol=origins[origin], reason=lost[origin])
            for origin in sorted(lost)
        ),
    )


type EndpointLabel = Callable[
    [InterfaceSymbol, InterfaceSymbol], tuple[Relation | None, ChangeLevel]
]
"""The label function: a pair's relation (``None`` when the kinds differ)
and, for ``adapted``, its change level, from the two built symbols."""


def endpoint_label(
    source: InterfaceSymbol, target: InterfaceSymbol
) -> tuple[Relation | None, ChangeLevel]:
    """The label of a pair, a function of its two endpoints.

    The relation is `quivers.packages.provenance.label`: ``same`` when
    kind, identity, body, and local name are equal, ``renamed`` when only
    the local name differs, ``adapted`` for any other pair of one kind, and
    none when the kinds differ. An ``adapted`` pair carries the level
    `quivers.packages.bump.symbol_change_level` assigns to the change from
    the source to the target.

    Parameters
    ----------
    source, target : InterfaceSymbol
        The built endpoints.

    Returns
    -------
    tuple[Relation | None, ChangeLevel]
        The relation (``None`` for a kind change) and, for ``adapted``, the
        change level (``none`` otherwise).
    """
    relation = label(Export.of(source), Export.of(target))
    if relation != "adapted":
        return relation, "none"
    return relation, symbol_change_level(source, target)


class ChosenImage(dx.Model):
    """A used source symbol's image, with the pair's endpoint label.

    Attributes
    ----------
    source : str
        The source symbol's path.
    target : str
        The target symbol's path.
    package : str
        The target's package.
    relation : Relation
        The pair's label, recomputed at the endpoints.
    change : ChangeLevel
        For ``adapted``, the change level; ``none`` otherwise.
    """

    source: str
    target: str
    package: str
    relation: Relation
    change: ChangeLevel = "none"


class UnmigratableSymbol(dx.Model):
    """A used source symbol no lens reaches.

    Attributes
    ----------
    source : str
        Its path.
    reason : str
        Why, from the derivation.
    """

    source: str
    reason: str


class AmbiguousSymbol(dx.Model):
    """A used source symbol with several followable images.

    Attributes
    ----------
    source : str
        Its path.
    targets : tuple[str, ...]
        Its images among the chosen targets.
    """

    source: str
    targets: tuple[str, ...]


class Restriction(dx.Model):
    """A derivation restricted to one dependent's uses and target choice.

    Attributes
    ----------
    images : tuple[ChosenImage, ...]
        Each used source symbol with exactly one followable image.
    unmigratable : tuple[UnmigratableSymbol, ...]
        Each used source symbol with no followable image, and why.
    ambiguous : tuple[AmbiguousSymbol, ...]
        Each used source symbol with several followable images among the
        chosen targets, and those images.
    """

    images: tuple[ChosenImage, ...] = ()
    unmigratable: tuple[UnmigratableSymbol, ...] = ()
    ambiguous: tuple[AmbiguousSymbol, ...] = ()

    def packages(self) -> tuple[str, ...]:
        """The target packages some used symbol maps to.

        Returns
        -------
        tuple[str, ...]
            Their names, sorted.
        """
        return tuple(sorted({image.package for image in self.images}))

    def reasons(self) -> dict[str, str]:
        """Why each unmigratable used symbol has no image.

        Returns
        -------
        dict[str, str]
            The reason, by source path.
        """
        return {item.source: item.reason for item in self.unmigratable}


def followable(relation: Relation, change: ChangeLevel) -> bool:
    """Whether a dependent can follow a pair without changing its meaning.

    Parameters
    ----------
    relation : Relation
        The pair's label.
    change : ChangeLevel
        For ``adapted``, its change level.

    Returns
    -------
    bool
        ``same`` and ``renamed`` always; ``adapted`` when its change is at
        most `FOLLOWABLE_LEVEL`.
    """
    if relation != "adapted":
        return True
    return CHANGE_LEVELS.index(change) <= CHANGE_LEVELS.index(FOLLOWABLE_LEVEL)


def _check_built(
    recorded: DerivationSymbol, built: InterfaceSymbol | None, claims: str
) -> InterfaceSymbol:
    if built is None:
        raise DerivationMigrationError(
            "migration-inconsistent",
            f"{claims} relates {recorded.path} of {recorded.release.describe()}, "
            "which the release's build does not export",
        )
    if (built.kind, built.identity, built.body) != (
        recorded.kind,
        recorded.identity,
        recorded.body,
    ):
        raise DerivationMigrationError(
            "migration-inconsistent",
            f"{claims} records {recorded.path} of {recorded.release.describe()} "
            f"as the {recorded.kind} {recorded.identity[:12]} with body "
            f"{recorded.body[:12]}, but the release builds the {built.kind} "
            f"{built.identity[:12]} with body {built.body[:12]}",
        )
    return built


def restrict(
    composed: ComposedDerivation,
    used: Iterable[str],
    sources: Mapping[str, InterfaceSymbol],
    targets: Mapping[tuple[str, str], InterfaceSymbol],
    label: EndpointLabel,
    *,
    prefer: Iterable[str] = (),
) -> Restriction:
    """Restrict a composite derivation to the symbols a dependent uses.

    Every endpoint the restriction touches is checked against its build:
    a recorded symbol whose kind, identity, or body differs from the built
    one is refused, so a migration never follows a record that does not
    describe what the dependent builds.

    Parameters
    ----------
    composed : ComposedDerivation
        The derivations, composed.
    used : Iterable[str]
        The source symbol paths the dependent uses.
    sources : Mapping[str, InterfaceSymbol]
        The built symbols of the source releases the dependent is locked
        to, by path.
    targets : Mapping[tuple[str, str], InterfaceSymbol]
        The built symbols of the target releases, by release URI and path.
    label : EndpointLabel
        The label function.
    prefer : Iterable[str]
        Target packages the dependent chooses (its ``--to`` packages and
        the targets it already depends on); a used symbol with several
        followable images takes the one in a chosen package when exactly
        one is.

    Returns
    -------
    Restriction
        Each used symbol's image, or why it has none, or its images when
        the choice is ambiguous.

    Raises
    ------
    DerivationMigrationError
        With ``migration-inconsistent`` when a recorded endpoint disagrees
        with its build.
    """
    single = len(composed.claims) == 1
    claims = (
        f"the derivation {composed.claims[0]}"
        if single
        else "the derivations " + ", ".join(composed.claims)
    )
    accounts, relates = (
        ("does not account for", "relates")
        if single
        else ("do not account for", "relate")
    )
    chosen = set(prefer)
    pairs_by: dict[str, list[DerivationPair]] = {}
    for pair in composed.pairs:
        pairs_by.setdefault(pair.source.path, []).append(pair)
    lost = {item.symbol.path: item.reason for item in composed.lost}
    images: list[ChosenImage] = []
    unmigratable: list[UnmigratableSymbol] = []
    ambiguous: list[AmbiguousSymbol] = []
    for path in sorted(set(used)):
        pairs = pairs_by.get(path, [])
        if not pairs:
            unmigratable.append(
                UnmigratableSymbol(
                    source=path,
                    reason=lost.get(path, f"{claims} {accounts} {path}"),
                )
            )
            continue
        candidates: list[ChosenImage] = []
        refused: list[str] = []
        for pair in pairs:
            source = _check_built(pair.source, sources.get(path), claims)
            target = _check_built(
                pair.target,
                targets.get((pair.target.release.uri, pair.target.path)),
                claims,
            )
            relation, change = label(source, target)
            if relation is None:
                refused.append(
                    f"{pair.target.path} (its kind changed from {source.kind} to "
                    f"{target.kind})"
                )
                continue
            if not followable(relation, change):
                refused.append(f"{pair.target.path} (adapted with a {change} change)")
                continue
            candidates.append(
                ChosenImage(
                    source=path,
                    target=pair.target.path,
                    package=pair.target.release.name,
                    relation=relation,
                    change=change if relation == "adapted" else "none",
                )
            )
        if not candidates:
            unmigratable.append(
                UnmigratableSymbol(
                    source=path,
                    reason=f"{claims} {relates} it only to "
                    + ", ".join(refused)
                    + "; a dependent follows same, renamed, and adapted pairs "
                    f"of at most a {FOLLOWABLE_LEVEL} change",
                )
            )
            continue
        if len(candidates) > 1:
            preferred = [image for image in candidates if image.package in chosen]
            if len(preferred) != 1:
                ambiguous.append(
                    AmbiguousSymbol(
                        source=path,
                        targets=tuple(
                            sorted(image.target for image in (preferred or candidates))
                        ),
                    )
                )
                continue
            candidates = preferred
        images.append(candidates[0])
    return Restriction(
        images=tuple(images),
        unmigratable=tuple(unmigratable),
        ambiguous=tuple(ambiguous),
    )


def restricted_lens(
    restriction: Restriction,
    old: Sequence[PackageInterface],
    new: Sequence[PackageInterface],
    label: str,
) -> DependencyLens:
    """The lens of a restriction, between the dependent's sources and targets.

    Parameters
    ----------
    restriction : Restriction
        The restriction.
    old : Sequence[PackageInterface]
        The interfaces of the source releases the dependent is locked to.
    new : Sequence[PackageInterface]
        The interfaces of the target releases it will depend on.
    label : str
        The lens's label.

    Returns
    -------
    DependencyLens
        The lens; every used symbol without an image is among its removed
        paths.

    Raises
    ------
    LensError
        If the interfaces or the images do not form a lens.
    """
    return DependencyLens.from_relation(
        old,
        new,
        [(image.source, image.target) for image in restriction.images],
        label,
    )


# -- manifest edits -------------------------------------------------------------


class TargetDependency(dx.Model):
    """A target package a migrated dependent must depend on.

    Attributes
    ----------
    name : str
        The package's name.
    version : Version
        The target release's version, the dependency's minimum.
    publisher : str
        The DID of the account that publishes it.
    workspace : str
        The name of the workspace it is published in; empty for none.
    index : str
        The name of an index in the dependent's ``[indexes]`` that grants
        the name to that publication; empty when none does, and the
        dependency names its publisher.
    """

    name: str
    version: Version
    publisher: str
    workspace: str = ""
    index: str = ""

    def fields(self) -> dict[str, str]:
        """The dependency's manifest entry.

        Returns
        -------
        dict[str, str]
            ``version`` with ``index``, ``package``, or, for a workspace
            member an index makes official, both.
        """
        qualified = PackageName(member=self.name, workspace=self.workspace).render()
        fields = {"version": self.version.render()}
        if not self.index:
            return fields | {"package": f"@{self.publisher}/{qualified}"}
        if self.workspace:
            fields["package"] = qualified
        return fields | {"index": self.index}

    def describe(self) -> str:
        """The dependency as the edit report names it.

        Returns
        -------
        str
            ``name version (index NAME)`` or ``name version (@did)``, with
            the package's qualified name.
        """
        qualified = PackageName(member=self.name, workspace=self.workspace).render()
        where = f"index {self.index}" if self.index else f"@{self.publisher}"
        return f"{qualified} {self.version.render()} ({where})"


class ManifestEdit(dx.Model):
    """The ``qvr.toml`` edits a derivation migration makes.

    Attributes
    ----------
    added : tuple[TargetDependency, ...]
        Target packages to add.
    raised : tuple[TargetDependency, ...]
        Target packages already depended on whose minimum rises to the
        target release.
    removed : tuple[PackageName, ...]
        Source packages no remaining use needs.
    """

    added: tuple[TargetDependency, ...] = ()
    raised: tuple[TargetDependency, ...] = ()
    removed: tuple[PackageName, ...] = ()

    def is_empty(self) -> bool:
        """Whether the edit changes nothing.

        Returns
        -------
        bool
            Whether nothing is added, raised, or removed.
        """
        return not (self.added or self.raised or self.removed)

    def render(self) -> str:
        """The edit as one line.

        Returns
        -------
        str
            E.g. ``remove lab/response_models; add timeseries/fmri 0.1.0
            (@did:plc:...)``.
        """
        parts: list[str] = []
        if self.removed:
            parts.append("remove " + ", ".join(item.render() for item in self.removed))
        if self.added:
            parts.append("add " + ", ".join(item.describe() for item in self.added))
        if self.raised:
            parts.append("raise " + ", ".join(item.describe() for item in self.raised))
        return "; ".join(parts)

    def apply(self, text: str, *, where: str) -> str:
        """Edit a manifest's text, keeping its formatting.

        Parameters
        ----------
        text : str
            The manifest.
        where : str
            Its path, for messages.

        Returns
        -------
        str
            The edited manifest.

        Raises
        ------
        ManifestError
            If the manifest is malformed, a removed package is not a
            dependency, or an added one already is.
        """
        for name in self.removed:
            text = dependency_edit(text, name.member, None, where=where)
        for item in self.added:
            text = dependency_edit(text, item.name, item.fields(), where=where)
        for item in self.raised:
            text = _minimum_edit(text, item.name, item.version, where=where)
        parse_manifest(text, where=where)
        return text


def _minimum_edit(text: str, name: str, version: Version, *, where: str) -> str:
    """Raise one versioned dependency's minimum, keeping the manifest's formatting."""
    try:
        document = tomlkit.parse(text)
        dependencies = document["dependencies"]
        assert isinstance(dependencies, MutableMapping)
        entry = dependencies[name]
        if isinstance(entry, str):
            dependencies[name] = version.render()
        else:
            assert isinstance(entry, MutableMapping)
            entry["version"] = version.render()
        return document.as_string()
    except TOMLKitError as error:
        raise ManifestError(f"{where}: {error}") from error


def plan_manifest_edit(
    manifest: Manifest,
    targets: Iterable[TargetDependency],
    removed: Iterable[str],
) -> ManifestEdit:
    """The manifest edit that moves a dependent onto its targets.

    A target the manifest does not name is added. A target named by an
    index or a publisher with a lower minimum has its minimum raised; one
    named by path or git is left to its source, and the migration checks
    that the build selects the target release.

    Parameters
    ----------
    manifest : Manifest
        The dependent's manifest.
    targets : Iterable[TargetDependency]
        The target packages some migrated use maps to.
    removed : Iterable[str]
        The source packages no remaining use needs.

    Returns
    -------
    ManifestEdit
        The edit.
    """
    added: list[TargetDependency] = []
    raised: list[TargetDependency] = []
    for target in sorted(targets, key=lambda item: item.name):
        existing = manifest.dependency(target.name)
        if existing is None:
            added.append(target)
            continue
        source = existing.source
        if isinstance(source, (IndexSource, PackageSource)) and (
            source.minimum.key() < target.version.key()
        ):
            raised.append(target)
    return ManifestEdit(
        added=tuple(added),
        raised=tuple(raised),
        removed=tuple(
            dependency.identity()
            for name in sorted(set(removed))
            if (dependency := manifest.dependency(name)) is not None
        ),
    )


__all__ = [
    "AmbiguousSymbol",
    "ChosenImage",
    "ComposedDerivation",
    "ManifestEdit",
    "TargetDependency",
    "plan_manifest_edit",
    "DerivationDrop",
    "DerivationMigrationCode",
    "DerivationMigrationError",
    "DerivationPair",
    "DerivationRelease",
    "DerivationStep",
    "DerivationSymbol",
    "EndpointLabel",
    "FOLLOWABLE_LEVEL",
    "LostSymbol",
    "Relation",
    "Restriction",
    "UnmigratableSymbol",
    "endpoint_label",
    "followable",
    "restrict",
    "restricted_lens",
    "compose_derivation_steps",
]


compose_derivation_steps = compose
"""Compose the symbol mappings of successive derivation steps."""
