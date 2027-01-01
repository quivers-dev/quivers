"""Lineages: publications joined into one package by established successions.

A *succession* says that a package record under one account and a package
record of the same name under another account are one package. Established
successions (`quivers.packages.atprovenance.successions` decides which are)
form a partial injection without cycles on publications; its chains are
*lineages* (`lineages`), whose versions are the releases each succession
carries plus every release of the head (`lineage_releases`). A predecessor
release no succession carries is an *orphan*. Two releases of one version
form a *within-version pair* only when they are content-identical
(`content_differences`): equal module pins, data pins, Quivers constraint,
and dependencies compared by lineage.

`Succession` is the one shape in which moves reach resolution, lockfiles,
displays, and the index. This module depends only on the version records
(`quivers.packages.atindex`, `quivers.packages.index`) so that resolution can
import it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Literal

import didactic.api as dx

from quivers.packages.atindex import PublishedVersion
from quivers.packages.atnames import SCHEME, package_uri
from quivers.packages.atrepo import JsonObject
from quivers.packages.index import IndexEntry
from quivers.packages.versions import Version


type EvidenceKind = Literal["endorsement", "attestation"]
"""What establishes a claim for a party."""


type LineageCode = Literal[
    "package-succession-ambiguous",
    "package-succession-cycle",
    "package-succession-collision",
    "succession-name-mismatch",
    "succession-same-publication",
    "succession-not-identical",
    "succession-gap",
    "succession-stale-ref",
]
"""The code of a refused succession or lineage."""


def did_of(uri: str) -> str:
    """The DID (or handle) an AT-URI's authority names.

    Parameters
    ----------
    uri : str
        ``at://<authority>/<collection>/<rkey>``.

    Returns
    -------
    str
        The authority.

    Raises
    ------
    ValueError
        If the URI is not an ``at://`` URI.
    """
    if not uri.startswith(SCHEME):
        raise ValueError(f"{uri} is not an AT-URI")
    return uri.removeprefix(SCHEME).partition("/")[0]


def collection_of(uri: str) -> str:
    """The collection an AT-URI names.

    Parameters
    ----------
    uri : str
        ``at://<authority>/<collection>/<rkey>``.

    Returns
    -------
    str
        The collection NSID.
    """
    return uri.removeprefix(SCHEME).split("/")[1]


def rkey_of(uri: str) -> str:
    """The record key an AT-URI names.

    Parameters
    ----------
    uri : str
        ``at://<authority>/<collection>/<rkey>``.

    Returns
    -------
    str
        The record key.
    """
    return uri.removeprefix(SCHEME).split("/", 2)[2]


class StrongRef(dx.Model):
    """A record pinned by AT-URI and CID.

    Attributes
    ----------
    uri : str
        The record's AT-URI.
    cid : str
        The CID the reference pins.
    """

    uri: str
    cid: str

    def live(self, records: Mapping[str, str]) -> bool:
        """Whether the record at the URI still has the pinned CID.

        Parameters
        ----------
        records : Mapping[str, str]
            The current CID of each record by URI; a URI absent from it has
            no record (it was deleted).

        Returns
        -------
        bool
            Whether the reference is live.
        """
        return records.get(self.uri) == self.cid

    def to_json(self) -> JsonObject:
        """The reference as a ``com.atproto.repo.strongRef`` value.

        Returns
        -------
        JsonObject
            ``{"uri": ..., "cid": ...}``.
        """
        return {"uri": self.uri, "cid": self.cid}


class ReleasePair(dx.Model):
    """A pair of releases a relation connects.

    Attributes
    ----------
    source : str
        The source release record's AT-URI.
    target : str
        The target release record's AT-URI.
    """

    source: str
    target: str


class LineageError(ValueError):
    """A succession or lineage that cannot be accepted.

    Parameters
    ----------
    code : LineageCode
        What was refused.
    message : str
        Why, naming the records.
    """

    def __init__(self, code: LineageCode, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code: LineageCode = code


class Evidence(dx.Model):
    """What establishes a claim for one party.

    Attributes
    ----------
    kind : EvidenceKind
        An endorsement by the party, or an index's attestation standing for
        it.
    uri : str
        The evidence record's AT-URI.
    cid : str
        Its CID.
    party : str
        The DID it stands for.
    """

    kind: EvidenceKind
    uri: str
    cid: str
    party: str


class WithinVersionPair(dx.Model):
    """A predecessor's release and the successor's release of the same version.

    Attributes
    ----------
    predecessor : StrongRef
        The predecessor's release.
    successor : StrongRef
        The successor's release, content-identical to it.
    """

    predecessor: StrongRef
    successor: StrongRef


class Succession(dx.Model):
    """An established succession between two publications.

    This is the only shape in which moves reach lineages, resolution,
    lockfiles, displays, and the index: how a succession is represented on
    the network and what establishes it is the business of
    `quivers.packages.atprovenance.successions` alone.

    Attributes
    ----------
    claim : StrongRef
        The record that states it.
    predecessor : str
        The predecessor publication's AT-URI.
    successor : str
        The successor publication's AT-URI.
    carried : tuple[StrongRef, ...]
        The predecessor's releases in the lineage.
    pairs : tuple[WithinVersionPair, ...]
        Within-version pairs.
    evidence : tuple[Evidence, ...]
        What established it.
    """

    claim: StrongRef
    predecessor: str
    successor: str
    carried: tuple[StrongRef, ...] = ()
    pairs: tuple[WithinVersionPair, ...] = ()
    evidence: tuple[Evidence, ...] = ()


def publication_name(uri: str) -> tuple[str, str]:
    """The collection of a publication and the name it keeps when it moves.

    A package may move to another workspace, or into or out of one, and keep the
    name its modules begin with; a workspace keeps its qualified name.

    Parameters
    ----------
    uri : str
        The publication's AT-URI.

    Returns
    -------
    tuple[str, str]
        Its collection, and the package's own name or the workspace's.
    """
    return collection_of(uri), rkey_of(uri).rpartition(".")[2]


def check_succession_ends(predecessor: str, successor: str) -> None:
    """Refuse a succession between publications that cannot be one package.

    Parameters
    ----------
    predecessor : str
        The predecessor publication's AT-URI.
    successor : str
        The successor publication's AT-URI.

    Raises
    ------
    LineageError
        ``succession-name-mismatch`` if the collections or names differ,
        ``succession-same-publication`` if both are one record.
    """
    if publication_name(predecessor) != publication_name(successor):
        raise LineageError(
            "succession-name-mismatch",
            f"{predecessor} and {successor} are not records of one collection and "
            "name; a succession joins two publications of the same name",
        )
    if predecessor == successor:
        raise LineageError(
            "succession-same-publication",
            f"{predecessor} does not succeed itself; a succession joins publications "
            "of two accounts or, for a package, of two workspaces",
        )


class Lineage(dx.Model):
    """The publications that established successions join into one package.

    Attributes
    ----------
    publications : tuple[str, ...]
        The chain ``p0 -> p1 -> ... -> pk``, oldest first.
    successions : tuple[Succession, ...]
        The successions joining consecutive publications.
    """

    publications: tuple[str, ...]
    successions: tuple[Succession, ...] = ()

    @property
    def head(self) -> str:
        """The newest publication, ``pk``.

        Returns
        -------
        str
            Its AT-URI.
        """
        return self.publications[-1]

    def holds(self, publication: str) -> bool:
        """Whether a publication belongs to the lineage.

        Parameters
        ----------
        publication : str
            The publication's AT-URI.

        Returns
        -------
        bool
            Whether it is one of `publications`.
        """
        return publication in self.publications


def lineages(successions: Iterable[Succession]) -> tuple[Lineage, ...]:
    """Join publications into lineages along established successions.

    Parameters
    ----------
    successions : Iterable[Succession]
        Established successions.

    Returns
    -------
    tuple[Lineage, ...]
        One lineage per chain of two or more publications, by head.

    Raises
    ------
    LineageError
        ``package-succession-ambiguous`` when a publication has two
        successors or two predecessors (naming both claims);
        ``package-succession-cycle`` when the successions form a cycle;
        the errors of `check_succession_ends`.
    """
    after: dict[str, Succession] = {}
    before: dict[str, Succession] = {}
    for succession in successions:
        check_succession_ends(succession.predecessor, succession.successor)
        for table, key, role in (
            (after, succession.predecessor, "successors"),
            (before, succession.successor, "predecessors"),
        ):
            seen = table.get(key)
            if seen is not None and seen.claim != succession.claim:
                raise LineageError(
                    "package-succession-ambiguous",
                    f"{key} has two established {role}: {seen.claim.uri} and "
                    f"{succession.claim.uri}",
                )
            table[key] = succession
    found: list[Lineage] = []
    visited: set[str] = set()
    for start in sorted(set(after) - set(before)):
        chain = [start]
        steps: list[Succession] = []
        while chain[-1] in after:
            step = after[chain[-1]]
            steps.append(step)
            chain.append(step.successor)
        visited.update(chain)
        found.append(Lineage(publications=tuple(chain), successions=tuple(steps)))
    cyclic = sorted(set(after) - visited)
    if cyclic:
        raise LineageError(
            "package-succession-cycle",
            "established successions form a cycle through " + ", ".join(cyclic),
        )
    return tuple(sorted(found, key=lambda lineage: lineage.head))


def lineage_of(publication: str, found: Iterable[Lineage]) -> Lineage:
    """The lineage a publication belongs to.

    Parameters
    ----------
    publication : str
        The publication's AT-URI.
    found : Iterable[Lineage]
        The lineages `lineages` computed.

    Returns
    -------
    Lineage
        The lineage holding it, or its own one-publication lineage.
    """
    for lineage in found:
        if lineage.holds(publication):
            return lineage
    return Lineage(publications=(publication,))


def content_differences(
    a: IndexEntry, b: IndexEntry, lineage_key: Callable[[str], str]
) -> tuple[str, ...]:
    """How two releases differ in content (``a ~ b`` iff there is no difference).

    Compared: module pins (path, core, interface), data pins, the Quivers
    constraint, and the dependencies by name, minimum, and lineage of the
    named package. Repository, commit, subdirectory, and documentation may
    differ.

    Parameters
    ----------
    a : IndexEntry
        One release.
    b : IndexEntry
        The other.
    lineage_key : Callable[[str], str]
        The lineage of a package URI (its head, or the URI itself when it
        is in no lineage).

    Returns
    -------
    tuple[str, ...]
        One line per differing pin; empty when content-identical.
    """
    found: list[str] = []
    modules_a = {module.path: module for module in a.modules}
    modules_b = {module.path: module for module in b.modules}
    for path in sorted(set(modules_a) | set(modules_b)):
        left, right = modules_a.get(path), modules_b.get(path)
        if left is None or right is None:
            found.append(f"module {path}: only in {'one' if left else 'the other'}")
        elif left != right:
            found.append(
                f"module {path}: core {left.core} / {right.core}, interface "
                f"{left.interface} / {right.interface}"
            )
    data_a = {datum.name: datum for datum in a.data}
    data_b = {datum.name: datum for datum in b.data}
    for name in sorted(set(data_a) | set(data_b)):
        if data_a.get(name) != data_b.get(name):
            found.append(f"data {name}: pins differ")
    if a.quivers != b.quivers:
        found.append(f"quivers: {a.quivers or '(any)'} / {b.quivers or '(any)'}")
    deps_a = {item.name: item for item in a.dependencies}
    deps_b = {item.name: item for item in b.dependencies}
    for name in sorted(set(deps_a) | set(deps_b)):
        left_dep, right_dep = deps_a.get(name), deps_b.get(name)
        if left_dep is None or right_dep is None:
            found.append(f"dependency {name}: only in one release")
            continue
        if left_dep.minimum != right_dep.minimum:
            found.append(
                f"dependency {name}: minimum {left_dep.minimum.render()} / "
                f"{right_dep.minimum.render()}"
            )
        if lineage_key(left_dep.package) != lineage_key(right_dep.package):
            found.append(
                f"dependency {name}: {left_dep.package} and {right_dep.package} are "
                "not one package"
            )
    return tuple(found)


def publication_of(release: PublishedVersion) -> str:
    """The package record a version record belongs to.

    Parameters
    ----------
    release : PublishedVersion
        The version.

    Returns
    -------
    str
        ``at://<its DID>/dev.quivers.package.package/<key>``.
    """
    return package_uri(did_of(release.uri), release.entry.identity())


class LineageVersion(dx.Model):
    """One version of a lineage.

    Attributes
    ----------
    version : Version
        The version.
    release : PublishedVersion
        The release resolution uses by default: the successor's of a
        within-version pair, else the only one.
    alternate : PublishedVersion | None
        The other release of a within-version pair.
    """

    version: Version
    release: PublishedVersion
    alternate: PublishedVersion | None = None

    @property
    def publication(self) -> str:
        """The publication of `release`.

        Returns
        -------
        str
            Its package AT-URI.
        """
        return publication_of(self.release)


class LineageReleases(dx.Model):
    """The versions of a lineage and the releases that are not versions of it.

    Attributes
    ----------
    lineage : Lineage
        The lineage.
    versions : tuple[LineageVersion, ...]
        Its versions, ascending.
    orphans : tuple[PublishedVersion, ...]
        Releases a predecessor published that no succession carries.
    """

    lineage: Lineage
    versions: tuple[LineageVersion, ...]
    orphans: tuple[PublishedVersion, ...] = ()

    def version(self, version: Version) -> LineageVersion | None:
        """The lineage version of a number.

        Parameters
        ----------
        version : Version
            The number.

        Returns
        -------
        LineageVersion | None
            It, or ``None`` when the lineage has no such version.
        """
        for item in self.versions:
            if item.version == version:
                return item
        return None

    def orphan(self, version: Version) -> PublishedVersion | None:
        """The orphan release of a number, if one exists.

        Parameters
        ----------
        version : Version
            The number.

        Returns
        -------
        PublishedVersion | None
            The orphan, or ``None``.
        """
        for item in self.orphans:
            if item.entry.version == version:
                return item
        return None


def lineage_releases(
    lineage: Lineage,
    releases: Mapping[str, tuple[PublishedVersion, ...]],
    lineage_key: Callable[[str], str],
) -> LineageReleases:
    """The versions of a lineage, checked.

    Parameters
    ----------
    lineage : Lineage
        The lineage.
    releases : Mapping[str, tuple[PublishedVersion, ...]]
        Every live release of each publication of the lineage, by
        publication URI.
    lineage_key : Callable[[str], str]
        The lineage of a package URI, for comparing dependencies.

    Returns
    -------
    LineageReleases
        Its versions, ascending, and the orphans.

    Raises
    ------
    LineageError
        ``succession-stale-ref`` when a carried or paired release is not a
        live release of its publication; ``succession-gap`` when a
        predecessor release older than a carried one is not carried;
        ``succession-not-identical`` when a within-version pair differs in
        content; ``package-succession-collision`` when two publications
        publish one version without a pair.
    """
    chosen: dict[Version, LineageVersion] = {}
    orphans: list[PublishedVersion] = []

    def add(item: LineageVersion) -> None:
        seen = chosen.get(item.version)
        if seen is not None:
            raise LineageError(
                "package-succession-collision",
                f"{seen.release.uri} and {item.release.uri} both publish "
                f"{item.version.render()} of the lineage of {lineage.head}, and no "
                "succession pairs them",
            )
        chosen[item.version] = item

    for succession in lineage.successions:
        published = {
            item.uri: item for item in releases.get(succession.predecessor, ())
        }
        successor = {item.uri: item for item in releases.get(succession.successor, ())}
        carried: dict[str, PublishedVersion] = {}
        for reference in succession.carried:
            release = published.get(reference.uri)
            if release is None or release.cid != reference.cid:
                raise LineageError(
                    "succession-stale-ref",
                    f"{succession.claim.uri} carries {reference.uri}, which is not a "
                    f"live release of {succession.predecessor}",
                )
            carried[release.uri] = release
        if carried:
            newest = max(carried.values(), key=lambda item: item.entry.version.key())
            for release in published.values():
                if release.uri in carried:
                    continue
                if release.entry.version.key() < newest.entry.version.key():
                    raise LineageError(
                        "succession-gap",
                        f"{succession.claim.uri} carries releases of "
                        f"{succession.predecessor} up to "
                        f"{newest.entry.version.render()} but not "
                        f"{release.entry.version.render()} ({release.uri})",
                    )
                orphans.append(release)
        else:
            orphans.extend(published.values())
        paired: dict[str, PublishedVersion] = {}
        for pair in succession.pairs:
            left = carried.get(pair.predecessor.uri)
            right = successor.get(pair.successor.uri)
            if left is None or right is None or right.cid != pair.successor.cid:
                raise LineageError(
                    "succession-stale-ref",
                    f"{succession.claim.uri} pairs {pair.predecessor.uri} with "
                    f"{pair.successor.uri}, which are not a carried and a live "
                    "successor release",
                )
            differences = content_differences(left.entry, right.entry, lineage_key)
            if left.entry.version != right.entry.version or differences:
                raise LineageError(
                    "succession-not-identical",
                    f"{left.uri} and {right.uri} are not one version's content: "
                    + "; ".join(
                        differences
                        or (
                            f"versions {left.entry.version.render()} / "
                            f"{right.entry.version.render()}",
                        )
                    ),
                )
            paired[left.uri] = right
        for release in carried.values():
            add(
                LineageVersion(
                    version=release.entry.version,
                    release=paired.get(release.uri, release),
                    alternate=release if release.uri in paired else None,
                )
            )
    paired_successors = {
        pair.successor.uri
        for succession in lineage.successions
        for pair in succession.pairs
    }
    for release in releases.get(lineage.head, ()):
        if release.uri in paired_successors:
            continue
        add(LineageVersion(version=release.entry.version, release=release))
    return LineageReleases(
        lineage=lineage,
        versions=tuple(sorted(chosen.values(), key=lambda item: item.version.key())),
        orphans=tuple(sorted(orphans, key=lambda item: item.entry.version.key())),
    )


def lineage_order(found: LineageReleases) -> frozenset[ReleasePair]:
    """``iota``: release pairs of one lineage in version order.

    Parameters
    ----------
    found : LineageReleases
        A lineage's versions.

    Returns
    -------
    frozenset[ReleasePair]
        ``(r, t)`` for releases ``r``, ``t`` of the lineage with
        ``v(r) <= v(t)``; both releases of a within-version pair are
        included.
    """
    members = [
        (item.version.key(), release.uri)
        for item in found.versions
        for release in (item.release, item.alternate)
        if release is not None
    ]
    return frozenset(
        ReleasePair(source=left, target=right)
        for left_key, left in members
        for right_key, right in members
        if left_key <= right_key
    )


__all__ = [
    "Evidence",
    "EvidenceKind",
    "Lineage",
    "LineageCode",
    "LineageError",
    "LineageReleases",
    "LineageVersion",
    "ReleasePair",
    "StrongRef",
    "Succession",
    "WithinVersionPair",
    "check_succession_ends",
    "collection_of",
    "content_differences",
    "did_of",
    "lineage_of",
    "lineage_order",
    "lineage_releases",
    "lineages",
    "publication_name",
    "publication_of",
    "rkey_of",
]
