"""The gate that every syntactic migration hop preserves every core hash.

A migration hop rewrites source from one grammar revision to the next. A
*syntactic* hop must not change what the source means, and the core hash of
a checked declaration ([`module_hashes`][quivers.qiec.content_hash.module_hashes])
is exactly what it means, with names, comments, and layout factored out. So a
syntactic hop must leave the multiset of core hashes of every file it rewrites
unchanged. A hop that may change meaning declares so in
[`SEMANTIC_HOPS`][quivers.cli.migrations.SEMANTIC_HOPS], and a feature of a
hop built from features in its ``semantic`` field.

Only the current grammar's compiler can check source, so the gate checks each
hop on the corpus files that are also valid source at the hop's revision: it
migrates such a file from that revision to ``HEAD`` and requires the result to
have the core hashes of the file itself. A hop that rewrites a construct it
should have left alone, renames inconsistently, or changes a constant fails,
even when every parse gate passes. Each feature of a hop built from features
is checked alone as well, so a failure names the feature responsible.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.cli.migrations import CHAIN, FEATURE_HOPS, MIGRATORS, SEMANTIC_HOPS
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Feature, migrate_with
from quivers.cli.migrations._grammar import HistoricalGrammarUnavailable
from quivers.incremental.identity import IdentityError, check_source
from quivers.qiec.content_hash import ContentHashError, module_hashes

CORPUS_ROOTS: tuple[str, ...] = (
    "docs/examples/source",
    "docs/examples/qiec",
    "docs/guides/source",
    "docs/tutorials/qvr/source",
    "tests/benchmarks/models",
    "tests/transpile/fixtures",
    "regression.qvr",
)
"""The ``.qvr`` corpus the gate runs over, relative to the repository root."""

type HopStatus = Literal["preserved", "identical", "changed", "rejected", "semantic"]
"""What the gate found for one hop and one file:

- ``preserved``: the hop rewrote the file and every core hash survived;
- ``identical``: the hop left the bytes unchanged;
- ``changed``: the hop rewrote the file and some core hash changed, which
  fails the gate;
- ``rejected``: the file is not valid source at the hop's revision, or the
  migrated text does not check at ``HEAD``, so the hop is not tested on it;
- ``semantic``: the hop declares that it may change meaning.
"""


class GateHop(ValueModel):
    """One migration step the gate checks.

    Parameters
    ----------
    source : str
        The revision the step starts at.
    target : str
        The revision the hop under test ends at.
    feature : str
        The feature of a feature-built hop applied alone, or empty for a
        whole hop.
    migrate : Callable[[bytes], bytes]
        The rewrite from the hop's source revision all the way to ``HEAD``,
        so the result can be checked.
    semantic : str
        Why the step may change meaning, or empty for a syntactic step.
    """

    source: str
    target: str
    feature: str = ""
    migrate: Callable[[bytes], bytes] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    semantic: str = ""

    @property
    def label(self) -> str:
        """The step's name in reports.

        Returns
        -------
        str
            ``source -> target``, with ``[feature]`` for a single feature.
        """
        name = f"{self.source} -> {self.target}"
        return f"{name} [{self.feature}]" if self.feature else name


class HopOutcome(dx.Model):
    """The gate's finding for one step and one file.

    Parameters
    ----------
    hop : str
        The step's label.
    file : str
        The file.
    status : HopStatus
        What was found.
    detail : str
        The reason for a rejection, the semantic declaration, or the core
        hashes that appeared and disappeared.
    """

    hop: str
    file: str
    status: HopStatus
    detail: str = ""


class InvarianceReport(dx.Model):
    """Everything the gate found.

    Parameters
    ----------
    files : tuple[str, ...]
        The corpus files that check at ``HEAD``, which the gate used.
    unchecked : tuple[str, ...]
        The corpus files that do not check at ``HEAD``, each with the reason.
    outcomes : tuple[HopOutcome, ...]
        One outcome per step and usable file.
    """

    files: tuple[str, ...] = ()
    unchecked: tuple[str, ...] = ()
    outcomes: tuple[HopOutcome, ...] = ()

    @property
    def failures(self) -> tuple[HopOutcome, ...]:
        """The outcomes that fail the gate.

        Returns
        -------
        tuple[HopOutcome, ...]
            Every ``changed`` outcome.
        """
        return tuple(item for item in self.outcomes if item.status == "changed")

    @property
    def ok(self) -> bool:
        """Whether every syntactic step preserved every core hash.

        Returns
        -------
        bool
            True when no outcome is ``changed``.
        """
        return not self.failures

    def summary_lines(self) -> tuple[str, ...]:
        """A human-readable report.

        Returns
        -------
        tuple[str, ...]
            One line per step with its counts, then one per failure.
        """
        counts: dict[str, dict[str, int]] = {}
        for outcome in self.outcomes:
            row = counts.setdefault(outcome.hop, {})
            row[outcome.status] = row.get(outcome.status, 0) + 1
        lines = [f"{len(self.files)} files check at HEAD; {len(self.unchecked)} do not"]
        for hop, row in counts.items():
            cells = ", ".join(
                f"{status} {count}" for status, count in sorted(row.items())
            )
            lines.append(f"{hop}: {cells}")
        for failure in self.failures:
            lines.append(f"FAIL {failure.hop} {failure.file}: {failure.detail}")
        lines.append("ok" if self.ok else f"{len(self.failures)} failure(s)")
        return tuple(lines)


def corpus_files(roots: Iterable[str]) -> tuple[Path, ...]:
    """Every ``.qvr`` file under some roots.

    A directory is searched recursively, passing over each project's ``.qvr``
    package cache, whose entries are fetched dependencies and not sources of
    the corpus. A root that names a file is kept as given.

    Parameters
    ----------
    roots : Iterable[str]
        Files and directories.

    Returns
    -------
    tuple[Path, ...]
        The files, each directory's sorted.
    """
    found: list[Path] = []
    for root in roots:
        path = Path(root)
        if not path.is_dir():
            found.append(path)
            continue
        files: list[Path] = []
        for directory, children, names in path.walk():
            if ".qvr" in children:
                children.remove(".qvr")
            files.extend(
                directory / name
                for name in names
                if name.endswith(".qvr") and (directory / name).is_file()
            )
        found.extend(sorted(files))
    return tuple(found)


def _compose(steps: Sequence[Callable[[bytes], bytes]]) -> Callable[[bytes], bytes]:
    """Compose rewrites, first to last.

    Parameters
    ----------
    steps : Sequence[Callable[[bytes], bytes]]
        The rewrites.

    Returns
    -------
    Callable[[bytes], bytes]
        Their composite.
    """

    def run(source: bytes) -> bytes:
        """Apply every rewrite in order.

        Parameters
        ----------
        source : bytes
            The source.

        Returns
        -------
        bytes
            The rewritten source.
        """
        for step in steps:
            source = step(source)
        return source

    return run


def _features_step(
    features: Sequence[Feature], pair: tuple[str, str]
) -> Callable[[bytes], bytes]:
    """A feature-built hop restricted to some of its features.

    Parameters
    ----------
    features : Sequence[Feature]
        The features to apply, in composition order.
    pair : tuple[str, str]
        The hop's source and target revisions.

    Returns
    -------
    Callable[[bytes], bytes]
        The rewrite of a file in the hop's source surface by those features
        alone.
    """
    selected = tuple(features)
    source_revision, target_revision = pair

    def run(source: bytes) -> bytes:
        """Migrate one file by the selected features.

        Parameters
        ----------
        source : bytes
            The file, in the hop's source surface.

        Returns
        -------
        bytes
            The file in the target surface.

        Raises
        ------
        MigrationError
            If the source is not valid at the hop's source revision, a
            feature refuses a construct, or the output does not parse.
        """
        return migrate_with(
            selected,
            source,
            source_revision=source_revision,
            target_revision=target_revision,
        )

    return run


def default_hops(
    *,
    chain: Sequence[str] = CHAIN,
    migrators: Mapping[tuple[str, str], Callable[[bytes], bytes]] = MIGRATORS,
    semantic: Mapping[tuple[str, str], str] = SEMANTIC_HOPS,
) -> tuple[GateHop, ...]:
    """The steps the gate checks for a migration chain.

    Parameters
    ----------
    chain : Sequence[str]
        The revisions, oldest first, ``HEAD`` last.
    migrators : Mapping[tuple[str, str], Callable[[bytes], bytes]]
        The hop of each adjacent pair.
    semantic : Mapping[tuple[str, str], str]
        The hops that declare they may change meaning.

    Returns
    -------
    tuple[GateHop, ...]
        One step per hop, migrating from the hop's source revision to
        ``HEAD``, and one step per feature of each feature-built hop. A
        feature-built hop on the way applies only its syntactic features, so
        a feature that may change meaning does not hide every older hop; a
        hop declared semantic that is not built from features ends the way,
        and every older step is declared semantic for its reason.
    """
    return chain_hops(
        chain=chain, migrators=migrators, semantic=semantic, features=FEATURE_HOPS
    )


def chain_hops(
    *,
    chain: Sequence[str],
    migrators: Mapping[tuple[str, str], Callable[[bytes], bytes]],
    semantic: Mapping[tuple[str, str], str],
    features: Mapping[tuple[str, str], Sequence[Feature]],
) -> tuple[GateHop, ...]:
    """The steps of a migration chain whose feature-built hops are given.

    Parameters
    ----------
    chain : Sequence[str]
        The revisions, oldest first, ``HEAD`` last.
    migrators : Mapping[tuple[str, str], Callable[[bytes], bytes]]
        The hop of each adjacent pair.
    semantic : Mapping[tuple[str, str], str]
        The hops that declare they may change meaning.
    features : Mapping[tuple[str, str], Sequence[Feature]]
        The hops built from features, with their features.

    Returns
    -------
    tuple[GateHop, ...]
        The steps `default_hops` describes.
    """
    pairs = list(zip(chain, chain[1:]))
    hops: list[GateHop] = []
    for index, (source, target) in enumerate(pairs):
        steps: list[Callable[[bytes], bytes]] = []
        reason = ""
        for pair in pairs[index:]:
            if pair in features:
                syntactic = [item for item in features[pair] if not item.semantic]
                steps.append(_features_step(syntactic, pair))
            elif pair in semantic:
                reason = reason or f"{pair[0]} -> {pair[1]}: {semantic[pair]}"
                break
            else:
                steps.append(migrators[pair])
        own = "" if (source, target) in features else semantic.get((source, target), "")
        hops.append(
            GateHop(
                source=source,
                target=target,
                migrate=_compose(steps),
                semantic=own or reason,
            )
        )
    for pair in pairs:
        for feature in features.get(pair, ()):
            hops.append(
                GateHop(
                    source=pair[0],
                    target=pair[1],
                    feature=feature.name,
                    migrate=_features_step((feature,), pair),
                    semantic=feature.semantic,
                )
            )
    return tuple(hops)


def _core(source: bytes, file: str) -> tuple[tuple[str, str], ...]:
    """The sorted core hashes of a source's checked declarations.

    Parameters
    ----------
    source : bytes
        The source.
    file : str
        The path diagnostics name.

    Returns
    -------
    tuple[tuple[str, str], ...]
        Each declaration's kind and hash, sorted: the identity a syntactic
        hop must preserve, independent of names and order.

    Raises
    ------
    IdentityError
        If the source does not parse or check.
    ContentHashError
        If the module holds a value with no core form.
    """
    module = check_source(
        source,
        module_name=Path(file).stem or "module",
        file_path=file,
        roots=(Path(file).parent,),
    )
    return tuple(
        sorted(
            (declaration.kind, declaration.hash)
            for declaration in module_hashes(module).declarations
        )
    )


def check_migration_invariance(
    files: Sequence[Path],
    *,
    hops: Sequence[GateHop] | None = None,
) -> InvarianceReport:
    """Run the gate over corpus files.

    Parameters
    ----------
    files : Sequence[Path]
        The corpus files, written in the ``HEAD`` surface.
    hops : Sequence[GateHop] or None
        The steps to check; `default_hops` when None.

    Returns
    -------
    InvarianceReport
        Every outcome; `InvarianceReport.ok` is the gate's verdict.
    """
    steps = default_hops() if hops is None else tuple(hops)
    return _prepare_corpus(files)(steps)


def _prepare_corpus(
    files: Sequence[Path],
) -> Callable[[Sequence[GateHop]], InvarianceReport]:
    """Check the original sources once for a group of independent migrations.

    Parameters
    ----------
    files : Sequence[Path]
        Files in one immutable checkout, including its import roots.

    Returns
    -------
    Callable
        A checker retaining the original bytes and hashes. Each call runs
        the requested rewrites and checks every changed source afresh.
    """
    usable: list[tuple[str, bytes, tuple[tuple[str, str], ...]]] = []
    unchecked: list[str] = []
    for path in files:
        text = path.read_bytes()
        try:
            usable.append((str(path), text, _core(text, str(path))))
        except (IdentityError, ContentHashError) as error:
            unchecked.append(f"{path}: {error}")

    def check(steps: Sequence[GateHop]) -> InvarianceReport:
        outcomes: list[HopOutcome] = []
        for hop in steps:
            for name, text, base in usable:
                outcomes.append(_check_one(hop, name, text, base))
        return InvarianceReport(
            files=tuple(name for name, _, _ in usable),
            unchecked=tuple(unchecked),
            outcomes=tuple(outcomes),
        )

    return check


def _check_one(
    hop: GateHop, name: str, text: bytes, base: tuple[tuple[str, str], ...]
) -> HopOutcome:
    """Check one step on one file.

    Parameters
    ----------
    hop : GateHop
        The step.
    name : str
        The file.
    text : bytes
        Its ``HEAD`` source.
    base : tuple[tuple[str, str], ...]
        Its core hashes.

    Returns
    -------
    HopOutcome
        The outcome.
    """
    if hop.semantic:
        return HopOutcome(
            hop=hop.label, file=name, status="semantic", detail=hop.semantic
        )
    try:
        migrated = hop.migrate(text)
    except (MigrationError, HistoricalGrammarUnavailable) as error:
        return HopOutcome(
            hop=hop.label,
            file=name,
            status="rejected",
            detail=str(error).splitlines()[0],
        )
    if migrated == text:
        return HopOutcome(hop=hop.label, file=name, status="identical")
    try:
        after = _core(migrated, name)
    except (IdentityError, ContentHashError) as error:
        return HopOutcome(
            hop=hop.label,
            file=name,
            status="rejected",
            detail=f"the migrated text does not check at HEAD: {error}",
        )
    if after == base:
        return HopOutcome(hop=hop.label, file=name, status="preserved")
    lost = sorted(set(base) - set(after))
    gained = sorted(set(after) - set(base))
    return HopOutcome(
        hop=hop.label,
        file=name,
        status="changed",
        detail=f"lost {[f'{kind} {digest[:12]}' for kind, digest in lost]}, "
        f"gained {[f'{kind} {digest[:12]}' for kind, digest in gained]}",
    )


__all__ = [
    "CORPUS_ROOTS",
    "GateHop",
    "HopOutcome",
    "HopStatus",
    "InvarianceReport",
    "check_migration_invariance",
    "corpus_files",
    "default_hops",
]
