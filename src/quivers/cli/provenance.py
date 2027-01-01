"""``qvr provenance``: claim, endorse, verify, and show the provenance of packages.

Surface::

    qvr provenance move NAME --from @PREDECESSOR [--republish VERSION]... [--note TEXT]
    qvr provenance derive --from REL... --to REL... [--draft FILE]
    qvr provenance publish FILE
    qvr provenance workspace --kind factored|gathered|merged --from REL... --to WSREL
        [--witness URI]... [--new REL]... [--note TEXT]
    qvr provenance endorse URI [--note TEXT] [--source]
    qvr provenance revoke URI --reason TEXT
    qvr provenance attest URI --verdict attests|disputes [--for DID]... [--reason R]
        [--check-content] [--index at://INDEX]
    qvr provenance verify URI|REL [--source]
    qvr provenance show REL|@PUBLISHER/NAME [--components] [--format text|json|prov-json]

Every command takes ``--json``, and ``--dry-run`` where it writes. A release
is written ``@<handle-or-did>/<name>@<version>`` or as its record's AT-URI;
a workspace release the same way with the workspace's name. Writes use the
session of ``qvr login`` or the ``QVR_ATPROTO_*`` variables and create
records under fresh TID keys; nothing is edited or deleted.

Exit status: 0 on success, 1 on a refusal or an inconsistent claim, 2 on a
malformed invocation, and, for ``verify``, 3 for a claim that is claimed,
disputed, or revoked.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version
from pathlib import Path

import didactic.api as dx

from quivers.packages import atindex
from quivers.packages.atindex import PublishedVersion, Publisher
from quivers.packages.atlineage import (
    MATCHED_PAIR,
    ProvenanceAuthoringError,
    ProvenanceView,
    SuccessionClaim,
    attest,
    claim_parties,
    claim_succession,
    endorse,
    establish_claim,
    record_uri,
    revoke,
    succession_problems,
    successions,
)
from quivers.packages.atnames import (
    COLLECTION,
    DERIVATION_COLLECTION,
    PACKAGE_COLLECTION,
    SUCCESSION_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    is_actor,
    PackageName,
    package_name_of_key,
    package_uri,
    parse_package_name,
    parse_package_reference,
    parse_workspace_reference,
    split_release_reference,
    split_version_key,
)
from quivers.packages.atprovenance import (
    read_derivation,
    derivation_establishment,
    derivation_record,
    derivation_statuses,
    parse_derivation,
    publish_derivation,
    publish_workspace_derivation,
    read_workspace_derivation,
    workspace_establishment,
)
from quivers.packages.atrepo import (
    JsonObject,
    JsonValue,
    RecordRepository,
    StoredRecord,
    actor_of,
)
from quivers.packages.atworkspace import WorkspacePublisher
from quivers.packages.claims import Establishment, Problem
from quivers.packages.continuity import Continuity
from quivers.packages.git import GitCache, GitError
from quivers.packages.index import PackageIndexError
from quivers.packages.lineage import (
    LineageError,
    LineageReleases,
    StrongRef,
    check_succession_ends,
    collection_of,
    content_differences,
    did_of,
    lineage_of,
    lineage_releases,
    lineages,
    publication_of,
    rkey_of,
)
from quivers.packages.manifest import DEFAULT_INDEX_URL, ManifestError
from quivers.packages.provenance import (
    FromFile,
    Symbol,
    ClaimRelease,
    Component,
    Derivation,
    Export,
    claim_relation,
    compose,
    coverage,
    export_digest,
    infer_pairs,
    labelled,
    prov_document,
)
from quivers.packages.provenance_sources import (
    resolve_file_source,
    unreachable_files,
    UNACCOUNTED_KEY,
    DraftError,
    complete_draft,
    draft_releases,
    release_interfaces,
    unaccounted_section,
    ProvenanceSourceError,
    edge_continuity,
    file_blobs,
    interfaces_of,
    lineage_continuity,
    published_release,
    release_interface,
    succession_content,
)
from quivers.packages.release import ReleaseError
from quivers.packages.versions import Version, VersionError

_EXIT_REFUSED = 1
_EXIT_UNESTABLISHED = 3
_DRY_RUN_CID = "(dry run)"


class CommandError(Exception):
    """A refused provenance command.

    Parameters
    ----------
    code : str
        The code it reports.
    message : str
        Why.
    problems : Sequence[Problem]
        The failed checks behind it, each printed on its own line.
    """

    def __init__(
        self, code: str, message: str, problems: Sequence[Problem] = ()
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.problems = tuple(problems)


class _DryRun:
    """A signed-in repository whose writes are collected instead of sent."""

    def __init__(self, inner: RecordRepository) -> None:
        self._inner = inner
        self.written: list[tuple[str, str, JsonObject]] = []

    @property
    def did(self) -> str:
        return self._inner.did

    @property
    def handle(self) -> str:
        return self._inner.handle

    def list_records(self, collection: str) -> Iterator[StoredRecord]:
        return self._inner.list_records(collection)

    def get_record(self, collection: str, rkey: str) -> StoredRecord | None:
        return self._inner.get_record(collection, rkey)

    def create_record(
        self, collection: str, rkey: str, value: Mapping[str, JsonValue]
    ) -> StoredRecord:
        body: JsonObject = json.loads(json.dumps(dict(value)))
        self.written.append((collection, rkey, body))
        return StoredRecord(rkey=rkey, cid=_DRY_RUN_CID, value=body)

    def put_record(
        self,
        collection: str,
        rkey: str,
        value: Mapping[str, JsonValue],
        *,
        swap_record: str | None = None,
    ) -> StoredRecord:
        raise CommandError(
            "provenance-refused",
            f"provenance commands never replace a record ({collection}/{rkey})",
        )

    def delete_record(
        self, collection: str, rkey: str, *, swap_record: str | None = None
    ) -> None:
        """Refuse a deletion, which no provenance command makes.

        Parameters
        ----------
        collection : str
            The collection NSID.
        rkey : str
            The record key.
        swap_record : str | None
            The CID the record would need.

        Raises
        ------
        CommandError
            Always.
        """
        raise CommandError(
            "provenance-refused",
            f"provenance commands never delete a record ({collection}/{rkey})",
        )

    def collections(self) -> tuple[str, ...]:
        """The collections of the repository read through.

        Returns
        -------
        tuple[str, ...]
            The collection NSIDs.
        """
        return self._inner.collections()


class _Context:
    """What every command reads through: the view, the trust set, and the cache."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.view = ProvenanceView()
        cache = getattr(args, "cache", None)
        self.cache = GitCache(
            Path(cache) if cache else Path.home() / ".cache" / "quivers" / "packages"
        )
        self._trust: tuple[str, ...] | None = None
        self._heads: dict[str, str] = {}

    @property
    def trust(self) -> tuple[str, ...]:
        if self._trust is None:
            urls = list(getattr(self.args, "trust", None) or []) or [DEFAULT_INDEX_URL]
            self._trust = tuple(sorted({self.did(actor_of(url)) for url in urls}))
        return self._trust

    def did(self, actor: str) -> str:
        actor = actor.removeprefix("@")
        if actor.startswith("did:"):
            return actor
        if not is_actor(actor):
            raise CommandError(
                "provenance-reference", f"{actor!r} is not a handle or a DID"
            )
        return self.view.repository(actor).did

    def name(self, did: str) -> str:
        handle = self.view.repository(did).handle
        return handle or did

    def lineage_key(self, uri: str) -> str:
        head = self._heads.get(uri)
        if head is None:
            found = lineages(successions(uri, self.view, self.trust))
            head = lineage_of(uri, found).head
            self._heads[uri] = head
        return head

    def owned(self, url: str | None = None) -> RecordRepository:
        repository = atindex.connect_owned_repository(url)
        if getattr(self.args, "dry_run", False):
            return _DryRun(repository)
        return repository

    def release(self, text: str) -> PublishedVersion:
        if text.startswith("at://"):
            try:
                return published_release(self.view, text)
            except ProvenanceSourceError as error:
                raise CommandError("provenance-reference", str(error)) from error
        reference, version = _split_release(text)
        actor, name = _named_package(reference)
        return Publisher(self.view.repository(self.did(actor))).version(name, version)

    def workspace_release(self, text: str) -> StrongRef:
        if text.startswith("at://"):
            if collection_of(text) != WORKSPACE_RELEASE_COLLECTION:
                raise CommandError(
                    "provenance-reference",
                    f"{text} is not a {WORKSPACE_RELEASE_COLLECTION} record",
                )
            cid = self.view.cid(text)
            if cid is None:
                raise CommandError("provenance-reference", f"{text} does not exist")
            return StrongRef(uri=text, cid=cid)
        reference, version = _split_release(text)
        try:
            actor, name = parse_workspace_reference(reference)
        except ValueError as error:
            raise CommandError("provenance-reference", str(error)) from error
        if not actor:
            raise CommandError(
                "provenance-reference",
                f"{text!r} names no publisher: write "
                "@<handle-or-did>/<workspace>@<version>",
            )
        try:
            found = WorkspacePublisher(self.view.repository(self.did(actor))).release(
                name, version
            )
        except PackageIndexError as error:
            raise CommandError("provenance-reference", str(error)) from error
        return StrongRef(uri=found.uri, cid=found.cid)

    def record(self, uri: str) -> StoredRecord:
        if not uri.startswith("at://") or uri.count("/") != 4:
            raise CommandError(
                "provenance-reference", f"{uri!r} is not a record AT-URI"
            )
        found = self.view.record(uri)
        if found is None:
            raise CommandError("provenance-reference", f"{uri} does not exist")
        return found


def _split_release(text: str) -> tuple[str, Version]:
    """The reference and the version of a release named in an argument.

    Parameters
    ----------
    text : str
        ``<reference>@<version>``.

    Returns
    -------
    tuple[str, Version]
        The package or workspace reference, and the version.

    Raises
    ------
    CommandError
        If the text has no such form or names no version.
    """
    try:
        reference, version = split_release_reference(text)
        return reference, Version.parse(version)
    except (ValueError, VersionError) as error:
        raise CommandError(
            "provenance-reference",
            f"{text!r} is not a release: write "
            "@<handle-or-did>/[<workspace>/]<name>@<version> or the record's AT-URI",
        ) from error


def _named_package(reference: str) -> tuple[str, PackageName]:
    """The publisher and the package of a reference that must name both.

    Parameters
    ----------
    reference : str
        ``@<handle-or-did>/[<workspace>/]<name>``.

    Returns
    -------
    tuple[str, PackageName]
        The publisher's handle or DID, and the package.

    Raises
    ------
    CommandError
        If the text has no such form.
    """
    try:
        actor, name = parse_package_reference(reference)
    except ValueError as error:
        raise CommandError("provenance-reference", str(error)) from error
    if not actor:
        raise CommandError(
            "provenance-reference",
            f"{reference!r} names no publisher: write "
            "@<handle-or-did>/[<workspace>/]<name>",
        )
    return actor, name


def _ref(release: PublishedVersion) -> StrongRef:
    return StrongRef(uri=release.uri, cid=release.cid)


def _describe(release: PublishedVersion) -> str:
    return f"{release.entry.identity().render()} {release.entry.version.render()}"


def _dump(model: dx.Model) -> JsonValue:
    return json.loads(model.model_dump_json())


# -- establishment, at record or source level ---------------------------------------


class Verdict(dx.Model):
    """One claim's state, as `verify`, `endorse`, and `attest` report it.

    Attributes
    ----------
    claim : str
        The claim's AT-URI.
    kind : str
        ``succession``, ``derivation``, or ``workspace``.
    establishment : Establishment
        Its state and evidence.
    continuity : tuple[Continuity, ...]
        History evidence across repositories, at source level.
    notes : tuple[str, ...]
        What the check left unchecked, printed as warnings.
    """

    claim: str
    kind: str
    establishment: Establishment
    continuity: tuple[Continuity, ...] = ()
    notes: tuple[str, ...] = ()


def _with_problems(
    context: _Context,
    claim: StrongRef,
    parties: Iterable[str],
    problems: Sequence[Problem],
) -> Establishment:
    return establish_claim(
        claim,
        parties=parties,
        problems=problems,
        view=context.view,
        trust=context.trust,
    )


def _succession_verdict(context: _Context, uri: str, source: bool) -> Verdict:
    claim = context.view.succession_claim(uri)
    problems = list(succession_problems(claim, context.view))
    continuity: list[Continuity] = []
    if source:
        problems += succession_content(context.view, claim, context.lineage_key)
        continuity += _succession_continuity(context, claim)
    return Verdict(
        claim=uri,
        kind="succession",
        establishment=_with_problems(context, claim.claim, claim.parties(), problems),
        continuity=tuple(continuity),
    )


def _succession_continuity(
    context: _Context, claim: SuccessionClaim
) -> list[Continuity]:
    publications = (claim.predecessor.uri, claim.successor.uri)
    releases = {uri: context.view.releases(uri) for uri in publications}
    lineage = lineage_of(
        claim.successor.uri,
        lineages([claim.succession()]),
    )
    try:
        joined = lineage_releases(lineage, releases, context.lineage_key)
    except LineageError:
        return []
    found: list[Continuity] = []
    for _, _, evidence in lineage_continuity(joined, context.cache):
        found.append(evidence)
    for publication in publications:
        ordered = sorted(
            releases[publication], key=lambda item: item.entry.version.key()
        )
        pairs = [
            (before.uri, after.uri)
            for before, after in zip(ordered, ordered[1:], strict=False)
        ]
        found += [
            item for _, _, item in edge_continuity(context.view, pairs, context.cache)
        ]
    return list({item.model_dump_json(): item for item in found}.values())


def _require_files(claim: Derivation, cache: GitCache) -> None:
    unreachable = unreachable_files(claim, cache)
    if unreachable:
        raise CommandError(
            "provenance-file-unreachable",
            "a file source cannot be read, so its blob cannot be checked: "
            + "; ".join(unreachable),
        )


def _derivation_verdict(context: _Context, uri: str, source: bool) -> Verdict:
    interfaces = None
    blobs = None
    if source:
        claim = context.view.record(uri)
        if claim is None:
            raise CommandError("provenance-reference", f"{uri} does not exist")
        parsed = parse_derivation(StrongRef(uri=uri, cid=claim.cid), claim.value)
        interfaces = interfaces_of(context.view, parsed, context.cache)
        _require_files(parsed, context.cache)
        blobs = file_blobs(parsed, context.cache)
    notes: tuple[str, ...] = ()
    if not source:
        claim = read_derivation(context.view, uri)
        if claim.file_sources:
            notes = (
                f"{len(claim.file_sources)} file sources not checked at record "
                "level; verify --source reads their blobs",
            )
    return Verdict(
        claim=uri,
        kind="derivation",
        notes=notes,
        establishment=derivation_establishment(
            context.view, uri, context.trust, interfaces=interfaces, blobs=blobs
        ),
    )


def _workspace_verdict(context: _Context, uri: str, source: bool) -> Verdict:
    continuity: tuple[Continuity, ...] = ()
    if source:
        claim = read_workspace_derivation(context.view, uri)
        edges = [
            (edge.source.uri, edge.target.uri)
            for edge in claim.members or ()
            if edge.via == "lineage"
        ]
        continuity = tuple(
            item for _, _, item in edge_continuity(context.view, edges, context.cache)
        )
    return Verdict(
        claim=uri,
        kind="workspace",
        establishment=workspace_establishment(context.view, uri, context.trust),
        continuity=continuity,
    )


_VERDICTS: dict[str, Callable[[_Context, str, bool], Verdict]] = {
    SUCCESSION_COLLECTION: _succession_verdict,
    DERIVATION_COLLECTION: _derivation_verdict,
    WORKSPACE_DERIVATION_COLLECTION: _workspace_verdict,
}


def _verdict(context: _Context, uri: str, source: bool) -> Verdict:
    reader = _VERDICTS.get(collection_of(uri)) if uri.startswith("at://") else None
    if reader is None:
        raise CommandError(
            "provenance-reference",
            f"{uri} is not a claim ({', '.join(_VERDICTS)})",
        )
    context.record(uri)
    return reader(context, uri, source)


def _verdict_lines(context: _Context, verdict: Verdict) -> list[str]:
    found = verdict.establishment
    lines = [f"{verdict.claim}: {found.state}"]
    for item in found.evidence:
        if item.kind == "endorsement":
            lines.append(f"  endorsed by {context.name(item.party)}: {item.uri}")
        else:
            lines.append(
                f"  attested by {context.name(did_of(item.uri))} for "
                f"{context.name(item.party)}: {item.uri}"
            )
    if found.missing and found.state != "inconsistent":
        lines.append(
            "  awaiting: " + ", ".join(context.name(party) for party in found.missing)
        )
    lines += [f"  disputed: {item.uri}" for item in found.disputes]
    lines += [f"  revoked: {item.uri}" for item in found.revoked]
    lines += [f"  {problem.render()}" for problem in found.problems]
    lines += [f"  {item.render()}" for item in verdict.continuity]
    lines += [f"  warning: {note}" for note in verdict.notes]
    return lines


# -- commands -----------------------------------------------------------------------


class Outcome(dx.Model):
    """What a command prints and returns.

    Attributes
    ----------
    lines : tuple[str, ...]
        The text output.
    payload : str
        The JSON output, serialized.
    status : int
        The exit status.
    """

    lines: tuple[str, ...]
    payload: str
    status: int = 0


def _outcome(lines: Iterable[str], payload: JsonValue, status: int = 0) -> Outcome:
    return Outcome(
        lines=tuple(lines),
        payload=json.dumps(payload, indent=2, sort_keys=True),
        status=status,
    )


def _written(dry_run: bool, uri: str) -> str:
    return "would claim" if dry_run else f"claimed {uri}"


def _refused(error: ProvenanceAuthoringError) -> CommandError:
    problems = error.problems
    if problems:
        return CommandError(
            problems[0].code, "the claim would not hold", problems=problems
        )
    return CommandError("provenance-refused", str(error))


def _move(context: _Context) -> Outcome:
    args = context.args
    repository = atindex.connect_owned_repository(None)
    try:
        name = parse_package_name(args.name)
    except ValueError as error:
        raise CommandError("provenance-reference", str(error)) from error
    source = str(args.source)
    actor, named = (
        _named_package(source) if "/" in source else (source.removeprefix("@"), name)
    )
    predecessor = package_uri(context.did(actor), named)
    successor = package_uri(repository.did, name)
    try:
        check_succession_ends(predecessor, successor)
    except LineageError as error:
        raise CommandError(error.code, str(error).partition(": ")[2]) from error
    context.record(predecessor)
    context.record(successor)
    view = context.view
    for publication in (predecessor, successor):
        for status in MATCHED_PAIR.statuses(publication, view, context.trust):
            claim = status.claim
            if status.establishment.established and (
                claim.predecessor.uri == predecessor or claim.successor.uri == successor
            ):
                raise CommandError(
                    "succession-exists",
                    f"the established succession {claim.claim.uri} already moves "
                    f"{claim.predecessor.uri} to {claim.successor.uri}; revoke it "
                    "before claiming another",
                )
    before = {item.entry.version: item for item in view.releases(predecessor)}
    after = {item.entry.version: item for item in view.releases(successor)}
    republished: dict[str, StrongRef] = {}
    lines: list[str] = []
    for text in args.republish:
        version = Version.parse(text)
        old, new = before.get(version), after.get(version)
        if old is None or new is None:
            missing = predecessor if old is None else successor
            raise CommandError(
                "provenance-reference", f"{missing} has no release {version.render()}"
            )
        differences = content_differences(old.entry, new.entry, context.lineage_key)
        if differences:
            raise CommandError(
                "succession-not-identical",
                f"{new.uri} is not content-identical to {old.uri}: "
                + "; ".join(differences),
            )
        entry = old.entry
        lines.append(
            f"checked {_describe(old)}: {len(entry.modules)} module pins, "
            f"{len(entry.data)} data pins, dependencies, Quivers "
            f"{entry.quivers or '(any)'} equal"
        )
        republished[old.uri] = _ref(new)
    collisions = sorted(
        set(before) & set(after) - {Version.parse(v) for v in args.republish},
        key=Version.key,
    )
    if collisions:
        raise CommandError(
            "succession-collision",
            f"{successor} publishes "
            + ", ".join(version.render() for version in collisions)
            + f", which {predecessor} published as well; pass --republish for each "
            "version the successor republished unchanged",
        )
    try:
        claim = claim_succession(
            repository,
            view,
            predecessor,
            successor,
            republished=republished,
            note=args.note,
            dry_run=bool(args.dry_run),
        )
    except ProvenanceAuthoringError as error:
        raise _refused(error) from error
    carried = []
    for item in claim.carried:
        release = _release_by_uri(before, item.release.uri)
        text = _describe(release)
        if item.republished is not None:
            text += f" (republished by {context.name(repository.did)})"
        carried.append(text)
    lines.append(_written(bool(args.dry_run), claim.claim.uri))
    lines.append("  carried: " + ", ".join(carried))
    lines.append("the predecessor endorses it with:")
    lines.append(f"  qvr provenance endorse {claim.claim.uri}")
    return _outcome(lines, {"claim": _dump(claim), "dry_run": bool(args.dry_run)})


def _release_by_uri(
    releases: Mapping[Version, PublishedVersion], uri: str
) -> PublishedVersion:
    for release in releases.values():
        if release.uri == uri:
            return release
    raise CommandError("provenance-reference", f"{uri} is not a live release")


def _claim_release(
    release: PublishedVersion, cache: GitCache
) -> tuple[ClaimRelease, tuple[Export, ...]]:
    exports = tuple(Export.of(symbol) for symbol in release_interface(release, cache))
    return (
        ClaimRelease(
            ref=_ref(release),
            name=release.entry.name,
            version=release.entry.version.render(),
            exports=export_digest(exports),
        ),
        exports,
    )


def _derive(context: _Context) -> Outcome:
    args = context.args
    if not args.sources and not args.files:
        raise CommandError(
            "provenance-no-sources",
            "a derivation needs a source: name releases with --from, files with "
            "--from-file, or both",
        )
    sources = [context.release(text) for text in args.sources]
    targets = [context.release(text) for text in args.targets]
    try:
        files = [resolve_file_source(text, context.cache) for text in args.files]
    except DraftError as error:
        raise CommandError(error.code, error.message) from error
    built_sources = [_claim_release(item, context.cache) for item in sources]
    built_targets = [_claim_release(item, context.cache) for item in targets]
    interfaces = {
        release.uri: release_interface(release, context.cache)
        for release in (*sources, *targets)
    }
    pairs = infer_pairs(
        tuple(interfaces[item.uri] for item in sources),
        tuple(interfaces[item.uri] for item in targets),
    )
    paired = {(pair.target.release, pair.target.path) for pair in pairs}
    from_files = (
        [
            FromFile(file=0, target=Symbol.of(index, Export.of(symbol)))
            for index, item in enumerate(targets)
            for symbol in interfaces[item.uri]
            if (index, symbol.path) not in paired
        ]
        if len(files) == 1
        else []
    )
    value = derivation_record(
        sources=[item for item, _ in built_sources],
        targets=[item for item, _ in built_targets],
        pairs=pairs,
        file_sources=files,
        from_files=from_files,
    )
    draft = parse_derivation(
        StrongRef(
            uri=record_uri(did_of(targets[0].uri), DERIVATION_COLLECTION, "draft"),
            cid="",
        ),
        value,
    )
    lines: list[str] = []
    summary: list[JsonValue] = []
    for index, (release, exports) in enumerate(built_sources):
        found = coverage(release.ref, [draft], exports=exports)
        related = {pair.source.path for pair in pairs if pair.source.release == index}
        lines.append(
            f"{_release_name(release)}: {found.total} exports, "
            f"{len(found.covered)} related ({len(related)} same or renamed), "
            f"{len(found.unaccounted)} unaccounted"
        )
        if found.unaccounted:
            shown = list(found.unaccounted[:5])
            if len(found.unaccounted) > 5:
                shown.append("...")
            lines.append("  unaccounted: " + ", ".join(shown))
        summary.append(_dump(found))
    for source in files:
        drafted = len(from_files)
        lines.append(
            f"{source.key}: blob {source.blob[:12]}, "
            + (
                f"{drafted} target symbols drafted as derived from it"
                if drafted
                else "add a fromFiles entry for each target symbol derived from it"
            )
        )
    written: JsonObject = {
        **value,
        UNACCOUNTED_KEY: unaccounted_section(
            [(_describe(item), interfaces[item.uri]) for item in sources],
            [(_describe(item), interfaces[item.uri]) for item in targets],
            [
                (
                    pair.source.release,
                    pair.source.path,
                    pair.target.release,
                    pair.target.path,
                )
                for pair in pairs
            ],
            [(item.target.release, item.target.path) for item in from_files],
        ),
    }
    if args.draft:
        Path(args.draft).write_text(
            json.dumps(written, indent=2, sort_keys=True) + "\n"
        )
        lines.append(
            f"wrote {args.draft}; pair or drop each symbol it lists under "
            f"{UNACCOUNTED_KEY} (by release and path), then run qvr provenance "
            f"publish {args.draft}"
        )
    return _outcome(lines, {"coverage": summary, "draft": written})


def _publish(context: _Context) -> Outcome:
    args = context.args
    try:
        value = json.loads(Path(args.draft).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise CommandError("provenance-malformed", f"{args.draft}: {error}") from error
    repository = atindex.connect_owned_repository(None)
    try:
        interfaces = release_interfaces(
            context.view, draft_releases(value), context.cache
        )
        record = complete_draft(value, interfaces)
    except DraftError as error:
        raise CommandError(error.code, error.message) from error
    try:
        draft = parse_derivation(
            StrongRef(
                uri=record_uri(repository.did, DERIVATION_COLLECTION, "draft"), cid=""
            ),
            record,
        )
    except PackageIndexError as error:
        raise CommandError("provenance-malformed", str(error)) from error
    _require_files(draft, context.cache)
    blobs = file_blobs(draft, context.cache)
    try:
        claim = publish_derivation(
            repository,
            context.view,
            sources=draft.sources,
            targets=draft.targets,
            pairs=draft.pairs,
            dropped=draft.dropped,
            complete=draft.complete,
            file_sources=draft.file_sources,
            from_files=draft.from_files,
            note=draft.note,
            interfaces=interfaces,
            blobs=blobs,
            trust=context.trust,
            dry_run=bool(args.dry_run),
        )
    except ProvenanceAuthoringError as error:
        raise _refused(error) from error
    lines = [_written(bool(args.dry_run), claim.claim.uri)]
    for party in claim.parties():
        lines.append(f"{context.name(party)} endorses it with:")
        lines.append(f"  qvr provenance endorse {claim.claim.uri}")
    return _outcome(lines, {"claim": _dump(claim), "dry_run": bool(args.dry_run)})


def _workspace(context: _Context) -> Outcome:
    args = context.args
    repository = atindex.connect_owned_repository(None)
    if args.kind == "gathered":
        sources = [_ref(context.release(text)) for text in args.sources]
    else:
        sources = [context.workspace_release(text) for text in args.sources]
    target = context.workspace_release(args.target)
    witnesses: list[StrongRef] = []
    for uri in args.witness:
        record = context.record(uri)
        witnesses.append(StrongRef(uri=uri, cid=record.cid))
    new = [_ref(context.release(text)) for text in args.new]
    try:
        claim = publish_workspace_derivation(
            repository,
            context.view,
            args.kind,
            sources,
            target,
            witnesses=witnesses,
            new=new,
            note=args.note,
            trust=context.trust,
            dry_run=bool(args.dry_run),
        )
    except ProvenanceAuthoringError as error:
        raise _refused(error) from error
    lines = [f"{_written(bool(args.dry_run), claim.claim.uri)} ({claim.kind})"]
    for edge in claim.members or ():
        lines.append(f"  {edge.source.uri} -> {edge.target.uri} ({edge.via})")
    for item in claim.new:
        lines.append(f"  new: {item.uri}")
    for party in claim.parties():
        lines.append(f"{context.name(party)} endorses it with:")
        lines.append(f"  qvr provenance endorse {claim.claim.uri}")
    return _outcome(lines, {"claim": _dump(claim), "dry_run": bool(args.dry_run)})


def _endorse(context: _Context) -> Outcome:
    args = context.args
    record = context.record(args.uri)
    repository = context.owned()
    try:
        parties = claim_parties(args.uri, record.value)
    except PackageIndexError as error:
        raise CommandError("provenance-malformed", str(error)) from error
    if repository.did not in parties:
        raise CommandError(
            "provenance-not-a-party",
            f"{context.name(repository.did)} is not a party to {args.uri}: its "
            "parties are "
            + (", ".join(context.name(party) for party in parties) or "none"),
        )
    verdict = _verdict(context, args.uri, args.source)
    lines = _verdict_lines(context, verdict)
    if verdict.establishment.problems:
        raise CommandError(
            "provenance-endorse-inconsistent",
            f"{args.uri} fails its checks; endorse a consistent claim",
            problems=verdict.establishment.problems,
        )
    try:
        written = endorse(repository, context.view, args.uri, note=args.note)
    except ProvenanceAuthoringError as error:
        raise CommandError("provenance-refused", str(error)) from error
    lines.append(
        "would endorse it"
        if isinstance(repository, _DryRun)
        else f"endorsed it with {written.ref.uri}"
    )
    return _outcome(
        lines,
        {
            "verdict": _dump(verdict),
            "endorsement": _dump(written),
            "dry_run": bool(args.dry_run),
        },
    )


def _revoke(context: _Context) -> Outcome:
    args = context.args
    repository = context.owned()
    if not str(args.uri).startswith("at://"):
        raise CommandError("provenance-reference", f"{args.uri!r} is not an AT-URI")
    if did_of(args.uri) != repository.did:
        raise CommandError(
            "provenance-not-author",
            f"{args.uri} is a record of {context.name(did_of(args.uri))}, not of the "
            f"signed-in {context.name(repository.did)}; only its author revokes it",
        )
    try:
        written = revoke(repository, context.view, args.uri, args.reason)
    except ProvenanceAuthoringError as error:
        raise CommandError("provenance-refused", str(error)) from error
    lines = [
        f"would revoke {args.uri}"
        if isinstance(repository, _DryRun)
        else f"revoked {args.uri} with {written.ref.uri}"
    ]
    return _outcome(
        lines, {"revocation": _dump(written), "dry_run": bool(args.dry_run)}
    )


def _checker() -> str:
    try:
        return f"quivers {installed_version('quivers')}"
    except PackageNotFoundError:
        return "quivers"


def _attest(context: _Context) -> Outcome:
    args = context.args
    repository = context.owned(args.index or DEFAULT_INDEX_URL)
    verdict = _verdict(context, args.uri, args.check_content)
    lines = _verdict_lines(context, verdict)
    problems = verdict.establishment.problems
    if args.verdict == "attests" and problems:
        raise CommandError(
            problems[0].code,
            f"{args.uri} fails its checks; an index attests a consistent claim",
            problems=problems,
        )
    checks = ("records", "content") if args.check_content else ("records",)
    if verdict.continuity and all(
        item.status == "continues" for item in verdict.continuity
    ):
        checks += ("continuity",)
    try:
        written = attest(
            repository,
            context.view,
            args.uri,
            args.verdict,
            stands_for=[context.did(party) for party in args.stands_for],
            checks=checks,
            checker=_checker(),
            reason=args.reason,
        )
    except ProvenanceAuthoringError as error:
        raise CommandError("provenance-refused", str(error)) from error
    lines.append(
        f"would record {args.verdict}"
        if isinstance(repository, _DryRun)
        else f"recorded {args.verdict} with {written.ref.uri}"
    )
    return _outcome(
        lines,
        {
            "verdict": _dump(verdict),
            "attestation": _dump(written),
            "dry_run": bool(args.dry_run),
        },
    )


def _claims_naming(context: _Context, release: PublishedVersion) -> list[str]:
    publication = publication_of(release)
    found: set[str] = set()
    for status in MATCHED_PAIR.statuses(publication, context.view, context.trust):
        claim = status.claim
        pinned = {item.release.uri for item in claim.carried} | {
            item.republished.uri for item in claim.carried if item.republished
        }
        if release.uri in pinned or claim.successor.uri == publication:
            found.add(claim.claim.uri)
    for status in derivation_statuses(context.view, [release.uri], context.trust):
        found.add(status.claim.claim.uri)
    return sorted(found)


def _verify(context: _Context) -> Outcome:
    args = context.args
    subject = str(args.subject)
    if subject.startswith("at://") and collection_of(subject) != COLLECTION:
        claims = [subject]
    else:
        claims = _claims_naming(context, context.release(subject))
        if not claims:
            return _outcome([f"no claim names {subject}"], {"claims": []})
    verdicts = [_verdict(context, uri, args.source) for uri in claims]
    lines = [line for verdict in verdicts for line in _verdict_lines(context, verdict)]
    states = {verdict.establishment.state for verdict in verdicts}
    status = (
        _EXIT_REFUSED
        if "inconsistent" in states
        else _EXIT_UNESTABLISHED
        if states - {"established"}
        else 0
    )
    return _outcome(lines, {"claims": [_dump(item) for item in verdicts]}, status)


def _publication(context: _Context, subject: str) -> str:
    if subject.startswith("at://"):
        if collection_of(subject) == PACKAGE_COLLECTION:
            context.record(subject)
            return subject
        return publication_of(context.release(subject))
    if "@" in subject[1:]:
        return publication_of(context.release(subject))
    actor, name = _named_package(subject)
    publication = package_uri(context.did(actor), name)
    context.record(publication)
    return publication


def _show(context: _Context) -> Outcome:
    args = context.args
    publication = _publication(context, str(args.subject))
    found = successions(publication, context.view, context.trust)
    lineage = lineage_of(publication, lineages(found))
    releases = {uri: context.view.releases(uri) for uri in lineage.publications}
    try:
        joined = lineage_releases(lineage, releases, context.lineage_key)
    except LineageError as error:
        raise CommandError(error.code, str(error).partition(": ")[2]) from error
    uris = sorted({item.uri for items in releases.values() for item in items})
    statuses = derivation_statuses(context.view, uris, context.trust)
    held = set(uris)
    into = [s for s in statuses if held & {item.ref.uri for item in s.claim.sources}]
    out_of = [s for s in statuses if held & {item.ref.uri for item in s.claim.targets}]
    established = [s.claim for s in statuses if s.establishment.established]
    if args.format == "prov-json":
        document = prov_document(established, lineage.successions)
        return Outcome(
            lines=(json.dumps(document, indent=2, sort_keys=True),),
            payload=json.dumps(document, indent=2, sort_keys=True),
        )
    name = package_name_of_key(rkey_of(publication)).render()
    count = len(lineage.publications)
    lines = [
        f"{name} (lineage of {count} publications)"
        if count > 1
        else f"{name} (one publication)"
    ]
    for uri in lineage.publications:
        lines.append(f"  {uri}" + ("  (head)" if uri == lineage.head else ""))
        lines += _version_lines(context, joined, uri)
    for succession in lineage.successions:
        evidence = ", ".join(
            f"endorsed by {context.name(item.party)}"
            if item.kind == "endorsement"
            else f"attested by {context.name(did_of(item.uri))} for "
            f"{context.name(item.party)}"
            for item in succession.evidence
        )
        lines.append(
            f"  succession established: claim {rkey_of(succession.claim.uri)}"
            + (f", {evidence}" if evidence else "")
        )
    for label, chosen in (("derived into", into), ("derived from", out_of)):
        if not chosen:
            lines.append(f"{label}: (none)")
            continue
        lines.append(f"{label}:")
        for status in chosen:
            claim = status.claim
            lines.append(
                f"  {claim.claim.uri} ({status.establishment.state}): "
                + ", ".join(_release_name(item) for item in claim.sources)
                + " -> "
                + ", ".join(_release_name(item) for item in claim.targets)
            )
            for source in claim.sources:
                if source.ref.uri in held and source.exports is not None:
                    covered = coverage(
                        source.ref,
                        [c for c in established if c.claim != claim.claim] + [claim],
                        count=source.exports.count,
                    )
                    lines.append(
                        f"    coverage of {_release_name(source)}: "
                        f"{len(covered.covered)} of {covered.total} exports"
                    )
    components: list[JsonValue] = []
    if args.components:
        lines.append("components:")
        for row in _component_rows([s.claim for s in into], [s.claim for s in out_of]):
            source, target, relation = row
            lines.append(
                f"  {_component(source)} -> {_component(target)}  "
                f"{relation or 'kind change'}"
            )
            components.append(
                {
                    "source": _dump(source),
                    "target": _dump(target),
                    "relation": relation,
                }
            )
    payload: JsonObject = {
        "lineage": _dump(joined),
        "successions": [_dump(item) for item in lineage.successions],
        "derived_into": [_dump(item) for item in into],
        "derived_from": [_dump(item) for item in out_of],
    }
    if args.components:
        payload["components"] = components
    return _outcome(lines, payload)


def _version_lines(
    context: _Context, joined: LineageReleases, publication: str
) -> list[str]:
    lines: list[str] = []
    head = joined.lineage.head
    for item in joined.versions:
        number = item.version.render()
        alternate = item.alternate
        if alternate is not None and publication_of(alternate) == publication:
            lines.append(
                f"    {number}  carried, republished by "
                f"{context.name(did_of(item.release.uri))}"
            )
        elif item.publication == publication and alternate is not None:
            lines.append(f"    {number}  same content as the predecessor's {number}")
        elif item.publication == publication:
            lines.append(f"    {number}" + ("" if publication == head else "  carried"))
    for orphan in joined.orphans:
        if publication_of(orphan) == publication:
            lines.append(
                f"    {orphan.entry.version.render()}  not carried (an orphan)"
            )
    return lines


def _release_name(release: ClaimRelease) -> str:
    """A package release a claim relates, by its qualified name and version.

    Parameters
    ----------
    release : ClaimRelease
        The release.

    Returns
    -------
    str
        ``<workspace>/<member> <version>``, or ``<name> <version>`` for a
        standalone package.
    """
    name, _version = split_version_key(rkey_of(release.ref.uri))
    return f"{name.render()} {release.version}"


def _component(component: Component) -> str:
    return f"{component.release} {component.export.path}"


def _component_rows(
    into: Sequence[Derivation], out_of: Sequence[Derivation]
) -> list[tuple[Component, Component, str | None]]:
    relations = [claim_relation(claim) for claim in (*out_of, *into)]
    for before in out_of:
        for after in into:
            composite = compose(claim_relation(before), claim_relation(after))
            if composite:
                relations.append(composite)
    rows: dict[tuple[str, str, str, str], tuple[Component, Component, str | None]] = {}
    for relation in relations:
        for pair in labelled(relation):
            key = (
                pair.source.release,
                pair.source.export.path,
                pair.target.release,
                pair.target.export.path,
            )
            rows[key] = (pair.source, pair.target, pair.relation)
    return [rows[key] for key in sorted(rows)]


_COMMANDS: dict[str, Callable[[_Context], Outcome]] = {
    "move": _move,
    "derive": _derive,
    "publish": _publish,
    "workspace": _workspace,
    "endorse": _endorse,
    "revoke": _revoke,
    "attest": _attest,
    "verify": _verify,
    "show": _show,
}


def run(args: argparse.Namespace) -> Outcome:
    """Run one ``qvr provenance`` action.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    Outcome
        What to print and the exit status.

    Raises
    ------
    CommandError
        When the action is refused.
    """
    context = _Context(args)
    try:
        return _COMMANDS[str(args.action)](context)
    except LineageError as error:
        raise CommandError(error.code, str(error).partition(": ")[2]) from error
    except (
        GitError,
        ManifestError,
        PackageIndexError,
        ProvenanceSourceError,
        ReleaseError,
        VersionError,
    ) as error:
        raise CommandError("provenance-reference", str(error)) from error


def main(args: argparse.Namespace) -> int:
    """Run ``qvr provenance`` and print its result.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 on success; 1 on a refusal or an inconsistent claim; for
        ``verify``, 3 for a claim that is not established and not
        inconsistent.
    """
    as_json = bool(args.json) or getattr(args, "format", "text") == "json"
    try:
        outcome = run(args)
    except CommandError as error:
        if as_json:
            print(
                json.dumps(
                    {
                        "error": {
                            "code": error.code,
                            "message": error.message,
                            "problems": [_dump(item) for item in error.problems],
                        }
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(f"qvr provenance: {error.code}: {error.message}", file=sys.stderr)
            for problem in error.problems:
                print(f"  {problem.render()}", file=sys.stderr)
        return _EXIT_REFUSED
    if as_json and getattr(args, "format", "text") != "prov-json":
        print(outcome.payload)
    else:
        for line in outcome.lines:
            print(line)
    return outcome.status


__all__: list[str] = []
