"""Resolve reviewed provenance declarations for a package repository release."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import didactic.api as dx

from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.modules.errors import ModuleError
from quivers.packages import atindex
from quivers.packages.atindex import PublishedVersion, record_key
from quivers.packages.atlineage import (
    MATCHED_PAIR,
    CarriedRelease,
    ProvenanceAuthoringError,
    ProvenanceView,
    attest,
    attestation_record,
    new_tid,
    parse_succession,
    record_uri,
    succession_record,
    successions,
)
from quivers.packages.atnames import (
    ATTESTATION_COLLECTION,
    COLLECTION,
    DERIVATION_COLLECTION,
    PACKAGE_COLLECTION,
    SUCCESSION_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    PackageName,
    is_did,
    is_name,
    parse_package_reference,
    parse_workspace_reference,
    split_release_reference,
)
from quivers.packages.atprovenance import (
    WORKSPACE_KINDS,
    derivation_establishment,
    derivation_record,
    parse_derivation,
    parse_workspace_derivation,
    workspace_checks,
    workspace_derivation_record,
    workspace_establishment,
)
from quivers.packages.atrepo import (
    JsonObject,
    JsonValue,
    RecordRepository,
    StoredRecord,
)
from quivers.packages.atworkspace import WorkspacePublisher
from quivers.packages.claims import Establishment, Problem
from quivers.packages.git import GitCache, GitError
from quivers.packages.index import IndexEntry, PackageIndexError
from quivers.packages.interface import InterfaceError, InterfaceSymbol
from quivers.packages.lineage import (
    LineageError,
    StrongRef,
    check_succession_ends,
    collection_of,
    did_of,
    lineage_of,
    lineages,
    rkey_of,
)
from quivers.packages.manifest import ManifestError
from quivers.packages.provenance import (
    CHANGES,
    RELATIONS,
    ClaimRelease,
    Export,
    WorkspaceKind,
    change_level,
    export_digest,
    infer_pairs,
    label,
    member_relation,
)
from quivers.packages.provenance_sources import (
    UNACCOUNTED_KEY,
    DraftError,
    ProvenanceSourceError,
    complete_draft,
    published_release,
    release_interface,
    resolve_file_source,
    succession_content,
    unaccounted_section,
)
from quivers.packages.release import ReleaseError, package_version_interface
from quivers.packages.resolve import ResolutionError
from quivers.packages.versions import Version, VersionError
from quivers.packages.workspace import PackageError

if TYPE_CHECKING:
    from quivers.packages.ci import Member, ReleaseSettings

_VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
_FILE = re.compile(r".+@[a-f0-9]{40}:[^/].*")
_RECORD = re.compile(r"at://([^/]+)/([^/]+)/([a-zA-Z0-9._:~-]+)")
_PENDING = "pending"
_CHECKS = ("records", "content")
_MOVES = ("package_move", "workspace_move")
type ClaimKind = Literal[
    "package", "package_move", "workspace_move", "factored", "gathered", "merged"
]
_BUILD_ERRORS = (
    CompileError,
    ModuleError,
    DraftError,
    GitError,
    InterfaceError,
    LineageError,
    ManifestError,
    PackageError,
    PackageIndexError,
    ProvenanceAuthoringError,
    ProvenanceSourceError,
    ReleaseError,
    ResolutionError,
    VersionError,
)


class CiError(ValueError):
    """The repository, release, or a provenance declaration was refused."""


class ReleaseName(dx.Model):
    """A declaration's release address, before resolving its CID.

    Parameters
    ----------
    publisher : str
        The publisher's DID.
    name : PackageName
        The package's name; for a workspace release, the workspace's own.
    version : str
        The version.
    collection : str
        Whether it is a package version or a workspace release.
    """

    publisher: str
    name: PackageName
    version: str
    collection: str = COLLECTION

    def uri(self) -> str:
        """The deterministic AT-URI of this version.

        Returns
        -------
        str
            The URI.
        """
        return record_uri(
            self.publisher,
            self.collection,
            record_key(self.name, Version.parse(self.version)),
        )


class Declaration(dx.Model):
    """A release-scoped package or workspace provenance declaration."""

    name: str
    kind: ClaimKind
    sources: tuple[ReleaseName, ...]
    targets: tuple[ReleaseName, ...]
    evidence: Literal["index", "endorsement", "none"]
    endorsements: tuple[str, ...]
    note: str
    pairs: tuple[JsonObject, ...] = ()
    dropped: tuple[JsonObject, ...] = ()
    complete: tuple[int, ...] = ()
    files: tuple[str, ...] = ()
    from_files: tuple[JsonObject, ...] = ()
    witnesses: tuple[str, ...] = ()
    new: tuple[ReleaseName, ...] = ()
    republish: tuple[str, ...] = ()

    def collection(self) -> str:
        """Return the record collection for this claim."""
        if self.kind == "package":
            return DERIVATION_COLLECTION
        if self.kind in _MOVES:
            return SUCCESSION_COLLECTION
        return WORKSPACE_DERIVATION_COLLECTION


class ResolvedClaim(dx.Model):
    """A claim body and evidence policy covered by plan approval.

    Its record omits the creation time. A null CID denotes a release to be
    written, or a reference to another claim under its declaration name.
    """

    name: str
    evidence: Literal["index", "endorsement", "none"]
    endorsements: tuple[str, ...]
    record: JsonObject


def _table(value: JsonValue, where: str, keys: set[str]) -> JsonObject:
    if not isinstance(value, dict):
        raise CiError(f"{where} must be an object")
    if unknown := set(value) - keys:
        raise CiError(f"{where} has unknown keys: {', '.join(sorted(unknown))}")
    return value


def _array(row: JsonObject, key: str, where: str) -> list[JsonValue]:
    value = row.get(key, [])
    if not isinstance(value, list):
        raise CiError(f"{where}.{key} must be an array")
    return value


def _string(value: JsonValue, where: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise CiError(f"{where} must be {'a' if empty else 'a nonempty'} string")
    return value


def _strings(row: JsonObject, key: str, where: str) -> tuple[str, ...]:
    return tuple(_string(item, f"{where}.{key}") for item in _array(row, key, where))


def _unique[T](items: Sequence[T], where: str) -> None:
    if len(set(items)) != len(items):
        raise CiError(f"{where} contains a duplicate")


def _version(value: str, where: str) -> str:
    if not _VERSION.fullmatch(value):
        raise CiError(
            f"{where} must be a stable MAJOR.MINOR.PATCH version, got {value!r}"
        )
    return value


def _release_name(
    text: str,
    where: str,
    publisher: str = "",
    collection: str = COLLECTION,
) -> ReleaseName:
    """Read a release a declaration names.

    Parameters
    ----------
    text : str
        ``@DID/<package>@<version>``, where the package is
        ``<workspace>/<member>`` or ``<name>``, or ``@DID/<workspace>@<version>``
        for a workspace release. A release of the declaring publisher leaves
        out ``@DID/``.
    where : str
        The declaration's field, for messages.
    publisher : str
        The declaring publisher's DID, when the release must be its own.
    collection : str
        Whether a package version or a workspace release is named.

    Returns
    -------
    ReleaseName
        The release.

    Raises
    ------
    CiError
        If the text has no such form.
    """
    form = "<workspace>" if collection == WORKSPACE_RELEASE_COLLECTION else "<package>"
    try:
        reference, release = split_release_reference(text)
        if collection == WORKSPACE_RELEASE_COLLECTION:
            actor, workspace = parse_workspace_reference(reference)
            name = PackageName(member=workspace)
        else:
            actor, name = parse_package_reference(reference)
    except ValueError as error:
        raise CiError(f"{where}: {error}") from error
    if publisher and actor:
        raise CiError(
            f"{where}: {text!r} names a publisher; a release of this repository is "
            f"{form}@<version>"
        )
    if not publisher and not is_did(actor):
        raise CiError(f"{where}: {text!r} must be @DID/{form}@<version>")
    return ReleaseName(
        publisher=publisher or actor,
        name=name,
        version=_version(release, where),
        collection=collection,
    )


def _number(value: JsonValue, size: int, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value < size):
        raise CiError(f"{where} must be an index from 0 through {size - 1}")
    return value


def _endpoint(value: JsonValue, size: int, where: str) -> JsonObject:
    found = _table(value, where, {"release", "path", "kind"})
    _number(found.get("release"), size, where)
    _string(found.get("path"), f"{where}.path")
    if "kind" in found:
        _string(found["kind"], f"{where}.kind")
    return found


def _package_fields(
    row: JsonObject, where: str, sources: int, targets: int, *, labeled: bool
) -> JsonObject:
    pairs: list[JsonValue] = []
    for entry in _array(row, "pairs", where):
        label = f"{where}.pairs"
        pair = _table(entry, label, {"source", "target", "relation", "change", "note"})
        _endpoint(pair.get("source"), sources, f"{label}.source")
        _endpoint(pair.get("target"), targets, f"{label}.target")
        relation = pair.get("relation")
        if relation not in RELATIONS and (labeled or "relation" in pair):
            raise CiError(f"{label}: invalid relation {relation!r} for {pair}")
        if (
            pair["change"] not in CHANGES or relation in ("same", "renamed")
            if "change" in pair
            else labeled and relation == "adapted"
        ):
            raise CiError(f"{label}: invalid change level for {pair}")
        if "note" in pair:
            _string(pair["note"], f"{label}.note", empty=True)
        pairs.append(pair)
    drops: list[JsonValue] = []
    for entry in _array(row, "dropped", where):
        label = f"{where}.dropped"
        drop = _table(entry, label, {"symbol", "reason", "supersededBy"})
        _endpoint(drop.get("symbol"), sources, f"{label}.symbol")
        _string(drop.get("reason"), f"{label}.reason")
        for end in _array(drop, "supersededBy", label):
            _endpoint(end, targets, f"{label}.supersededBy")
        drops.append(drop)
    files = _strings(row, "fileSources", where)
    _unique(files, f"{where}.fileSources")
    for file in files:
        if not _FILE.fullmatch(file):
            raise CiError(f"{where}: {file!r} must be GIT@FULL_COMMIT:PATH")
    mapped: list[JsonValue] = []
    for entry in _array(row, "fromFiles", where):
        label = f"{where}.fromFiles"
        edge = _table(entry, label, {"file", "target", "note"})
        _number(edge.get("file"), len(files), f"{label}.file")
        _endpoint(edge.get("target"), targets, f"{label}.target")
        if "note" in edge:
            _string(edge["note"], f"{label}.note", empty=True)
        mapped.append(edge)
    complete = [
        _number(index, sources, f"{where}.complete")
        for index in _array(row, "complete", where)
    ]
    _unique(complete, f"{where}.complete")
    return {
        "pairs": pairs,
        "dropped": drops,
        "complete": list(complete),
        "files": list(files),
        "from_files": mapped,
    }


def _unaccounted(row: JsonObject, where: str) -> None:
    if UNACCOUNTED_KEY not in row:
        return
    value = _table(row[UNACCOUNTED_KEY], f"{where}.unaccounted", {"sources", "targets"})
    paths: list[str] = []
    for side in ("sources", "targets"):
        for entry in _array(value, side, f"{where}.unaccounted"):
            item = _table(
                entry, f"{where}.unaccounted.{side}", {"release", "name", "paths"}
            )
            paths.extend(
                f"{item.get('name', side)}: {path}"
                for path in _strings(item, "paths", f"{where}.unaccounted.{side}")
            )
    if paths:
        raise CiError(f"{where}: unaccounted symbols: " + "; ".join(paths))


def _json_object(items: list[tuple[str, JsonValue]]) -> JsonObject:
    value: JsonObject = {}
    for key, item in items:
        if key in value:
            raise ValueError(f"duplicate provenance key {key!r}")
        value[key] = item
    return value


def _declaration(
    value: JsonValue,
    path: Path,
    publisher: str,
    workspace: str,
    *,
    labeled: bool,
) -> tuple[str, Declaration]:
    where = str(path)
    if not isinstance(value, dict):
        raise CiError(f"{where} must contain a claim object")
    name = _string(value.get("name"), f"{where}.name")
    if not is_name(name):
        raise CiError(f"{where}: invalid local claim name {name!r}")
    where = f"{where} ({name})"
    version = _version(
        _string(value.get("release"), f"{where}.release"), f"{where}.release"
    )
    kind = value.get("kind")
    common = {"name", "release", "kind", "sources", "evidence", "endorsements", "note"}
    if kind == "package":
        keys = {
            "targets",
            "pairs",
            "dropped",
            "complete",
            "fileSources",
            "fromFiles",
            UNACCOUNTED_KEY,
        }
    elif kind == "package_move":
        keys = {"targets", "republish"}
    elif kind == "workspace_move":
        keys = set()
    elif kind in WORKSPACE_KINDS:
        keys = {"witnesses", "new"}
    else:
        raise CiError(f"{where}: unknown claim kind {kind!r}")
    row = _table(value, where, common | keys)
    sources = tuple(
        _release_name(
            text,
            f"{where}.sources",
            collection=COLLECTION
            if kind in ("package", "gathered", "package_move")
            else WORKSPACE_RELEASE_COLLECTION,
        )
        for text in _strings(row, "sources", where)
    )
    if not sources and not row.get("fileSources"):
        raise CiError(f"{where}: no sources")
    _unique([item.uri() for item in sources], f"{where}.sources")
    fields: JsonObject = {}
    if kind == "package":
        targets = tuple(
            _release_name(text, f"{where}.targets", publisher)
            for text in _strings(row, "targets", where)
        )
        if not targets:
            raise CiError(f"{where}: no targets")
        _unique([item.uri() for item in targets], f"{where}.targets")
        _unaccounted(row, where)
        fields = _package_fields(
            row, where, len(sources), len(targets), labeled=labeled
        )
    elif kind in _MOVES:
        if kind == "package_move":
            targets = tuple(
                _release_name(text, f"{where}.targets", publisher)
                for text in _strings(row, "targets", where)
            )
        elif not workspace:
            raise CiError(f"{where}: a workspace move needs a workspace release")
        else:
            targets = (
                ReleaseName(
                    publisher=publisher,
                    name=PackageName(member=workspace),
                    version=version,
                    collection=WORKSPACE_RELEASE_COLLECTION,
                ),
            )
        if len(targets) != 1:
            raise CiError(f"{where}: a move requires exactly one target")
        if any(source.name.member != targets[0].name.member for source in sources):
            raise CiError(f"{where}: a move keeps the publication name")
        predecessors = {(source.publisher, source.name.key()) for source in sources}
        if len(predecessors) != 1 or (publisher, targets[0].name.key()) in predecessors:
            raise CiError(
                f"{where}: a move requires one predecessor of another account or "
                "another workspace"
            )
        republished = _strings(row, "republish", where)
        _unique(republished, f"{where}.republish")
        if set(republished) - {source.version for source in sources}:
            raise CiError(f"{where}: each republished version must be carried")
        fields = {"republish": list(republished)}
    else:
        if not workspace:
            raise CiError(f"{where}: a workspace claim needs a workspace release")
        targets = (
            ReleaseName(
                publisher=publisher,
                name=PackageName(member=workspace),
                version=version,
                collection=WORKSPACE_RELEASE_COLLECTION,
            ),
        )
        witnesses = _strings(row, "witnesses", where)
        _unique(witnesses, f"{where}.witnesses")
        for witness in witnesses:
            if not witness.startswith("at://"):
                if not is_name(witness):
                    raise CiError(f"{where}: invalid local witness {witness!r}")
                continue
            match = _RECORD.fullmatch(witness)
            if (
                match is None
                or not is_did(match[1])
                or match[2] not in (DERIVATION_COLLECTION, SUCCESSION_COLLECTION)
            ):
                raise CiError(
                    f"{where}: {witness} must name a derivation or succession record"
                )
        new = [
            _release_name(text, f"{where}.new", publisher)
            for text in _strings(row, "new", where)
        ]
        _unique([item.uri() for item in new], f"{where}.new")
        fields = {
            "witnesses": list(witnesses),
            "new": [
                {
                    "publisher": item.publisher,
                    "name": {
                        "member": item.name.member,
                        "workspace": item.name.workspace,
                    },
                    "version": item.version,
                }
                for item in new
            ],
        }
    evidence = row.get("evidence", "none")
    if evidence not in ("index", "endorsement", "none"):
        raise CiError(f"{where}: unknown evidence policy {evidence!r}")
    parties = tuple(sorted({item.publisher for item in sources} - {publisher}))
    endorsements = tuple(sorted(_strings(row, "endorsements", where)))
    if evidence == "endorsement":
        if not parties or endorsements != parties:
            raise CiError(
                f"{where}: endorsements must list its source publishers {parties}"
            )
    elif endorsements:
        raise CiError(f"{where}: endorsements requires evidence = endorsement")
    elif evidence == "none" and parties:
        raise CiError(f"{where}: declare evidence for {', '.join(parties)}")
    return version, Declaration(
        name=name,
        kind=cast(ClaimKind, kind),
        sources=sources,
        targets=targets,
        evidence=cast(Literal["index", "endorsement", "none"], evidence),
        endorsements=endorsements,
        note=_string(row.get("note", ""), f"{where}.note", empty=True),
        **fields,  # pyright: ignore[reportArgumentType]
    )


def read_declarations(
    root: Path,
    files: Sequence[str],
    release: ReleaseSettings,
    members: Sequence[Member],
) -> tuple[Declaration, ...]:
    """Read release declarations and validate their local references.

    Parameters
    ----------
    root : Path
        The repository root.
    files : Sequence[str]
        Declaration files relative to the root.
    release : ReleaseSettings
        The configured release.
    members : Sequence[Member]
        Members at their manifest versions.

    Returns
    -------
    tuple[Declaration, ...]
        Active declarations, with package claims before the workspace claim.

    Raises
    ------
    CiError
        A declaration is malformed, duplicated, or names an invalid target
        or witness.
    """
    _unique(files, "[provenance].claims")
    values: list[tuple[Path, JsonValue]] = []
    for relative in files:
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise CiError(
                f"{relative}: provenance file must exist inside the repository"
            )
        values.append((path, read_declaration_file(path)))
    return active_declarations(values, release, members)


def read_declaration_file(path: Path) -> JsonValue:
    """Read the JSON value of a declaration file.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    JsonValue
        Its value.

    Raises
    ------
    CiError
        The file cannot be read, is not JSON, or repeats a key of an object.
    """
    try:
        return json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_json_object
        )
    except (OSError, ValueError) as error:
        raise CiError(f"{path}: {error}") from error


def active_declarations(
    values: Sequence[tuple[Path, JsonValue]],
    release: ReleaseSettings,
    members: Sequence[Member],
    *,
    labeled: bool = True,
) -> tuple[Declaration, ...]:
    """Validate declarations and select those of the configured release.

    Parameters
    ----------
    values : Sequence[tuple[Path, JsonValue]]
        Each declaration's file, for diagnostics, and its value.
    release : ReleaseSettings
        The configured release.
    members : Sequence[Member]
        Members at their manifest versions.
    labeled : bool
        Whether each pair must state its relation, and its change when it is
        adapted. `ClaimResolution.prepare` computes those a pair leaves out.

    Returns
    -------
    tuple[Declaration, ...]
        Active declarations, with package claims before the workspace claim.

    Raises
    ------
    CiError
        A declaration is malformed, duplicated, or names an invalid target
        or witness.
    """
    version = release.version or members[0].version
    workspace = members[0].workspace
    active: dict[str, Declaration] = {}
    seen: set[tuple[str, str]] = set()
    for path, value in values:
        selected, claim = _declaration(
            value, path, release.publisher, workspace, labeled=labeled
        )
        key = selected, claim.name
        if key in seen:
            raise CiError(
                f"{path}: duplicate claim {claim.name} for release {selected}"
            )
        seen.add(key)
        if selected == version:
            active[claim.name] = claim
    versions = {member.identity().key(): member.version for member in members}
    workspaces = [claim for claim in active.values() if claim.kind in WORKSPACE_KINDS]
    if len(workspaces) > 1:
        raise CiError(
            "duplicate workspace claims: " + ", ".join(item.name for item in workspaces)
        )
    scopes: dict[tuple[frozenset[str], frozenset[str], tuple[str, ...]], str] = {}
    for claim in active.values():
        scope = (
            frozenset(item.uri() for item in claim.sources),
            frozenset(item.uri() for item in claim.targets),
            tuple(sorted(claim.files)),
        )
        if scope in scopes:
            raise CiError(
                f"{claim.name} and {scopes[scope]} declare the same claim scope"
            )
        scopes[scope] = claim.name
        if claim.evidence == "index" and release.index != release.publisher:
            raise CiError(
                f"{claim.name}: index attestation requires publisher and explicit index to match"
            )
        package_targets = (
            claim.targets if claim.kind in ("package", "package_move") else ()
        )
        for target in (*claim.new, *package_targets):
            if versions.get(target.name.key()) != target.version:
                raise CiError(
                    f"{claim.name}: {target.uri()} is not a member at its manifest version"
                )
        for witness in claim.witnesses:
            if not witness.startswith("at://") and (
                witness not in active
                or active[witness].kind not in ("package", "package_move")
            ):
                raise CiError(
                    f"{claim.name}: {witness!r} does not name an active package claim"
                )
    return tuple(
        sorted(
            active.values(),
            key=lambda claim: (claim.kind in WORKSPACE_KINDS, claim.name),
        )
    )


class _PlanningView(ProvenanceView):
    """The public snapshot plus reviewed releases and claims awaiting creation."""

    def __init__(self, live: ProvenanceView) -> None:
        super().__init__()
        self.public = live
        self.pending: dict[str, PublishedVersion] = {}
        self.records_to_write: dict[str, StoredRecord] = {}
        self.workspace: StrongRef | None = None

    def repository(self, did: str) -> RecordRepository:
        return self.public.repository(did)

    def records(self, did: str, collection: str) -> dict[str, StoredRecord]:
        return self.public.records(did, collection) | {
            record.rkey: record
            for uri, record in self.records_to_write.items()
            if did_of(uri) == did and collection_of(uri) == collection
        }

    def releases(self, publication: str) -> tuple[PublishedVersion, ...]:
        return (
            *self.public.releases(publication),
            *(
                item
                for uri, item in self.pending.items()
                if did_of(uri) == did_of(publication)
                and item.entry.identity().key() == rkey_of(publication)
            ),
        )

    def cid(self, uri: str) -> str | None:
        if self.workspace is not None and uri == self.workspace.uri:
            return self.workspace.cid
        if uri in self.pending:
            return self.pending[uri].cid
        return super().cid(uri)

    def add(self, ref: StrongRef, value: JsonObject) -> None:
        self.records_to_write[ref.uri] = StoredRecord(
            rkey=rkey_of(ref.uri),
            cid=ref.cid,
            value=value,
        )


def _body(value: Mapping[str, JsonValue]) -> JsonObject:
    return {key: item for key, item in value.items() if key != "createdAt"}


def _equal(left: JsonValue, right: JsonValue) -> bool:
    # Reading AT records can represent arrays as tuples.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _problems(problems: Sequence[Problem]) -> str:
    return "; ".join(item.render() for item in problems)


def _ref(view: ProvenanceView, uri: str) -> StrongRef:
    cid = view.cid(uri)
    if cid is None:
        raise CiError(f"{uri} is not live")
    return StrongRef(uri=uri, cid=cid)


def _parties(declaration: Declaration, publisher: str) -> tuple[str, ...]:
    return tuple(sorted({item.publisher for item in declaration.sources} - {publisher}))


def completed_declaration(value: JsonObject, claim: ResolvedClaim) -> JsonObject:
    """A declaration with the relation and the change of every pair.

    Parameters
    ----------
    value : JsonObject
        The declaration as it was written.
    claim : ResolvedClaim
        What `ClaimResolution.prepare` resolved it to.

    Returns
    -------
    JsonObject
        The declaration, with those the resolution computed for the pairs
        that omit them. A declaration without pairs is returned as written.
    """
    if "pairs" not in value:
        return value
    written = cast(list[JsonObject], value["pairs"])
    resolved = cast(list[JsonObject], claim.record["pairs"])
    keys = ("source", "target", "relation", "change", "note")
    pairs: list[JsonValue] = []
    for pair, labels in zip(written, resolved, strict=True):
        labeled = {**labels, **pair}
        pairs.append({key: labeled[key] for key in keys if key in labeled})
    return {**value, "pairs": pairs}


def _claim_error(claim: Declaration, error: Exception) -> str:
    sources = ", ".join(item.uri() for item in claim.sources) or ", ".join(claim.files)
    targets = ", ".join(item.uri() for item in claim.targets)
    return f"{claim.name} ({sources} -> {targets}): {error}"


def _normalize(value: JsonValue, aliases: Mapping[str, str]) -> JsonValue:
    if isinstance(value, dict):
        if set(value) == {"uri", "cid"} and isinstance(uri := value["uri"], str):
            if uri in aliases:
                return {"uri": aliases[uri], "cid": None}
            if value["cid"] == _PENDING:
                return {"uri": uri, "cid": None}
        return {key: _normalize(item, aliases) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(item, aliases) for item in value]
    return value


def _fill_pending(value: JsonValue, current: JsonValue) -> JsonValue:
    if isinstance(value, dict) and isinstance(current, dict):
        if (
            set(value) == {"uri", "cid"}
            and value.get("cid") is None
            and value.get("uri") == current.get("uri")
        ):
            return {"uri": value["uri"], "cid": current.get("cid")}
        return {
            key: _fill_pending(item, current.get(key)) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)) and isinstance(current, (list, tuple)):
        return [
            _fill_pending(item, current[index]) if index < len(current) else item
            for index, item in enumerate(value)
        ]
    return value


def matches_approval(earlier: ResolvedClaim, current: ResolvedClaim) -> bool:
    """Compare resolved claims while allowing only pending CIDs to change.

    Parameters
    ----------
    earlier : ResolvedClaim
        The approved plan's claim.
    current : ResolvedClaim
        The claim as resolved for publication.

    Returns
    -------
    bool
        Whether the claim and its evidence policy match.
    """
    return (
        earlier.name == current.name
        and earlier.evidence == current.evidence
        and earlier.endorsements == current.endorsements
        and _equal(_fill_pending(earlier.record, current.record), current.record)
    )


def _section(value: JsonObject, side: str, key: str) -> frozenset[str]:
    items = value.get(side)
    if not isinstance(items, (list, tuple)):
        return frozenset()
    found: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            reference = item.get(key, item)
            if isinstance(reference, dict) and isinstance(
                uri := reference.get("uri"), str
            ):
                found.add(uri)
    return frozenset(found)


def _publication_scope(reference: JsonValue) -> frozenset[str]:
    if isinstance(reference, dict) and isinstance(uri := reference.get("uri"), str):
        return frozenset({uri})
    return frozenset()


def _scope(
    value: JsonObject,
) -> tuple[str, frozenset[str], frozenset[str], tuple[str, ...]]:
    if value.get("$type") == SUCCESSION_COLLECTION:
        return (
            SUCCESSION_COLLECTION,
            _publication_scope(value.get("predecessor")),
            _publication_scope(value.get("successor")),
            (),
        )
    workspace = value.get("target")
    uri = workspace.get("uri") if isinstance(workspace, dict) else None
    targets = (
        frozenset({uri}) if isinstance(uri, str) else _section(value, "targets", "ref")
    )
    collection = value.get("$type")
    files = value.get("fileSources")
    addresses: list[str] = []
    if isinstance(files, (list, tuple)):
        addresses = sorted(
            f"{source.get('git')}@{source.get('commit')}:{source.get('path')}"
            for source in files
            if isinstance(source, dict)
        )
    return (
        collection if isinstance(collection, str) else "",
        frozenset() if uri is not None else _section(value, "sources", "ref"),
        targets,
        tuple(addresses),
    )


class ClaimResolution:
    """Built provenance for a release, with shared interfaces and public records.

    Parameters
    ----------
    release : ReleaseSettings
        The publisher, index, and release version.
    cache : GitCache
        Cache for sources and their dependencies.
    view : ProvenanceView | None
        The public records. By default a fresh view is used.
    """

    def __init__(
        self,
        release: ReleaseSettings,
        cache: GitCache,
        view: ProvenanceView | None = None,
    ) -> None:
        self.release = release
        self.cache = cache
        self.public = view or ProvenanceView()
        self.view = _PlanningView(self.public)
        self.interfaces: dict[str, tuple[InterfaceSymbol, ...]] = {}
        self.blobs: dict[str, str] = {}
        self.trust = (release.index,) if release.index else ()
        self.member_refs: tuple[StrongRef, ...] = ()
        self.planned_entries: Mapping[str, IndexEntry] = {}

    def _source(self, name: ReleaseName) -> tuple[InterfaceSymbol, ...]:
        uri = name.uri()
        if uri not in self.interfaces:
            release = published_release(self.public, uri)
            publisher = atindex.Publisher(self.public.repository(name.publisher))
            if release.entry.version not in publisher.available(name.name):
                raise CiError(f"{uri} is yanked")
            self.interfaces[uri] = release_interface(release, self.cache)
        return self.interfaces[uri]

    def _local(self, name: ReleaseName, directory: Path) -> tuple[InterfaceSymbol, ...]:
        interface = package_version_interface(directory, self.cache).interface
        if (interface.package, interface.version.render()) != (
            name.name.member,
            name.version,
        ):
            raise CiError(
                f"{name.uri()} built {interface.package} {interface.version.render()} in {directory}"
            )
        return interface.symbols

    def _release(self, name: ReleaseName, *, source: bool) -> ClaimRelease:
        uri = name.uri()
        symbols = self._source(name) if source else self.interfaces[uri]
        return ClaimRelease(
            ref=_ref(self.public if source else self.view, uri),
            name=name.name.member,
            version=name.version,
            exports=export_digest(Export.of(item) for item in symbols),
        )

    def _package(
        self,
        claim: Declaration,
        directories: Mapping[str, Path] | None,
    ) -> JsonObject:
        sources = [self._release(item, source=True) for item in claim.sources]
        for target in claim.targets:
            if target.uri() not in self.interfaces:
                self.interfaces[target.uri()] = (
                    self._local(target, directories[target.name.member])
                    if directories is not None
                    else self._source(target)
                )
        targets = [self._release(item, source=False) for item in claim.targets]
        files = [resolve_file_source(item, self.cache) for item in claim.files]
        self.blobs.update({item.key: item.blob for item in files})
        template = derivation_record(
            sources=sources,
            targets=targets,
            pairs=(),
            complete=claim.complete,
            file_sources=files,
            note=claim.note,
        )
        template["pairs"] = list(claim.pairs)
        if claim.dropped:
            template["dropped"] = list(claim.dropped)
        if claim.from_files:
            template["fromFiles"] = list(claim.from_files)
        record = complete_draft(template, self.interfaces)
        for pair in cast(list[JsonObject], record["pairs"]):
            self._label(claim, pair)
        return record

    def _label(self, claim: Declaration, pair: JsonObject) -> None:
        """Add the relation and the change that a pair with completed symbols omits."""
        ends: list[InterfaceSymbol] = []
        for side, releases in (("source", claim.sources), ("target", claim.targets)):
            end = cast(JsonObject, pair[side])
            symbols = self.interfaces[releases[cast(int, end["release"])].uri()]
            ends.extend(
                item
                for item in symbols
                if (item.path, item.kind) == (end["path"], end["kind"])
            )
        source, target = ends
        relation = label(Export.of(source), Export.of(target))
        if "relation" not in pair:
            if relation is None:
                raise CiError(
                    f"{source.path} is a {source.kind} and {target.path} is a "
                    f"{target.kind}; a kind change is a drop and a new symbol"
                )
            pair["relation"] = relation
        if relation == pair["relation"] == "adapted" and "change" not in pair:
            pair["change"] = change_level(source, target)

    def _move(self, item: Declaration, *, planned: bool) -> JsonObject:
        source, target = item.sources[0], item.targets[0]
        workspace = item.kind == "workspace_move"
        collection = WORKSPACE_COLLECTION if workspace else PACKAGE_COLLECTION
        before = record_uri(source.publisher, collection, source.name.key())
        after = record_uri(target.publisher, collection, target.name.key())
        check_succession_ends(before, after)
        view = self.view if planned else self.public
        if planned and view.cid(after) is None:
            self.view.add(StrongRef(uri=after, cid=_PENDING), {})
        carried = sorted(
            item.sources, key=lambda name: Version.parse(name.version).key()
        )
        if workspace:
            old = WorkspacePublisher(self.public.repository(source.publisher))
            new = WorkspacePublisher(self.public.repository(target.publisher))
            new_versions = set(new.versions(target.name.member)) | {
                Version.parse(target.version)
            }
            if set(old.versions(source.name.member)) & new_versions:
                raise CiError("a workspace move cannot republish a predecessor version")
        else:
            old_versions = {
                entry.entry.version.render() for entry in view.releases(before)
            }
            new_versions = {
                entry.entry.version.render() for entry in view.releases(after)
            }
            if old_versions & new_versions != set(item.republish):
                raise CiError("republish must name each version both publications hold")

        pairs = []
        for name in carried:
            copied = None
            if name.version in item.republish:
                destination = target.with_(version=name.version)
                if (
                    planned
                    and destination.uri() in self.view.pending
                    and name.name.member not in self.planned_entries
                ):
                    raise CiError(
                        f"{destination.uri()} needs a planned package record to check republication"
                    )
                copied = _ref(view, destination.uri())
            pairs.append(
                CarriedRelease(release=_ref(view, name.uri()), republished=copied)
            )
        return succession_record(
            _ref(view, before), _ref(view, after), pairs, note=item.note
        )

    def _move_state(self, view: ProvenanceView, uri: str) -> Establishment:
        claim = view.succession_claim(uri)
        state = MATCHED_PAIR.status(claim, view, self.trust).establishment
        related = {
            item.claim.uri: item
            for endpoint in (claim.predecessor.uri, claim.successor.uri)
            for item in successions(endpoint, self.public, self.trust)
            if (item.predecessor, item.successor)
            != (claim.predecessor.uri, claim.successor.uri)
        }
        lineages((*related.values(), claim.succession()))
        if not any(item.republished is not None for item in claim.carried):
            return state

        def lineage_key(publication: str) -> str:
            return lineage_of(
                publication, lineages(successions(publication, view, self.trust))
            ).head

        problems = succession_content(view, claim, lineage_key)
        if problems:
            raise CiError(_problems(problems))
        return state

    def _workspace(
        self,
        claim: Declaration,
        ref: StrongRef,
        local: Mapping[str, StrongRef],
        planned: bool,
    ) -> JsonObject:
        kind = cast(WorkspaceKind, claim.kind)
        sources = tuple(_ref(self.public, item.uri()) for item in claim.sources)
        witnesses = tuple(
            _ref(self.public, name) if name.startswith("at://") else local[name]
            for name in claim.witnesses
        )
        target = _ref(self.view, claim.targets[0].uri())
        new = tuple(_ref(self.view, item.uri()) for item in claim.new)
        value = workspace_derivation_record(
            kind,
            sources,
            target,
            witnesses=witnesses,
            new=new,
            note=claim.note,
        )
        draft = parse_workspace_derivation(ref, value)
        members, known, order, problems = workspace_checks(
            self.view,
            draft,
            self.trust,
            target_members=self.member_refs if planned else None,
        )
        if problems:
            raise CiError(_problems(problems))
        edges = member_relation(draft, members, known, order)
        value = workspace_derivation_record(
            kind,
            sources,
            target,
            witnesses=witnesses,
            members=edges,
            new=new,
            note=claim.note,
        )
        _, _, _, problems = workspace_checks(
            self.view,
            parse_workspace_derivation(ref, value),
            self.trust,
            target_members=self.member_refs if planned else None,
        )
        if problems:
            raise CiError(_problems(problems))
        return value

    def _add_local(self, item: Declaration, ref: StrongRef, value: JsonObject) -> None:
        self.view.add(ref, value)
        if item.evidence == "index":
            evidence_uri = record_uri(
                self.release.publisher, ATTESTATION_COLLECTION, rkey_of(ref.uri)
            )
            self.view.add(
                StrongRef(uri=evidence_uri, cid=_PENDING),
                attestation_record(
                    ref,
                    "attests",
                    stands_for=_parties(item, self.release.publisher),
                    checks=_CHECKS,
                ),
            )

    def _planned_members(
        self, members: Sequence[Member], git: str, commit: str
    ) -> None:
        publisher = self.release.publisher
        refs: list[StrongRef] = []
        for member in members:
            name = ReleaseName(
                publisher=publisher, name=member.identity(), version=member.version
            )
            uri = name.uri()
            cid = self.public.cid(uri)
            if cid is None:
                cid = _PENDING
                self.view.pending[uri] = PublishedVersion(
                    entry=self.planned_entries.get(member.name)
                    or IndexEntry(
                        name=member.name,
                        workspace=member.workspace,
                        version=Version.parse(member.version),
                        url=git,
                        commit=commit,
                        subdir=member.subdir(),
                    ),
                    cid=cid,
                    uri=uri,
                )
            refs.append(StrongRef(uri=uri, cid=cid))
        self.member_refs = tuple(refs)
        if members[0].workspace:
            workspace = ReleaseName(
                publisher=publisher,
                name=PackageName(member=members[0].workspace),
                version=self.release.version,
                collection=WORKSPACE_RELEASE_COLLECTION,
            ).uri()
            self.view.workspace = StrongRef(
                uri=workspace,
                cid=self.public.cid(workspace) or _PENDING,
            )

    def _state(self, item: Declaration, uri: str, *, planned: bool) -> Establishment:
        if item.kind == "package":
            return derivation_establishment(
                self.view if planned else self.public,
                uri,
                self.trust,
                interfaces=self.interfaces,
                blobs=self.blobs,
            )
        if item.kind in _MOVES:
            return self._move_state(self.view if planned else self.public, uri)
        return workspace_establishment(self.public, uri, self.trust)

    def prepare(
        self,
        declarations: Sequence[Declaration],
        members: Sequence[Member],
        git: str,
        commit: str,
        directories: Mapping[str, Path],
        planned_entries: Mapping[str, IndexEntry] | None = None,
    ) -> tuple[ResolvedClaim, ...]:
        """Build and check each declaration before release records exist.

            Parameters
            ----------
            declarations : Sequence[Declaration]
                This release's declarations.
            members : Sequence[Member]
                Every member of the release.
            git : str
                The release repository URL.
            commit : str
                The release commit.
            directories : Mapping[str, Path]
                Staged local packages with path-linked siblings.
        planned_entries : Mapping[str, IndexEntry] | None
            Package records computed for this release, including pins needed
            to check within-version republications.

            Returns
            -------
            tuple[ResolvedClaim, ...]
                The checked bodies, with unresolved CIDs represented by null.

            Raises
            ------
            CiError
                One or more declaration checks fail.
        """
        self.planned_entries = planned_entries or {}
        self._planned_members(members, git, commit)
        names: dict[str, StrongRef] = {}
        records: dict[str, JsonObject] = {}
        failures: list[str] = []
        invalid: set[str] = set()
        for claim in declarations:
            if claim.kind in WORKSPACE_KINDS:
                continue
            uri = record_uri(
                self.release.publisher, claim.collection(), f"draft-{claim.name}"
            )
            ref = StrongRef(uri=uri, cid=_PENDING)
            try:
                if claim.kind == "package":
                    value = self._package(claim, directories)
                    parse_derivation(ref, value)
                else:
                    value = self._move(claim, planned=True)
                    parse_succession(ref, value)
                self._add_local(claim, ref, value)
                state = self._state(claim, uri, planned=True)
                if state.problems:
                    raise CiError(_problems(state.problems))
            except (*_BUILD_ERRORS, CiError) as error:
                failures.append(_claim_error(claim, error))
                invalid.add(claim.name)
                self.view.records_to_write.pop(uri, None)
                continue
            names[claim.name], records[claim.name] = ref, value
        for claim in declarations:
            if claim.kind not in WORKSPACE_KINDS:
                continue
            try:
                missing = [name for name in claim.witnesses if name in invalid]
                if missing:
                    raise CiError(f"invalid declared witnesses: {', '.join(missing)}")
                ref = StrongRef(
                    uri=record_uri(
                        self.release.publisher,
                        WORKSPACE_DERIVATION_COLLECTION,
                        f"draft-{claim.name}",
                    ),
                    cid=_PENDING,
                )
                records[claim.name] = self._workspace(claim, ref, names, planned=True)
            except (*_BUILD_ERRORS, CiError) as error:
                failures.append(_claim_error(claim, error))
        by_scope: dict[
            tuple[str, frozenset[str], frozenset[str], tuple[str, ...]], str
        ] = {}
        for name, value in records.items():
            scope = _scope(value)
            if scope in by_scope:
                failures.append(
                    f"{name} and {by_scope[scope]} declare the same claim scope"
                )
            by_scope[scope] = name
        if failures:
            raise CiError("provenance checks failed:\n" + "\n".join(failures))
        aliases = {ref.uri: f"claim:{name}" for name, ref in names.items()}
        return tuple(
            ResolvedClaim(
                name=claim.name,
                evidence=claim.evidence,
                endorsements=claim.endorsements,
                record=cast(
                    JsonObject, _normalize(_body(records[claim.name]), aliases)
                ),
            )
            for claim in declarations
        )

    def _matching(self, expected: JsonObject) -> tuple[StrongRef, ...]:
        collection = _string(expected.get("$type"), "provenance collection")
        scope = _scope(expected)
        matches: list[StrongRef] = []
        for key, record in self.public.records(
            self.release.publisher, collection
        ).items():
            if isinstance(record.value, dict) and _scope(record.value) == scope:
                ref = StrongRef(
                    uri=record_uri(self.release.publisher, collection, key),
                    cid=record.cid,
                )
                if not _equal(_body(record.value), _body(expected)):
                    raise CiError(f"{ref.uri} differs from the declared claim")
                matches.append(ref)
        if len(matches) > 1:
            raise CiError(
                "duplicate claims: " + ", ".join(item.uri for item in matches)
            )
        return tuple(matches)

    def _attestation_state(self, item: Declaration, ref: StrongRef) -> str:
        index = self.release.index
        revoked = tuple(entry.subject for entry in self.public.revocations(index))
        matching = [
            entry
            for entry in self.public.attestations(index)
            if entry.subject == ref
            and entry.verdict == "attests"
            and set(_CHECKS) <= set(entry.checks)
            and set(entry.stands_for) == set(_parties(item, self.release.publisher))
        ]
        live = [entry for entry in matching if entry.ref not in revoked]
        if len(live) > 1:
            raise CiError(f"{ref.uri}: duplicate checked index attestations")
        if live:
            return "checked"
        return "revoked" if matching else "missing"

    def _verify_evidence(
        self,
        item: Declaration,
        ref: StrongRef,
        owned: RecordRepository | None,
    ) -> None:
        state = self._state(item, ref.uri, planned=False)
        if state.problems or state.state not in ("established", "claimed"):
            detail = _problems(state.problems) or state.state
            raise CiError(f"{ref.uri}: {detail}")
        if item.evidence == "index":
            evidence = self._attestation_state(item, ref)
            if evidence == "revoked":
                raise CiError(f"{ref.uri}: its checked index attestation was revoked")
            if evidence == "missing":
                if owned is None or owned.did != self.release.index:
                    raise CiError(f"{ref.uri} lacks its checked index attestation")
                attest(
                    owned,
                    self.public,
                    ref.uri,
                    "attests",
                    stands_for=_parties(item, self.release.publisher),
                    checks=_CHECKS,
                    checker=f"quivers {installed_version('quivers')}",
                )
                self.public.forget(owned.did)
                if self._attestation_state(item, ref) != "checked":
                    raise CiError(f"{ref.uri}: the index attestation is not readable")
                state = self._state(item, ref.uri, planned=False)
        if state.established:
            return
        if (
            item.evidence == "endorsement"
            and state.state == "claimed"
            and (state.missing and set(state.missing) <= set(item.endorsements))
        ):
            for party in state.missing:
                print(f"{item.name}: pending endorsement from {party}", flush=True)
                print(f"  qvr provenance endorse {ref.uri}", flush=True)
            return
        raise CiError(
            f"{ref.uri} is {state.state}; missing evidence from {', '.join(state.missing)}"
        )

    def finish(
        self,
        declarations: Sequence[Declaration],
        approved: Sequence[ResolvedClaim] = (),
        owned: RecordRepository | None = None,
    ) -> None:
        """Publish or verify a resolved release's public provenance.

        Parameters
        ----------
        declarations : Sequence[Declaration]
            Active claims, with package claims before their workspace claim.
        approved : Sequence[ResolvedClaim]
            The approved plan when publishing.
        owned : RecordRepository | None
            The signed-in publisher for a write. When omitted, only verify.

        Raises
        ------
        CiError
            A record or its evidence fails a check, is missing, or drifts.
        """
        local: dict[str, StrongRef] = {}
        planned = {item.name: item for item in approved}
        for item in declarations:
            collection = item.collection()
            draft = StrongRef(
                uri=record_uri(
                    self.release.publisher, collection, f"draft-{item.name}"
                ),
                cid=_PENDING,
            )
            try:
                if item.kind == "package":
                    value = self._package(item, None)
                elif item.kind in _MOVES:
                    value = self._move(item, planned=False)
                else:
                    value = self._workspace(item, draft, local, planned=False)
                if not _equal(_normalize(value, {}), value):
                    raise CiError("a public claim still contains a pending reference")
                if owned is not None:
                    actual = _normalize(
                        _body(value),
                        {ref.uri: f"claim:{name}" for name, ref in local.items()},
                    )
                    earlier = planned[item.name].record
                    if not _equal(_fill_pending(earlier, actual), actual):
                        raise CiError(
                            "the resolved claim differs from the approved plan"
                        )
                matches = self._matching(value)
                if matches:
                    ref = matches[0]
                elif owned is None:
                    raise CiError(
                        "the declared claim is missing from the publisher's records"
                    )
                else:
                    if item.kind not in WORKSPACE_KINDS:
                        self._add_local(item, draft, value)
                        state = self._state(item, draft.uri, planned=True)
                        del self.view.records_to_write[draft.uri]
                        if state.problems:
                            raise CiError(_problems(state.problems))
                    stored = owned.create_record(collection, new_tid(), value)
                    self.public.forget(owned.did)
                    matches = self._matching(value)
                    if not matches or matches[0].cid != stored.cid:
                        raise CiError("the newly written claim is not readable")
                    ref = matches[0]
                    print(f"published {ref.uri}", flush=True)
                self._verify_evidence(item, ref, owned)
                local[item.name] = ref
            except (*_BUILD_ERRORS, CiError) as error:
                raise CiError(_claim_error(item, error)) from error

    def draft(
        self,
        name: str,
        version: str,
        sources: Sequence[str],
        targets: Sequence[str],
        directories: Mapping[str, Path],
    ) -> JsonObject:
        """Draft a package declaration from published sources and staged targets.

        Parameters
        ----------
        name : str
            The claim's local name.
        version : str
            The repository release version.
        sources : Sequence[str]
            Published release identifiers.
        targets : Sequence[str]
            Local releases, ``<package>@<version>``.
        directories : Mapping[str, Path]
            Staged local members by name.

        Returns
        -------
        JsonObject
            A declaration with the required pairs and the unaccounted symbols.

        Raises
        ------
        CiError
            A named source or target cannot be built.
        """
        if not is_name(name):
            raise CiError(f"{name!r} is not a local claim name")
        if not sources or not targets:
            raise CiError(
                f"{name}: name at least one published source and local target"
            )
        source_names = [_release_name(text, name) for text in sources]
        target_names = [
            _release_name(text, name, self.release.publisher) for text in targets
        ]
        try:
            left = tuple(self._source(item) for item in source_names)
            right = tuple(
                self._local(item, directories[item.name.member])
                for item in target_names
            )
        except (*_BUILD_ERRORS, CiError) as error:
            raise CiError(f"{name}: {error}") from error
        pairs = infer_pairs(left, right)
        paths = [
            (
                pair.source.release,
                pair.source.path,
                pair.target.release,
                pair.target.path,
            )
            for pair in pairs
        ]
        return {
            "name": name,
            "release": version,
            "kind": "package",
            "sources": list(sources),
            "targets": list(targets),
            "pairs": [
                {
                    "source": {
                        "release": pair.source.release,
                        "path": pair.source.path,
                        "kind": pair.source.kind,
                    },
                    "target": {
                        "release": pair.target.release,
                        "path": pair.target.path,
                        "kind": pair.target.kind,
                    },
                    "relation": pair.relation,
                }
                for pair in pairs
            ],
            UNACCOUNTED_KEY: unaccounted_section(
                zip(sources, left, strict=True),
                zip(targets, right, strict=True),
                paths,
            ),
        }


__all__ = ["CiError"]
