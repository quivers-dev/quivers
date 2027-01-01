"""Plans that rename and delete an account's records, and their application.

A package's name is its record's key, so a package is renamed by writing its
records again under the new name and deleting the old ones. `plan_rename` finds
everything that has to be written again: the package, the versions kept, their
availability and metadata records, and the workspace releases that list them.
`plan_deletion` orders deletions. Both only read, and give a `RecordPlan`: the
writes in order, each with the CID the record has now, or with its absence.
A reviewed plan is applied by `apply_plan`, which writes nothing unless every
record is as the plan found it, keeps a copy of every record it would change,
and may be run again after an interruption.

A strong reference to a record the plan writes has no CID yet. The plan writes
it with a null ``cid``, and applying the plan puts in the CID the repository
gave the record.

Provenance claims are never written again: a claim speaks of the records it
pins, so its author makes it again. They, and the records of other accounts,
are listed as referrers, with the account that must act.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.packages.atlineage import ProvenanceView
from quivers.packages.atnames import (
    ATTESTATION_COLLECTION,
    COLLECTION,
    DERIVATION_COLLECTION,
    ENDORSEMENT_COLLECTION,
    ENTRY_COLLECTION,
    METADATA_COLLECTION,
    PACKAGE_COLLECTION,
    PROFILE_COLLECTION,
    REQUEST_COLLECTION,
    REVOCATION_COLLECTION,
    SCHEME,
    SUCCESSION_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    WORKSPACE_ENTRY_COLLECTION,
    WORKSPACE_METADATA_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    WORKSPACE_REQUEST_COLLECTION,
    YANK_COLLECTION,
    PackageName,
    package_uri,
    split_package_uri,
    split_version_key,
)
from quivers.packages.atrepo import (
    JsonObject,
    JsonValue,
    RecordRepository,
    StoredRecord,
)
from quivers.packages.atworkspace import workspace_record, workspace_uri
from quivers.packages.lineage import collection_of, did_of, rkey_of
from quivers.packages.records import (
    HeldRecord,
    RecordReference,
    quivers_record,
    read_account,
    references,
    satisfies,
    shape_problem,
)
from quivers.packages.versions import Version, VersionError

type Action = Literal["create", "replace", "delete"]
"""What a write does to its record."""

ACTIONS: tuple[Action, ...] = ("create", "replace", "delete")
"""Every action, in the order a plan takes them."""

_DELETION_ORDER: tuple[str, ...] = (
    REVOCATION_COLLECTION,
    ENDORSEMENT_COLLECTION,
    ATTESTATION_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    DERIVATION_COLLECTION,
    SUCCESSION_COLLECTION,
    REQUEST_COLLECTION,
    WORKSPACE_REQUEST_COLLECTION,
    ENTRY_COLLECTION,
    WORKSPACE_ENTRY_COLLECTION,
    YANK_COLLECTION,
    METADATA_COLLECTION,
    WORKSPACE_METADATA_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    COLLECTION,
    PACKAGE_COLLECTION,
    WORKSPACE_COLLECTION,
    PROFILE_COLLECTION,
)
"""The collections with every record before the records it names."""

_UNWRITTEN = "a CID the repository will give"
"""Stands for the CID of a planned record when the plan checks a value's shape."""


class RecordPlanError(ValueError):
    """A plan that cannot be made, read, or applied."""


class RecordWrite(dx.Model):
    """One write of a plan.

    Parameters
    ----------
    action : Action
        What it does.
    uri : str
        The record's AT-URI.
    cid : str
        The CID of the record it replaces or deletes; empty for a record it
        creates, which must not exist.
    value : JsonValue
        The value it writes, with a null ``cid`` in each strong reference to a
        record the plan writes earlier; ``None`` for a deletion.
    """

    action: Action
    uri: str
    cid: str = ""
    value: JsonValue = None

    def render(self) -> str:
        """The write as one line.

        Returns
        -------
        str
            The action, the record, and the CID it has now.
        """
        return f"{self.action} {self.uri}" + (f" ({self.cid})" if self.cid else "")


class Referrer(dx.Model):
    """A record a plan leaves naming a record that the plan deletes.

    Parameters
    ----------
    uri : str
        The record's AT-URI; its account must delete it or write it again.
    names : tuple[str, ...]
        The deleted records it names.
    """

    uri: str
    names: tuple[str, ...]

    def render(self, did: str) -> str:
        """The referrer as one line.

        Parameters
        ----------
        did : str
            The account the plan is for.

        Returns
        -------
        str
            The record, what it names, and the account when it is another.
        """
        owner = did_of(self.uri)
        act = "" if owner == did else f", for {owner} to change"
        return f"{self.uri} names {', '.join(self.names)}{act}"


class RecordPlan(dx.Model):
    """The writes that change one account's records, in order.

    Parameters
    ----------
    did : str
        The account.
    writes : tuple[RecordWrite, ...]
        The writes.
    referrers : tuple[Referrer, ...]
        The records that name a deleted record afterwards.
    """

    did: str
    writes: tuple[RecordWrite, ...]
    referrers: tuple[Referrer, ...] = ()

    def lines(self) -> tuple[str, ...]:
        """The plan as its commands print it.

        Returns
        -------
        tuple[str, ...]
            One line per write and per referrer.
        """
        return (
            *(write.render() for write in self.writes),
            *(f"left: {item.render(self.did)}" for item in self.referrers),
        )

    def render(self) -> str:
        """The plan as a file's text.

        Returns
        -------
        str
            Indented JSON, which `parse_plan` reads back.
        """
        writes: list[JsonValue] = []
        for write in self.writes:
            row: JsonObject = {"action": write.action, "uri": write.uri}
            if write.cid:
                row["cid"] = write.cid
            if write.action != "delete":
                row["value"] = write.value
            writes.append(row)
        document: JsonObject = {
            "account": self.did,
            "writes": writes,
            "referrers": [
                {"uri": item.uri, "names": list(item.names)} for item in self.referrers
            ],
        }
        return json.dumps(document, indent=2) + "\n"


def _table(value: JsonValue, where: str, allowed: set[str]) -> dict[str, JsonValue]:
    """A JSON object with known keys.

    Parameters
    ----------
    value : JsonValue
        The value.
    where : str
        Its place, for messages.
    allowed : set[str]
        The keys it may have.

    Returns
    -------
    dict[str, JsonValue]
        The object.

    Raises
    ------
    RecordPlanError
        If it is no object or has another key.
    """
    if not isinstance(value, dict):
        raise RecordPlanError(f"{where} is not a JSON object")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise RecordPlanError(f"{where} has unknown keys: {', '.join(unknown)}")
    return value


def _string(table: Mapping[str, JsonValue], key: str, where: str) -> str:
    """A nonempty string field.

    Parameters
    ----------
    table : Mapping[str, JsonValue]
        The object.
    key : str
        The field.
    where : str
        Its place, for messages.

    Returns
    -------
    str
        The string.

    Raises
    ------
    RecordPlanError
        If the field is absent, empty, or no string.
    """
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise RecordPlanError(f"{where} needs {key}, a nonempty string")
    return value


def _rows(table: Mapping[str, JsonValue], key: str, where: str) -> list[JsonValue]:
    """An array field.

    Parameters
    ----------
    table : Mapping[str, JsonValue]
        The object.
    key : str
        The field.
    where : str
        Its place, for messages.

    Returns
    -------
    list[JsonValue]
        The array.

    Raises
    ------
    RecordPlanError
        If the field is no array.
    """
    value = table.get(key)
    if not isinstance(value, list):
        raise RecordPlanError(f"{where} needs {key}, an array")
    return value


def parse_plan(text: str, *, where: str) -> RecordPlan:
    """Read a plan file.

    Parameters
    ----------
    text : str
        The file's text.
    where : str
        Its path, for messages.

    Returns
    -------
    RecordPlan
        The plan.

    Raises
    ------
    RecordPlanError
        If the text is not a plan, a write concerns another account or no
        Quivers record, or two writes concern one record.
    """
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise RecordPlanError(f"{where}: {error}") from error
    table = _table(document, where, {"account", "writes", "referrers"})
    did = _string(table, "account", where)
    writes: list[RecordWrite] = []
    for index, item in enumerate(_rows(table, "writes", where)):
        place = f"{where}: writes[{index}]"
        row = _table(item, place, {"action", "uri", "cid", "value"})
        uri = _string(row, "uri", place)
        action: Action | None = next(
            (kind for kind in ACTIONS if kind == row.get("action")), None
        )
        if action is None:
            raise RecordPlanError(f"{place}: action must be {', '.join(ACTIONS)}")
        if not quivers_record(uri) or did_of(uri) != did:
            raise RecordPlanError(f"{place}: {uri} is no Quivers record of {did}")
        if (action == "create") == ("cid" in row):
            raise RecordPlanError(
                f"{place}: a replaced or deleted record has its cid, a created one none"
            )
        if (action == "delete") == isinstance(row.get("value"), dict):
            raise RecordPlanError(
                f"{place}: a created or replaced record has a value, a deleted one none"
            )
        writes.append(
            RecordWrite(
                action=action,
                uri=uri,
                cid="" if action == "create" else _string(row, "cid", place),
                value=row.get("value"),
            )
        )
    if len({write.uri for write in writes}) != len(writes):
        raise RecordPlanError(f"{where}: two writes concern one record")
    referrers: list[Referrer] = []
    for index, item in enumerate(_rows(table, "referrers", where)):
        place = f"{where}: referrers[{index}]"
        row = _table(item, place, {"uri", "names"})
        names = [name for name in _rows(row, "names", place) if isinstance(name, str)]
        referrers.append(Referrer(uri=_string(row, "uri", place), names=tuple(names)))
    return RecordPlan(did=did, writes=tuple(writes), referrers=tuple(referrers))


# -- planning -------------------------------------------------------------------


class PackageRename(dx.Model):
    """A package to rename.

    Parameters
    ----------
    old : PackageName
        The name it is published under.
    new : PackageName
        The name it gets, whose own part is the same.
    version : str
        The one version to keep; empty to keep all. The others are deleted.
    """

    old: PackageName
    new: PackageName
    version: str = ""


def _remapped(value: JsonValue, moved: Mapping[str, str]) -> JsonValue:
    """A value whose references follow renamed records.

    Parameters
    ----------
    value : JsonValue
        The value.
    moved : Mapping[str, str]
        Each renamed record's new AT-URI, by its old one.

    Returns
    -------
    JsonValue
        The value; a strong reference to a renamed record has a null ``cid``.
    """
    if isinstance(value, str):
        return moved.get(value, value)
    if isinstance(value, Mapping):
        uri = value.get("uri")
        if "cid" in value and isinstance(uri, str) and uri in moved:
            return {**value, "uri": moved[uri], "cid": None}
        return {key: _remapped(item, moved) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_remapped(item, moved) for item in value]
    return value


def _resolved(value: JsonValue, cids: Mapping[str, str]) -> JsonValue:
    """A value with the CIDs of the records written for it.

    Parameters
    ----------
    value : JsonValue
        The value.
    cids : Mapping[str, str]
        The written records' CIDs, by AT-URI.

    Returns
    -------
    JsonValue
        The value; a reference to a record not written yet keeps its null
        ``cid``.
    """
    if isinstance(value, Mapping):
        uri = value.get("uri")
        if "cid" in value and value["cid"] is None and isinstance(uri, str):
            return {**value, "cid": cids.get(uri)}
        return {key: _resolved(item, cids) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_resolved(item, cids) for item in value]
    return value


def _named(value: JsonValue) -> tuple[RecordReference, ...]:
    """The records a planned value names, those without a CID included.

    Parameters
    ----------
    value : JsonValue
        The value.

    Returns
    -------
    tuple[RecordReference, ...]
        The references.
    """
    pending = _pending(value)
    return references(_resolved(value, dict.fromkeys(pending, _UNWRITTEN)))


def _pending(value: JsonValue) -> tuple[str, ...]:
    """The records a value pins without a CID.

    Parameters
    ----------
    value : JsonValue
        The value.

    Returns
    -------
    tuple[str, ...]
        Their AT-URIs.
    """
    if isinstance(value, Mapping):
        uri = value.get("uri")
        if "cid" in value and value["cid"] is None and isinstance(uri, str):
            return (uri,)
        return tuple(uri for item in value.values() for uri in _pending(item))
    if isinstance(value, list | tuple):
        return tuple(uri for item in value for uri in _pending(item))
    return ()


def _checked(write: RecordWrite) -> RecordWrite:
    """Refuse a planned value its collection cannot hold.

    Parameters
    ----------
    write : RecordWrite
        The write.

    Returns
    -------
    RecordWrite
        The write.

    Raises
    ------
    RecordPlanError
        If the value is malformed.
    """
    value = _resolved(write.value, dict.fromkeys(_pending(write.value), _UNWRITTEN))
    record = StoredRecord(rkey=rkey_of(write.uri), cid="", value=value)
    problem = shape_problem(
        HeldRecord(
            did=did_of(write.uri), collection=collection_of(write.uri), record=record
        )
    )
    if problem:
        raise RecordPlanError(f"{write.uri} cannot be written: {problem}")
    return write


def _read(
    did: str, readers: Iterable[str], view: ProvenanceView
) -> dict[str, HeldRecord]:
    """The records of an account and of the accounts that may name them.

    Parameters
    ----------
    did : str
        The account.
    readers : Iterable[str]
        The other accounts.
    view : ProvenanceView
        Reads the records.

    Returns
    -------
    dict[str, HeldRecord]
        The records, by AT-URI.
    """
    return {
        held.uri(): held
        for actor in (did, *readers)
        for held in read_account(actor, view).records
    }


def _referrers(
    records: Mapping[str, HeldRecord], deleted: set[str], written: set[str]
) -> tuple[Referrer, ...]:
    """The records that name a deleted record after a plan.

    Parameters
    ----------
    records : Mapping[str, HeldRecord]
        The records read.
    deleted : set[str]
        The AT-URIs the plan deletes.
    written : set[str]
        The AT-URIs it replaces.

    Returns
    -------
    tuple[Referrer, ...]
        The referrers, by AT-URI.
    """
    found: list[Referrer] = []
    for uri, held in sorted(records.items()):
        if uri in deleted or uri in written:
            continue
        names = {item.uri for item in held.references()} & deleted
        if names:
            found.append(Referrer(uri=uri, names=tuple(sorted(names))))
    return tuple(found)


def _deletions(
    records: Mapping[str, HeldRecord], uris: Iterable[str]
) -> tuple[RecordWrite, ...]:
    """Deletions, of each record before the records it names.

    Parameters
    ----------
    records : Mapping[str, HeldRecord]
        The records, by AT-URI.
    uris : Iterable[str]
        The records to delete. One of an undefined collection goes first.

    Returns
    -------
    tuple[RecordWrite, ...]
        The writes.
    """
    rank = {collection: place for place, collection in enumerate(_DELETION_ORDER)}
    return tuple(
        RecordWrite(action="delete", uri=uri, cid=records[uri].record.cid)
        for uri in sorted(
            set(uris), key=lambda uri: (rank.get(collection_of(uri), -1), uri)
        )
    )


def plan_rename(
    publisher: str,
    renames: Sequence[PackageRename],
    *,
    source: str = "",
    follow: Mapping[str, str] | None = None,
    readers: Iterable[str] = (),
    view: ProvenanceView | None = None,
) -> RecordPlan:
    """Plan to rename packages of one account.

    Parameters
    ----------
    publisher : str
        The account's handle or DID.
    renames : Sequence[PackageRename]
        The packages. Two that depend on each other are renamed in one plan.
    source : str
        The repository of the workspace, for the workspace record when the plan
        creates it, and for the metadata of the renamed packages. Required in
        the first case; the metadata keeps its source when empty.
    follow : Mapping[str, str] | None
        Packages of other accounts that were renamed, the new AT-URI by the
        old one: the written records name the new ones.
    readers : Iterable[str]
        Other accounts whose records may name the renamed packages.
    view : ProvenanceView | None
        Reads the records; a fresh one when omitted.

    Returns
    -------
    RecordPlan
        The plan.

    Raises
    ------
    RecordPlanError
        If a package or its kept version is missing, a new name is taken or has
        another own part, a workspace to create has no source, or a record
        would be malformed.
    PackageIndexError
        If an account cannot be read.
    """
    view = ProvenanceView() if view is None else view
    did = view.repository(publisher.removeprefix("@")).did
    records = _read(did, readers, view)
    moved = dict(follow or {})
    values: dict[str, str] = {}
    deleted: set[str] = set()
    for rename in renames:
        old, new = package_uri(did, rename.old), package_uri(did, rename.new)
        if old not in records:
            raise RecordPlanError(f"{old} does not exist")
        if rename.old.member != rename.new.member:
            raise RecordPlanError(
                f"{rename.old.render()} cannot become {rename.new.render()}: its "
                "modules begin with its own name, which a rename keeps"
            )
        if rename.version:
            _require_version(records, did, rename)
        moved[old] = new
        for uri in _records_of(records, did, rename.old):
            deleted.add(uri)
            key = rkey_of(uri).removeprefix(rename.old.key())
            if not rename.version or key in ("", f":{rename.version}"):
                target = f"{SCHEME}{did}/{collection_of(uri)}/{rename.new.key()}{key}"
                if target in records:
                    raise RecordPlanError(f"{target} exists already")
                moved[uri], values[target] = target, uri
    writes = [
        _created_workspace(did, name, source)
        for name in sorted({rename.new.workspace for rename in renames})
        if name and workspace_uri(did, name) not in records
    ]
    order = (PACKAGE_COLLECTION, COLLECTION, YANK_COLLECTION, METADATA_COLLECTION)
    for collection in order:
        for target, uri in sorted(values.items()):
            if collection_of(target) != collection:
                continue
            value = _remapped(records[uri].record.value, moved)
            if not isinstance(value, dict):
                raise RecordPlanError(f"{uri} is not a JSON object")
            if collection == PACKAGE_COLLECTION:
                name = split_package_uri(target)[1]
                value.pop("workspace", None)
                if name.workspace:
                    value["workspace"] = workspace_uri(did, name.workspace)
            if collection == METADATA_COLLECTION and source:
                value["source"] = source
            writes.append(RecordWrite(action="create", uri=target, value=value))
    replaced = {
        uri: held
        for uri, held in records.items()
        if did_of(uri) == did
        and held.collection == WORKSPACE_RELEASE_COLLECTION
        and {item.uri for item in held.references()} & set(moved)
    }
    writes += [
        RecordWrite(
            action="replace",
            uri=uri,
            cid=held.record.cid,
            value=_remapped(held.record.value, moved),
        )
        for uri, held in sorted(replaced.items())
    ]
    for write in writes:
        gone = sorted({item.uri for item in _named(write.value)} & deleted)
        if gone:
            raise RecordPlanError(
                f"{write.uri} would name {', '.join(gone)}, which the plan deletes; "
                "keep every version"
            )
    return RecordPlan(
        did=did,
        writes=(*map(_checked, writes), *_deletions(records, deleted)),
        referrers=_referrers(records, deleted, set(replaced)),
    )


def _require_version(
    records: Mapping[str, HeldRecord], did: str, rename: PackageRename
) -> None:
    """Refuse to keep a version a package does not have.

    Parameters
    ----------
    records : Mapping[str, HeldRecord]
        The records.
    did : str
        The account.
    rename : PackageRename
        The rename.

    Raises
    ------
    RecordPlanError
        If the version is malformed or not published.
    """
    try:
        version = Version.parse(rename.version).render()
    except VersionError as error:
        raise RecordPlanError(str(error)) from error
    uri = f"{SCHEME}{did}/{COLLECTION}/{rename.old.key()}:{version}"
    if uri not in records:
        raise RecordPlanError(f"{uri} does not exist")


def _records_of(
    records: Mapping[str, HeldRecord], did: str, name: PackageName
) -> tuple[str, ...]:
    """The records an account keeps under a package's name.

    Parameters
    ----------
    records : Mapping[str, HeldRecord]
        The records.
    did : str
        The account.
    name : PackageName
        The package.

    Returns
    -------
    tuple[str, ...]
        The AT-URIs of the package, its versions, and their availability and
        metadata records.
    """
    keyed = (PACKAGE_COLLECTION, COLLECTION, YANK_COLLECTION, METADATA_COLLECTION)
    return tuple(
        uri
        for uri, held in records.items()
        if held.did == did
        and held.collection in keyed
        and held.record.rkey.partition(":")[0] == name.key()
    )


def _created_workspace(did: str, name: str, source: str) -> RecordWrite:
    """Write the workspace record a renamed package belongs to.

    Parameters
    ----------
    did : str
        The account.
    name : str
        The workspace.
    source : str
        Its repository.

    Returns
    -------
    RecordWrite
        The write.

    Raises
    ------
    RecordPlanError
        If the source is empty.
    """
    uri = workspace_uri(did, name)
    if not source:
        raise RecordPlanError(
            f"{uri} does not exist; name its repository with a source"
        )
    return RecordWrite(action="create", uri=uri, value=workspace_record(name, source))


def plan_deletion(
    uris: Sequence[str],
    *,
    readers: Iterable[str] = (),
    view: ProvenanceView | None = None,
) -> RecordPlan:
    """Plan to delete records of one account.

    Parameters
    ----------
    uris : Sequence[str]
        The records' AT-URIs.
    readers : Iterable[str]
        Other accounts whose records may name them.
    view : ProvenanceView | None
        Reads the records; a fresh one when omitted.

    Returns
    -------
    RecordPlan
        The plan.

    Raises
    ------
    RecordPlanError
        If a record is missing, two belong to different accounts, a record that
        stays names one that goes, or a version that stays depends on a package
        that no remaining version satisfies.
    PackageIndexError
        If an account cannot be read.
    """
    for uri in uris:
        if not quivers_record(uri):
            raise RecordPlanError(f"{uri!r} is not the AT-URI of a Quivers record")
    owners = sorted({did_of(uri) for uri in uris})
    if len(owners) != 1:
        raise RecordPlanError(
            f"a plan concerns one account, but the records belong to {', '.join(owners)}"
        )
    view = ProvenanceView() if view is None else view
    records = _read(owners[0], readers, view)
    missing = sorted(set(uris) - set(records))
    if missing:
        raise RecordPlanError(f"{', '.join(missing)}: no such record")
    deleted = set(uris)
    lines = [
        item.render(owners[0]) for item in _referrers(records, deleted, set())
    ] + _unsatisfied(records, deleted)
    if lines:
        raise RecordPlanError(
            "records that stay need records that would go:\n  " + "\n  ".join(lines)
        )
    return RecordPlan(did=owners[0], writes=_deletions(records, deleted))


def _version_of(held: HeldRecord) -> tuple[str, Version] | None:
    """The package and the version a version record's key names.

    Parameters
    ----------
    held : HeldRecord
        The record.

    Returns
    -------
    tuple[str, Version] | None
        The package's AT-URI and the version; ``None`` for a record of another
        collection, or one whose key names neither.
    """
    if held.collection != COLLECTION:
        return None
    try:
        name, text = split_version_key(held.record.rkey)
        return package_uri(held.did, name), Version.parse(text)
    except ValueError:
        return None


def _unsatisfied(records: Mapping[str, HeldRecord], deleted: set[str]) -> list[str]:
    """The dependencies that deleting some versions leaves without a version.

    Parameters
    ----------
    records : Mapping[str, HeldRecord]
        The records read.
    deleted : set[str]
        The AT-URIs to delete.

    Returns
    -------
    list[str]
        One line per dependency of a version that stays.
    """
    left: dict[str, list[Version]] = {}
    packages: set[str] = set()
    for uri, held in records.items():
        named = _version_of(held)
        if named is None:
            continue
        package, version = named
        if uri in deleted:
            packages.add(package)
        else:
            left.setdefault(package, []).append(version)
    lines: list[str] = []
    for uri, held in sorted(records.items()):
        value = held.record.value
        if (
            held.collection != COLLECTION
            or uri in deleted
            or not isinstance(value, Mapping)
        ):
            continue
        dependencies = value.get("dependencies")
        if not isinstance(dependencies, list | tuple):
            continue
        for item in dependencies:
            if not isinstance(item, Mapping):
                continue
            needed, minimum = item.get("package"), item.get("minimum")
            if (
                isinstance(needed, str)
                and isinstance(minimum, str)
                and needed in packages
                and not any(
                    satisfies(version, Version.parse(minimum))
                    for version in left.get(needed, ())
                )
            ):
                lines.append(f"{uri} needs {needed} at {minimum} or above")
    return lines


# -- applying -------------------------------------------------------------------


def _canonical(value: JsonValue) -> str:
    """A value as text that equal values share.

    Parameters
    ----------
    value : JsonValue
        The value.

    Returns
    -------
    str
        The JSON text, with sorted keys.
    """
    return json.dumps(value, sort_keys=True)


def _stored(repository: RecordRepository, uri: str) -> StoredRecord | None:
    """The record at an AT-URI of a repository.

    Parameters
    ----------
    repository : RecordRepository
        The repository.
    uri : str
        The record's AT-URI.

    Returns
    -------
    StoredRecord | None
        The record, or ``None``.
    """
    return repository.get_record(collection_of(uri), rkey_of(uri))


def remaining_writes(
    plan: RecordPlan, repository: RecordRepository, view: ProvenanceView
) -> tuple[tuple[RecordWrite, ...], dict[str, str]]:
    """The writes of a plan that are still to be made.

    Parameters
    ----------
    plan : RecordPlan
        The plan.
    repository : RecordRepository
        The account's repository.
    view : ProvenanceView
        Reads the records the written ones pin.

    Returns
    -------
    tuple[tuple[RecordWrite, ...], dict[str, str]]
        The writes, in order, and the CIDs of the records written before.

    Raises
    ------
    RecordPlanError
        If a record is neither as the plan found it nor as the plan leaves it,
        or a written record pins one that has another CID.
    """
    if repository.did != plan.did:
        raise RecordPlanError(
            f"the plan is for {plan.did}, and the repository is {repository.did}'s"
        )
    left: list[RecordWrite] = []
    cids: dict[str, str] = {}
    problems: list[str] = []
    for write in plan.writes:
        found = _stored(repository, write.uri)
        cid = "" if found is None else found.cid
        value = _resolved(write.value, cids)
        if write.action == "delete":
            if found is not None and cid != write.cid:
                problems.append(f"{write.uri} is {cid}, not {write.cid}")
            elif found is not None:
                left.append(write)
            continue
        for reference in references(write.value):
            if reference.cid and view.cid(reference.uri) != reference.cid:
                problems.append(
                    f"{write.uri} would pin {reference.uri} at {reference.cid}, which "
                    "is not its CID"
                )
        if (
            found is not None
            and not _pending(value)
            and _canonical(found.value) == _canonical(value)
        ):
            cids[write.uri] = cid
        elif cid == write.cid:
            left.append(write)
        elif write.action == "create":
            problems.append(f"{write.uri} exists, as {cid}")
        else:
            problems.append(f"{write.uri} is {cid or 'gone'}, not {write.cid}")
    if problems:
        raise RecordPlanError(
            "the records are not as the plan found them, and nothing was written:\n  "
            + "\n  ".join(problems)
        )
    return tuple(left), cids


def write_backup(
    path: Path,
    plan: RecordPlan,
    left: Sequence[RecordWrite],
    repository: RecordRepository,
    view: ProvenanceView,
) -> bool:
    """Keep a copy of an account's Quivers records before a plan changes them.

    The copy is JSON: each record's AT-URI, CID, and value. Equal values have
    equal CIDs, so writing a value back under its key restores the record every
    reference pins. A CAR export of the repository would restore only as a whole,
    with the account's records of other applications.

    Parameters
    ----------
    path : Path
        The file. An existing one, which an interrupted run wrote, is kept when
        it has every record still to be changed.
    plan : RecordPlan
        The plan.
    left : Sequence[RecordWrite]
        The writes still to be made.
    repository : RecordRepository
        The account's repository.
    view : ProvenanceView
        Reads the records.

    Returns
    -------
    bool
        Whether the file was written.

    Raises
    ------
    RecordPlanError
        If the file exists and lacks a record the plan changes.
    """
    if path.exists():
        needed = {(write.uri, write.cid) for write in left if write.cid}
        try:
            written = json.loads(path.read_text(encoding="utf-8"))
            kept = {(row["uri"], row["cid"]) for row in written["records"]}
        except (ValueError, KeyError, TypeError) as error:
            raise RecordPlanError(f"{path} exists and is no backup") from error
        if not needed <= kept:
            raise RecordPlanError(
                f"{path} exists and lacks records this plan changes; name another file"
            )
        return False
    view.forget(repository.did)
    records: list[JsonValue] = [
        {"uri": held.uri(), "cid": held.record.cid, "value": held.record.value}
        for held in read_account(plan.did, view).records
    ]
    document: JsonObject = {"account": plan.did, "records": records}
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return True


def apply_plan(
    plan: RecordPlan,
    repository: RecordRepository,
    *,
    backup: Path,
    report: Callable[[str], None],
    view: ProvenanceView | None = None,
) -> int:
    """Make a plan's writes.

    Every record is checked before the first write, and each write requires the
    CID the plan names, so a record changed since is never overwritten. After an
    interruption the same plan makes the writes that are left.

    Parameters
    ----------
    plan : RecordPlan
        The plan.
    repository : RecordRepository
        The account's repository, signed in.
    backup : Path
        The file that keeps the account's records (`write_backup`).
    report : Callable[[str], None]
        Takes one line per write made.
    view : ProvenanceView | None
        Reads the records; a fresh one when omitted.

    Returns
    -------
    int
        The number of writes made.

    Raises
    ------
    RecordPlanError
        If the records are not as the plan found them, or the backup file is
        another one.
    PackageIndexError
        If a record cannot be read or written.
    """
    view = ProvenanceView() if view is None else view
    left, cids = remaining_writes(plan, repository, view)
    if not left:
        return 0
    if write_backup(backup, plan, left, repository, view):
        report(f"kept the account's records in {backup}")
    for write in left:
        collection, rkey = collection_of(write.uri), rkey_of(write.uri)
        if write.action == "delete":
            repository.delete_record(collection, rkey, swap_record=write.cid)
            report(write.render())
            continue
        value = _resolved(write.value, cids)
        assert isinstance(value, dict)
        unwritten = _pending(value)
        if unwritten:
            raise RecordPlanError(
                f"{write.uri} pins {', '.join(unwritten)}, which no earlier write of "
                "the plan makes"
            )
        stored = (
            repository.create_record(collection, rkey, value)
            if write.action == "create"
            else repository.put_record(collection, rkey, value, swap_record=write.cid)
        )
        cids[write.uri] = stored.cid
        report(write.render())
    return len(left)


__all__ = [
    "RecordPlan",
    "RecordPlanError",
    "RecordWrite",
    "Referrer",
    "PackageRename",
    "apply_plan",
    "parse_plan",
    "plan_deletion",
    "plan_rename",
]
