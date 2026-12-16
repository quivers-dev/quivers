"""Publish the repository's lexicons as ``com.atproto.lexicon.schema`` records.

Lexicon resolution finds a schema by its NSID: the authority's ``_lexicon``
TXT record names a DID, and that DID's repository holds a
``com.atproto.lexicon.schema`` record keyed by the NSID whose value is the
lexicon document. This tool writes one such record per file of
``lexicons/`` into the publishing account's repository, and prints the TXT
records each authority needs (one per authority: resolution is not
hierarchical).

A record is written only when its file differs from the published record,
and only when the change keeps atproto's evolution rules
(`tools.lexicons.evolution.evolution_problems`) against what is published:
a schema NSID names one evolving schema, so updating the record in place is
intended, and a change the rules forbid needs a new NSID instead.

Usage::

    python -m tools.lexicons.publish [--account at://quivers.dev] [--dry-run]

Writing signs in as the account with ``QVR_ATPROTO_IDENTIFIER`` and
``QVR_ATPROTO_APP_PASSWORD`` (an app password), or the session ``qvr login``
saved. ``--dry-run`` reads the published records and prints what would be
written, without signing in.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.packages.atindex import connect_owned_repository, connect_repository
from quivers.packages.atrepo import JsonObject, JsonValue, RecordRepository
from quivers.packages.index import PackageIndexError
from tools.lexicons.evolution import (
    ROOT,
    Document,
    Json,
    authority,
    evolution_problems,
    read_tree,
    txt_name,
)

SCHEMA_COLLECTION = "com.atproto.lexicon.schema"
"""The collection lexicon schema records live in."""

ACCOUNT = "at://quivers.dev"
"""The account the Quivers lexicons are published under."""

type Action = Literal["create", "update", "unchanged"]
"""What publishing does with one lexicon."""


class LexiconChange(dx.Model):
    """What publishing one lexicon does.

    Attributes
    ----------
    nsid : str
        The lexicon's NSID, the schema record's key.
    action : Action
        ``create`` (no record yet), ``update`` (the file differs from the
        record), or ``unchanged``.
    problems : tuple[str, ...]
        The evolution rules the change breaks against the published record;
        a change with problems is never written.
    """

    nsid: str
    action: Action
    problems: tuple[str, ...] = ()


class TxtRecord(dx.Model):
    """A DNS TXT record lexicon resolution needs.

    Attributes
    ----------
    name : str
        The record's name, ``_lexicon.<authority reversed>``.
    value : str
        ``did=<the publishing account's DID>``.
    """

    name: str
    value: str


def schema_record(document: Document) -> JsonObject:
    """A lexicon document as a schema record value.

    Parameters
    ----------
    document : Document
        The lexicon document.

    Returns
    -------
    JsonObject
        The document with ``$type`` set to ``com.atproto.lexicon.schema``.
    """
    value: JsonObject = {"$type": SCHEMA_COLLECTION}
    value.update(_json_object(document))
    return value


def _json_object(document: Document) -> JsonObject:
    return {key: _json(value) for key, value in document.items()}


def _json(value: Json | JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json(item) for item in value]
    return value


def published_document(value: JsonValue) -> Document:
    """The lexicon document a schema record holds.

    Parameters
    ----------
    value : JsonValue
        The record's value.

    Returns
    -------
    Document
        The value without ``$type``, arrays as lists.

    Raises
    ------
    PackageIndexError
        If the value is not a schema record.
    """
    if not isinstance(value, dict) or value.get("$type") != SCHEMA_COLLECTION:
        raise PackageIndexError(f"{value!r} is not a {SCHEMA_COLLECTION} record")
    plain = _json(value)
    assert isinstance(plain, dict)
    plain.pop("$type")
    return plain


def plan(
    repository: RecordRepository, tree: dict[str, Document]
) -> tuple[LexiconChange, ...]:
    """What publishing a lexicon tree into a repository does.

    Parameters
    ----------
    repository : RecordRepository
        The publishing account's repository.
    tree : dict[str, Document]
        The lexicons by NSID.

    Returns
    -------
    tuple[LexiconChange, ...]
        One change per lexicon, by NSID.

    Raises
    ------
    PackageIndexError
        If a published record is not a schema record.
    """
    changes: list[LexiconChange] = []
    for nsid, document in sorted(tree.items()):
        stored = repository.get_record(SCHEMA_COLLECTION, nsid)
        if stored is None:
            changes.append(LexiconChange(nsid=nsid, action="create"))
            continue
        published = published_document(stored.value)
        if published == _json(document):
            changes.append(LexiconChange(nsid=nsid, action="unchanged"))
            continue
        changes.append(
            LexiconChange(
                nsid=nsid,
                action="update",
                problems=evolution_problems(published, document),
            )
        )
    return tuple(changes)


def publish(
    repository: RecordRepository, tree: dict[str, Document]
) -> tuple[LexiconChange, ...]:
    """Write every created or updated lexicon's schema record.

    Parameters
    ----------
    repository : RecordRepository
        The publishing account's repository, signed in.
    tree : dict[str, Document]
        The lexicons by NSID.

    Returns
    -------
    tuple[LexiconChange, ...]
        The changes written, and the unchanged lexicons.

    Raises
    ------
    PackageIndexError
        If any change breaks the evolution rules (nothing is written then),
        or a record changed while it was written.
    """
    changes = plan(repository, tree)
    broken = [problem for change in changes for problem in change.problems]
    if broken:
        raise PackageIndexError(
            "refusing to publish lexicons that break the evolution rules:\n"
            + "\n".join(f"  {problem}" for problem in broken)
        )
    for change in changes:
        if change.action == "unchanged":
            continue
        value = schema_record(tree[change.nsid])
        if change.action == "create":
            repository.create_record(SCHEMA_COLLECTION, change.nsid, value)
            continue
        stored = repository.get_record(SCHEMA_COLLECTION, change.nsid)
        if stored is None:
            raise PackageIndexError(
                f"{change.nsid}: the schema record disappeared while publishing"
            )
        repository.put_record(
            SCHEMA_COLLECTION, change.nsid, value, swap_record=stored.cid
        )
    return changes


def txt_records(tree: dict[str, Document], did: str) -> tuple[TxtRecord, ...]:
    """The ``_lexicon`` TXT records the tree's authorities need.

    Parameters
    ----------
    tree : dict[str, Document]
        The lexicons by NSID.
    did : str
        The publishing account's DID.

    Returns
    -------
    tuple[TxtRecord, ...]
        One record per authority, by name.
    """
    names = sorted({txt_name(authority(nsid)) for nsid in tree})
    return tuple(TxtRecord(name=name, value=f"did={did}") for name in names)


def main(argv: Sequence[str] | None = None) -> int:
    """Publish the lexicons, or print what publishing would do.

    Parameters
    ----------
    argv : Sequence[str] | None
        The arguments; ``sys.argv[1:]`` when ``None``.

    Returns
    -------
    int
        0 on success, 1 when a change breaks the evolution rules or a
        repository refuses.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--account", default=ACCOUNT, help="the publishing account")
    parser.add_argument("--root", type=Path, default=ROOT, help="the lexicon tree")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the plan without writing"
    )
    arguments = parser.parse_args(argv)
    tree = read_tree(arguments.root)
    try:
        if arguments.dry_run:
            repository = connect_repository(arguments.account)
            changes = plan(repository, tree)
        else:
            repository = connect_owned_repository(arguments.account)
            changes = publish(repository, tree)
    except PackageIndexError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    verb = "would" if arguments.dry_run else ""
    status = 0
    for change in changes:
        if change.problems:
            status = 1
            for problem in change.problems:
                print(f"error: {problem}", file=sys.stderr)
            continue
        if change.action != "unchanged":
            print(" ".join(filter(None, [verb, change.action, change.nsid])))
    print(f"lexicon resolution needs these DNS TXT records ({repository.did}):")
    for record in txt_records(tree, repository.did):
        print(f'  {record.name} TXT "{record.value}"')
    return status


__all__ = [
    "ACCOUNT",
    "Action",
    "LexiconChange",
    "SCHEMA_COLLECTION",
    "TxtRecord",
    "main",
    "plan",
    "publish",
    "published_document",
    "schema_record",
    "txt_records",
]

if __name__ == "__main__":
    sys.exit(main())
