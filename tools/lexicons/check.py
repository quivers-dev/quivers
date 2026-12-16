"""Check that the published lexicons are the repository's.

Usage::

    python -m tools.lexicons.check [--account at://quivers.dev]

It resolves each authority's ``_lexicon`` TXT record, confirms it names the
publishing account's DID, reads every schema record, and compares it with its
file. A scheduled CI job runs it and fails on drift: a missing or wrong TXT
record, a missing record, or a record that differs from its file. The
evolution rules are checked by ``tools/lexicons/evolution.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import didactic.api as dx
import dns.exception
import dns.resolver

from quivers.packages.atindex import connect_repository
from quivers.packages.atrepo import RecordRepository
from quivers.packages.index import PackageIndexError
from tools.lexicons.evolution import (
    ROOT,
    Document,
    authority,
    read_tree,
    txt_name,
)
from tools.lexicons.publish import (
    ACCOUNT,
    SCHEMA_COLLECTION,
    published_document,
)

type TxtResolver = Callable[[str], tuple[str, ...]]
"""Reads the TXT strings published at a DNS name (none when it has none)."""


class Drift(dx.Model):
    """One way the published lexicons disagree with the repository.

    Attributes
    ----------
    subject : str
        The NSID, or the TXT record's name.
    problem : str
        What disagrees.
    """

    subject: str
    problem: str


def resolve_txt(name: str) -> tuple[str, ...]:
    """The TXT strings at a DNS name, through dnspython.

    Parameters
    ----------
    name : str
        The DNS name.

    Returns
    -------
    tuple[str, ...]
        Each TXT record's strings, joined; empty when the name has no TXT
        record or does not exist.
    """
    try:
        answer = dns.resolver.resolve(name, "TXT")
    except dns.resolver.NXDOMAIN, dns.resolver.NoAnswer:
        return ()
    except dns.exception.DNSException as error:
        raise PackageIndexError(f"{name}: {error}") from error
    return tuple(
        b"".join(record.strings).decode("utf-8")  # pyright: ignore[reportAttributeAccessIssue]
        for record in answer
    )


def published_drift(
    repository: RecordRepository,
    tree: dict[str, Document],
    resolver: TxtResolver,
) -> tuple[Drift, ...]:
    """Every disagreement between the published lexicons and a tree.

    Parameters
    ----------
    repository : RecordRepository
        The publishing account's repository.
    tree : dict[str, Document]
        The lexicons by NSID.
    resolver : TxtResolver
        How TXT records are read.

    Returns
    -------
    tuple[Drift, ...]
        The disagreements; empty when everything is published as it is in
        the tree.

    Raises
    ------
    PackageIndexError
        If a DNS lookup fails for a reason other than a missing record.
    """
    drift: list[Drift] = []
    expected = f"did={repository.did}"
    for name in sorted({txt_name(authority(nsid)) for nsid in tree}):
        values = resolver(name)
        if expected not in values:
            found = ", ".join(values) or "no TXT record"
            drift.append(
                Drift(subject=name, problem=f"expected {expected}, found {found}")
            )
    for nsid, document in sorted(tree.items()):
        stored = repository.get_record(SCHEMA_COLLECTION, nsid)
        if stored is None:
            drift.append(Drift(subject=nsid, problem="no schema record is published"))
            continue
        try:
            published = published_document(stored.value)
        except PackageIndexError as error:
            drift.append(Drift(subject=nsid, problem=str(error)))
            continue
        if json.dumps(published, sort_keys=True) != json.dumps(
            document, sort_keys=True
        ):
            drift.append(
                Drift(
                    subject=nsid, problem="the published record differs from the file"
                )
            )
    return tuple(drift)


def main(
    argv: Sequence[str] | None = None, *, resolver: TxtResolver = resolve_txt
) -> int:
    """Compare the published lexicons with the tree.

    Parameters
    ----------
    argv : Sequence[str] | None
        The arguments; ``sys.argv[1:]`` when ``None``.
    resolver : TxtResolver
        How TXT records are read.

    Returns
    -------
    int
        0 when everything is published as in the tree, 1 on drift or when
        the account cannot be read.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="the lexicon tree")
    parser.add_argument("--account", default=ACCOUNT, help="the publishing account")
    arguments = parser.parse_args(argv)
    tree = read_tree(arguments.root)
    try:
        repository = connect_repository(arguments.account)
        drift = published_drift(repository, tree, resolver)
    except PackageIndexError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for item in drift:
        print(f"drift: {item.subject}: {item.problem}", file=sys.stderr)
    if not drift:
        print(f"{len(tree)} lexicons published as in {arguments.root}")
    return 1 if drift else 0


__all__ = [
    "Drift",
    "TxtResolver",
    "main",
    "published_drift",
    "resolve_txt",
]

if __name__ == "__main__":
    sys.exit(main())
