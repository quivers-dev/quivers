"""``qvr records``: the Quivers records accounts hold.

``list`` prints them, ``check`` holds them against each other
(`quivers.packages.records`), ``rename`` and ``delete`` write a plan file, and
``apply`` makes a plan's writes (`quivers.packages.record_plans`). Only
``apply`` needs the account's session: the one of ``qvr login``, or the
``QVR_ATPROTO_*`` variables.

Exit status: 0 on success, 1 on a finding or a refusal, 2 on a malformed
invocation.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from quivers.packages import atindex
from quivers.packages.atlineage import ProvenanceView
from quivers.packages.atnames import (
    SCHEME,
    PackageName,
    package_uri,
    parse_package_reference,
    split_release_reference,
)
from quivers.packages.atrepo import JsonObject, JsonValue, actor_of
from quivers.packages.git import GitCache
from quivers.packages.manifest import DEFAULT_INDEX_URL
from quivers.packages.record_plans import (
    RecordPlan,
    PackageRename,
    apply_plan,
    parse_plan,
    plan_deletion,
    plan_rename,
    remaining_writes,
)
from quivers.packages.records import HeldRecord, check_records, read_account


class _UsageError(Exception):
    """Arguments the parser accepts one by one but that say nothing together."""


def _count(number: int, noun: str) -> str:
    """A number of things.

    Parameters
    ----------
    number : int
        How many.
    noun : str
        What, in the singular.

    Returns
    -------
    str
        The phrase.
    """
    return f"{number} {noun}" + ("" if number == 1 else "s")


def _listed(held: HeldRecord) -> JsonObject:
    """A record as ``list --json`` prints it.

    Parameters
    ----------
    held : HeldRecord
        The record.

    Returns
    -------
    JsonObject
        Its AT-URI, its CID, and the records it names.
    """
    names: list[JsonValue] = [
        {"uri": item.uri, "cid": item.cid} if item.cid else {"uri": item.uri}
        for item in held.references()
    ]
    return {"uri": held.uri(), "cid": held.record.cid, "names": names}


def _list(args: argparse.Namespace) -> int:
    """Print every record of the accounts, by collection.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0.
    """
    view = ProvenanceView()
    accounts = [read_account(actor, view) for actor in args.accounts]
    if args.json:
        document: list[JsonValue] = [
            {
                "did": account.did,
                "handle": account.handle,
                "records": [_listed(held) for held in account.records],
            }
            for account in accounts
        ]
        print(json.dumps(document, indent=2))
        return 0
    for account in accounts:
        print(
            f"{account.name()} ({account.did}): {_count(len(account.records), 'record')}"
        )
        for collection in dict.fromkeys(held.collection for held in account.records):
            chosen = [held for held in account.records if held.collection == collection]
            print(f"  {collection} ({len(chosen)})")
            for held in chosen:
                print(f"    {held.record.rkey}")
                for reference in held.references():
                    print(f"      names {reference.uri}")
    return 0


def _check(args: argparse.Namespace) -> int:
    """Print what is not coherent in the accounts' records.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        1 when there is a finding that is no note, else 0.

    Raises
    ------
    _UsageError
        If a cache is named without a build.
    """
    if args.cache and not args.build:
        raise _UsageError("--cache applies only to --build")
    cache = Path(args.cache) if args.cache else Path.home() / ".cache/quivers/packages"
    findings = check_records(
        args.accounts,
        index=args.index or DEFAULT_INDEX_URL,
        staged=args.staged,
        build=GitCache(cache) if args.build else None,
    )
    wrong = sum(not item.note for item in findings)
    if args.json:
        document: list[JsonValue] = [
            {
                "code": item.code,
                "uri": item.uri,
                "message": item.message,
                "note": item.note,
            }
            for item in findings
        ]
        print(json.dumps(document, indent=2))
        return int(wrong > 0)
    for item in findings:
        print(item.render())
    accounts = ", ".join(args.accounts)
    print(f"{accounts}: " + (_count(wrong, "finding") if wrong else "coherent"))
    return int(wrong > 0)


def _whole(text: str) -> tuple[str, PackageName]:
    """A package named with its publisher.

    Parameters
    ----------
    text : str
        ``@<publisher>/[<workspace>/]<name>``.

    Returns
    -------
    tuple[str, PackageName]
        The publisher's handle or DID, and the package.

    Raises
    ------
    _UsageError
        If the reference names no publisher.
    """
    actor, name = parse_package_reference(text)
    if not actor:
        raise _UsageError(
            f"{text!r} names no publisher: write @<publisher>/[<workspace>/]<name>"
        )
    return actor, name


def _write_plan(args: argparse.Namespace, make: Callable[[], RecordPlan]) -> int:
    """Make a plan, print it, and write its file.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.
    make : Callable[[], RecordPlan]
        Makes the plan.

    Returns
    -------
    int
        0.

    Raises
    ------
    _UsageError
        If no file is named and the writes are not only to be printed.
    """
    if args.plan is None and not args.dry_run:
        raise _UsageError("give --plan FILE, or --dry-run to print the writes alone")
    plan = make()
    for line in plan.lines():
        print(line)
    if args.dry_run:
        return 0
    Path(args.plan).write_text(plan.render(), encoding="utf-8")
    print(
        f"wrote {args.plan}, {_count(len(plan.writes), 'write')} for {plan.did}; review "
        f"it, then run qvr records apply {args.plan}"
    )
    return 0


def _readers(args: argparse.Namespace) -> Iterable[str]:
    """The accounts to read for records that name the changed ones.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    Iterable[str]
        The index and every ``--referrer``.
    """
    return (args.index or DEFAULT_INDEX_URL, *args.referrers)


def _rename(args: argparse.Namespace) -> int:
    """Plan to rename packages.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0.

    Raises
    ------
    _UsageError
        If the names are not in pairs or belong to several accounts.
    """
    if len(args.names) % 2:
        raise _UsageError("give each package and its new name, in pairs")
    view = ProvenanceView()
    owners: set[str] = set()
    renames: list[PackageRename] = []
    for before, after in zip(args.names[::2], args.names[1::2], strict=True):
        reference, version = split_release_reference(before)
        (old_actor, old), (new_actor, new) = _whole(reference), _whole(after)
        owners |= {view.repository(actor).did for actor in (old_actor, new_actor)}
        renames.append(PackageRename(old=old, new=new, version=version))
    if len(owners) != 1:
        raise _UsageError(
            "a rename stays in one account; a package moves to another with qvr "
            "provenance move"
        )

    def followed(text: str) -> str:
        """The AT-URI of a package another account renamed.

        Parameters
        ----------
        text : str
            The package, with its publisher.

        Returns
        -------
        str
            Its AT-URI.
        """
        actor, name = _whole(text)
        return package_uri(view.repository(actor).did, name)

    return _write_plan(
        args,
        lambda: plan_rename(
            owners.pop(),
            renames,
            source=args.source,
            follow={followed(old): followed(new) for old, new in args.follow},
            readers=_readers(args),
            view=view,
        ),
    )


def _delete(args: argparse.Namespace) -> int:
    """Plan to delete records.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0.
    """
    return _write_plan(args, lambda: plan_deletion(args.uris, readers=_readers(args)))


def _apply(args: argparse.Namespace) -> int:
    """Make the writes of a plan.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0.
    """
    file = Path(args.plan)
    plan = parse_plan(file.read_text(encoding="utf-8"), where=args.plan)
    url = f"{SCHEME}{actor_of(f'{SCHEME}{plan.did}')}"
    if args.dry_run:
        left, _cids = remaining_writes(
            plan, atindex.connect_repository(url), ProvenanceView()
        )
        for write in left:
            print(write.render())
        print(f"{_count(len(left), 'write')} left of {len(plan.writes)}; wrote nothing")
        return 0
    backup = Path(args.backup) if args.backup else file.with_suffix(".backup.json")
    made = apply_plan(
        plan,
        atindex.connect_owned_repository(url),
        backup=backup,
        report=lambda line: print(line, flush=True),
    )
    print(f"made {_count(made, 'write')} of {len(plan.writes)}")
    return 0


_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "list": _list,
    "check": _check,
    "rename": _rename,
    "delete": _delete,
    "apply": _apply,
}


def main(args: argparse.Namespace) -> int:
    """Run one ``qvr records`` command.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments; ``args.action`` names the command.

    Returns
    -------
    int
        The exit status.
    """
    try:
        return _COMMANDS[str(args.action)](args)
    except _UsageError as error:
        print(f"qvr records {args.action}: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"qvr records {args.action}: {error}", file=sys.stderr)
        return 1


__all__: list[str] = []
