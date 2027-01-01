"""The argument parser of ``qvr records``.

The command is `quivers.cli.records`; its parser lives apart so building the
``qvr`` parser imports nothing of the package layer.
"""

from __future__ import annotations

import argparse

_PACKAGE = "@PUBLISHER/[WORKSPACE/]NAME"


def _plan_arguments(command: argparse.ArgumentParser) -> None:
    """Add the options of a command that makes a plan.

    Parameters
    ----------
    command : argparse.ArgumentParser
        The command.
    """
    command.add_argument(
        "--plan",
        metavar="FILE",
        help="Write the plan here, for qvr records apply. Required without --dry-run.",
    )
    command.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the writes the plan would make and write no file.",
    )
    command.add_argument(
        "--referrer",
        dest="referrers",
        metavar="ACCOUNT",
        action="append",
        default=[],
        help="Another account whose records may name the changed ones; read along "
        "with the index (repeatable).",
    )
    _index_argument(command, "An index whose records may name the changed ones")


def _index_argument(command: argparse.ArgumentParser, role: str) -> None:
    """Add ``--index``.

    Parameters
    ----------
    command : argparse.ArgumentParser
        The command.
    role : str
        What the command reads the index for.
    """
    command.add_argument(
        "--index", metavar="at://INDEX", help=f"{role} (default: the Quivers index)."
    )


def add_records_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add ``qvr records`` to the ``qvr`` argument parser.

    Parameters
    ----------
    sub : argparse._SubParsersAction
        The ``qvr`` subcommand table.
    """
    command = sub.add_parser(
        "records",
        help="List, check, rename, and delete the Quivers records of accounts.",
        description="Work on the dev.quivers.* records accounts hold. list, check, "
        "rename, and delete read public records and need no sign-in; rename and "
        "delete only write a plan file, and apply alone writes records.",
    )
    actions = command.add_subparsers(dest="action", required=True)

    listing = actions.add_parser(
        "list",
        help="List every Quivers record of an account and the records each names.",
    )
    listing.add_argument(
        "accounts", nargs="+", metavar="ACCOUNT", help="A handle or DID."
    )
    listing.add_argument(
        "--json", action="store_true", help="Print the records as JSON, with CIDs."
    )

    check = actions.add_parser(
        "check",
        help="Check that the records of accounts are coherent.",
        description="Check that every Quivers record of the accounts is well formed, "
        "names records that exist at the CIDs it pins, and is of use: no grant of a "
        "name to nothing, no package or workspace without a release, no dependency "
        "nothing satisfies, no claim that is not established, no request that waits "
        "for nothing. Exits 1 on any finding; a note is not one.",
    )
    check.add_argument(
        "accounts", nargs="+", metavar="ACCOUNT", help="A handle or DID."
    )
    check.add_argument(
        "--staged",
        metavar="[@PUBLISHER/]WORKSPACE",
        action="append",
        default=[],
        help="A workspace being released, which may have no release yet and packages "
        "no release lists (repeatable).",
    )
    check.add_argument(
        "--build",
        action="store_true",
        help="Also fetch and build every version with the running Quivers.",
    )
    check.add_argument(
        "--cache",
        metavar="DIR",
        help="With --build: the git cache (default: the user cache).",
    )
    check.add_argument(
        "--json", action="store_true", help="Print the findings as JSON."
    )
    _index_argument(check, "The index whose attestations establish claims")

    rename = actions.add_parser(
        "rename",
        help="Plan to publish packages again under other names.",
        description="Plan the writes that rename packages of one account: the "
        "workspace record when there is none, each package with its versions, "
        "availability, and metadata, the workspace releases that list them, then "
        "the deletion of the old records. Claims, grants, requests, and the records "
        "of other accounts that name the old records are listed and left alone.",
    )
    rename.add_argument(
        "names",
        nargs="+",
        metavar=f"{_PACKAGE}[@VERSION] {_PACKAGE}",
        help="A package and its new name, for each package. With a version, that "
        "version alone is kept and the others are deleted. The package's own name "
        "stays the same.",
    )
    rename.add_argument(
        "--source",
        metavar="URL",
        default="",
        help="The repository of the workspace, for its record when it is created and "
        "for the packages' metadata.",
    )
    rename.add_argument(
        "--follow",
        nargs=2,
        metavar=("OLD", "NEW"),
        action="append",
        default=[],
        help=f"A package of another account that was renamed, {_PACKAGE} before and "
        "after; the written records name the new one (repeatable).",
    )
    _plan_arguments(rename)

    delete = actions.add_parser(
        "delete",
        help="Plan to delete records.",
        description="Plan to delete records of one account, each before the records "
        "it names. Refused while a record that stays names one that would go.",
    )
    delete.add_argument(
        "uris",
        nargs="+",
        metavar="AT-URI",
        help="A record of a dev.quivers collection.",
    )
    _plan_arguments(delete)

    apply = actions.add_parser(
        "apply",
        help="Make the writes of a plan, signed in as its account.",
        description="Make the writes of a reviewed plan. Nothing is written unless "
        "every record is as the plan found it. Each write requires the record's CID. "
        "After an interruption, the same command makes the writes that are left.",
    )
    apply.add_argument("plan", metavar="FILE", help="The plan.")
    apply.add_argument(
        "--backup",
        metavar="FILE",
        help="Where to keep the account's Quivers records, as JSON with each CID and "
        "value, before the first write (default: FILE with the suffix "
        ".backup.json).",
    )
    apply.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the records, print the writes that are left, and write nothing; "
        "needs no sign-in.",
    )


__all__ = ["add_records_parser"]
