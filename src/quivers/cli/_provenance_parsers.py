"""The argument parser of ``qvr provenance``.

The command is `quivers.cli.provenance`; its parser lives apart so building
the ``qvr`` parser imports nothing of the package layer.
"""

from __future__ import annotations

import argparse

_KINDS = ("factored", "gathered", "merged")
_VERDICTS = ("attests", "disputes")
_FORMATS = ("text", "json", "prov-json")


def _common(command: argparse.ArgumentParser, *, writes: bool, trusts: bool) -> None:
    command.add_argument(
        "--json", action="store_true", help="Print the result as JSON."
    )
    if writes:
        command.add_argument(
            "--dry-run",
            action="store_true",
            help="Run every check and print what would be written, writing nothing.",
        )
    if trusts:
        command.add_argument(
            "--trust",
            action="append",
            default=[],
            metavar="at://INDEX",
            help="An index whose attestations count (repeatable; the Quivers "
            "index when omitted).",
        )
    command.add_argument(
        "--cache",
        metavar="DIR",
        help="The git cache releases are built through (default: the user cache).",
    )


def add_provenance_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add ``qvr provenance`` to the ``qvr`` argument parser.

    Parameters
    ----------
    sub : argparse._SubParsersAction
        The ``qvr`` subcommand table.
    """
    command = sub.add_parser(
        "provenance",
        help="Claim, endorse, verify, and show moves and derivations of packages.",
    )
    actions = command.add_subparsers(dest="action", required=True)

    move = actions.add_parser(
        "move",
        help="Claim that a package moved to the signed-in account, or to another "
        "workspace of it.",
    )
    move.add_argument(
        "name",
        metavar="[WORKSPACE/]NAME",
        help="The package as the signed-in account publishes it.",
    )
    move.add_argument(
        "--from",
        dest="source",
        required=True,
        metavar="@PREDECESSOR",
        help="The package moved from, @<publisher>/[<workspace>/]<name>, or "
        "@<publisher> alone when it had the same qualified name there. NAME itself "
        "stays the same.",
    )
    move.add_argument(
        "--republish",
        action="append",
        default=[],
        metavar="VERSION",
        help="A version the signed-in account republished, content-identical "
        "(repeatable).",
    )
    move.add_argument("--note", default="", help="A note for readers.")
    _common(move, writes=True, trusts=True)

    derive = actions.add_parser(
        "derive", help="Draft a derivation claim from source and target releases."
    )
    derive.add_argument(
        "--from",
        dest="sources",
        action="append",
        default=[],
        metavar="REL",
        help="A source release, @<publisher>/[<workspace>/]<name>@<version> or an "
        "AT-URI (repeatable).",
    )
    derive.add_argument(
        "--from-file",
        dest="files",
        action="append",
        default=[],
        metavar="GIT@COMMIT:PATH",
        help="A file at a commit the targets were derived from (repeatable).",
    )
    derive.add_argument(
        "--to",
        dest="targets",
        action="append",
        required=True,
        metavar="REL",
        help="A target release of the signed-in account, in the same form "
        "(repeatable).",
    )
    derive.add_argument("--draft", metavar="FILE", help="Write the draft claim here.")
    _common(derive, writes=False, trusts=False)

    publish = actions.add_parser(
        "publish", help="Check a derivation draft at source level and publish it."
    )
    publish.add_argument("draft", metavar="FILE")
    _common(publish, writes=True, trusts=True)

    workspace = actions.add_parser(
        "workspace", help="Claim how a workspace release came from its sources."
    )
    workspace.add_argument("--kind", required=True, choices=_KINDS)
    workspace.add_argument(
        "--from",
        dest="sources",
        action="append",
        required=True,
        metavar="REL",
        help="A source workspace release, @<publisher>/<workspace>@<version> or an "
        "AT-URI; for gathered, a package release, "
        "@<publisher>/[<workspace>/]<name>@<version> (repeatable).",
    )
    workspace.add_argument(
        "--to",
        dest="target",
        required=True,
        metavar="WSREL",
        help="The target workspace release, in the same form.",
    )
    workspace.add_argument(
        "--witness",
        action="append",
        default=[],
        metavar="URI",
        help="A succession or derivation claim the member relation rests on.",
    )
    workspace.add_argument(
        "--new",
        action="append",
        default=[],
        metavar="REL",
        help="A target member release with no source (repeatable).",
    )
    workspace.add_argument("--note", default="", help="A note for readers.")
    _common(workspace, writes=True, trusts=True)

    endorse = actions.add_parser(
        "endorse", help="Endorse a claim that uses the signed-in account's records."
    )
    endorse.add_argument("uri", metavar="URI")
    endorse.add_argument("--note", default="", help="A note for readers.")
    endorse.add_argument(
        "--source", action="store_true", help="Check the claim at source level first."
    )
    _common(endorse, writes=True, trusts=True)

    revoke = actions.add_parser(
        "revoke", help="Revoke a claim, endorsement, or attestation of this account."
    )
    revoke.add_argument("uri", metavar="URI")
    revoke.add_argument("--reason", required=True, help="Why.")
    _common(revoke, writes=True, trusts=False)

    attest = actions.add_parser(
        "attest", help="Attest to or dispute a claim as an index."
    )
    attest.add_argument("uri", metavar="URI")
    attest.add_argument("--verdict", required=True, choices=_VERDICTS)
    attest.add_argument(
        "--for",
        dest="stands_for",
        action="append",
        default=[],
        metavar="DID",
        help="A party whose endorsement the attestation replaces (repeatable).",
    )
    attest.add_argument("--reason", default="", help="Why.")
    attest.add_argument(
        "--check-content",
        action="store_true",
        help="Check the claim at source level and record the content check.",
    )
    attest.add_argument(
        "--index",
        metavar="at://INDEX",
        help="The index account to sign in as (default: the Quivers index).",
    )
    _common(attest, writes=True, trusts=True)

    verify = actions.add_parser(
        "verify",
        help="Print where a claim stands; exit 0 established, 1 inconsistent, "
        "3 claimed, disputed, or revoked.",
    )
    verify.add_argument("subject", metavar="URI|REL")
    verify.add_argument(
        "--source",
        action="store_true",
        help="Build the releases, compare content, and report continuity.",
    )
    _common(verify, writes=False, trusts=True)

    show = actions.add_parser(
        "show", help="Print a package's lineage and its derivations."
    )
    show.add_argument("subject", metavar="REL|@PUBLISHER/[WORKSPACE/]NAME")
    show.add_argument(
        "--components",
        action="store_true",
        help="Print the component table, composite relations included.",
    )
    show.add_argument(
        "--format",
        choices=_FORMATS,
        default="text",
        help="text, json (as --json), or a PROV-JSON document.",
    )
    _common(show, writes=False, trusts=True)


__all__ = ["add_provenance_parser"]
