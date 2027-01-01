"""The argument parser of ``qvr ci``.

The command is `quivers.cli.ci`; its parser lives apart so building the
``qvr`` parser imports nothing of the package layer.
"""

from __future__ import annotations

import argparse

_MODES = (
    "layout",
    "source",
    "require-main-ci",
    "plan",
    "publish",
    "verify",
    "provenance-draft",
    "provenance-check",
)


def add_ci_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``qvr ci`` to the ``qvr`` argument parser.

    Parameters
    ----------
    sub : argparse._SubParsersAction
        The ``qvr`` subcommand table.
    """
    command = sub.add_parser(
        "ci",
        help="Check a package repository and publish its releases, driven by "
        ".github/qvr-ci.toml.",
    )
    command.add_argument("mode", choices=_MODES)
    command.add_argument(
        "files",
        metavar="FILE",
        nargs="*",
        help="With provenance-check: the declarations to check, listed under "
        "[provenance].claims or not.",
    )
    command.add_argument(
        "--root",
        metavar="DIR",
        help="The repository root (default: the nearest directory at or above "
        "the working directory with .github/qvr-ci.toml).",
    )
    command.add_argument(
        "--member",
        metavar="NAME",
        help="With source: run one source check instead of all of them.",
    )
    command.add_argument(
        "--prepare",
        metavar="DIR",
        help="With source --member: stage, lock, fetch, and build the member into "
        "DIR (absent or empty) and run no test. Prints the shares to divide its "
        "tests into, about 12 declared tests each, as a JSON list, and writes "
        "them as the `shares` output under GitHub Actions. DIR may be moved to "
        "another machine, as a tar file, since it has hidden files. The checked "
        "modules in it are signed with a key of the user, so another user's run "
        "ignores them and checks those modules again.",
    )
    command.add_argument(
        "--prepared",
        metavar="DIR",
        help="With source --member: run the tests from what --prepare wrote to "
        "DIR, resolving and fetching nothing. DIR must be of this commit, member, "
        "and Quivers version.",
    )
    command.add_argument(
        "--share",
        metavar="K/N",
        help="With source --member: run share K of the N the tests are divided "
        "into, K from 1 to N. Each module file, and the checks directory, is in "
        "exactly one share; the shares are balanced by declared tests.",
    )
    command.add_argument(
        "--plan",
        metavar="FILE",
        help="With plan and publish: the publication plan to write or read.",
    )

    command.add_argument(
        "--claim", metavar="NAME", help="Local name for a provenance draft."
    )
    command.add_argument(
        "--from",
        dest="sources",
        metavar="@DID/[WORKSPACE/]NAME@VERSION",
        action="append",
        default=[],
        help="Published source of a provenance draft. May be repeated.",
    )
    command.add_argument(
        "--to",
        dest="targets",
        metavar="MEMBER",
        action="append",
        default=[],
        help="Working-tree target of a provenance draft. May be repeated.",
    )


__all__ = ["add_ci_parser"]
