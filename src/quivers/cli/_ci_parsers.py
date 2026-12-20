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
        metavar="@DID/NAME@VERSION",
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
