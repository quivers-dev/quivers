"""The argument parsers of the package commands.

The commands themselves are in `quivers.cli.packages`; their parsers live
apart so building the ``qvr`` parser imports nothing of the package layer.
"""

from __future__ import annotations

import argparse


def add_package_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add the package commands to the ``qvr`` argument parser.

    Parameters
    ----------
    sub : argparse._SubParsersAction
        The ``qvr`` subcommand table.
    """
    lock = sub.add_parser(
        "lock",
        help="Resolve qvr.toml, check every package of the build, and write qvr.lock.",
    )
    _package_option(lock)
    build = sub.add_parser(
        "build",
        help="Check the package against qvr.lock, refusing any module whose hashes "
        "differ from their pins.",
    )
    _package_option(build)
    bumping = sub.add_parser(
        "bump",
        help="Classify the package's interface change against a previous version "
        "and check (or write) its version.",
    )
    _package_option(bumping)
    bumping.add_argument(
        "--against",
        required=True,
        metavar="REF",
        help="The previous version: a directory, or a git revision (tag, branch, "
        "commit) of the repository holding the package.",
    )
    bumping.add_argument(
        "--to",
        default=None,
        metavar="VERSION",
        help="The version to publish; refused when it understates the change.",
    )
    bumping.add_argument(
        "--write",
        action="store_true",
        help="Write the required version into qvr.toml when it still has the "
        "previous version.",
    )
    bumping.add_argument(
        "--json", action="store_true", help="Print the changes as JSON."
    )
    publishing = sub.add_parser(
        "publish",
        help="Add a version of a package to a package index: a git repository of "
        "package metadata (committing the entry in a checkout of it), or an atproto "
        "repository (creating a record in it, signed in through "
        "QVR_ATPROTO_IDENTIFIER and QVR_ATPROTO_APP_PASSWORD or `lairs login`).",
    )
    publishing.add_argument(
        "index",
        help="A git working tree of the index, or at://<did-or-handle> for the "
        "signed-in account's atproto index.",
    )
    publishing.add_argument(
        "--git", required=True, metavar="URL", help="The package's repository."
    )
    publishing.add_argument(
        "--rev",
        default="",
        metavar="REV",
        help="The commit, tag, or branch to publish (default: the default branch).",
    )
    publishing.add_argument(
        "--cache",
        default=None,
        metavar="DIR",
        help="The git cache to read through (default: .qvr/packages of the "
        "package containing the working directory, else ~/.cache/quivers/packages).",
    )


def _package_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--package",
        default=None,
        metavar="DIR",
        help="The package directory (default: the one containing the working "
        "directory).",
    )


__all__: list[str] = []
