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
    new = sub.add_parser("new", help="Create a package in a new directory.")
    new.add_argument("directory", metavar="DIR")
    new.add_argument("--name", help="Package name (default: derived from DIR).")
    init = sub.add_parser("init", help="Initialize a package in an existing directory.")
    init.add_argument("directory", nargs="?", default=".", metavar="DIR")
    init.add_argument("--name", help="Package name (default: derived from DIR).")
    add = sub.add_parser("add", help="Add a dependency to qvr.toml.")
    add.add_argument("dependency", metavar="NAME[@VERSION]")
    _package_option(add)
    origin = add.add_mutually_exclusive_group()
    origin.add_argument("--index", metavar="NAME", help="Select a named registry.")
    origin.add_argument(
        "--publisher", metavar="ACTOR", help="Use a publisher's handle or DID."
    )
    origin.add_argument("--path", metavar="DIR", help="Use a local package directory.")
    origin.add_argument("--git", metavar="URL", help="Use a git repository.")
    add.add_argument("--rev", metavar="REV", help="Select a git revision with --git.")
    update = sub.add_parser(
        "update", help="Update one dependency within its compatibility line."
    )
    update.add_argument("name", metavar="NAME")
    _package_option(update)
    search = sub.add_parser("search", help="Find packages in a registry.")
    search.add_argument("query", nargs="?", default="")
    search.add_argument("--index", metavar="REGISTRY", help="Index name or URL.")
    docs = sub.add_parser("docs", help="Print the documentation URL for a release.")
    docs.add_argument("dependency", metavar="NAME[@VERSION]")
    docs.add_argument("--index", metavar="REGISTRY", help="Index name or URL.")
    yank = sub.add_parser(
        "yank", help="Change the availability of a published version."
    )
    yank.add_argument("dependency", metavar="NAME@VERSION")
    yank.add_argument(
        "--publisher", metavar="AT_URL", help="Publisher's atproto account."
    )
    yank.add_argument("--undo", action="store_true", help="Restore availability.")
    login = sub.add_parser(
        "login", help="Save an atproto session using an app password."
    )
    login.add_argument(
        "identifier", metavar="ACCOUNT", help="Your atproto handle or DID."
    )
    lock = sub.add_parser(
        "lock",
        help="Resolve qvr.toml, check every package of the build, and write qvr.lock.",
    )
    _package_option(lock)
    lock.add_argument(
        "--workspace", action="store_true", help="Lock every workspace member."
    )
    lock.add_argument(
        "--features", metavar="NAME[,NAME...]", help="Enable named package features."
    )
    lock.add_argument(
        "--no-default-features",
        action="store_true",
        help="Omit the package's default feature.",
    )
    build = sub.add_parser(
        "build",
        help="Check the package against qvr.lock, refusing any module whose hashes "
        "differ from their pins.",
    )
    _package_option(build)
    build.add_argument(
        "--workspace", action="store_true", help="Build every workspace member."
    )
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
        help="Publish a version of a package: into a git index (committing the "
        "entry in a checkout of it), or into the signed-in account's atproto "
        "repository as a record of its package (sign in with qvr login).",
    )
    publishing.add_argument(
        "index",
        nargs="?",
        help="A git index working tree or atproto publisher URL. Defaults to the signed-in account.",
    )
    publishing.add_argument(
        "--git", metavar="URL", help="The package's repository (default: origin)."
    )
    publishing.add_argument(
        "--rev",
        metavar="REV",
        help="The source revision (default: local HEAD, or the default branch with --git).",
    )
    publishing.add_argument(
        "--docs",
        metavar="URL",
        default="",
        help="HTTPS documentation for this version.",
    )
    publishing.add_argument(
        "--cache",
        default=None,
        metavar="DIR",
        help="The git cache to read through (default: .qvr/packages of the "
        "package containing the working directory, else ~/.cache/quivers/packages).",
    )
    publishing.add_argument(
        "--subdir",
        metavar="DIR",
        help="Package directory relative to the published repository.",
    )
    granting = sub.add_parser(
        "grant",
        help="Grant a published package its name in the signed-in account's atproto "
        "index, replacing any grant of that name.",
    )
    granting.add_argument(
        "index", nargs="?", help="The index account (default: Quivers)."
    )
    granting.add_argument(
        "package",
        help="The package, @<handle-or-did>/<name>; its publisher must have "
        "published a version of it.",
    )
    granting.add_argument(
        "--status",
        default="active",
        help="The grant's status: active, deprecated (resolution follows it and "
        "qvr lock reports it), or transferred (the name was repointed at the "
        "package's new publisher). Default: active.",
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
