"""The argument parsers of the package commands.

The commands themselves are in `quivers.cli.packages`; their parsers live
apart so building the ``qvr`` parser imports nothing of the package layer.
"""

from __future__ import annotations

import argparse

_PACKAGE = "[@PUBLISHER/][WORKSPACE/]NAME"
_WORKSPACE = "[@PUBLISHER/]WORKSPACE"
_PACKAGE_HELP = (
    "The package: workspace/member, or the name alone of a standalone package. "
    "After @handle/ or @did/ it is that publisher's; otherwise the index names it."
)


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
    for command in (new, init):
        command.add_argument(
            "--literate",
            action="store_true",
            help="Write a .qvr.md starter module with a checked example.",
        )
    add = sub.add_parser(
        "add",
        help="Add a dependency, or a workspace dependency, to qvr.toml.",
        epilog="examples:\n"
        "  qvr add timeseries/observation\n"
        "  qvr add timeseries/observation@0.1.0\n"
        "  qvr add @alice.example/timeseries/observation\n"
        "  qvr add --workspace timeseries",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add.add_argument(
        "dependency",
        nargs="?",
        metavar=f"{_PACKAGE}[@VERSION]",
        help=f"{_PACKAGE_HELP} The newest release this Quivers can build when "
        "VERSION is omitted. With --path or --git, the package's own name.",
    )
    _package_option(add)
    origin = add.add_mutually_exclusive_group()
    origin.add_argument(
        "--index", metavar="INDEX", help="Use an index [indexes] names."
    )
    origin.add_argument(
        "--publisher", metavar="ACTOR", help="Use a publisher's handle or DID."
    )
    origin.add_argument("--path", metavar="DIR", help="Use a local package directory.")
    origin.add_argument("--git", metavar="URL", help="Use a git repository.")
    add.add_argument(
        "--workspace",
        metavar=f"{_WORKSPACE}[@VERSION]",
        help="Depend on every member of a published workspace (in [workspaces]); "
        "the newest release when VERSION is omitted. A name without a publisher is "
        "the one the index grants.",
    )
    add.add_argument(
        "--as",
        dest="label",
        metavar="LABEL",
        help="The [workspaces] label for --workspace (default: the workspace's name).",
    )
    add.add_argument("--rev", metavar="REV", help="Select a git revision with --git.")
    add.add_argument("--no-lock", action="store_true", help="Edit qvr.toml alone.")
    _lock_jobs_option(add)
    remove = sub.add_parser(
        "remove", help="Remove a dependency and refresh its lockfile."
    )
    remove.add_argument(
        "name",
        nargs="?",
        metavar=_PACKAGE,
        help="The dependency: the package, or the name its modules are imported by.",
    )
    remove.add_argument(
        "--workspace",
        metavar="LABEL",
        help="Remove the [workspaces] entry of this label instead of a dependency.",
    )
    remove.add_argument("--no-lock", action="store_true", help="Edit qvr.toml alone.")
    _package_option(remove)
    _lock_jobs_option(remove)
    update = sub.add_parser(
        "update", help="Update one dependency within its compatibility line."
    )
    update.add_argument(
        "name",
        metavar=_PACKAGE,
        help="The locked package, or the name its modules are imported by.",
    )
    _package_option(update)
    _lock_jobs_option(update)
    update.add_argument(
        "--dry-run", action="store_true", help="Preview lockfile changes."
    )
    search = sub.add_parser("search", help="Find official packages in an index.")
    search.add_argument(
        "query",
        nargs="?",
        default="",
        help="Text the package's name contains, as in timeseries or timeseries/obs.",
    )
    search.add_argument("--index", metavar="INDEX", help="Index name or URL.")
    info = sub.add_parser(
        "info",
        help="Show a package's releases, source, and requirements, or a workspace's "
        "releases and members.",
    )
    info.add_argument(
        "dependency",
        nargs="?",
        metavar=f"{_PACKAGE}[@VERSION]",
        help=_PACKAGE_HELP,
    )
    info.add_argument(
        "--workspace",
        metavar=f"{_WORKSPACE}[@VERSION]",
        help="Show a workspace's releases and the members of one of them (the "
        "newest when VERSION is omitted).",
    )
    info.add_argument("--index", metavar="INDEX", help="Index name or URL.")
    docs = sub.add_parser("docs", help="Print the documentation URL for a release.")
    docs.add_argument("dependency", metavar=f"{_PACKAGE}[@VERSION]", help=_PACKAGE_HELP)
    docs.add_argument("--index", metavar="INDEX", help="Index name or URL.")
    yank = sub.add_parser(
        "yank", help="Change the availability of a published version."
    )
    yank.add_argument(
        "dependency",
        metavar="[WORKSPACE/]NAME@VERSION",
        help="The published version.",
    )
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
    sub.add_parser("whoami", help="Show the active atproto publisher account.")
    sub.add_parser("logout", help="Remove the saved atproto session.")
    lock = sub.add_parser(
        "lock",
        help="Resolve qvr.toml and write qvr.lock.",
    )
    _package_option(lock)
    _lock_jobs_option(lock)
    lock.add_argument(
        "--check",
        action="store_true",
        help="Also check published modules against their pins.",
    )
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
    build.add_argument(
        "--offline", action="store_true", help="Use only locally cached pins."
    )
    fetch = sub.add_parser(
        "fetch", help="Cache the sources and release records in qvr.lock."
    )
    _package_option(fetch)
    fetch.add_argument(
        "--workspace", action="store_true", help="Fetch pins for every member."
    )
    tree = sub.add_parser("tree", help="Show the dependency graph pinned in qvr.lock.")
    tree.add_argument(
        "name",
        nargs="?",
        metavar=_PACKAGE,
        help="Start at this locked package instead of the root.",
    )
    _package_option(tree)
    why = sub.add_parser("why", help="Show which locked packages depend on a package.")
    why.add_argument(
        "name",
        metavar=_PACKAGE,
        help="The locked package, or the name its modules are imported by.",
    )
    _package_option(why)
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
        help="The previous version: a directory; a published release "
        "@<handle-or-did>/[<workspace>/]<name>@<version>; a version number, published by the "
        "signed-in account; or a git revision (tag, branch, commit) of the "
        "repository holding the package, which finds the package by name wherever "
        "it was in the repository at that revision.",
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
        "package containing the working directory, or of the workspace it is a "
        "member of, else ~/.cache/quivers/packages).",
    )
    publishing.add_argument(
        "--subdir",
        metavar="DIR",
        help="Package directory relative to the published repository.",
    )
    publishing.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the release and preview its destination.",
    )
    publishing.add_argument(
        "--republish",
        metavar="@PUBLISHER/[WORKSPACE/]NAME@VERSION",
        help="Publish this version as the successor's side of a within-version "
        "pair with the named release of another publisher, after checking that "
        "their content is identical.",
    )
    metadata = sub.add_parser(
        "metadata", help="Edit a published package's catalog entry."
    )
    metadata.add_argument(
        "name",
        metavar="[WORKSPACE/]NAME",
        help="Package owned by the signed-in account.",
    )
    metadata.add_argument(
        "--description",
        metavar="TEXT",
        help="Set the description. Pass an empty string to clear it. Refused when "
        "the newest available release sets package.description in its qvr.toml.",
    )
    metadata.add_argument(
        "--tag",
        metavar="LABEL",
        action="append",
        help="Add a plain tag to the replacement tag list.",
    )
    metadata.add_argument(
        "--grounded-tag",
        metavar=("LABEL", "URI"),
        nargs=2,
        action="append",
        help="Add a tag linked to a concept URI to the replacement tag list.",
    )
    metadata.add_argument("--clear-tags", action="store_true", help="Remove all tags.")
    metadata.add_argument(
        "--example",
        metavar="NAME",
        action="append",
        help="Add an example, examples/NAME.qvr.md, to the replacement list, in "
        "reading order. Each must exist in the newest available release, whose "
        "qvr.toml must not list package.examples.",
    )
    metadata.add_argument(
        "--clear-examples",
        action="store_true",
        help="Remove the examples list, so the index lists the examples by name.",
    )
    metadata.add_argument(
        "--source",
        metavar="URL",
        help=(
            "Set the repository the package is published from now, when it moved "
            "since the package record was created. Pass an empty string to clear it."
        ),
    )
    workspace_publish = sub.add_parser(
        "publish-workspace",
        help="Publish or verify a workspace release and its pinned member versions.",
    )
    workspace_publish.add_argument(
        "version",
        metavar="VERSION",
        help="The release's version. The workspace's name is the one "
        "qvr-workspace.toml gives in [workspace] name.",
    )
    workspace_publish.add_argument(
        "--publisher",
        metavar="AT_URL",
        help="Publisher repository at://<handle-or-did>.",
    )
    workspace_publish.add_argument(
        "--git", metavar="URL", help="Source repository (default: origin)."
    )
    workspace_publish.add_argument(
        "--rev", metavar="REV", help="Source commit, tag, or branch."
    )
    workspace_publish.add_argument(
        "--subdir",
        metavar="DIR",
        help="Workspace directory relative to the repository.",
    )
    workspace_publish.add_argument(
        "--cache", metavar="DIR", help="Git cache directory."
    )
    workspace_publish.add_argument(
        "--docs", metavar="URL", default="", help="Release documentation URL."
    )
    workspace_publish.add_argument(
        "--display-name", metavar="TEXT", help="Set the workspace display name."
    )
    workspace_publish.add_argument(
        "--description", metavar="TEXT", help="Set the workspace summary."
    )
    workspace_publish.add_argument(
        "--exact-members",
        action="store_true",
        help="Require all member releases to use the workspace commit.",
    )
    workspace_publish.add_argument(
        "--json",
        action="store_true",
        help="Print the release URI and member pins as JSON.",
    )
    read_only = workspace_publish.add_mutually_exclusive_group()
    read_only.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the source and member pins without publishing.",
    )
    read_only.add_argument(
        "--check",
        action="store_true",
        help="Verify the pinned workspace release is public.",
    )
    request = sub.add_parser(
        "request-grant",
        help="Ask an index to grant a released workspace, or a published "
        "standalone package, its name.",
    )
    requested = request.add_mutually_exclusive_group(required=True)
    requested.add_argument(
        "name",
        metavar="NAME",
        nargs="?",
        help="The signed-in account's standalone package.",
    )
    requested.add_argument(
        "--workspace",
        metavar="WORKSPACE",
        help="The signed-in account's workspace: granting it its name makes every "
        "package its releases list official.",
    )
    request.add_argument(
        "--index", metavar="AT_URL", help="Index account (default: Quivers)."
    )
    notify = sub.add_parser(
        "notify-grants",
        help="Check pending grant requests and notify index maintainers.",
    )
    notify.add_argument(
        "--index", metavar="AT_URL", help="Index account (default: Quivers)."
    )
    notify.add_argument(
        "--publisher",
        action="append",
        help="Scan this publisher instead of discovering publishers via the relay. Repeatable.",
    )
    notify.add_argument(
        "--relay",
        default="https://bsky.network",
        help="Collection directory for publisher discovery.",
    )
    notify.add_argument(
        "--email",
        action="append",
        help="Send email to this maintainer via SMTP. Repeatable.",
    )
    notify.add_argument(
        "--mention",
        action="append",
        help="Publicly mention this maintainer's Bluesky handle. Repeatable.",
    )
    notify.add_argument(
        "--bot", metavar="AT_URL", help="Signed-in bot account for public mentions."
    )
    notify.add_argument(
        "--state",
        metavar="FILE",
        help="SQLite delivery history (default: ~/.local/state/quivers/grants.sqlite3).",
    )
    notify.add_argument(
        "--dry-run",
        action="store_true",
        help="List pending reviews without sending notifications or storing receipts.",
    )
    granting = sub.add_parser(
        "grant",
        help="Grant a published standalone package, or a released workspace, "
        "its name in the signed-in account's atproto index, replacing any grant of "
        "that name.",
        usage="%(prog)s [-h] [INDEX] (@PUBLISHER/NAME | --workspace "
        "@PUBLISHER/WORKSPACE) [--status STATUS]",
    )
    granting.add_argument(
        "targets",
        nargs="*",
        metavar="[INDEX] @PUBLISHER/NAME",
        help="The index account, at://<handle-or-did> (default: Quivers), then the "
        "standalone package, @<handle-or-did>/<name>, whose publisher must "
        "have published a version of it. A workspace's member needs no grant of "
        "its own.",
    )
    granting.add_argument(
        "--workspace",
        metavar="@PUBLISHER/WORKSPACE",
        help="Grant a workspace, @<handle-or-did>/<name>, its name instead. Its "
        "publisher must have released it; every package its releases list is then "
        "official as <workspace>/<member>.",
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


def _lock_jobs_option(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "-j",
        "--jobs",
        type=_positive_jobs,
        metavar="N",
        help="Use at most N workers for module checks (default: up to 4).",
    )


def _positive_jobs(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("jobs must be at least one")
    return count


__all__: list[str] = []
