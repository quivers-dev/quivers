"""``qvr lock``, ``qvr build``, ``qvr bump``, ``qvr publish``, ``qvr grant``, and dependency migration.

Surface::

    qvr lock                      # resolve qvr.toml, check every package, write qvr.lock
    qvr build                     # check the package against qvr.lock and its pins
    qvr bump --against v1.2.0     # classify the interface change, check the version
    qvr bump --against v1.2.0 --write
    qvr publish INDEX --git URL --rev v1.3.0
    qvr publish at://alice.example --git URL --rev v1.3.0
    qvr grant at://index.example @alice.example/worlds
    qvr grant at://index.example @bob.example/worlds --status transferred
    qvr migrate --dependency worlds@1.0.0..2.0.0 runs/fit.json

Each command works on the package containing the working directory, or the
one ``--package DIR`` names.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from quivers.cli.migrations._common import MigrationError
from quivers.dsl.modules import ModuleError
from quivers.dsl.parser import ParseError
from quivers.packages.bump import BumpError
from quivers.packages.git import GitCache, GitError
from quivers.packages.atnames import grant_status
from quivers.packages.atrepo import is_atproto_index
from quivers.packages.index import PackageIndexError
from quivers.packages.lenses import LensError
from quivers.packages.lockfile import LockfileError
from quivers.packages.manifest import ManifestError, find_package_root
from quivers.packages.migration import DependencyMigrationError, DependencyMigrator
from quivers.packages.release import (
    ReleaseError,
    bump,
    previous_version,
    grant,
    publish,
    publish_record,
)
from quivers.packages.resolve import ResolutionError
from quivers.packages.versions import Version, VersionError
from quivers.packages.workspace import PackageError, Workspace

_FAILURES = (
    BumpError,
    DependencyMigrationError,
    GitError,
    LensError,
    LockfileError,
    ManifestError,
    MigrationError,
    ModuleError,
    PackageError,
    PackageIndexError,
    ParseError,
    ReleaseError,
    ResolutionError,
    VersionError,
)


def _workspace(args: argparse.Namespace) -> Workspace:
    start = Path(getattr(args, "package", None) or Path.cwd())
    root = find_package_root(start)
    if root is None:
        raise ManifestError(
            f"no qvr.toml at or above {start}: a package is a directory with a "
            "qvr.toml manifest"
        )
    return Workspace(root)


def _fail(error: Exception) -> int:
    print(f"qvr: {error}", file=sys.stderr)
    return 1


def lock_main(args: argparse.Namespace) -> int:
    """Run ``qvr lock``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when the lockfile was written, 1 on a refusal.
    """
    try:
        workspace = _workspace(args)
        locked = workspace.lock()
    except _FAILURES as error:
        return _fail(error)
    for package in locked.packages:
        modules = len(package.modules)
        where = package.location or package.source
        print(
            f"locked {package.name} {package.version.render()} ({where}"
            + (f" at {package.commit[:12]}" if package.commit else "")
            + f"), {modules} module{'s' if modules != 1 else ''}"
        )
    for granted in locked.grants:
        note = "" if granted.status == "active" else f" ({granted.status})"
        print(
            f"locked grant {granted.name} by {granted.index}: {granted.package}{note}"
        )
    for handle in locked.handles:
        print(f"locked handle {handle.handle}: {handle.did}")
    for owner, pins in (
        (locked.root, locked.data),
        *((package.name, package.data) for package in locked.packages),
    ):
        for datum in pins:
            what = (
                f"{datum.uri}, {datum.records} records"
                if datum.source == "layers"
                else datum.location
            )
            print(
                f"locked data {owner}.{datum.name} ({what}) blake3:{datum.blake3[:12]}"
            )
    print(f"wrote {workspace.root / 'qvr.lock'}")
    return 0


def build_main(args: argparse.Namespace) -> int:
    """Run ``qvr build``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when every pin holds and every module checks, 1 otherwise.
    """
    try:
        workspace = _workspace(args)
        locked, modules = workspace.build()
    except _FAILURES as error:
        return _fail(error)
    print(
        f"built {locked.root}: {len(modules)} module{'s' if len(modules) != 1 else ''} "
        f"against {len(locked.packages)} pinned package"
        f"{'s' if len(locked.packages) != 1 else ''}"
    )
    return 0


def bump_main(args: argparse.Namespace) -> int:
    """Run ``qvr bump``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when the version publishes the change, 1 when it understates it
        or the comparison fails.
    """
    try:
        workspace = _workspace(args)
        against = previous_version(workspace.root, str(args.against), workspace.cache)
        proposed = Version.parse(args.to) if args.to else None
        diff = bump(
            workspace.root,
            against,
            workspace.cache,
            proposed=proposed,
            write=bool(args.write),
        )
    except _FAILURES as error:
        return _fail(error)
    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "package": diff.package,
                    "from": diff.old_version.render(),
                    "level": diff.level,
                    "required": diff.required().render(),
                    "changes": [
                        json.loads(change.model_dump_json()) for change in diff.changes
                    ],
                },
                indent=2,
            )
        )
        return 0
    for change in diff.changes:
        print(change.render())
    print(
        f"{diff.package}: a {diff.level} change from {diff.old_version.render()}; "
        f"the next version is {diff.required().render()}"
    )
    return 0


def publish_main(args: argparse.Namespace) -> int:
    """Run ``qvr publish``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when the entry was committed (or its record created), 1 on a refusal.
    """
    if args.cache:
        cache = GitCache(Path(args.cache))
    else:
        package = find_package_root(Path.cwd())
        cache = (
            GitCache.for_package(package)
            if package is not None
            else GitCache(Path.home() / ".cache" / "quivers" / "packages")
        )
    target = str(args.index)
    try:
        if is_atproto_index(target):
            entry, uri = publish_record(target, str(args.git), str(args.rev), cache)
            destination = uri

        else:
            entry = publish(Path(target), str(args.git), str(args.rev), cache)
            destination = target

    except _FAILURES as error:
        return _fail(error)
    print(
        f"published {entry.name} {entry.version.render()} ({entry.url} at "
        f"{entry.commit[:12]}) to {destination}"
    )
    return 0


def grant_main(args: argparse.Namespace) -> int:
    """Run ``qvr grant``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when the grant was written, 1 on a refusal, 2 on an unknown status.
    """
    try:
        status = grant_status(str(args.status))
    except ValueError as error:
        print(f"qvr grant: --status: {error}", file=sys.stderr)
        return 2
    try:
        granted, uri = grant(str(args.index), str(args.package), status=status)
    except _FAILURES as error:
        return _fail(error)
    print(f"granted {granted.name} to {granted.package} ({granted.status}) at {uri}")
    return 0


def migrate_dependency_main(args: argparse.Namespace) -> int:
    """Run ``qvr migrate --dependency PKG@OLD..NEW [RECORDS...]``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed ``migrate`` arguments.

    Returns
    -------
    int
        0 when every module and record migrated, 1 when some place has no
        lens (each is listed), 2 on malformed input.
    """
    spec = str(args.dependency)
    name, at, versions = spec.partition("@")
    old_text, dots, new_text = versions.partition("..")
    if not at or not dots or not name:
        print(
            f"qvr migrate: --dependency takes PACKAGE@OLD..NEW, e.g. "
            f"worlds@1.0.0..2.0.0, not {spec!r}",
            file=sys.stderr,
        )
        return 2
    try:
        old = Version.parse(old_text)
        new = Version.parse(new_text)
        workspace = _workspace(args)
        migration = DependencyMigrator(workspace, name, old, new).migrate(
            [Path(path) for path in args.paths]
        )
    except _FAILURES as error:
        print(f"qvr migrate: {error}", file=sys.stderr)
        return 2
    for report in migration.unmigratable:
        print(report.render())
    changed = [item.path for item in migration.files if item.changed]
    if args.dry_run:
        for path in changed:
            print(f"would migrate {path}")
    else:
        for path in migration.write():
            print(f"migrated {path}")
    if migration.unmigratable:
        count = len(migration.unmigratable)
        print(
            f"qvr migrate: {count} place{'s' if count != 1 else ''} "
            f"{'have' if count != 1 else 'has'} no lens from "
            f"{name} {old.render()} to {new.render()}; their files are unchanged",
            file=sys.stderr,
        )
        return 1
    if not args.dry_run and changed:
        print(f"run `qvr lock` to pin {name} {new.render()}")
    return 0


def main(args: argparse.Namespace) -> int:
    """Dispatch one of the package commands.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments; ``args.cmd`` names the command.

    Returns
    -------
    int
        The command's exit status.
    """
    commands = {
        "lock": lock_main,
        "build": build_main,
        "bump": bump_main,
        "publish": publish_main,
        "grant": grant_main,
    }
    return commands[str(args.cmd)](args)


__all__: list[str] = []
