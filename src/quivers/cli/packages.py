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
import getpass
import json
import os
import sys
from pathlib import Path

from quivers.cli.migrations._common import MigrationError
from quivers.dsl.modules import ModuleError
from quivers.dsl.parser import ParseError
from quivers.packages.bump import BumpError
from quivers.packages.git import GitCache, GitError
from quivers.packages.atindex import (
    Publisher,
    connect_owned_repository,
    save_publisher_login,
)
from quivers.packages.atnames import grant_status, is_actor, parse_package_reference
from quivers.packages.atrepo import is_atproto_index
from quivers.packages.index import PackageIndexError
from quivers.packages.lenses import LensError
from quivers.packages.lockfile import Lockfile, LockfileError
from quivers.packages.manifest import (
    DEFAULT_INDEX_NAME,
    DEFAULT_INDEX_URL,
    ManifestError,
    find_package_root,
    implicit_index,
    read_manifest,
)
from quivers.packages.migration import DependencyMigrationError, DependencyMigrator
from quivers.packages.release import (
    ReleaseError,
    bump,
    previous_version,
    publication_source,
    grant,
    publish,
    publish_record,
)
from quivers.packages.project import add_dependency, scaffold
from quivers.packages.projects import find_workspace_root, workspace_members
from quivers.packages.registry import registry_entry, search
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
    OSError,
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
    enclosing = find_workspace_root(root)
    if enclosing is not None:
        for member in workspace_members(enclosing):
            if member.root == root:
                return member
    return Workspace(root)


def _fail(error: Exception) -> int:
    print(f"qvr: {error}", file=sys.stderr)
    return 1


def _registry_url(directory: Path, explicit: str | None) -> str:
    root = find_package_root(directory)
    if root is None:
        return explicit or DEFAULT_INDEX_URL
    manifest = read_manifest(root)
    names = tuple(index.name for index in manifest.indexes)
    if explicit is None:
        return manifest.index_url(implicit_index(names, where=str(root / "qvr.toml")))
    return (
        manifest.index_url(explicit)
        if explicit in (*names, DEFAULT_INDEX_NAME)
        else explicit
    )


def _reference(text: str) -> tuple[str, Version | None]:
    name, at, version = text.rpartition("@")
    if at and name:
        return name, Version.parse(version)
    return text, None


def _cache(directory: Path) -> GitCache:
    root = find_package_root(directory)
    if root is not None:
        return GitCache.for_package(root)
    return GitCache(Path.home() / ".cache" / "quivers" / "packages")


def _scaffold_main(args: argparse.Namespace) -> int:
    manifest = scaffold(Path(args.directory), args.name, new=args.cmd == "new")
    print(f"created {manifest}")
    return 0


def _add_main(args: argparse.Namespace) -> int:
    workspace = _workspace(args)
    name, version = _reference(args.dependency)
    manifest = read_manifest(workspace.root)
    publisher = args.publisher
    if name.startswith("@"):
        if any((args.index, args.git, args.path, publisher)):
            raise ManifestError(
                "a publisher-qualified dependency already names its source"
            )
        try:
            publisher, name = parse_package_reference(name)
        except ValueError as error:
            raise ManifestError(str(error)) from error
    if args.rev and not args.git:
        raise ManifestError("--rev requires --git")
    if args.path or args.git:
        if version is not None:
            raise ManifestError("omit @VERSION when adding a path or git dependency")
        if args.path:
            relative = os.path.relpath(Path(args.path).absolute(), workspace.root)
            fields = {"path": Path(relative).as_posix()}
        else:
            fields = {"git": args.git}
        if args.rev:
            fields["rev"] = args.rev
    else:
        reference = f"@{publisher}/{name}" if publisher else name
        url = manifest.index_url(args.index) if args.index else ""
        if version is None:
            if not (url or publisher):
                url = _registry_url(workspace.root, None)
            version = registry_entry(url, reference, workspace.cache).version
        fields = {"version": version.render()}
        if args.index:
            fields["index"] = args.index
        if publisher:
            fields["package"] = reference
    path = add_dependency(workspace.root, name, fields)
    print(f"added {name} to {path}")
    return 0


def _update_main(args: argparse.Namespace) -> int:
    workspace = _workspace(args)
    lock = workspace.update(args.name)
    pin = lock.package(args.name)
    assert pin is not None
    print(f"locked {pin.name} {pin.version.render()} in {workspace.root / 'qvr.lock'}")
    return 0


def _search_main(args: argparse.Namespace) -> int:
    directory = Path.cwd()
    url = _registry_url(directory, args.index)
    for name, version, origin in search(url, args.query, _cache(directory)):
        print(f"{name} {version.render()}  {origin}")
    return 0


def _docs_main(args: argparse.Namespace) -> int:
    directory = Path.cwd()
    name, version = _reference(args.dependency)
    url = "" if name.startswith("@") else _registry_url(directory, args.index)
    entry = registry_entry(url, name, _cache(directory), version)
    if not entry.documentation:
        raise PackageIndexError(
            f"{entry.name} {entry.version.render()} has no documentation URL"
        )
    print(entry.documentation)
    return 0


def _yank_main(args: argparse.Namespace) -> int:
    name, version = _reference(args.dependency)
    if version is None:
        raise VersionError("qvr yank needs NAME@VERSION")
    publisher = Publisher(connect_owned_repository(args.publisher))
    uri = publisher.yank(name, version, yanked=not args.undo)
    print(f"{'restored' if args.undo else 'yanked'} {name} {version.render()} ({uri})")
    return 0


def _login_main(args: argparse.Namespace) -> int:
    if not is_actor(args.identifier):
        raise PackageIndexError("sign in with an atproto handle or DID")
    if not sys.stdin.isatty():
        raise PackageIndexError(
            "qvr login needs a terminal to read an app password without echo"
        )
    password = getpass.getpass("App password: ")
    if not password:
        raise PackageIndexError("an app password is required")
    did = save_publisher_login(args.identifier, password)
    print(f"signed in as {did}")
    return 0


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
    workspaces = _workspaces(args)
    plans: list[tuple[Workspace, Lockfile]] = []
    for workspace in workspaces:
        features: tuple[str, ...] | None = None
        if args.features is not None or args.no_default_features:
            if len(workspaces) != 1:
                raise ManifestError(
                    "select one workspace member with --package to choose features"
                )
            manifest = read_manifest(workspace.root)
            selected = args.features.split(",") if args.features is not None else []
            if not args.no_default_features and any(
                f.name == "default" for f in manifest.features
            ):
                selected.append("default")
            features = tuple(selected)
        plans.append((workspace, workspace.plan_lock(features=features)))
    for workspace, locked in plans:
        workspace.write_lock(locked)
        _print_lock(workspace, locked)
    return 0


def _workspaces(args: argparse.Namespace) -> tuple[Workspace, ...]:
    directory = Path.cwd().resolve()
    root = find_workspace_root(directory)
    if args.workspace and args.package:
        raise ManifestError("select either --workspace or --package")
    if args.workspace:
        if root is None:
            raise ManifestError(f"no qvr-workspace.toml at or above {directory}")
        return workspace_members(root)
    if args.package is None and directory == root:
        assert root is not None
        return workspace_members(root)
    return (_workspace(args),)


def _print_lock(workspace: Workspace, locked: Lockfile) -> None:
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
    for workspace in _workspaces(args):
        locked, modules = workspace.build()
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
    directory = Path.cwd()
    cache = GitCache(Path(args.cache)) if args.cache else _cache(directory)
    target = args.index
    try:
        source = find_package_root(directory) or directory
        url, revision, subdir = publication_source(
            source,
            args.git or "",
            args.rev,
            args.subdir,
        )
        if target is None or is_atproto_index(target):
            entry, destination = publish_record(
                target,
                url,
                revision,
                cache,
                documentation=args.docs,
                subdir=subdir,
            )
        else:
            entry = publish(
                Path(target),
                url,
                revision,
                cache,
                documentation=args.docs,
                subdir=subdir,
            )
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
        granted, uri = grant(
            args.index or DEFAULT_INDEX_URL, str(args.package), status=status
        )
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
        "add": _add_main,
        "docs": _docs_main,
        "init": _scaffold_main,
        "login": _login_main,
        "new": _scaffold_main,
        "search": _search_main,
        "update": _update_main,
        "yank": _yank_main,
        "lock": lock_main,
        "build": build_main,
        "bump": bump_main,
        "publish": publish_main,
        "grant": grant_main,
    }
    try:
        return commands[str(args.cmd)](args)
    except _FAILURES as error:
        return _fail(error)


__all__: list[str] = []
