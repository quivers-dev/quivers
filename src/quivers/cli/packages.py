"""``qvr lock``, ``qvr build``, ``qvr bump``, ``qvr publish``, ``qvr grant``, and dependency migration.

Surface::

    qvr lock                      # resolve qvr.toml and write qvr.lock
    qvr build                     # check the package against qvr.lock and its pins
    qvr bump --against v1.2.0     # classify the interface change, check the version
    qvr bump --against v1.2.0 --write
    qvr publish INDEX --git URL --rev v1.3.0
    qvr publish at://alice.example --git URL --rev v1.3.0
    qvr add logics/worlds          # depend on a member of an official workspace
    qvr add --workspace logics     # depend on every member of it
    qvr grant at://index.example @alice.example/counts
    qvr grant at://index.example --workspace @alice.example/logics
    qvr migrate --dependency logics/worlds@1.0.0..2.0.0 runs/fit.json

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
from quivers.dsl.compiler import CompileError
from quivers.dsl.modules import ModuleError
from quivers.dsl.modules.loader import STANDARD_LIBRARY_NAME
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.packages.bump import BumpError
from quivers.packages.git import GitCache, GitError
from quivers.packages.atindex import (
    PublishedVersion,
    Publisher,
    connect_repository,
    connect_owned_repository,
    publisher_identity,
    remove_publisher_login,
    save_publisher_login,
)
from quivers.packages.atnames import (
    WORKSPACE_COLLECTION,
    grant_status,
    is_actor,
    is_did,
    PackageName,
    package_uri,
    parse_package_name,
    parse_package_reference,
    parse_workspace_reference,
    split_package_uri,
    split_release_reference,
)
from quivers.packages._workspace_release import publish_workspace
from quivers.packages.atrepo import IDENTIFIER_VARIABLE, is_atproto_index
from quivers.packages.index import PackageIndexError
from quivers.packages.lenses import LensError
from quivers.packages.lockfile import Lockfile, LockfileError, read_lockfile
from quivers.packages.manifest import (
    DEFAULT_INDEX_NAME,
    DEFAULT_INDEX_URL,
    ManifestError,
    PackageSource,
    find_package_root,
    implicit_index,
    member_workspace_root,
    read_manifest,
    read_workspace_manifest,
)
from quivers.packages.metadata import write_package_metadata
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
from quivers.packages.atworkspace import split_workspace_uri
from quivers.packages.atlineage import ProvenanceView, successions, trust_set
from quivers.packages.atrepo import actor_of
from quivers.packages.lineage import collection_of, did_of, lineage_of, lineages
from quivers.packages.project import dependency_edit, scaffold, workspace_edit
from quivers.packages.projects import find_workspace_root, workspace_members
from quivers.packages.registry import (
    newest_workspace_release,
    registry_entry,
    registry_info,
    search,
    workspace_info,
)
from quivers.packages.resolve import ResolutionError
from quivers.packages.surface import require_released_surface
from quivers.packages.versions import Version, VersionError
from quivers.packages.workspace import PackageError, Workspace

_FAILURES = (
    BumpError,
    CompileError,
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
    QiecDiagnosticError,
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
    """Split a command's ``REFERENCE[@VERSION]`` argument.

    Parameters
    ----------
    text : str
        The argument.

    Returns
    -------
    tuple[str, Version | None]
        The reference and the version, ``None`` when it names none.

    Raises
    ------
    VersionError
        If what follows the reference is not a version.
    """
    try:
        reference, version = split_release_reference(text)
    except ValueError as error:
        raise VersionError(str(error)) from error
    return reference, Version.parse(version) if version else None


def _import_name(
    text: str, found: PackageName | None, publisher: str, place: str
) -> str:
    """The import name of a dependency a command names.

    Parameters
    ----------
    text : str
        The argument: the import name, or the package's reference.
    found : PackageName | None
        The package of that import name in the manifest or the lockfile.
    publisher : str
        The publisher it is named by there; empty for none.
    place : str
        The file, for the refusal.

    Returns
    -------
    str
        The import name.

    Raises
    ------
    ManifestError
        If the file has no such package, or has another one of the same
        import name.
    """
    actor, name = _package_reference(text)
    if found is None:
        raise ManifestError(f"{place} names no dependency {name.member}")
    if (name.workspace or actor) and (name, actor or publisher) != (found, publisher):
        held = f"@{publisher}/{found.render()}" if publisher else found.render()
        raise ManifestError(f"{place} takes {name.member} from {held}, not {text}")
    return name.member


def _package_reference(text: str) -> tuple[str, PackageName]:
    """Read a package reference a command is given.

    Parameters
    ----------
    text : str
        The argument.

    Returns
    -------
    tuple[str, PackageName]
        The publisher, empty for none, and the package.

    Raises
    ------
    ManifestError
        If the text is no package reference.
    """
    try:
        return parse_package_reference(text)
    except ValueError as error:
        raise ManifestError(str(error)) from error


def _own_name(root: Path, member: str) -> str:
    """The qualified name of the package in a directory.

    Parameters
    ----------
    root : Path
        The package's directory.
    member : str
        The name its manifest declares.

    Returns
    -------
    str
        ``<workspace>/<member>`` for a member of a named workspace, else the
        name alone.

    Raises
    ------
    ManifestError
        If the workspace manifest is malformed.
    """
    enclosing = member_workspace_root(root)
    workspace = "" if enclosing is None else read_workspace_manifest(enclosing).name
    return PackageName(member=member, workspace=workspace).render()


def _cache(directory: Path) -> GitCache:
    root = find_package_root(directory)
    if root is not None:
        return GitCache.for_package(root)
    return GitCache(Path.home() / ".cache" / "quivers" / "packages")


def _scaffold_main(args: argparse.Namespace) -> int:
    manifest = scaffold(
        Path(args.directory), args.name, new=args.cmd == "new", literate=args.literate
    )
    print(f"created {manifest}")
    return 0


def _add_workspace(args: argparse.Namespace) -> int:
    if args.dependency is not None:
        raise ManifestError("give either a package or --workspace, not both")
    if args.rev or args.publisher or args.path or args.git:
        raise ManifestError(
            "--workspace names a published workspace and takes no --rev, --publisher, "
            "--path, or --git"
        )
    workspace = _workspace(args)
    reference, version = _reference(args.workspace)
    try:
        publisher, name = parse_workspace_reference(reference)
    except ValueError as error:
        raise ManifestError(
            f"--workspace {args.workspace!r} is not a workspace reference: write "
            "<name>, @<handle>/<name>, or @<did>/<name>, optionally followed by "
            f"@<version> ({error})"
        ) from error
    if publisher and args.index:
        raise ManifestError("a publisher-qualified workspace already names its source")
    label = args.label or name
    if version is None:
        url = "" if publisher else _registry_url(workspace.root, args.index)
        _uri, version = newest_workspace_release(url, reference)
    path = workspace.root / "qvr.toml"
    fields = {"version": version.render()}
    if args.index:
        fields["index"] = args.index
    fields["workspace"] = reference
    lock = workspace.edit_dependencies(
        lambda text: workspace_edit(text, label, fields, where=str(path)),
        relock=not args.no_lock,
        adding=True,
        jobs=_lock_jobs(args),
    )
    print(f"added workspace {label} ({reference} {version.render()}) to {path}")
    if lock is not None:
        print(f"wrote {workspace.root / 'qvr.lock'}")
    return 0


def _add_main(args: argparse.Namespace) -> int:
    if args.workspace is not None:
        return _add_workspace(args)
    if args.label is not None:
        raise ManifestError("--as names a workspace label; use it with --workspace")
    if args.dependency is None:
        raise ManifestError(
            "qvr add needs a package, [WORKSPACE/]NAME[@VERSION], or --workspace "
            "WORKSPACE[@VERSION]"
        )
    workspace = _workspace(args)
    text, version = _reference(args.dependency)
    manifest = read_manifest(workspace.root)
    publisher, named = _package_reference(text)
    if publisher and any((args.index, args.git, args.path, args.publisher)):
        raise ManifestError("a publisher-qualified dependency already names its source")
    publisher = publisher or args.publisher or ""
    name = named.member
    if name == STANDARD_LIBRARY_NAME:
        raise ManifestError(f"{name} ships with Quivers and is already available")
    declared = manifest.dependency(name)
    if declared is not None:
        raise ManifestError(
            f"{workspace.root / 'qvr.toml'} already declares a dependency on "
            f"{declared.identity().render()}"
        )
    if args.rev and not args.git:
        raise ManifestError("--rev requires --git")
    if args.path or args.git:
        if version is not None:
            raise ManifestError("omit @VERSION when adding a path or git dependency")
        if named.workspace:
            raise ManifestError(
                f"a path or git dependency is identified by its place: name it {name}"
            )
        if args.path:
            relative = os.path.relpath(Path(args.path).absolute(), workspace.root)
            fields = {"path": Path(relative).as_posix()}
        else:
            fields = {"git": args.git}
        if args.rev:
            fields["rev"] = args.rev
    else:
        reference = f"@{publisher}/{named.render()}" if publisher else named.render()
        if version is None:
            url = "" if publisher else _registry_url(workspace.root, args.index)
            version = registry_entry(
                url, reference, workspace.cache, for_build=True
            ).version
        fields = {"version": version.render()}
        if args.index:
            fields["index"] = args.index
        if publisher or named.workspace:
            fields["package"] = reference
    path = workspace.root / "qvr.toml"
    lock = workspace.edit_dependencies(
        lambda text: dependency_edit(text, name, fields, where=str(path)),
        relock=not args.no_lock,
        adding=True,
        jobs=_lock_jobs(args),
    )
    print(
        f"added {named.render()}"
        + (f" {version.render()}" if version is not None else "")
        + f" to {path}"
    )
    if lock is not None:
        print(f"wrote {workspace.root / 'qvr.lock'}")
    return 0


def _remove_main(args: argparse.Namespace) -> int:
    if (args.name is None) == (args.workspace is None):
        raise ManifestError(
            "qvr remove needs either a package, [WORKSPACE/]NAME, or --workspace LABEL"
        )
    workspace = _workspace(args)
    path = workspace.root / "qvr.toml"
    if args.workspace is not None:
        label = args.workspace
        lock = workspace.edit_dependencies(
            lambda text: workspace_edit(text, label, where=str(path)),
            relock=not args.no_lock,
            jobs=_lock_jobs(args),
        )
        print(f"removed workspace {label} from {path}")
    else:
        _actor, named = _package_reference(args.name)
        held = read_manifest(workspace.root).dependency(named.member)
        name = _import_name(
            args.name,
            held.identity() if held is not None else None,
            held.source.publisher
            if held is not None and isinstance(held.source, PackageSource)
            else "",
            str(path),
        )
        lock = workspace.edit_dependencies(
            lambda text: dependency_edit(text, name, where=str(path)),
            relock=not args.no_lock,
            jobs=_lock_jobs(args),
        )
        assert held is not None
        print(f"removed {held.identity().render()} from {path}")
    if lock is not None:
        print(f"wrote {workspace.root / 'qvr.lock'}")
    return 0


def _update_main(args: argparse.Namespace) -> int:
    workspace = _workspace(args)
    old = read_lockfile(workspace.root)
    _actor, named = _package_reference(args.name)
    held = old.package(named.member) if old is not None else None
    name = (
        _import_name(
            args.name,
            held.identity() if held is not None else None,
            did_of(held.location)
            if held is not None and held.source == "atproto"
            else "",
            str(workspace.root / "qvr.lock"),
        )
        if old is not None
        else named.member
    )
    lock = workspace.update(name, dry_run=args.dry_run, jobs=_lock_jobs(args))
    if args.dry_run and old is not None:
        _print_update(old, lock)
        return 0
    pin = lock.package(name)
    assert pin is not None
    print(
        f"locked {pin.identity().render()} {pin.version.render()} in "
        f"{workspace.root / 'qvr.lock'}"
    )
    for line in _succession_lines(_newly_crossed(old, lock), pin.location):
        print(line)
    return 0


def _newly_crossed(old: Lockfile | None, new: Lockfile) -> Lockfile:
    """The new lockfile, keeping only the successions the old one lacks."""
    known = {item.claim for item in old.successions} if old is not None else set()
    return new.with_(
        successions=tuple(item for item in new.successions if item.claim not in known)
    )


def _print_update(old: Lockfile, new: Lockfile) -> None:
    """Print each changed selection, with the successions it newly crosses.

    Parameters
    ----------
    old : Lockfile
        The lockfile before the update.
    new : Lockfile
        The lockfile after it.
    """
    names = sorted({pin.name for lock in (old, new) for pin in lock.packages})
    crossed = _newly_crossed(old, new)
    changed = False
    for name in names:
        before, after = old.package(name), new.package(name)
        if before == after:
            continue
        changed = True
        if before is None:
            assert after is not None
            print(f"add {after.identity().render()} {after.version.render()}")
        elif after is None:
            print(f"remove {before.identity().render()} {before.version.render()}")
        elif before.identity() != after.identity():
            print(
                f"replace {before.identity().render()} {before.version.render()} -> "
                f"{after.identity().render()} {after.version.render()}"
            )
        elif before.version != after.version:
            print(
                f"update {after.identity().render()} {before.version.render()} -> "
                f"{after.version.render()}"
            )
        elif before.commit != after.commit:
            print(
                f"update {after.identity().render()} {before.commit[:12]} -> "
                f"{after.commit[:12]}"
            )
        else:
            print(
                f"refresh pins for {after.identity().render()} {after.version.render()}"
            )
        if after is not None:
            for line in _succession_lines(crossed, after.location):
                print(line)
    if not changed:
        print("all package selections are current")


def _search_main(args: argparse.Namespace) -> int:
    directory = Path.cwd()
    url = _registry_url(directory, args.index)
    for name, version, origin in search(url, args.query, _cache(directory)):
        print(f"{name} {version.render()}  {origin}")
    return 0


def _lineage_lines(directory: Path, publisher: str, name: PackageName) -> list[str]:
    """The lineage of a publication, as ``qvr info`` reports it.

    The trusted indexes are the enclosing package's (`trust_set`), or the
    Quivers registry outside a package.
    """
    view = ProvenanceView()
    root = find_package_root(directory)
    trust = (
        trust_set(read_manifest(root), view)
        if root is not None
        else (actor_of(DEFAULT_INDEX_URL),)
    )
    did = publisher if is_did(publisher) else view.repository(publisher).did
    publication = package_uri(did, name)
    found = lineage_of(publication, lineages(successions(publication, view, trust)))
    if len(found.publications) < 2:
        return []
    lines = [f"lineage    {found.head}"]
    for step in found.successions:
        how = ", ".join(f"{item.kind} by {did_of(item.uri)}" for item in step.evidence)
        if found.publications.index(step.successor) <= found.publications.index(
            publication
        ):
            lines.append(f"moved from {step.predecessor} ({how})")
        else:
            lines.append(f"moved to   {step.successor} ({how})")
    return lines


def _workspace_info_main(args: argparse.Namespace) -> int:
    """Print a workspace's releases and the members of one of them.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command line, with the workspace reference and the index.

    Returns
    -------
    int
        Exit code 0.
    """
    reference, version = _reference(args.workspace)
    url = "" if reference.startswith("@") else _registry_url(Path.cwd(), args.index)
    workspace = workspace_info(url, reference, version)
    release = workspace.release
    print(f"workspace  {workspace.name}")
    print(f"publisher  @{workspace.publisher}/{workspace.name}")
    if url:
        print(f"registry   {url}")
    if workspace.grant is not None:
        print(f"grant      {workspace.grant.status}")
    print(
        "releases   "
        + ", ".join(item.render() for item in reversed(workspace.versions))
    )
    print(f"release    {release.version.render()}")
    print(f"source     {release.git} at {release.commit}")
    if release.subdir:
        print(f"directory  {release.subdir}")
    for member in release.members:
        name = PackageName(member=member.name, workspace=workspace.name)
        print(f"member     {name.render()} {member.version.render()}")
    return 0


def _info_main(args: argparse.Namespace) -> int:
    if (args.dependency is None) == (args.workspace is None):
        raise ManifestError(
            "qvr info needs either a package, [@PUBLISHER/][WORKSPACE/]NAME[@VERSION], "
            "or --workspace [@PUBLISHER/]WORKSPACE[@VERSION]"
        )
    if args.workspace is not None:
        return _workspace_info_main(args)
    directory = Path.cwd()
    name, version = _reference(args.dependency)
    url = "" if name.startswith("@") else _registry_url(directory, args.index)
    package = registry_info(url, name, _cache(directory), version)
    print(package.name.render())
    if package.publisher:
        print(f"publisher  @{package.publisher}/{package.name.render()}")
    if url:
        print(f"registry   {url}")
    if package.grant is not None:
        print(
            f"official   through {package.listing.name} "
            f"{package.listing.version.render()} ({package.grant.status})"
            if package.listing is not None
            else f"official   by its own grant ({package.grant.status})"
        )
    if package.publisher:
        for line in _lineage_lines(directory, package.publisher, package.name):
            print(line)
    for label, versions in (
        ("available", package.available),
        ("yanked", package.yanked),
    ):
        values = ", ".join(v.render() for v in reversed(versions))
        print(f"{label:<10} {values or 'none'}")
    if package.entry is not None:
        entry = package.entry
        print(f"release    {entry.version.render()}")
        if entry.quivers:
            print(f"quivers    {entry.quivers}")
        print(f"source     {entry.url} at {entry.commit}")
        if entry.subdir:
            print(f"directory  {entry.subdir}")
        if entry.documentation:
            print(f"docs       {entry.documentation}")
        for dependency in entry.dependencies:
            print(
                f"requires   {dependency.identity().render()} "
                f"{dependency.minimum.render()}"
            )
    return 0


def _whoami_main(_args: argparse.Namespace) -> int:
    handle, did, pds, source = publisher_identity()
    print(f"{handle + ' ' if handle else ''}{did}")
    print(f"PDS {pds} ({source})")
    return 0


def _logout_main(_args: argparse.Namespace) -> int:
    removed = remove_publisher_login()
    print(
        "removed the saved atproto session" if removed else "no saved atproto session"
    )
    if os.environ.get(IDENTIFIER_VARIABLE):
        print("atproto credentials from the environment remain active")
    return 0


def _docs_main(args: argparse.Namespace) -> int:
    directory = Path.cwd()
    name, version = _reference(args.dependency)
    url = "" if name.startswith("@") else _registry_url(directory, args.index)
    entry = registry_entry(url, name, _cache(directory), version)
    if not entry.documentation:
        raise PackageIndexError(
            f"{entry.identity().render()} {entry.version.render()} has no "
            "documentation URL"
        )
    print(entry.documentation)
    return 0


def _yank_main(args: argparse.Namespace) -> int:
    name, version = _reference(args.dependency)
    if version is None:
        raise VersionError("qvr yank needs a version: [WORKSPACE/]NAME@VERSION")
    publisher = Publisher(connect_owned_repository(args.publisher))
    uri = publisher.yank(parse_package_name(name), version, yanked=not args.undo)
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
        lockfile = workspace.plan_lock(
            features=features, check=args.check, jobs=_lock_jobs(args)
        )
        if args.check:
            for line in _revoked_since_lock(workspace, lockfile):
                print(line, file=sys.stderr)
        plans.append((workspace, lockfile))
    for workspace, locked in plans:
        workspace.write_lock(locked)
        _print_lock(workspace, locked)
    return 0


def _revoked_since_lock(workspace: Workspace, planned: Lockfile) -> list[str]:
    """Warn of each succession the current lockfile records that no longer holds.

    A succession the new lock no longer records is reported when it is no
    longer established for the package's trusted indexes, so a build that
    crossed it will not cross it again.
    """
    current = read_lockfile(workspace.root)
    if current is None:
        return []
    kept = {item.claim for item in planned.successions}
    view = ProvenanceView()
    trust = trust_set(read_manifest(workspace.root), view)
    lines: list[str] = []
    for entry in current.successions:
        if entry.claim in kept:
            continue
        established = {
            item.claim.uri for item in successions(entry.predecessor, view, trust)
        }
        if entry.claim not in established:
            lines.append(
                f"warning[succession-revoked-since-lock]: qvr.lock records the "
                f"succession {entry.claim} from {entry.predecessor} to "
                f"{entry.successor}, which is no longer established; the new lock "
                "does not cross it"
            )
    return lines


def _lock_jobs(args: argparse.Namespace) -> int:
    return args.jobs if args.jobs is not None else min(4, os.process_cpu_count() or 1)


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


def _succession_lines(locked: Lockfile, publication: str) -> list[str]:
    """The ``succeeds`` lines of a locked publication, newest step first."""
    lines: list[str] = []
    current = publication
    seen = {current}
    while True:
        step = next(
            (item for item in locked.successions if item.successor == current), None
        )
        if step is None or step.predecessor in seen:
            return lines
        how = ", ".join(
            f"endorsed by {did_of(item.uri)}"
            if item.kind == "endorsement"
            else f"attested by {did_of(item.uri)} for {did_of(step.predecessor)}"
            for item in step.evidence
        )
        lines.append(f"  succeeds {step.predecessor}" + (f" ({how})" if how else ""))
        current = step.predecessor
        seen.add(current)


def _print_lock(workspace: Workspace, locked: Lockfile) -> None:
    for package in locked.packages:
        modules = len(package.modules)
        where = package.location or package.source
        print(
            f"locked {package.identity().render()} {package.version.render()} ({where}"
            + (f" at {package.commit[:12]}" if package.commit else "")
            + f"), {modules} module{'s' if modules != 1 else ''}"
        )
        for line in _succession_lines(locked, package.location):
            print(line)
    for granted in locked.grants:
        kind = (
            "workspace"
            if collection_of(granted.subject) == WORKSPACE_COLLECTION
            else "package"
        )
        note = "" if granted.status == "active" else f" ({granted.status})"
        print(
            f"locked grant of {granted.name} to a {kind} by {granted.index}: "
            f"{granted.subject}{note}"
        )
    for listing in locked.listings:
        _did, listed = split_package_uri(listing.package)
        print(
            f"locked listing of {listed.render()} in {listing.release} (record "
            f"{listing.record})"
        )
    for handle in locked.handles:
        print(f"locked handle {handle.handle}: {handle.did}")
    for release in locked.workspaces:
        print(
            f"locked workspace {release.uri} {release.version.render()} (record "
            f"{release.record}): {', '.join(release.members)}"
        )
    for owner, pins in (
        (_own_name(workspace.root, locked.root), locked.data),
        *((package.identity().render(), package.data) for package in locked.packages),
    ):
        for datum in pins:
            what = (
                f"{datum.uri}, {datum.records} records"
                if datum.source == "layers"
                else datum.location
            )
            print(
                f"locked data {datum.name} of {owner} ({what}) blake3:{datum.blake3[:12]}"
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
        locked, modules = workspace.build(offline=args.offline)
        print(
            f"built {_own_name(workspace.root, locked.root)}: "
            f"{len(modules)} module{'s' if len(modules) != 1 else ''} "
            f"against {len(locked.packages)} pinned package"
            f"{'s' if len(locked.packages) != 1 else ''}"
        )
    return 0


def _fetch_main(args: argparse.Namespace) -> int:
    for workspace in _workspaces(args):
        lock = workspace.fetch()
        count = len(lock.packages)
        print(
            f"cached {_own_name(workspace.root, lock.root)} and its {count} pinned "
            f"dependenc{'ies' if count != 1 else 'y'}"
        )
    return 0


def _locked_name(text: str | None, lock: Lockfile, own: str, place: str) -> str:
    """The import name of the package a graph command starts at.

    The lockfile names publishers by DID, so a handle it did not resolve is
    refused with the DID to write in its place.

    Parameters
    ----------
    text : str | None
        The argument: an import name, a package reference, or ``None`` for
        the root package.
    lock : Lockfile
        The lockfile.
    own : str
        The root package's qualified name.
    place : str
        The lockfile's path, for the refusal.

    Returns
    -------
    str
        The import name, which the lockfile's edges are keyed by.

    Raises
    ------
    ManifestError
        If the lockfile has no such package, or has another one of the same
        import name.
    """
    if text is None or text in (lock.root, own):
        return lock.root
    publisher, named = _package_reference(text)
    pin = lock.package(named.member)
    did = lock.did(publisher)
    return _import_name(
        text if did is None else f"@{did}/{named.render()}",
        pin.identity() if pin is not None else None,
        did_of(pin.location) if pin is not None and pin.source == "atproto" else "",
        place,
    )


def _graph_main(args: argparse.Namespace) -> int:
    workspace = _workspace(args)
    lock = workspace.require_lock()
    own = _own_name(workspace.root, lock.root)
    name = _locked_name(args.name, lock, own, str(workspace.root / "qvr.lock"))
    packages = {pin.name: pin for pin in lock.packages}
    edges = {lock.root: lock.dependencies}
    edges.update({pin.name: pin.dependencies for pin in lock.packages})
    if args.cmd == "why":
        parents: dict[str, list[str]] = {item: [] for item in edges}
        for parent, children in sorted(edges.items()):
            for child in children:
                if child in parents:
                    parents[child].append(parent)
        edges = {child: tuple(owners) for child, owners in parents.items()}
    seen: set[str] = set()
    via: dict[str, list[str]] = {}
    for release in lock.workspaces:
        _did, label = split_workspace_uri(release.uri)
        for member in release.members:
            via.setdefault(member, []).append(
                f"workspace {label} {release.version.render()}"
            )

    pending = [(name, "", "")]
    while pending:
        node, prefix, marker = pending.pop()
        pin = packages.get(node)
        shown = (
            f"{pin.identity().render()} {pin.version.render()}"
            if pin is not None
            else own
        )
        children = edges.get(node, ())
        repeated = node in seen and bool(children)
        through = f" (via {', '.join(via[node])})" if node in via else ""
        print(f"{prefix}{marker}{shown}{through}{' (*)' if repeated else ''}")
        if repeated:
            continue
        seen.add(node)
        indent = prefix + {"└── ": "    ", "├── ": "│   ", "": ""}[marker]
        pending.extend(
            (child, indent, "└── " if index == len(children) - 1 else "├── ")
            for index, child in reversed(tuple(enumerate(children)))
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
    name = _own_name(workspace.root, diff.package)
    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "package": name,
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
        f"{name}: a {diff.level} change from {diff.old_version.render()}; "
        f"the next version is {diff.required().render()}"
    )
    return 0


def _republished(reference: str | None) -> PublishedVersion | None:
    """The release ``--republish @<publisher>/[<workspace>/]<name>@<version>`` names."""
    if reference is None:
        return None
    named, version = _reference(reference)
    if version is None:
        raise ReleaseError(
            f"--republish {reference}: name the release as "
            "@<handle-or-did>/[<workspace>/]<name>@<version>"
        )
    publisher, name = parse_package_reference(named)
    return Publisher.open(publisher).version(name, version)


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
        if not args.dry_run:
            require_released_surface()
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
                dry_run=args.dry_run,
                republish=_republished(args.republish),
            )
        else:
            if args.republish is not None:
                raise ReleaseError(
                    "--republish names a release of another publisher; a git index "
                    "has one publisher"
                )
            entry = publish(
                Path(target),
                url,
                revision,
                cache,
                documentation=args.docs,
                subdir=subdir,
                dry_run=args.dry_run,
            )
            destination = target
    except _FAILURES as error:
        return _fail(error)
    action = "would publish" if args.dry_run else "published"
    commit = entry.commit if args.dry_run else entry.commit[:12]
    print(
        f"{action} {entry.identity().render()} {entry.version.render()} ({entry.url} at {commit}) to {destination}"
    )
    if args.dry_run:
        if entry.quivers:
            print(f"quivers        {entry.quivers}")
        print(f"language       {entry.language}")
        if entry.documentation:
            print(f"documentation  {entry.documentation}")
        for requirement in entry.dependencies:
            print(
                f"requires       {requirement.identity().render()} "
                f"{requirement.minimum.render()}"
            )
    return 0


def _publish_workspace_main(args: argparse.Namespace) -> int:
    directory = Path.cwd()
    workspace = find_workspace_root(directory)
    cache = (
        GitCache(Path(args.cache))
        if args.cache
        else (GitCache.for_package(workspace) if workspace else _cache(directory))
    )
    url, revision, subdir = publication_source(
        workspace or directory, args.git or "", args.rev, args.subdir
    )
    if args.check or args.dry_run:
        publisher = args.publisher
        if publisher is None:
            _, did, _, _ = publisher_identity()
            publisher = f"at://{did}"
        repository = connect_repository(publisher)
    else:
        require_released_surface()
        repository = connect_owned_repository(args.publisher)
    result = publish_workspace(
        repository,
        Version.parse(args.version),
        url,
        revision,
        cache,
        subdir=subdir,
        documentation=args.docs,
        display_name=args.display_name,
        description=args.description,
        dry_run=args.dry_run,
        check=args.check,
        exact_members=args.exact_members,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"{result['status']} workspace {result['name']} {result['version']} at {result['uri']} ({result['commit']})"
        )
    return 0


def _metadata_main(args: argparse.Namespace) -> int:
    if args.clear_tags and (args.tag or args.grounded_tag):
        raise PackageIndexError(
            "--clear-tags cannot be combined with --tag or --grounded-tag"
        )
    if args.clear_examples and args.example:
        raise PackageIndexError("--clear-examples cannot be combined with --example")
    tags = None
    if args.clear_tags or args.tag or args.grounded_tag:
        tags = [(label, None) for label in args.tag or ()]
        tags.extend((label, uri) for label, uri in args.grounded_tag or ())
    examples = None
    if args.clear_examples or args.example:
        examples = tuple(args.example or ())
    uri = write_package_metadata(
        connect_owned_repository(None),
        args.name,
        description=args.description,
        tags=tags,
        cache=_cache(Path.cwd()),
        source=args.source,
        examples=examples,
    )
    print(f"updated {args.name} metadata at {uri}")
    return 0


def _request_grant_main(args: argparse.Namespace) -> int:
    from quivers.packages._grant_requests import request_grant

    uri = request_grant(
        args.index or DEFAULT_INDEX_URL,
        args.workspace or args.name,
        workspace=args.workspace is not None,
    )
    print(f"requested review at {uri}")
    return 0


def _notify_grants_main(args: argparse.Namespace) -> int:
    from quivers.packages._grant_notifications import notify_grants

    state = (
        Path(args.state)
        if args.state
        else Path.home() / ".local/state/quivers/grants.sqlite3"
    )
    return notify_grants(
        args.index or DEFAULT_INDEX_URL,
        publishers=args.publisher or (),
        relay=args.relay,
        emails=args.email or (),
        mentions=args.mention or (),
        bot=args.bot,
        state=state,
        dry_run=args.dry_run,
    )


def grant_main(args: argparse.Namespace) -> int:
    """Run ``qvr grant``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when the grant was written, 1 on a refusal, 2 on an unknown status or
        when the arguments name no one package or workspace.
    """
    try:
        status = grant_status(str(args.status))
    except ValueError as error:
        print(f"qvr grant: --status: {error}", file=sys.stderr)
        return 2
    targets = [str(target) for target in args.targets]
    index = (
        targets.pop(0)
        if targets and is_atproto_index(targets[0])
        else DEFAULT_INDEX_URL
    )
    subjects = [*targets, *([args.workspace] if args.workspace is not None else [])]
    if len(subjects) != 1:
        print(
            "qvr grant: name one package, [INDEX] @<handle-or-did>/<name>, or one "
            "workspace, [INDEX] --workspace @<handle-or-did>/<name>",
            file=sys.stderr,
        )
        return 2
    try:
        granted, uri = grant(
            index,
            subjects[0],
            workspace=args.workspace is not None,
            status=status,
        )
    except _FAILURES as error:
        return _fail(error)
    print(
        f"granted {granted.name} to the {granted.kind()} {granted.subject} ({granted.status}) at {uri}"
    )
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
    reference, at, versions = spec.rpartition("@")
    old_text, dots, new_text = versions.partition("..")
    if not at or not dots or not reference:
        print(
            f"qvr migrate: --dependency takes [WORKSPACE/]NAME@OLD..NEW, e.g. "
            f"logics/worlds@1.0.0..2.0.0, not {spec!r}",
            file=sys.stderr,
        )
        return 2
    try:
        old = Version.parse(old_text)
        new = Version.parse(new_text)
        workspace = _workspace(args)
        lock = workspace.require_lock()
        name = _locked_name(
            reference, lock, lock.root, str(workspace.root / "qvr.lock")
        )
        pin = lock.package(name)
        shown = pin.identity().render() if pin is not None else name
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
            f"{shown} {old.render()} to {new.render()}; their files are unchanged",
            file=sys.stderr,
        )
        return 1
    if not args.dry_run and changed:
        print(f"run `qvr lock` to pin {shown} {new.render()}")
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
        "remove": _remove_main,
        "docs": _docs_main,
        "init": _scaffold_main,
        "login": _login_main,
        "new": _scaffold_main,
        "search": _search_main,
        "update": _update_main,
        "yank": _yank_main,
        "info": _info_main,
        "logout": _logout_main,
        "whoami": _whoami_main,
        "lock": lock_main,
        "build": build_main,
        "fetch": _fetch_main,
        "tree": _graph_main,
        "why": _graph_main,
        "bump": bump_main,
        "publish": publish_main,
        "metadata": _metadata_main,
        "publish-workspace": _publish_workspace_main,
        "grant": grant_main,
        "request-grant": _request_grant_main,
        "notify-grants": _notify_grants_main,
    }
    try:
        return commands[str(args.cmd)](args)
    except _FAILURES as error:
        return _fail(error)


__all__: list[str] = []
