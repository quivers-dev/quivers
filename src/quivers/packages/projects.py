"""Group package projects in a workspace with a shared source cache."""

from __future__ import annotations

from pathlib import Path

from quivers.packages.git import GitCache
from quivers.packages.manifest import (
    MANIFEST_NAME,
    WORKSPACE_MANIFEST_NAME,
    ManifestError,
    find_workspace_root,
    read_manifest,
    read_workspace_manifest,
)
from quivers.packages.workspace import Workspace

WORKSPACE_NAME = WORKSPACE_MANIFEST_NAME


def workspace_members(root: Path) -> tuple[Workspace, ...]:
    """Read the workspace's package directories and provide their shared cache.

    Parameters
    ----------
    root : Path
        The directory holding ``qvr-workspace.toml``.

    Returns
    -------
    tuple[Workspace, ...]
        One workspace per member package, by package name, sharing the
        workspace's git cache.

    Raises
    ------
    ManifestError
        If the workspace manifest is malformed, a member lies outside the
        workspace or has no manifest, or two members are one package.
    """
    path = root / WORKSPACE_NAME
    workspace = read_workspace_manifest(root)
    cache = GitCache.for_package(root)
    projects: dict[str, Workspace] = {}
    for member in workspace.members:
        relative = Path(member)
        directory = (root / relative).resolve()
        if relative.is_absolute() or not directory.is_relative_to(root.resolve()):
            raise ManifestError(f"{path}: member {member!r} is outside the workspace")
        if not (directory / MANIFEST_NAME).is_file():
            raise ManifestError(f"{path}: member {member!r} has no {MANIFEST_NAME}")
        name = read_manifest(directory).name
        if name in projects:
            raise ManifestError(f"{path}: the workspace lists package {name} twice")
        projects[name] = Workspace(directory, cache=cache)
    return tuple(projects[name] for name in sorted(projects))


def sibling_directories(directory: Path) -> dict[str, Path]:
    """The other members of a package's workspace.

    Parameters
    ----------
    directory : Path
        The package's directory.

    Returns
    -------
    dict[str, Path]
        Each other member's directory by its package name, in the nearest
        workspace manifest at or above the package; empty when there is none
        or it does not list the package.

    Raises
    ------
    ManifestError
        If the workspace manifest or a member's manifest is malformed.
    """
    root = find_workspace_root(directory)
    if root is None:
        return {}
    resolved = directory.resolve()
    members = {
        read_manifest(member.root).name: member.root
        for member in workspace_members(root)
    }
    if resolved not in members.values():
        return {}
    return {name: found for name, found in members.items() if found != resolved}


__all__ = [
    "WORKSPACE_NAME",
    "find_workspace_root",
    "sibling_directories",
    "workspace_members",
]
