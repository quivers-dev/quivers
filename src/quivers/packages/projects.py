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


__all__ = ["WORKSPACE_NAME", "find_workspace_root", "workspace_members"]
