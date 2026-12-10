"""Group package projects in a workspace with a shared source cache."""

from __future__ import annotations

import tomllib
from pathlib import Path

from quivers.packages.git import GitCache
from quivers.packages.manifest import MANIFEST_NAME, ManifestError, read_manifest
from quivers.packages.workspace import Workspace

WORKSPACE_NAME = "qvr-workspace.toml"


def find_workspace_root(start: Path) -> Path | None:
    """Return the nearest directory holding a workspace manifest."""
    current = start.resolve()
    return next(
        (
            root
            for root in (current, *current.parents)
            if (root / WORKSPACE_NAME).is_file()
        ),
        None,
    )


def workspace_members(root: Path) -> tuple[Workspace, ...]:
    """Read the workspace's package directories and provide their shared cache."""
    path = root / WORKSPACE_NAME
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ManifestError(f"{path}: {error}") from error
    table = document.get("workspace")
    members = table.get("members") if isinstance(table, dict) else None
    if (
        set(document) != {"workspace"}
        or not isinstance(table, dict)
        or set(table) != {"members"}
        or not isinstance(members, list)
        or not members
        or not all(isinstance(member, str) and member for member in members)
    ):
        raise ManifestError(
            f"{path}: workspace.members must be a nonempty list of directories"
        )
    cache = GitCache.for_package(root)
    projects: dict[str, Workspace] = {}
    for member in members:
        relative = Path(member)
        directory = (root / relative).resolve()
        if relative.is_absolute() or not directory.is_relative_to(root):
            raise ManifestError(f"{path}: member {member!r} is outside the workspace")
        if not (directory / MANIFEST_NAME).is_file():
            raise ManifestError(f"{path}: member {member!r} has no {MANIFEST_NAME}")
        name = read_manifest(directory).name
        if name in projects:
            raise ManifestError(f"{path}: the workspace lists package {name} twice")
        projects[name] = Workspace(directory, cache=cache)
    return tuple(projects[name] for name in sorted(projects))


__all__: list[str] = []
