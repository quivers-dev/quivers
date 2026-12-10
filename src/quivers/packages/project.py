"""Create package projects and edit their TOML manifests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import tomlkit
from tomlkit.exceptions import TOMLKitError
from tomlkit.items import InlineTable, Table

from quivers._atomic import atomic_output, exclusive_file_lock
from quivers.dsl.modules.loader import STANDARD_LIBRARY_NAME
from quivers.packages.manifest import (
    MANIFEST_NAME,
    ManifestError,
    find_package_root,
    parse_manifest,
)


def scaffold(directory: Path, name: str | None = None, *, new: bool = False) -> Path:
    """Create a manifest and starter module, preserving files in an existing directory."""
    directory = directory.resolve()
    name = name if name is not None else directory.name.replace("-", "_")
    if name == STANDARD_LIBRARY_NAME:
        raise ManifestError(f"{name!r} is reserved for the standard library")
    text = tomlkit.dumps(
        {
            "package": {
                "name": name,
                "version": "0.1.0",
                "modules": [name],
                "source": "src",
            }
        }
    )
    manifest = directory / MANIFEST_NAME
    parse_manifest(text, where=str(manifest))
    if new:
        try:
            directory.mkdir(parents=True)
        except FileExistsError as error:
            raise ManifestError(
                f"{directory} already exists. Use qvr init there."
            ) from error
    if manifest.exists():
        raise ManifestError(f"{manifest} already exists")
    module = directory / "src" / f"{name}.qvr"
    module.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with module.open("x", encoding="utf-8") as file:
            created = True
            file.write("export define value() : Real !{} =\n    return 0.0\n")
    except FileExistsError:
        if not module.is_file():
            raise ManifestError(f"{module} exists but is not a regular file") from None
    try:
        with manifest.open("x", encoding="utf-8") as file:
            file.write(text)
    except OSError:
        if created:
            module.unlink()
        raise
    if new:
        (directory / ".gitignore").write_text(".qvr/\n", encoding="utf-8")
        (directory / "README.md").write_text(f"# {name}\n", encoding="utf-8")
    return manifest


def add_dependency(directory: Path, name: str, fields: Mapping[str, str]) -> Path:
    """Add a dependency to an existing manifest, preserving its formatting."""
    root = find_package_root(directory)
    if root is None:
        raise ManifestError(f"no {MANIFEST_NAME} at or above {directory}")
    path = root / MANIFEST_NAME
    cache = root / ".qvr"
    cache.mkdir(exist_ok=True)
    with exclusive_file_lock(cache / "manifest.lock"):
        _edit_dependency(path, name, fields)
    return path


def _edit_dependency(path: Path, name: str, fields: Mapping[str, str]) -> None:
    text = path.read_text(encoding="utf-8")
    manifest = parse_manifest(text, where=str(path))
    if manifest.dependency(name) is not None:
        raise ManifestError(f"{path} already declares a dependency on {name}")
    if name == STANDARD_LIBRARY_NAME:
        raise ManifestError(f"{name} ships with Quivers and is already available")
    try:
        document = tomlkit.parse(text)
        if "dependencies" not in document:
            document.add("dependencies", tomlkit.table())
        dependencies = document["dependencies"]
        assert isinstance(dependencies, Table | InlineTable)
        entry = tomlkit.inline_table()
        entry.update(fields)
        dependencies[name] = entry
        updated = document.as_string()
    except TOMLKitError as error:
        raise ManifestError(f"{path}: {error}") from error
    parse_manifest(updated, where=str(path))
    with atomic_output(path) as output:
        output.write_text(updated, encoding="utf-8")
