"""Create package projects and edit their TOML manifests."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from pathlib import Path

import tomlkit
from tomlkit.exceptions import TOMLKitError
from tomlkit.items import Array

from quivers.dsl.literate.tangle import LITERATE_SUFFIX
from quivers.dsl.modules.loader import (
    MODULE_SUFFIX,
    MODULE_SUFFIXES,
    STANDARD_LIBRARY_NAME,
)
from quivers.packages.manifest import (
    MANIFEST_NAME,
    ManifestError,
    parse_manifest,
)


def scaffold(
    directory: Path,
    name: str | None = None,
    *,
    new: bool = False,
    literate: bool = False,
) -> Path:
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
    root = directory / "src"
    root.mkdir(parents=True, exist_ok=True)
    existing = [
        root / (name + suffix)
        for suffix in MODULE_SUFFIXES
        if (root / (name + suffix)).exists()
    ]
    if len(existing) > 1:
        raise ManifestError(
            f"ambiguous module {name}: both {existing[0]} and {existing[1]} exist"
        )
    if existing and not existing[0].is_file():
        raise ManifestError(f"{existing[0]} exists but is not a regular file")
    module = root / (name + (LITERATE_SUFFIX if literate else MODULE_SUFFIX))
    created = False
    if not existing:
        starter = "export define value() : Real !{} =\n    return 0.0\n"
        if literate:
            starter = (
                f"# {name}\n\nThe computation `value` returns zero.\n\n"
                f"```qvr\n{starter}```\n\n"
                "```qvr example\nexpect value() == 0 exactly\n```\n"
            )
        with module.open("x", encoding="utf-8") as file:
            file.write(starter)
            created = True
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


def dependency_edit(
    text: str, name: str, fields: Mapping[str, str] | None = None, *, where: str
) -> str:
    """Add or remove a dependency while retaining the manifest's formatting."""
    manifest = parse_manifest(text, where=where)
    found = manifest.dependency(name) is not None
    if name == STANDARD_LIBRARY_NAME:
        raise ManifestError(f"{name} ships with Quivers and is already available")
    if not found and fields is None:
        raise ManifestError(f"{where} declares no dependency on {name}")
    if found and fields is not None:
        raise ManifestError(f"{where} already declares a dependency on {name}")
    try:
        document = tomlkit.parse(text)
        if "dependencies" not in document:
            document.add("dependencies", tomlkit.table())
        dependencies = document["dependencies"]
        assert isinstance(dependencies, MutableMapping)
        if fields is None:
            del dependencies[name]
            if "features" in document:
                features = document["features"]
                assert isinstance(features, MutableMapping)
                for declaration in features.values():
                    items = (
                        declaration.get("dependencies")
                        if isinstance(declaration, Mapping)
                        else declaration
                    )
                    if isinstance(items, Array):
                        while name in items:
                            items.remove(name)
        else:
            entry = tomlkit.inline_table()
            entry.update(fields)
            dependencies[name] = entry
        return document.as_string()
    except TOMLKitError as error:
        raise ManifestError(f"{where}: {error}") from error


def workspace_edit(
    text: str, label: str, fields: Mapping[str, str] | None = None, *, where: str
) -> str:
    """Add or remove a ``[workspaces]`` entry while retaining the formatting.

    Parameters
    ----------
    text : str
        The manifest's text.
    label : str
        The entry's label.
    fields : Mapping[str, str] | None
        The entry's ``version`` and ``workspace`` to add it; ``None`` to
        remove it.
    where : str
        The manifest's file, for diagnostics.

    Returns
    -------
    str
        The edited text, which parses as a manifest.

    Raises
    ------
    ManifestError
        If the manifest is malformed, the label is already declared when
        adding or undeclared when removing, or the edited manifest does not
        parse.
    """
    manifest = parse_manifest(text, where=where)
    found = manifest.workspace(label) is not None
    if not found and fields is None:
        raise ManifestError(f"{where} declares no workspace {label}")
    if found and fields is not None:
        raise ManifestError(f"{where} already declares a workspace {label}")
    try:
        document = tomlkit.parse(text)
        if "workspaces" not in document:
            document.add("workspaces", tomlkit.table())
        workspaces = document["workspaces"]
        assert isinstance(workspaces, MutableMapping)
        if fields is None:
            del workspaces[label]
        else:
            entry = tomlkit.inline_table()
            entry.update(fields)
            workspaces[label] = entry
        edited = document.as_string()
    except TOMLKitError as error:
        raise ManifestError(f"{where}: {error}") from error
    parse_manifest(edited, where=where)
    return edited


__all__: list[str] = []
