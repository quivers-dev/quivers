"""Hatch hook that bundles QVR parsers and the native special functions."""

from __future__ import annotations

import runpy
import shutil
import tempfile
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Produce a platform wheel containing source-bound parser libraries."""

    PLUGIN_NAME = "custom"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._temporary_directories: list[Path] = []

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if version != "standard":
            return

        root = Path(self.root)
        grammar_dir = root / "grammars" / "qvr"
        support = runpy.run_path(str(root / "src" / "quivers" / "_grammar_build.py"))

        output_root = Path(
            tempfile.mkdtemp(prefix=".quivers-native-", dir=self.directory)
        )
        self._temporary_directories.append(output_root)
        force_include = build_data.setdefault("force_include", {})
        force_include.update(support["_bundle_parsers"](grammar_dir, output_root))
        special_dir = root / "src" / "quivers" / "special"
        special = runpy.run_path(str(special_dir / "_native_build.py"))
        native = output_root / f"_incomplete_torch{special['_extension']()}"
        special["_compile"](native)
        force_include[str(native)] = f"quivers/special/{native.name}"
        build_data["pure_python"] = False
        build_data["infer_tag"] = True

    def finalize(
        self,
        version: str,
        build_data: dict[str, Any],
        artifact_path: str,
    ) -> None:
        del version, build_data, artifact_path
        self._remove_temporary_directories()

    def clean(self, versions: list[str]) -> None:
        del versions
        self._remove_temporary_directories()
        build_dir = Path(self.directory)
        if build_dir.is_dir():
            for candidate in build_dir.glob(".quivers-native-*"):
                if candidate.is_dir():
                    shutil.rmtree(candidate)

    def _remove_temporary_directories(self) -> None:
        for directory in self._temporary_directories:
            shutil.rmtree(directory, ignore_errors=True)
        self._temporary_directories.clear()
