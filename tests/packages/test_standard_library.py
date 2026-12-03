"""The standard library as the builtin package every package depends on."""

from __future__ import annotations

from pathlib import Path

import pytest

import quivers
from quivers.packages.resolve import ResolutionError
from quivers.packages.sources import standard_library
from quivers.packages.workspace import Workspace
from quivers.qiec.entries import invoke_entry

from tests.packages._support import package_manifest, write_package

EXTRA = """export define half(x : Real) : Real !{} =
    return x / 2.0
"""

APP = """import std.extra

define main() : Real !{} =
    let h <- std.extra.half(3.0)
    return h
"""


def _library(tmp_path: Path) -> Path:
    root = tmp_path / "stdlib"
    (root / "std").mkdir(parents=True)
    (root / "std" / "extra.qvr").write_text(EXTRA, encoding="utf-8")
    return root


def test_the_builtin_package_exposes_every_module_below_std(tmp_path: Path) -> None:
    package = standard_library(_library(tmp_path))
    assert package.name == "std"
    assert package.source == "builtin"
    assert package.implicit
    assert package.manifest.modules == ("std.extra",)
    assert (
        package.version.render() == quivers.__version__.split("+")[0].split(".dev")[0]
    )
    assert "std.semiring" in standard_library().manifest.modules


def test_every_package_depends_on_it_without_naming_it(tmp_path: Path) -> None:
    library = _library(tmp_path)
    root = write_package(
        tmp_path / "app", package_manifest("app", "0.1.0"), {"app.lib": APP}
    )
    workspace = Workspace(root, standard_library_root=library)
    locked = workspace.lock()
    assert locked.dependencies == ("std",)
    std = locked.package("std")
    assert std is not None
    assert (std.source, std.location, std.commit, std.modules) == (
        "builtin",
        "",
        "",
        (),
    )
    _locked, modules = workspace.build()
    assert modules[0].qiec is not None
    assert invoke_entry(modules[0].qiec, "main").to_data()["value"] == 1.5


def test_naming_it_as_a_dependency_is_refused(tmp_path: Path) -> None:
    root = write_package(
        tmp_path / "app",
        package_manifest("app", "0.1.0", 'std = { path = "../std" }\n'),
        {"app.lib": APP},
    )
    with pytest.raises(ResolutionError, match="ships with quivers"):
        Workspace(root).resolve()


def test_the_shipped_semiring_module_is_importable_from_a_package(
    tmp_path: Path,
) -> None:
    root = write_package(
        tmp_path / "app",
        package_manifest("app", "0.1.0"),
        {
            "app.lib": "import std.semiring\n\ndefine one() : Real !{} =\n"
            "    return 1.0\n"
        },
    )
    workspace = Workspace(root)
    workspace.lock()
    _locked, modules = workspace.build()
    assert [module.path for module in modules] == ["app.lib"]
