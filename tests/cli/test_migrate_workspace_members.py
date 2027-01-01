"""A migration reads the members of a workspace from their sources.

A member that depends on another member by its published name is migrated
before either has a release: the other member's directory supplies the
dependency. The commands that build a package keep reading releases.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

import quivers.cli.migrate as migrate_cli  # noqa: E402
from quivers.packages.resolve import SiblingPackage  # noqa: E402
from quivers.packages.projects import sibling_packages  # noqa: E402
from quivers.packages.resolve import ResolutionError  # noqa: E402
from quivers.packages.workspace import Workspace, package_build  # noqa: E402
from tests.packages._network import (  # noqa: E402
    HANDLES,
    FakeNetwork,
    fake_network,
)

_PUBLISHER = next(iter(HANDLES.values()))
_WIDE = """define wide() : Real[Fin 2, Fin 3] !{} =
    return for i : Fin 2, j : Fin 3. 1.0
"""
_FLAT = """import {imported} (wide)

define flat() : Real[Fin 6] !{{}} =
    let x <- wide()
    let r = flatten(x)
    return r
"""
_REEXPORT = """import base (wide)

export wide
"""


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


def _member(
    root: Path, name: str, source: str, needs: str = "", version: str = "0.1.0"
) -> Path:
    """Write a member package of one module, needing another by published name."""
    directory = root / "packages" / name
    (directory / "src").mkdir(parents=True)
    dependency = (
        f'\n[dependencies]\n{needs} = {{ version = "0.1.0", '
        f'package = "@{_PUBLISHER}/{needs}" }}\n'
        if needs
        else ""
    )
    (directory / "qvr.toml").write_text(
        f'[package]\nname = "{name}"\nversion = "{version}"\nquivers = ">=0.1"\n'
        f'modules = ["{name}"]\nsource = "src"\n{dependency}'
    )
    (directory / "src" / f"{name}.qvr").write_text(source)
    return directory


def _workspace(root: Path, *names: str) -> None:
    listed = ", ".join(f'"packages/{name}"' for name in names)
    (root / "qvr-workspace.toml").write_text(f"[workspace]\nmembers = [{listed}]\n")


def _migrate(directory: Path) -> int:
    return migrate_cli.main(
        argparse.Namespace(
            check=False,
            roots=None,
            from_ref="v0.97.0",
            to_ref=["HEAD"],
            paths=[str(directory / "src")],
            output=None,
            dry_run=False,
        )
    )


def test_an_unpublished_member_supplies_the_dependency(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _member(tmp_path, "base", "export " + _WIDE)
    source = _FLAT.format(imported="base")
    app = _member(tmp_path, "app", source, needs="base")
    _workspace(tmp_path, "base", "app")

    assert _migrate(app) == 0
    assert (app / "src/app.qvr").read_text() == source.replace(
        "flatten(x)", "reindex_axis[Fin 6](flatten(x))"
    )


def test_a_member_supplies_what_another_member_depends_on(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _member(tmp_path, "base", "export " + _WIDE)
    _member(tmp_path, "middle", _REEXPORT, needs="base")
    app = _member(tmp_path, "app", _FLAT.format(imported="middle"), needs="middle")
    _workspace(tmp_path, "base", "middle", "app")

    build = package_build(Workspace(app), members=sibling_packages(app))
    assert {
        package.name: Path(package.directory).name
        for package in build.packages
        if package.name != "std"
    } == {"base": "base", "middle": "middle"}


def test_a_package_builds_from_releases_unless_members_are_given(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _member(tmp_path, "base", "export " + _WIDE)
    app = _member(tmp_path, "app", _FLAT.format(imported="base"), needs="base")
    _workspace(tmp_path, "base", "app")

    with pytest.raises(ResolutionError, match="base"):
        package_build(Workspace(app))


@pytest.mark.parametrize("version", ["0.0.9", "0.2.0"])
def test_a_member_the_requirement_excludes_supplies_nothing(
    network: FakeNetwork, tmp_path: Path, version: str
) -> None:
    _member(tmp_path, "base", "export " + _WIDE, version=version)
    app = _member(tmp_path, "app", _FLAT.format(imported="base"), needs="base")
    _workspace(tmp_path, "base", "app")

    with pytest.raises(ResolutionError, match="base"):
        package_build(Workspace(app), members=sibling_packages(app))


def test_a_directory_the_workspace_does_not_list_has_no_siblings(
    tmp_path: Path,
) -> None:
    base = _member(tmp_path, "base", "export " + _WIDE)
    app = _member(tmp_path, "app", _FLAT.format(imported="base"), needs="base")
    other = _member(tmp_path, "other", _WIDE)
    _workspace(tmp_path, "base", "app")

    assert sibling_packages(app) == {
        "base": SiblingPackage(directory=str(base.resolve()))
    }
    assert sibling_packages(other) == {}
