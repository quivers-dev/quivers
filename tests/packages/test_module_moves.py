"""Migrating dependents across symbols that moved between a dependency's modules.

``shapes`` 2.0.0 keeps the family ``Shape`` in ``shapes.core``, moves
``area`` to ``shapes.measure``, and moves ``perimeter`` to ``shapes.edges``
under the name ``boundary``. ``qvr migrate --dependency`` rewrites each
dependent's import paths: an aliased import whose uses now live in three
modules splits into three imports (the module with the most uses keeps the
alias, the others take fresh ones), a selection import splits by module,
and an import whose every use moved to one module changes its path. The
migrated modules have the content hashes against 2.0.0 that the originals
had against 1.0.0. A split that would let another declaration capture a
moved name is refused.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.packages.migration import DependencyMigrator
from quivers.packages.surface import running_surface
from quivers.packages.versions import Version
from quivers.packages.workspace import PackageError, Workspace
from quivers.qiec.content_hash import module_hashes

from tests.packages._support import (
    bare_clone,
    commit_all,
    isolate_git,
    push,
    write_package,
)

FAMILY = """export family Shape : Type
    constructor Square : Real -> Shape
"""

AREA = """export define area(s : Shape) : Real !{} =
    case s motive => Real
        Square(x) =>
            return x * x
"""

PERIMETER = """export define perimeter(s : Shape) : Real !{} =
    case s motive => Real
        Square(x) =>
            return 4.0 * x
"""

V1 = {"shapes.core": FAMILY + "\n" + AREA + "\n" + PERIMETER}

USES_CORE = "import shapes.core (Shape, Square)\n\n"

V2 = {
    "shapes.core": FAMILY,
    "shapes.measure": USES_CORE + AREA,
    "shapes.edges": USES_CORE + PERIMETER.replace("perimeter", "boundary"),
}

ALIASED = """import shapes.core as S

export define total(x : Real) : Real !{} =
    let a <- S.area((S.Square(x) : S.Shape))
    let p <- S.perimeter((S.Square(x) : S.Shape))
    return a + p
"""

ALIASED_MIGRATED = """import shapes.core as S
import shapes.edges as S_edges
import shapes.measure as S_measure

export define total(x : Real) : Real !{} =
    let a <- S_measure.area((S.Square(x) : S.Shape))
    let p <- S_edges.boundary((S.Square(x) : S.Shape))
    return a + p
"""

TAKEN = (
    ALIASED
    + """
define S_edges() : Real !{} =
    return 1.0
"""
)

TAKEN_MIGRATED = (
    ALIASED_MIGRATED.replace("S_edges", "S_edges2")
    + """
define S_edges() : Real !{} =
    return 1.0
"""
)

SELECTION = """import shapes.core (Shape, Square, area)

export define one() : Real !{} =
    let a <- area((Square(1.0) : Shape))
    return a
"""

SELECTION_MIGRATED = """import shapes.core (Shape, Square)
import shapes.measure (area)

export define one() : Real !{} =
    let a <- area((Square(1.0) : Shape))
    return a
"""

SINGLE = """import shapes.core (Shape, Square)
import shapes.core as C

export define three() : Real !{} =
    let a <- C.area((Square(2.0) : Shape))
    return a
"""

SINGLE_MIGRATED = SINGLE.replace(
    "import shapes.core as C", "import shapes.measure as C"
)

CAPTURED = """import shapes.core (Shape, Square, perimeter)

define boundary(s : Shape) : Real !{} =
    return 0.0

export define four() : Real !{} =
    let p <- perimeter((Square(1.0) : Shape))
    return p
"""

MODULES = {
    "app.aliased": ALIASED,
    "app.taken": TAKEN,
    "app.selection": SELECTION,
    "app.single": SINGLE,
}


def _shapes_manifest(version: str, modules: dict[str, str]) -> str:
    exposed = ", ".join(f'"{module}"' for module in sorted(modules))
    return (
        f'[package]\nname = "shapes"\nversion = "{version}"\nmodules = [{exposed}]\n'
        f'language = "{running_surface()}"\n'
    )


def _app_manifest(url: str, rev: str) -> str:
    return (
        '[package]\nname = "app"\nversion = "0.1.0"\n\n'
        f'[dependencies]\nshapes = {{ git = "{url}", rev = "{rev}" }}\n'
    )


def _shapes(tmp_path: Path) -> str:
    working = tmp_path / "shapes-src"
    bare = tmp_path / "shapes.git"
    for version, modules in (("1.0.0", V1), ("2.0.0", V2)):
        for stale in working.glob("shapes/*.qvr"):
            stale.unlink()
        write_package(working, _shapes_manifest(version, modules), modules)
        commit_all(working, f"shapes {version}", tag=f"v{version}")
    url = bare_clone(working, bare) if not bare.exists() else bare.resolve().as_uri()
    push(working, bare)
    return url


def _project(tmp_path: Path, modules: dict[str, str]) -> tuple[Path, str]:
    url = _shapes(tmp_path)
    root = write_package(tmp_path / "app", _app_manifest(url, "v1.0.0"), modules)
    Workspace(root).lock()
    return root, url


def _hashes(workspace: Workspace, modules: tuple[str, ...]) -> dict[str, set[str]]:
    locked = workspace.resolve()
    found: dict[str, set[str]] = {}
    for module in modules:
        built = workspace.build_module(module, locked)
        assert built.qiec is not None
        found[module] = {
            f"{declaration.kind}:{declaration.hash}"
            for declaration in module_hashes(built.qiec).declarations
            if ":" not in declaration.name
        }
    return found


@pytest.fixture
def migrated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, set[str]], dict[str, set[str]]]:
    isolate_git(monkeypatch, tmp_path)
    root, url = _project(tmp_path, MODULES)
    workspace = Workspace(root)
    before = _hashes(workspace, tuple(MODULES))
    (root / "qvr.toml").write_text(_app_manifest(url, "v2.0.0"), encoding="utf-8")
    migrator = DependencyMigrator(
        workspace, "shapes", Version.parse("1.0.0"), Version.parse("2.0.0")
    )
    moved = {(rename.old, rename.new) for rename in migrator.lens.renames}
    assert moved == {
        ("shapes.core.area", "shapes.measure.area"),
        ("shapes.core.perimeter", "shapes.edges.boundary"),
    }
    migration = migrator.migrate()
    assert migration.unmigratable == ()
    migration.write()
    return root, before, _hashes(Workspace(root), tuple(MODULES))


@pytest.mark.parametrize(
    ("module", "expected"),
    (
        ("app.aliased", ALIASED_MIGRATED),
        ("app.taken", TAKEN_MIGRATED),
        ("app.selection", SELECTION_MIGRATED),
        ("app.single", SINGLE_MIGRATED),
    ),
)
def test_split_migration_rewrites_paths_and_splits_imports(
    migrated: tuple[Path, dict[str, set[str]], dict[str, set[str]]],
    module: str,
    expected: str,
) -> None:
    """Each import follows its uses' modules, and meaning is unchanged.

    Mutation caught: rewriting last segments only (the capture check
    refuses, and the texts differ), a second import with the first's alias,
    a fresh alias that collides with a declaration in scope, and content
    hashes that change because a use now names another declaration.
    """
    root, before, after = migrated
    path = root.joinpath(*module.split(".")).with_suffix(".qvr")
    assert path.read_text() == expected
    assert after[module] == before[module]


def test_module_move_within_a_package(
    migrated: tuple[Path, dict[str, set[str]], dict[str, set[str]]],
) -> None:
    """``qvr migrate --dependency`` migrates symbols moved between modules.

    Mutation caught: the import-path edit missing, which leaves every
    moved use resolving to nothing.
    """
    _root, before, after = migrated
    assert after == before


def test_a_split_that_a_declaration_would_capture_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A moved name another declaration in scope already has is refused.

    Mutation caught: dropping the capture check after splitting imports.
    """
    isolate_git(monkeypatch, tmp_path)
    root, url = _project(tmp_path, {"app.captured": CAPTURED})
    (root / "qvr.toml").write_text(_app_manifest(url, "v2.0.0"), encoding="utf-8")
    migrator = DependencyMigrator(
        Workspace(root), "shapes", Version.parse("1.0.0"), Version.parse("2.0.0")
    )
    with pytest.raises(PackageError) as raised:
        migrator.migrate()
    assert "shapes.edges.boundary" in str(raised.value)
    assert (root / "app" / "captured.qvr").read_text() == CAPTURED
