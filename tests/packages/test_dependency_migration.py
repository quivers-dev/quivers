"""Migrating dependents and stored runs across a dependency's interface change.

A dependency renames a family and a sample site between two tagged versions.
Three modules of a dependent package and a stored run record migrate along
the dependency lens; the migrated programs give the same results on the
reference machine, keep their content hashes, and the migrated record replays
to the same log joint. A version that removes an export with no replacement
is reported at every place that names it, and nothing is rewritten.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.packages.lenses import DependencyLens
from quivers.packages.lockfile import Lockfile, read_lockfile
from quivers.packages.migration import DependencyMigrator
from quivers.packages.release import package_version_interface
from quivers.packages.surface import running_surface
from quivers.packages.versions import Version
from quivers.packages.workspace import Workspace
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.entries import invoke_entry

from tests.packages._support import (
    bare_clone,
    cache_at,
    commit_all,
    isolate_git,
    push,
    write_package,
)

WORLDS_V1 = """export family World : Type
    constructor Wet : World
    constructor Dry : World

export define weight(w : World) : Real !{} =
    case w motive => Real
        Wet =>
            return 1.0
        Dry =>
            return 0.5

object Obs : FinSet 4

object Values : Real 1

export program model(scale : Real) : Obs -> Values
    let prior <- sample Normal(loc=0.0, scale=1.0)
    let theta <- sample Normal(loc=prior, scale=scale)
    return theta
"""

WORLDS_V2 = re.sub(r"\bWorld\b", "Domain", WORLDS_V1).replace("prior", "center")

WORLDS_V3 = WORLDS_V2.replace(
    """export define weight(w : Domain) : Real !{} =
    case w motive => Real
        Wet =>
            return 1.0
        Dry =>
            return 0.5

""",
    "",
)

TALLY = """import worlds.boolean as W

export define tally(w : W.World) : Real !{} =
    let x <- W.weight(w)
    return x + 1.0

define wet() : Real !{} =
    let t <- tally((W.Wet() : W.World))
    return t
"""

PICK = """import worlds.boolean (World, Wet, Dry, weight)

define choose(flag : Bool) : World !{} =
    if flag then
        return (Wet() : World)
    else
        return (Dry() : World)

define score() : Real !{} =
    let w <- choose(false)
    let s <- weight(w)
    return s
"""

FIT = """import worlds.boolean as D

object Obs : FinSet 4

program fit : Obs -> Real 1
    let a <- program D.model(0.5)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a
export fit
"""

OBSERVED = [0.2, 0.1, -0.3, 0.4]


def _worlds_manifest(version: str) -> str:
    return (
        '[package]\nname = "worlds"\n'
        f'version = "{version}"\nmodules = ["worlds.boolean"]\n'
        f'language = "{running_surface()}"\n'
    )


def _experiments_manifest(url: str, rev: str) -> str:
    return (
        '[package]\nname = "experiments"\nversion = "0.1.0"\n\n'
        f'[dependencies]\nworlds = {{ git = "{url}", rev = "{rev}" }}\n'
    )


def _worlds_repository(tmp_path: Path, versions: dict[str, str]) -> str:
    working = tmp_path / "worlds-src"
    bare = tmp_path / "worlds.git"
    for version, text in versions.items():
        write_package(working, _worlds_manifest(version), {"worlds.boolean": text})
        commit_all(working, f"worlds {version}", tag=f"v{version}")
    if bare.exists():
        push(working, bare)
        return bare.resolve().as_uri()
    return bare_clone(working, bare)


def _qvr(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    return main()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    isolate_git(monkeypatch, tmp_path)
    url = _worlds_repository(
        tmp_path, {"1.0.0": WORLDS_V1, "2.0.0": WORLDS_V2, "3.0.0": WORLDS_V3}
    )
    root = write_package(
        tmp_path / "experiments",
        _experiments_manifest(url, "v1.0.0"),
        {
            "experiments.tally": TALLY,
            "experiments.pick": PICK,
            "experiments.fit": FIT,
        },
    )
    Workspace(root).lock()
    return root, url


def _values(workspace: Workspace) -> dict[str, object]:
    locked = workspace.locked_build(_lock(workspace))
    results: dict[str, object] = {}
    for module, entry in (
        ("experiments.tally", "wet"),
        ("experiments.pick", "score"),
    ):
        built = workspace.build_module(module, locked)
        assert built.qiec is not None
        results[module] = invoke_entry(built.qiec, entry).to_data()["value"]
    return results


def _hashes(workspace: Workspace) -> dict[str, dict[tuple[str, str], str]]:
    locked = workspace.locked_build(_lock(workspace))
    found: dict[str, dict[tuple[str, str], str]] = {}
    for module in ("experiments.tally", "experiments.pick", "experiments.fit"):
        built = workspace.build_module(module, locked)
        assert built.qiec is not None
        found[module] = {
            (declaration.kind, declaration.name): declaration.hash
            for declaration in module_hashes(built.qiec).declarations
            if ":" not in declaration.name
        }
    return found


def _lock(workspace: Workspace) -> Lockfile:
    locked = read_lockfile(workspace.root)
    assert locked is not None
    return locked


def _move_to(root: Path, url: str, rev: str) -> None:
    (root / "qvr.toml").write_text(_experiments_manifest(url, rev), encoding="utf-8")


def test_the_lens_renames_the_family_and_the_site_and_removes_nothing(
    project: tuple[Path, str],
) -> None:
    root, url = project
    _move_to(root, url, "v2.0.0")
    migrator = DependencyMigrator(
        Workspace(root), "worlds", Version.parse("1.0.0"), Version.parse("2.0.0")
    )
    renames = {(rename.old, rename.new) for rename in migrator.lens.renames}
    assert ("worlds.boolean.World", "worlds.boolean.Domain") in renames
    assert ("worlds.boolean.model.prior", "worlds.boolean.model.center") in renames
    assert migrator.lens.removed == ()
    assert migrator.lens.added == ()


def test_three_dependents_and_a_run_record_migrate_with_identical_results(
    project: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, url = project
    workspace = Workspace(root)
    before_values = _values(workspace)
    before_hashes = _hashes(workspace)
    fit = root / "experiments" / "fit.qvr"
    data = f"y={json.dumps(OBSERVED)}"
    run = ("run", "--json", "--data", data, "--seed", "7")
    assert _qvr(monkeypatch, *run, "--site", "a$prior=0.3", str(fit), "fit") == 0
    stored = json.loads(capsys.readouterr().out)
    assert stored["site_values"] == {"a$prior": 0.3}
    record = root / "runs" / "fit.json"
    record.parent.mkdir()
    record.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")

    _move_to(root, url, "v2.0.0")
    migration = DependencyMigrator(
        workspace, "worlds", Version.parse("1.0.0"), Version.parse("2.0.0")
    ).migrate([record])
    assert migration.unmigratable == ()
    written = migration.write()
    assert sorted(Path(path).name for path in written) == [
        "fit.json",
        "pick.qvr",
        "tally.qvr",
    ]
    assert (root / "experiments" / "tally.qvr").read_text() == TALLY.replace(
        "W.World", "W.Domain"
    )
    assert (root / "experiments" / "pick.qvr").read_text() == re.sub(
        r"\bWorld\b", "Domain", PICK
    )
    assert (root / "experiments" / "fit.qvr").read_text() == FIT

    workspace.lock()
    assert _values(workspace) == before_values
    assert _hashes(workspace) == before_hashes

    migrated = json.loads(record.read_text())
    assert migrated["site_values"] == {"a$center": 0.3}
    assert [site["key"] for site in migrated["sites"]["sites"]][:2] == [
        "a$center",
        "a",
    ]
    replay = ("run", "--json", "--data", data, "--seed", "7", "--replay", str(record))
    assert _qvr(monkeypatch, *replay, str(fit), "fit") == 0
    replayed = json.loads(capsys.readouterr().out)
    assert replayed["site_values"] == {"a$center": 0.3}
    assert replayed["log_joint"] == pytest.approx(stored["log_joint"], abs=1e-12)
    assert replayed["value"] == stored["value"]


def test_a_removed_export_is_reported_at_every_place_and_nothing_is_rewritten(
    project: tuple[Path, str],
) -> None:
    root, url = project
    _move_to(root, url, "v3.0.0")
    before = {path: path.read_text() for path in (root / "experiments").glob("*.qvr")}
    migration = DependencyMigrator(
        Workspace(root), "worlds", Version.parse("1.0.0"), Version.parse("3.0.0")
    ).migrate()
    reported = sorted(
        (Path(item.file).name, item.line, item.column, item.symbol)
        for item in migration.unmigratable
    )
    assert reported == [
        ("pick.qvr", 1, 40, "worlds.boolean.weight"),
        ("pick.qvr", 11, 13, "worlds.boolean.weight"),
        ("tally.qvr", 4, 13, "worlds.boolean.weight"),
    ]
    assert all("has no replacement" in item.reason for item in migration.unmigratable)
    assert [Path(item.path).name for item in migration.files] == ["fit.qvr"]
    migration.write()
    assert {
        path: path.read_text() for path in (root / "experiments").glob("*.qvr")
    } == before


def test_an_emitted_lens_is_the_lens_the_migration_applies(
    project: tuple[Path, str], tmp_path: Path
) -> None:
    root, url = project
    _move_to(root, url, "v2.0.0")
    migrator = DependencyMigrator(
        Workspace(root), "worlds", Version.parse("1.0.0"), Version.parse("2.0.0")
    )
    (old_interface,) = migrator.old_interfaces
    (new_interface,) = migrator.new_interfaces
    computed = DependencyLens.between(old_interface, new_interface)
    assert DependencyLens.from_json(computed.to_json()) == computed
    assert migrator.lens == computed
    locked = migrator.old_build.package("worlds")
    assert locked is not None
    old = package_version_interface(
        Path(locked.directory), cache_at(tmp_path, "other")
    ).interface
    assert old == old_interface


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_literate_migration_only_changes_resolved_names_in_module_blocks(
    project: tuple[Path, str], newline: str
) -> None:
    root, url = project
    plain = root / "experiments/tally.qvr"
    doc = plain.with_suffix(".qvr.md")
    plain.rename(doc)
    first, rest = TALLY.split("\n\n", 1)
    intro = "# A wet world\n\nThe older name was W.World. λ\n\n"
    between = "\nThe examples below use the same computation.\n\n"
    after = (
        "\n```qvr example\nexpect wet() == 2 exactly\n```\n"
        "\n<!-- compile: standalone -->\n```qvr\n# W.World\n```\n"
        "\nW.World remains here."
    )

    def render(body: str) -> bytes:
        indented = "\n".join(f"  {line}  " for line in body.splitlines())
        text = (
            f"{intro}```qvr\n{first}\n```\n{between}"
            f"  ```qvr\n{indented}\n  ```\n{after}"
        )
        return text.replace("\n", newline).encode()

    doc.write_bytes(render(rest))
    workspace = Workspace(root)
    before = _values(workspace)
    _move_to(root, url, "v2.0.0")
    migration = DependencyMigrator(
        workspace, "worlds", Version.parse("1.0.0"), Version.parse("2.0.0")
    ).migrate()
    assert not migration.unmigratable
    assert str(doc.resolve()) in migration.write()
    assert doc.read_bytes() == render(rest.replace("W.World", "W.Domain"))
    assert not plain.exists()
    workspace.lock()
    assert _values(workspace) == before
