"""The package commands: ``qvr lock``, ``qvr build``, ``qvr publish``, and
``qvr migrate --dependency``, with their exit statuses and messages."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from quivers.cli import main

from tests.packages._support import (
    bare_clone,
    commit_all,
    git,
    isolate_git,
    package_manifest,
    write_package,
)

WORLDS = """export family World : Type
    constructor Wet : World
    constructor Dry : World

export define weight(w : World) : Real !{} =
    case w motive => Real
        Wet =>
            return 1.0
        Dry =>
            return 0.5
"""

APP = """import worlds.boolean as W

define main() : Real !{} =
    let x <- W.weight((W.Dry() : W.World))
    return x
"""


def _qvr(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    return main()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    isolate_git(monkeypatch, tmp_path)
    working = tmp_path / "worlds-src"
    for version, text in (
        ("1.0.0", WORLDS),
        ("2.0.0", re.sub(r"\bWorld\b", "Domain", WORLDS)),
        ("3.0.0", WORLDS.split("\n\nexport define")[0] + "\n"),
    ):
        write_package(
            working,
            package_manifest("worlds", version, modules=("worlds.boolean",)),
            {"worlds.boolean": text},
        )
        commit_all(working, f"worlds {version}", tag=f"v{version}")
    url = bare_clone(working, tmp_path / "worlds.git")
    root = write_package(
        tmp_path / "app",
        package_manifest(
            "app", "0.1.0", f'worlds = {{ git = "{url}", rev = "v1.0.0" }}\n'
        ),
        {"app.lib": APP},
    )
    monkeypatch.chdir(root)
    return root, url


def test_lock_build_and_run_in_a_package(
    project: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, _url = project
    assert _qvr(monkeypatch, "build") == 1
    assert "run `qvr lock` first" in capsys.readouterr().err
    assert _qvr(monkeypatch, "lock") == 0
    out = capsys.readouterr().out
    assert "locked worlds 1.0.0 (" in out and "1 module" in out
    assert (root / "qvr.lock").is_file()
    assert _qvr(monkeypatch, "build") == 0
    assert "built app: 1 module against 2 pinned packages" in capsys.readouterr().out
    assert _qvr(monkeypatch, "run", "app/lib.qvr", "main") == 0
    assert "main = 0.5" in capsys.readouterr().out


def test_migrate_dependency_rewrites_the_package_and_reports_removals(
    project: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, url = project
    assert _qvr(monkeypatch, "lock") == 0
    capsys.readouterr()
    manifest = root / "qvr.toml"
    manifest.write_text(manifest.read_text().replace("v1.0.0", "v3.0.0"))
    assert _qvr(monkeypatch, "migrate", "--dependency", "worlds@1.0.0..3.0.0") == 1
    captured = capsys.readouterr()
    assert "app/lib.qvr:4:13: unmigratable: worlds.boolean.weight" in captured.out
    assert "1 place has no lens" in captured.err
    assert (root / "app" / "lib.qvr").read_text() == APP

    manifest.write_text(manifest.read_text().replace("v3.0.0", "v2.0.0"))
    arguments = ("migrate", "--dependency", "worlds@1.0.0..2.0.0")
    assert _qvr(monkeypatch, *arguments, "--dry-run") == 0
    assert "would migrate" in capsys.readouterr().out
    assert (root / "app" / "lib.qvr").read_text() == APP
    assert _qvr(monkeypatch, *arguments) == 0
    out = capsys.readouterr().out
    assert "migrated" in out and "run `qvr lock` to pin worlds 2.0.0" in out
    assert (root / "app" / "lib.qvr").read_text() == APP.replace("W.World", "W.Domain")
    assert _qvr(monkeypatch, "lock") == 0
    assert _qvr(monkeypatch, "run", "app/lib.qvr", "main") == 0
    assert "main = 0.5" in capsys.readouterr().out


@pytest.mark.parametrize(
    "spec", ["worlds", "worlds@1.0.0", "@1.0.0..2.0.0", "worlds@1.0..2.0.0"]
)
def test_a_malformed_dependency_spec_exits_2(
    project: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    spec: str,
) -> None:
    assert _qvr(monkeypatch, "migrate", "--dependency", spec) == 2
    assert "qvr migrate:" in capsys.readouterr().err


def test_publish_commits_an_index_entry(
    project: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _root, url = project
    bare = tmp_path / "index.git"
    git(tmp_path, "init", "--quiet", "--bare", str(bare))
    git(tmp_path, "clone", "--quiet", str(bare), str(tmp_path / "index"))
    index = str(tmp_path / "index")
    assert _qvr(monkeypatch, "publish", index, "--git", url, "--rev", "v1.0.0") == 0
    assert "published worlds 1.0.0" in capsys.readouterr().out
    entry = (tmp_path / "index" / "worlds" / "1.0.0.toml").read_text()
    assert 'path = "worlds.boolean"' in entry
    assert git(tmp_path / "index", "log", "--format=%s", "-1") == "publish worlds 1.0.0"
    assert _qvr(monkeypatch, "publish", index, "--git", url, "--rev", "v1.0.0") == 1
    assert "already lists worlds 1.0.0" in capsys.readouterr().err


def test_lock_reports_and_build_checks_data_pins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = write_package(
        tmp_path / "app",
        package_manifest(
            "app", "0.1.0", extra='[data]\nnorms = { path = "norms.csv" }\n'
        ),
        {"app.lib": "define main() : Real !{} =\n    return 0.5\n"},
    )
    (root / "norms.csv").write_text("word,rt\nthe,312\n", encoding="utf-8")
    monkeypatch.chdir(root)
    assert _qvr(monkeypatch, "lock") == 0
    assert "locked data app.norms (norms.csv) blake3:" in capsys.readouterr().out
    assert _qvr(monkeypatch, "build") == 0
    capsys.readouterr()
    (root / "norms.csv").write_text("word,rt\nthe,313\n", encoding="utf-8")
    assert _qvr(monkeypatch, "build") == 1
    assert "error[package-data-mismatch]" in capsys.readouterr().err
