"""The package commands: ``qvr lock``, ``qvr build``, ``qvr publish``, and
``qvr migrate --dependency``, with their exit statuses and messages."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from quivers.cli import main

from tests.packages._support import (
    as_released_compiler,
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
    as_released_compiler(monkeypatch)
    _root, url = project
    bare = tmp_path / "index.git"
    git(tmp_path, "init", "--quiet", "--bare", str(bare))
    git(tmp_path, "clone", "--quiet", str(bare), str(tmp_path / "index"))
    index = str(tmp_path / "index")
    preview = ["publish", index, "--git", url, "--rev", "v1.0.0", "--dry-run"]
    assert main(preview) == 0
    assert "would publish worlds 1.0.0" in capsys.readouterr().out
    assert not (tmp_path / "index" / "worlds").exists()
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
    assert "locked data norms of app (norms.csv) blake3:" in capsys.readouterr().out
    assert _qvr(monkeypatch, "build") == 0
    capsys.readouterr()
    (root / "norms.csv").write_text("word,rt\nthe,313\n", encoding="utf-8")
    assert _qvr(monkeypatch, "build") == 1
    assert "error[package-data-mismatch]" in capsys.readouterr().err


def test_scaffold_and_add_preserve_user_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "my-library"
    assert main(["new", str(root)]) == 0
    monkeypatch.chdir(root)
    assert main(["lock"]) == 0
    assert main(["build"]) == 0
    manifest = root / "qvr.toml"
    original = "# project settings\n" + manifest.read_text()
    manifest.write_text(original + "\n[dependencies] # keep this\n")
    assert main(["add", "worlds@1.2.0", "--no-lock"]) == 0
    updated = manifest.read_text()
    assert updated.startswith(original)
    assert '[dependencies] # keep this\nworlds = {version = "1.2.0"}' in updated
    assert main(["add", "worlds@2.0.0"]) == 1
    assert "already declares a dependency" in capsys.readouterr().err
    assert manifest.read_text() == updated
    assert main(["init"]) == 1
    assert manifest.read_text() == updated


def test_workspace_locks_builds_and_replays_optional_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path
    library = "export define value() : Real !{} =\n    return 0.5\n"
    helper = write_package(
        root / "helper", package_manifest("helper", "0.1.0"), {"helper.lib": library}
    )
    app = write_package(
        root / "app",
        package_manifest(
            "app",
            "0.1.0",
            'helper = { path = "../helper" }\n',
            modules=("app.lib", "app.extra"),
            extra='[features.extra]\ndependencies = ["helper"]\nmodules = ["app.extra"]\n',
        ),
        {
            "app.lib": library,
            "app.extra": "import helper.lib as H\n\n"
            "export define extra() : Real !{} =\n    let x <- H.value()\n    return x\n",
        },
    )
    (root / "qvr-workspace.toml").write_text(
        '[workspace]\nmembers = ["app", "helper"]\n'
    )
    monkeypatch.chdir(root)
    assert main(["lock"]) == 0
    assert (helper / "qvr.lock").is_file()
    lock = app / "qvr.lock"
    assert "features = []" in lock.read_text()
    assert 'name = "helper"' not in lock.read_text()
    assert main(["build"]) == 0
    assert "built app: 1 module" in capsys.readouterr().out
    assert main(["lock", "--package", "app", "--features", "extra"]) == 0
    assert 'features = ["extra"]' in lock.read_text()
    assert 'name = "helper"' in lock.read_text()
    assert main(["build", "--workspace"]) == 0
    assert "built app: 2 modules" in capsys.readouterr().out
    assert main(["lock", "--package", "app", "--features", "bogus"]) == 1
    assert "package app has no feature bogus" in capsys.readouterr().err
    assert 'features = ["extra"]' in lock.read_text()


def test_publish_workspace_member_and_consume_it_from_git_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    isolate_git(monkeypatch, tmp_path)
    repo = tmp_path / "repo"
    working = write_package(
        repo / "packages" / "worlds",
        package_manifest("worlds", "1.0.0", modules=("worlds.boolean",)),
        {"worlds.boolean": WORLDS},
    )
    (repo / "qvr-workspace.toml").write_text(
        '[workspace]\nname = "logics"\nmembers = ["packages/worlds"]\n'
    )
    commit_all(repo, "initial")
    url = bare_clone(repo, tmp_path / "source.git")
    git(repo, "remote", "add", "origin", url)
    bare = tmp_path / "index.git"
    index = tmp_path / "index"
    git(tmp_path, "init", "--quiet", "--bare", str(bare))
    git(tmp_path, "clone", "--quiet", str(bare), str(index))
    monkeypatch.chdir(working)
    as_released_compiler(monkeypatch)
    assert main(["publish", str(index)]) == 0
    entry = (index / "logics" / "worlds" / "1.0.0.toml").read_text()
    assert 'subdir = "packages/worlds"' in entry
    git(index, "push", "origin", "HEAD")

    app = write_package(
        tmp_path / "app",
        package_manifest(
            "app",
            "0.1.0",
            'worlds = { version = "1.0.0", package = "logics/worlds" }\n',
            f'default = "{bare.as_uri()}"\n',
        ),
        {"app.lib": APP},
    )
    monkeypatch.chdir(app)
    assert main(["lock"]) == 0
    assert main(["build"]) == 0
    assert "built app" in capsys.readouterr().out


def test_hosted_readme_uses_the_release_commit_and_actual_file_case(
    tmp_path: Path,
) -> None:
    from quivers.packages.release import _hosted_readme

    (tmp_path / "readme.md").write_text("# Worlds\n", encoding="utf-8")
    url = "https://tangled.org/did:plc:example"
    commit = "a" * 40
    assert _hosted_readme(url, commit, tmp_path, "members/worlds") == (
        f"{url}/blob/{commit}/members/worlds/readme.md"
    )


def test_dependency_edits_lock_transactionally_and_tree_uses_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from quivers.packages.workspace import Workspace

    root = tmp_path / "app"
    assert main(["new", str(root)]) == 0
    library = tmp_path / "worlds"
    assert main(["new", str(library)]) == 0
    monkeypatch.chdir(root)
    assert main(["lock"]) == 0
    manifest, lock = root / "qvr.toml", root / "qvr.lock"
    original = manifest.read_bytes(), lock.read_bytes()
    assert main(["add", "missing", "--path", "../missing"]) == 1
    assert (manifest.read_bytes(), lock.read_bytes()) == original

    assert main(["add", "worlds", "--path", "../worlds"]) == 0
    assert 'worlds = {path = "../worlds"}' in manifest.read_text()
    assert 'name = "worlds"' in lock.read_text()
    capsys.readouterr()
    assert main(["tree"]) == 0
    tree = capsys.readouterr().out
    assert tree.startswith("app\n") and "worlds 0.1.0" in tree
    assert main(["why", "worlds"]) == 0
    assert capsys.readouterr().out == "worlds 0.1.0\n└── app\n"

    source = root / "src" / "app.qvr"
    code = source.read_text()
    source.write_text("import worlds as Worlds\n" + code)
    before = manifest.read_bytes(), lock.read_bytes()
    assert main(["remove", "worlds"]) == 1
    assert (manifest.read_bytes(), lock.read_bytes()) == before
    source.write_text(code)

    manifest.write_text(
        manifest.read_text() + "[features]\n" + 'optional = ["worlds"]\n'
    )
    assert main(["remove", "worlds"]) == 0
    assert "optional = []" in manifest.read_text()
    assert 'name = "worlds"' not in lock.read_text()

    locked = manifest.read_bytes(), lock.read_bytes()

    def cannot_write(*args: object) -> None:
        raise OSError("simulated disk write error")

    monkeypatch.setattr(Workspace, "_write_lock", cannot_write)
    assert main(["add", "worlds", "--path", "../worlds"]) == 1
    assert "simulated disk write error" in capsys.readouterr().err
    assert (manifest.read_bytes(), lock.read_bytes()) == locked


def test_git_pins_fetch_then_build_without_a_remote(
    project: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from quivers.packages.git import GitCache

    root, _url = project
    assert main(["lock"]) == 0
    original = (root / "qvr.lock").read_bytes()
    assert main(["fetch"]) == 0
    monkeypatch.setattr(
        GitCache, "fetch", lambda *args: pytest.fail("unexpected git fetch")
    )
    assert main(["build", "--offline"]) == 0
    assert (root / "qvr.lock").read_bytes() == original
    # A different git revision needs a new lock, even when its objects are already on disk.
    path = root / "qvr.toml"
    path.write_text(path.read_text().replace("v1.0.0", "v2.0.0"))
    assert main(["build", "--offline"]) == 1
    assert "has no git pin for worlds" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("origin", "public"),
    [
        ("git@github.com:alice/worlds.git", "https://github.com/alice/worlds.git"),
        ("git@tangled.org:did:plc:worlds", "https://tangled.org/did:plc:worlds"),
    ],
)
def test_publication_defaults_to_public_git_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, public: str
) -> None:
    from quivers.packages.release import publication_source

    isolate_git(monkeypatch, tmp_path)
    package = write_package(
        tmp_path / "members" / "worlds", package_manifest("worlds", "1.0.0"), {}
    )
    commit = commit_all(tmp_path, "initial")
    git(tmp_path, "remote", "add", "origin", origin)
    assert publication_source(package, "", None, None) == (
        public,
        commit,
        "members/worlds",
    )


@pytest.mark.parametrize("command", ["new", "init"])
def test_literate_starter_is_an_ordinary_package(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quivers.testing.runner import run_paths

    root = tmp_path / "little-grammar"
    assert main([command, str(root), "--literate"]) == 0
    doc = root / "src/little_grammar.qvr.md"
    assert doc.is_file()
    assert not (root / "src/little_grammar.qvr").exists()
    monkeypatch.chdir(root)
    assert main(["lock"]) == 0
    assert main(["build", "--offline"]) == 0
    assert main(["check", str(doc)]) == 0
    report = run_paths([doc.parent])
    assert report.ok and report.counts()["passed"] == 1, report.modules[0].to_data()


@pytest.mark.parametrize(
    ("suffix", "flags"), [(".qvr.md", []), (".qvr", ["--literate"])]
)
def test_init_adopts_the_existing_module(
    tmp_path: Path, suffix: str, flags: list[str]
) -> None:
    root = tmp_path / "already"
    module = root / "src" / f"already{suffix}"
    module.parent.mkdir(parents=True)
    contents = b"# My module\n"
    module.write_bytes(contents)
    assert main(["init", str(root), *flags]) == 0
    assert list(module.parent.iterdir()) == [module]
    assert module.read_bytes() == contents


def test_init_rejects_an_ambiguous_module_before_writing_a_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "twice"
    (root / "src").mkdir(parents=True)
    for suffix in (".qvr", ".qvr.md"):
        (root / "src" / f"twice{suffix}").touch()
    assert main(["init", str(root)]) == 1
    assert "ambiguous module twice" in capsys.readouterr().err
    assert not (root / "qvr.toml").exists()
