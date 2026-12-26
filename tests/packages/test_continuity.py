"""Continuity evidence across repositories, checked in real git repositories.

Each test builds an old repository holding a package at its root and a new
repository that holds the package under ``packages/<name>``: once with the
old history imported unchanged (the commits are ancestors), once with it
rewritten (same trees, other commit ids), and once with the old commit
present but off the new commit's ancestry.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from quivers.packages.continuity import history_continues

from tests.packages._support import (
    bare_clone,
    cache_at,
    commit_all,
    git,
    isolate_git,
    package_manifest,
    write_package,
)


@pytest.fixture(autouse=True)
def _git_identity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    isolate_git(monkeypatch, tmp_path)


def _old_repository(tmp_path: Path) -> tuple[str, str, Path]:
    working = write_package(
        tmp_path / "old",
        package_manifest("grammar", "0.3.0"),
        {"grammar.lib": "export define value() : Real !{} =\n    return 1.0\n"},
    )
    commit = commit_all(working, "release grammar 0.3.0", tag="v0.3.0")
    url = bare_clone(working, tmp_path / "old.git")
    return url, commit, working


def _joined(tmp_path: Path, old: Path, *, rewrite: bool) -> tuple[str, str]:
    """A workspace repository whose history imports the old one."""
    new = tmp_path / ("rewritten" if rewrite else "joined")
    new.mkdir()
    git(new, "init", "--quiet")
    git(new, "fetch", "--quiet", "--no-tags", str(old), "main:refs/import/main")
    head = git(new, "rev-parse", "refs/import/main")
    if rewrite:
        tree = git(new, "rev-parse", f"{head}^{{tree}}")
        head = git(new, "commit-tree", tree, "-m", "import grammar without history")
    inner = git(new, "rev-parse", f"{head}^{{tree}}")
    packages = _mktree(new, f"040000 tree {inner}\tgrammar\n")
    root = _mktree(new, f"040000 tree {packages}\tpackages\n")
    moved = git(new, "commit-tree", root, "-p", head, "-m", "move grammar")
    git(new, "update-ref", "refs/heads/main", moved)
    git(new, "update-ref", "-d", "refs/import/main")
    git(new, "checkout", "--quiet", "main")
    (new / "packages" / "grammar" / "CHANGELOG.md").write_text("0.3.1\n")
    release = commit_all(new, "release grammar 0.3.1")
    url = bare_clone(new, tmp_path / f"{new.name}.git")
    return url, release


def _mktree(directory: Path, listing: str) -> str:
    if sys.platform == "emscripten":
        from ._browser import fixture_git

        return fixture_git(directory, ["mktree"], listing)
    completed = subprocess.run(
        ["git", "mktree"],
        cwd=directory,
        input=listing,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def test_joined_history_continues(tmp_path: Path) -> None:
    old_url, old_commit, old = _old_repository(tmp_path)
    new_url, new_commit = _joined(tmp_path, old, rewrite=False)
    found = history_continues(
        old_url, old_commit, new_url, new_commit, cache_at(tmp_path)
    )
    assert found.status == "continues"
    assert found.render().startswith("history continues: ")
    assert old_commit[:12] in found.detail and new_commit[:12] in found.detail


def test_rewritten_history_does_not_continue(tmp_path: Path) -> None:
    """Same tree, another commit: the evidence is absent, not forged by trees."""
    old_url, old_commit, old = _old_repository(tmp_path)
    new_url, new_commit = _joined(tmp_path, old, rewrite=True)
    cache = cache_at(tmp_path)
    found = history_continues(old_url, old_commit, new_url, new_commit, cache)
    assert found.status == "unrelated"
    assert "does not contain" in found.detail
    mirror = cache.mirror_path(new_url)
    old_tree = git(old, "rev-parse", f"{old_commit}^{{tree}}")
    assert old_tree == git(mirror, "rev-parse", f"{new_commit}~2^{{tree}}")
    assert old_commit != git(mirror, "rev-parse", f"{new_commit}~2")


def test_present_commit_off_the_ancestry_does_not_continue(tmp_path: Path) -> None:
    old_url, old_commit, old = _old_repository(tmp_path)
    (old / "NOTES.md").write_text("a later change on another branch\n")
    git(old, "checkout", "--quiet", "-b", "side")
    side = commit_all(old, "side change")
    git(old, "checkout", "--quiet", "main")
    new_url, new_commit = _joined(tmp_path, old, rewrite=False)
    new_bare = Path(new_url.removeprefix("file://"))
    git(new_bare, "fetch", "--quiet", str(old), "side:refs/heads/side")
    found = history_continues(old_url, side, new_url, new_commit, cache_at(tmp_path))
    assert found.status == "unrelated"
    assert "not an ancestor" in found.detail
    assert (
        history_continues(
            old_url, old_commit, new_url, new_commit, cache_at(tmp_path, "second")
        ).status
        == "continues"
    )


def test_missing_target_commit_is_unverifiable(tmp_path: Path) -> None:
    old_url, old_commit, old = _old_repository(tmp_path)
    new_url, _ = _joined(tmp_path, old, rewrite=False)
    found = history_continues(
        old_url, old_commit, new_url, "e" * 40, cache_at(tmp_path)
    )
    assert found.status == "unverifiable"
    assert "has no commit" in found.detail


def test_unreachable_repository_is_unverifiable(tmp_path: Path) -> None:
    old_url, old_commit, _ = _old_repository(tmp_path)
    missing = (tmp_path / "gone.git").resolve().as_uri()
    found = history_continues(
        old_url, old_commit, missing, "e" * 40, cache_at(tmp_path)
    )
    assert found.status == "unverifiable"
    assert "cannot be fetched" in found.detail
    assert found.render().startswith("continuity unverifiable: ")


@pytest.mark.parametrize("which", ["source", "target"])
def test_short_commit_ids_are_refused(tmp_path: Path, which: str) -> None:
    full = "a" * 40
    source, target = ("abc123", full) if which == "source" else (full, "abc123")
    with pytest.raises(ValueError, match=f"the {which} commit"):
        history_continues("a", source, "b", target, cache_at(tmp_path))
