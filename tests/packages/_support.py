"""Builders for package trees, git repositories, and indexes in a test's temp dir."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from quivers.packages.git import GitCache


def isolate_git(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Give git a private configuration with a fixed identity.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The test's monkeypatch.
    tmp_path : Path
        The test's temp dir.
    """
    config = tmp_path / "gitconfig"
    config.write_text(
        "[user]\n\tname = Package Tests\n\temail = packages@example.org\n"
        "[init]\n\tdefaultBranch = main\n"
        "[commit]\n\tgpgsign = false\n[tag]\n\tgpgsign = false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def git(directory: Path, *arguments: str) -> str:
    """Run git in a directory and return its output.

    Parameters
    ----------
    directory : Path
        Where to run.
    *arguments : str
        The arguments after ``git``.

    Returns
    -------
    str
        Standard output, stripped.
    """
    completed = subprocess.run(
        ["git", *arguments], cwd=directory, capture_output=True, check=True, text=True
    )
    return completed.stdout.strip()


def write_package(directory: Path, manifest: str, modules: dict[str, str]) -> Path:
    """Write a package: its manifest and its module files.

    Parameters
    ----------
    directory : Path
        The package directory.
    manifest : str
        The ``qvr.toml`` text.
    modules : dict[str, str]
        Module path to source text.

    Returns
    -------
    Path
        The directory.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "qvr.toml").write_text(manifest, encoding="utf-8")
    for path, text in modules.items():
        file = directory.joinpath(*path.split(".")).with_suffix(".qvr")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    return directory


def commit_all(directory: Path, message: str, *, tag: str = "") -> str:
    """Commit every file of a working tree, optionally tagging the commit.

    Parameters
    ----------
    directory : Path
        The working tree (initialized when it is not a repository yet).
    message : str
        The commit message.
    tag : str
        A tag for the commit.

    Returns
    -------
    str
        The commit id.
    """
    if not (directory / ".git").exists():
        git(directory, "init", "--quiet")
    git(directory, "add", "--all")
    git(directory, "commit", "--quiet", "--allow-empty", "-m", message)
    if tag:
        git(directory, "tag", tag)
    return git(directory, "rev-parse", "HEAD")


def bare_clone(working: Path, bare: Path) -> str:
    """Publish a working tree as a bare repository.

    Parameters
    ----------
    working : Path
        The working tree.
    bare : Path
        Where the bare repository goes.

    Returns
    -------
    str
        Its ``file://`` URL.
    """
    subprocess.run(
        ["git", "clone", "--quiet", "--bare", str(working), str(bare)],
        check=True,
        capture_output=True,
    )
    return bare.resolve().as_uri()


def push(working: Path, bare: Path) -> None:
    """Push every branch and tag of a working tree to a bare repository.

    Parameters
    ----------
    working : Path
        The working tree.
    bare : Path
        The bare repository.
    """
    git(working, "push", "--quiet", "--force", str(bare), "--all")
    git(working, "push", "--quiet", "--force", str(bare), "--tags")


def cache_at(tmp_path: Path, name: str = "cache") -> GitCache:
    """A git cache inside the test's temp dir.

    Parameters
    ----------
    tmp_path : Path
        The test's temp dir.
    name : str
        The cache directory's name.

    Returns
    -------
    GitCache
        The cache.
    """
    return GitCache(tmp_path / name)
