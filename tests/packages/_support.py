"""Builders for package trees, git repositories, and indexes in a test's temp dir."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from quivers.cli import packages as packages_cli
from quivers.packages.git import GitCache
from quivers.packages.index import IndexEntry, IndexRequirement, render_entry
from quivers.packages.release import publish
from quivers.packages.surface import running_surface
from quivers.packages.versions import Version

LIBRARY = """export define value() : Real !{{}} =
    return {value}
"""
"""A one-computation module returning a constant."""


def package_manifest(
    name: str,
    version: str,
    dependencies: str = "",
    indexes: str = "",
    *,
    modules: tuple[str, ...] = (),
    extra: str = "",
    language: str | None = None,
) -> str:
    """A manifest's text.

    Parameters
    ----------
    name, version : str
        The package.
    dependencies : str
        The lines of its ``[dependencies]`` table.
    indexes : str
        The lines of its ``[indexes]`` table.
    modules : tuple[str, ...]
        Its exposed modules; ``<name>.lib`` when empty.
    extra : str
        Further tables, verbatim.
    language : str | None
        The language surface it names; the running compiler's when ``None``,
        and none when empty.

    Returns
    -------
    str
        The ``qvr.toml`` text.
    """
    exposed = ", ".join(f'"{module}"' for module in (modules or (f"{name}.lib",)))
    text = f'[package]\nname = "{name}"\nversion = "{version}"\nmodules = [{exposed}]\n'
    named = running_surface() if language is None else language
    if named:
        text += f'language = "{named}"\n'
    if dependencies:
        text += f"\n[dependencies]\n{dependencies}"
    if indexes:
        text += f"\n[indexes]\n{indexes}"
    if extra:
        text += f"\n{extra}"
    return text


def as_released_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the publishing commands run as in a released compiler.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The test's monkeypatch.
    """
    monkeypatch.setattr(packages_cli, "require_released_surface", lambda: None)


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
    if sys.platform == "emscripten":
        from ._browser import fixture_git

        return fixture_git(directory, arguments)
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
    git(working, "clone", "--quiet", "--bare", str(working), str(bare))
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


class Registry:
    """Package repositories and one index repository in a temp dir."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.index_work = root / "index-work"
        self.index_bare = root / "index.git"
        self.index_url = ""
        self.entries: list[IndexEntry] = []

    def release(
        self,
        name: str,
        version: str,
        requires: dict[str, str] | None = None,
        value: float = 1.0,
        sources: dict[str, str] | None = None,
        modules: tuple[str, ...] = (),
        data: dict[str, str] | None = None,
    ) -> IndexEntry:
        """Commit a version of a package to its repository and list it.

        Each ``data`` item is a file ``data/<name>.csv`` with the given
        content, declared in the manifest's ``[data]`` table as ``<name>``.
        """
        working = self.root / f"{name}-src"
        bare = self.root / f"{name}.git"
        dependencies = "".join(
            f'{dep} = {{ version = "{minimum}", index = "main" }}\n'
            for dep, minimum in (requires or {}).items()
        )
        indexes = f'main = "{self.index_location()}"\n' if requires else ""
        table = "".join(
            f'{label} = {{ path = "data/{label}.csv" }}\n' for label in data or {}
        )
        write_package(
            working,
            package_manifest(
                name,
                version,
                dependencies,
                indexes,
                modules=tuple(modules or ()),
                extra=f"[data]\n{table}" if table else "",
            ),
            sources or {f"{name}.lib": LIBRARY.format(value=value)},
        )
        for label, content in (data or {}).items():
            path = working / "data" / f"{label}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        commit = commit_all(working, f"{name} {version}", tag=f"v{version}")
        if bare.exists():
            push(working, bare)
        else:
            bare_clone(working, bare)
        entry = IndexEntry(
            name=name,
            version=Version.parse(version),
            url=bare.resolve().as_uri(),
            commit=commit,
            dependencies=tuple(
                IndexRequirement(name=dep, minimum=Version.parse(minimum))
                for dep, minimum in (requires or {}).items()
            ),
        )
        self.entries.append(entry)
        return entry

    def index_location(self) -> str:
        return self.index_bare.resolve().as_uri()

    def published(
        self,
        name: str,
        version: str,
        requires: dict[str, str] | None = None,
        value: float = 1.0,
        sources: dict[str, str] | None = None,
        modules: tuple[str, ...] = (),
        data: dict[str, str] | None = None,
    ) -> IndexEntry:
        """Release a version and publish it through `publish`, with its pins."""
        if not self.index_bare.exists():
            git(self.root, "init", "--quiet", "--bare", str(self.index_bare))
            git(
                self.root,
                "clone",
                "--quiet",
                str(self.index_bare),
                str(self.index_work),
            )
        released = self.release(name, version, requires, value, sources, modules, data)
        self.entries.remove(released)
        entry = publish(
            self.index_work,
            released.url,
            f"v{version}",
            cache_at(self.root, "publisher"),
        )
        git(self.index_work, "push", "--quiet", "origin", "HEAD")
        self.index_url = self.index_location()
        return entry

    def publish_index(self) -> str:
        """Write every listed entry into the index repository."""
        for entry in self.entries:
            path = self.index_work / entry.name / f"{entry.version.render()}.toml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_entry(entry), encoding="utf-8")
        commit_all(self.index_work, "index")
        if self.index_bare.exists():
            push(self.index_work, self.index_bare)
        else:
            bare_clone(self.index_work, self.index_bare)
        self.index_url = self.index_location()
        return self.index_url


DATA_FIXTURE = (
    Path(__file__).parents[1]
    / "experiments"
    / "fixtures"
    / "reading-times.layers-records.json"
)
"""Layers records of a reading-time corpus, as a Lairs repository saves them."""

DATA_CORPUS = "at://did:web:example.org/pub.layers.corpus.corpus/reading-demo"
"""The corpus record of `DATA_FIXTURE`."""

DATA_NORMS = "word,rt\nthe,312\ncat,401\n"
"""The content of the ``data/norms.csv`` file `data_app` ships."""


def data_manifest(data: str, dependencies: str = "") -> str:
    """The manifest of package ``app`` with a ``[data]`` table.

    Parameters
    ----------
    data : str
        The body of the ``[data]`` table.
    dependencies : str
        The body of the ``[dependencies]`` table.

    Returns
    -------
    str
        The manifest text.
    """
    return package_manifest("app", "0.1.0", dependencies, extra=f"[data]\n{data}")


def data_app(tmp_path: Path, data: str, dependencies: str = "") -> Path:
    """Write package ``app`` with a ``[data]`` table and a ``data/norms.csv`` file.

    Parameters
    ----------
    tmp_path : Path
        The directory the package is written under, as ``app``.
    data : str
        The body of the ``[data]`` table.
    dependencies : str
        The body of the ``[dependencies]`` table.

    Returns
    -------
    Path
        The package's directory.
    """
    root = write_package(
        tmp_path / "app",
        data_manifest(data, dependencies),
        {"app.lib": LIBRARY.format(value=0.0)},
    )
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "norms.csv").write_text(DATA_NORMS, encoding="utf-8")
    return root
