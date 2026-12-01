"""Resolution by minimal version selection over directories, git, and an index.

The index is a git repository of package metadata held in a bare repository
under the test's temp dir; every package source is a local git repository.
Selection takes the largest minimum any visited requirement names, never a
newer version; requirements no single version satisfies are refused with a
derivation in the style of PubGrub; and the lockfile is the same from any
project directory and any cache.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.packages.index import IndexEntry, IndexRequirement, render_entry
from quivers.packages.release import publish
from quivers.packages.resolve import ResolutionError, Resolver
from quivers.packages.sources import PackageSources
from quivers.packages.versions import Version
from quivers.packages.workspace import Workspace

from tests.packages._support import (
    bare_clone,
    cache_at,
    commit_all,
    git,
    isolate_git,
    push,
    write_package,
)

LIBRARY = """export define value() : Real !{{}} =
    return {value}
"""


def _manifest(
    name: str, version: str, dependencies: str = "", indexes: str = ""
) -> str:
    text = (
        f'[package]\nname = "{name}"\nversion = "{version}"\nmodules = ["{name}.lib"]\n'
    )
    if dependencies:
        text += f"\n[dependencies]\n{dependencies}"
    if indexes:
        text += f"\n[indexes]\n{indexes}"
    return text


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
    ) -> IndexEntry:
        """Commit a version of a package to its repository and list it."""
        working = self.root / f"{name}-src"
        bare = self.root / f"{name}.git"
        dependencies = "".join(
            f'{dep} = {{ version = "{minimum}", index = "main" }}\n'
            for dep, minimum in (requires or {}).items()
        )
        indexes = f'main = "{self.index_location()}"\n' if requires else ""
        write_package(
            working,
            _manifest(name, version, dependencies, indexes),
            {f"{name}.lib": LIBRARY.format(value=value)},
        )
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
    ) -> IndexEntry:
        """Release a version and publish it through `publish`, with its pins."""
        if not self.index_bare.exists():
            git(self.root, "init", "--quiet", "--bare", str(self.index_bare))
            git(self.root, "clone", "--quiet", str(self.index_bare), str(self.index_work))
        released = self.release(name, version, requires, value)
        self.entries.remove(released)
        entry = publish(
            self.index_work, released.url, f"v{version}", cache_at(self.root, "publisher")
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


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Registry:
    isolate_git(monkeypatch, tmp_path)
    return Registry(tmp_path)


def _root(directory: Path, dependencies: str, index_url: str = "") -> Path:
    indexes = f'main = "{index_url}"\n' if index_url else ""
    return write_package(
        directory,
        _manifest("app", "0.1.0", dependencies, indexes),
        {"app.lib": LIBRARY.format(value=0.0)},
    )


def _selected(root: Path, cache_name: str = "cache") -> dict[str, str]:
    resolver = Resolver(PackageSources(root, cache_at(root.parent, cache_name)))
    resolution = resolver.resolve()
    return {
        package.name: package.version.render()
        for package in resolution.packages
        if package.name != "std"
    }


def test_selection_takes_the_largest_minimum_never_a_newer_version(
    registry: Registry, tmp_path: Path
) -> None:
    for version in ("1.0.0", "1.1.0", "1.2.0", "1.9.0"):
        registry.release("core", version)
    registry.release("alpha", "1.0.0", {"core": "1.1.0"})
    registry.release("beta", "1.0.0", {"core": "1.0.0"})
    registry.release("beta", "1.1.0", {"core": "1.2.0"})
    url = registry.publish_index()
    root = _root(
        tmp_path / "app",
        'alpha = { version = "1.0.0" }\nbeta = { version = "1.0.0" }\n',
        url,
    )
    assert _selected(root) == {"alpha": "1.0.0", "beta": "1.0.0", "core": "1.1.0"}


def test_a_requirement_reached_through_a_visited_version_still_counts(
    registry: Registry, tmp_path: Path
) -> None:
    registry.release("core", "1.0.0")
    registry.release("core", "1.4.0")
    registry.release("alpha", "1.0.0", {"core": "1.0.0"})
    registry.release("alpha", "1.2.0", {"core": "1.4.0"})
    registry.release("beta", "1.0.0", {"alpha": "1.2.0"})
    url = registry.publish_index()
    root = _root(
        tmp_path / "app",
        'alpha = { version = "1.0.0" }\nbeta = { version = "1.0.0" }\n',
        url,
    )
    assert _selected(root) == {"alpha": "1.2.0", "beta": "1.0.0", "core": "1.4.0"}


def test_two_compatibility_lines_are_refused_with_a_derivation(
    registry: Registry, tmp_path: Path
) -> None:
    registry.release("core", "1.2.0")
    registry.release("core", "2.0.0")
    registry.release("alpha", "1.0.0", {"core": "1.2.0"})
    registry.release("beta", "3.0.0", {"core": "2.0.0"})
    url = registry.publish_index()
    root = _root(
        tmp_path / "app",
        'alpha = { version = "1.0.0" }\nbeta = { version = "3.0.0" }\n',
        url,
    )
    with pytest.raises(ResolutionError) as raised:
        _selected(root)
    assert str(raised.value) == "\n".join(
        [
            "Because alpha 1.0.0 depends on core 1.x from 1.2.0",
            "  and beta 3.0.0 depends on core 2.x from 2.0.0,",
            "  alpha 1.0.0 is incompatible with beta 3.0.0 (no version of core is "
            "on both 1.x and 2.x).",
            "And because app depends on alpha 1.x from 1.0.0, app is incompatible "
            "with beta 3.0.0.",
            "So, because app depends on beta 3.x from 3.0.0, version solving failed.",
        ]
    )


def test_a_missing_version_is_refused_with_its_path_from_the_root(
    registry: Registry, tmp_path: Path
) -> None:
    registry.release("core", "1.0.0")
    registry.release("alpha", "1.0.0", {"core": "1.5.0"})
    url = registry.publish_index()
    root = _root(tmp_path / "app", 'alpha = { version = "1.0.0" }\n', url)
    with pytest.raises(ResolutionError) as raised:
        _selected(root)
    assert str(raised.value) == "\n".join(
        [
            "Because alpha 1.0.0 depends on core 1.x from 1.5.0",
            "  and index main has no core 1.5.0 (it has 1.0.0),",
            "  alpha 1.0.0 is forbidden.",
            "So, because app depends on alpha 1.x from 1.0.0, version solving failed.",
        ]
    )


def test_one_package_from_two_sources_is_refused(
    registry: Registry, tmp_path: Path
) -> None:
    write_package(
        tmp_path / "worlds",
        _manifest("worlds", "1.0.0"),
        {"worlds.lib": LIBRARY.format(value=1.0)},
    )
    write_package(
        tmp_path / "other-worlds",
        _manifest("worlds", "1.0.0"),
        {"worlds.lib": LIBRARY.format(value=2.0)},
    )
    write_package(
        tmp_path / "discourse",
        _manifest("discourse", "1.0.0", 'worlds = { path = "../other-worlds" }\n'),
        {"discourse.lib": LIBRARY.format(value=3.0)},
    )
    root = _root(
        tmp_path / "app",
        'worlds = { path = "../worlds" }\ndiscourse = { path = "../discourse" }\n',
    )
    with pytest.raises(ResolutionError, match="worlds cannot come from two sources"):
        _selected(root)


def test_a_pinned_version_must_satisfy_every_indexed_requirement(
    registry: Registry, tmp_path: Path
) -> None:
    registry.release("core", "1.4.0")
    registry.release("alpha", "1.0.0", {"core": "1.4.0"})
    url = registry.publish_index()
    write_package(
        tmp_path / "core",
        _manifest("core", "1.2.0"),
        {"core.lib": LIBRARY.format(value=1.0)},
    )
    root = _root(
        tmp_path / "app",
        'core = { path = "../core" }\nalpha = { version = "1.0.0" }\n',
        url,
    )
    with pytest.raises(
        ResolutionError,
        match="is core 1.2.0, which does not satisfy core 1.x from 1.4.0",
    ):
        _selected(root)


def test_the_lockfile_is_the_same_from_any_directory_and_cache(
    registry: Registry, tmp_path: Path
) -> None:
    registry.published("core", "1.0.0")
    registry.published("core", "1.1.0", value=2.0)
    registry.published("alpha", "1.0.0", {"core": "1.1.0"})
    url = registry.index_url
    dependencies = 'alpha = { version = "1.0.0" }\nlocal = { path = "../local" }\n'
    texts: list[str] = []
    for machine in ("one", "two"):
        base = tmp_path / machine / "deep" / "projects"
        write_package(
            base / "local",
            _manifest("local", "0.2.0"),
            {"local.lib": LIBRARY.format(value=4.0)},
        )
        root = _root(base / "app", dependencies, url)
        workspace = Workspace(root, cache=cache_at(tmp_path / machine, "cache"))
        workspace.lock()
        texts.append((root / "qvr.lock").read_text())
    assert texts[0] == texts[1]
    assert str(tmp_path / "one") not in texts[0]
    assert 'name = "core"\nversion = "1.1.0"\nsource = "index"' in texts[0]
    first_index = git(registry.index_bare, "rev-parse", "HEAD")

    registry.published("core", "1.2.0", value=3.0)
    root = tmp_path / "one" / "deep" / "projects" / "app"
    Workspace(root, cache=cache_at(tmp_path / "one", "cache")).lock()
    again = (root / "qvr.lock").read_text()
    newest = git(registry.index_bare, "rev-parse", "HEAD")
    assert newest != first_index
    assert again == texts[0].replace(first_index, newest)
