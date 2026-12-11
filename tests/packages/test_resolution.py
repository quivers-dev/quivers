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

from quivers.packages.resolve import ResolutionError, Resolver
from quivers.packages.sources import PackageSources
from quivers.packages.workspace import Workspace

from tests.packages._support import (
    LIBRARY,
    Registry,
    cache_at,
    git,
    isolate_git,
    package_manifest as _manifest,
    write_package,
)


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


def test_selective_updates_keep_other_versions_and_replay_the_lock(
    registry: Registry, tmp_path: Path
) -> None:
    for name in ("alpha", "beta"):
        registry.published(name, "1.0.0")
        registry.published(name, "1.1.0")
        registry.published(name, "1.2.0")
        registry.published(name, "2.0.0")
    registry.published("core", "1.0.0")
    registry.published("core", "1.1.0")
    registry.published("core", "1.2.0")
    registry.published("beta", "1.3.0", {"core": "1.2.0"})
    registry.published("core", "2.0.0")
    registry.published("beta", "1.4.0", {"core": "2.0.0"})
    url = registry.index_location()
    root = _root(
        tmp_path / "app",
        'alpha = "1.0.0"\nbeta = "1.0.0"\ncore = "1.0.0"\n',
        url,
    )
    workspace = Workspace(root)
    workspace.lock()
    alpha = workspace.update("alpha").package("alpha")
    assert alpha is not None and alpha.version.render() == "1.2.0"
    lock = workspace.update("beta")
    assert lock.package("alpha") == alpha
    beta = lock.package("beta")
    assert beta is not None and beta.version.render() == "1.3.0"
    core = lock.package("core")
    assert core is not None and core.version.render() == "1.2.0"
    assert workspace.build()[0] == lock
    assert 'alpha = "1.0.0"' in (root / "qvr.toml").read_text()

    from quivers.cli import main

    registry.published("delta", "1.0.0")
    assert main(["add", "delta@1.0.0", "--package", str(root)]) == 0
    edited, _modules = workspace.build()
    assert edited.package("alpha") == alpha
    assert edited.package("beta") == beta
    assert edited.package("delta") is not None
    assert main(["remove", "delta", "--package", str(root)]) == 0
    edited, _modules = workspace.build()
    assert edited.package("alpha") == alpha
    assert edited.package("beta") == beta
    assert edited.package("delta") is None


def test_runtime_constraint_checked_for_root_path_and_offline_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quivers

    monkeypatch.setattr(quivers, "__version__", "0.86.1")
    root = _root(tmp_path / "app", 'lib = { path = "../lib" }\n')
    library = write_package(
        tmp_path / "lib",
        _manifest("lib", "1.0.0").replace(
            "[package]", '[package]\nquivers = ">=0.86,<0.87"'
        ),
        {"lib.lib": LIBRARY.format(value=1.0)},
    )
    workspace = Workspace(root)
    lock = workspace.lock()
    workspace.build(offline=True)
    monkeypatch.setattr(quivers, "__version__", "0.87.0")
    with pytest.raises(
        ResolutionError, match="lib 1.0.0 requires Quivers >=0.86,<0.87"
    ):
        workspace.resolve()
    with pytest.raises(ResolutionError, match="requires Quivers"):
        workspace.locked_build(lock)
    with pytest.raises(ResolutionError, match="requires Quivers"):
        Workspace(library).lock()


def test_runtime_constraint_applies_only_to_selected_versions(
    registry: Registry, tmp_path: Path
) -> None:
    from quivers.packages.index import parse_entry, render_entry
    from quivers.packages.registry import registry_entry

    registry.published("core", "1.0.0")
    registry.published("core", "1.1.0")
    future = registry.release("core", "1.2.0").with_(quivers=">=999")
    registry.entries[-1] = future
    assert parse_entry(render_entry(future), where="core") == future
    url = registry.publish_index()
    root = _root(tmp_path / "app", 'core = "1.0.0"\n', url)
    workspace = Workspace(root)
    workspace.lock()
    assert (
        registry_entry(url, "core", workspace.cache, for_build=True).version.render()
        == "1.1.0"
    )
    assert registry_entry(url, "core", workspace.cache).version.render() == "1.2.0"
    assert workspace.update("core").package("core").version.render() == "1.1.0"
    root = _root(tmp_path / "future", 'core = "1.2.0"\n', url)
    with pytest.raises(ResolutionError, match="core 1.2.0 requires Quivers >=999"):
        Workspace(root).resolve()
