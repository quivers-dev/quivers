"""Building packages: the three-package example, pins, visibility, and holes.

The example is three packages from three kinds of source: ``worlds``
published to a local index, ``discourse`` from a git repository (it has a
hole, ``Worlds``, whose default link is ``worlds.boolean``), and the root
``experiments``. It resolves, locks with every module's hashes pinned,
builds, and runs. The rest of the file proves what a build refuses.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl.modules import ModuleError
from quivers.experiments.data import file_digest
from quivers.packages.git import GitCache
from quivers.packages.index import PackageIndexError, parse_entry, render_entry
from quivers.packages.lockfile import read_lockfile, render_lockfile
from quivers.packages.release import publish
from quivers.packages.workspace import PackageError, Workspace
from quivers.qiec.entries import invoke_entry

from tests.packages._support import (
    LIBRARY,
    Registry,
    bare_clone,
    cache_at,
    commit_all,
    git,
    isolate_git,
    package_manifest,
    write_package,
)

WORLDS = """export define weight(n : Int) : Real !{} =
    return 0.25
"""

SIGS = """export signature WorldModel
    define weight(n : Int) : Real !{}

hole Worlds : WorldModel
"""

SCORE = """import discourse.sigs
import Worlds

export define score(n : Int) : Real !{} =
    let w <- Worlds.weight(n)
    return w * 2.0
"""

RUN = """import discourse.score as D

define main() : Real !{} =
    let s <- D.score(3)
    return s
"""


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Registry:
    isolate_git(monkeypatch, tmp_path)
    return Registry(tmp_path)


def _example(registry: Registry, tmp_path: Path) -> Path:
    registry.published(
        "worlds",
        "1.0.0",
        sources={"worlds.boolean": WORLDS},
        modules=("worlds.boolean",),
    )
    index = registry.index_url
    discourse = write_package(
        tmp_path / "discourse-src",
        package_manifest(
            "discourse",
            "0.3.0",
            'worlds = { version = "1.0.0", index = "main" }\n',
            f'main = "{index}"\n',
            modules=("discourse.score", "discourse.sigs"),
            extra='[holes]\nWorlds = { default = "worlds.boolean" }\n',
        ),
        {"discourse.sigs": SIGS, "discourse.score": SCORE},
    )
    commit_all(discourse, "discourse 0.3.0", tag="v0.3.0")
    url = bare_clone(discourse, tmp_path / "discourse.git")
    return write_package(
        tmp_path / "experiments",
        package_manifest(
            "experiments",
            "0.1.0",
            f'discourse = {{ git = "{url}", rev = "v0.3.0" }}\n'
            'worlds = { version = "1.0.0", index = "main" }\n',
            f'main = "{index}"\n',
            modules=("experiments.run",),
        ),
        {"experiments.run": RUN},
    )


def test_three_packages_resolve_lock_with_pins_build_and_run(
    registry: Registry, tmp_path: Path
) -> None:
    root = _example(registry, tmp_path)
    workspace = Workspace(root)
    locked = workspace.lock()
    assert locked.dependencies == ("discourse", "std", "worlds")
    discourse = locked.package("discourse")
    worlds = locked.package("worlds")
    assert discourse is not None and worlds is not None
    assert (discourse.source, discourse.revision, len(discourse.commit)) == (
        "git",
        "v0.3.0",
        40,
    )
    assert worlds.source == "index"
    assert [module.path for module in discourse.modules] == [
        "discourse.score",
        "discourse.sigs",
    ]
    assert [module.path for module in worlds.modules] == ["worlds.boolean"]
    for module in (*discourse.modules, *worlds.modules):
        assert len(module.core) == 64 and len(module.interface) == 64
    assert read_lockfile(root) == locked

    pinned, modules = workspace.build()
    assert pinned == locked
    assert [module.path for module in modules] == ["experiments.run"]
    assert modules[0].qiec is not None
    value = invoke_entry(modules[0].qiec, "main").to_data()["value"]
    assert value == 0.5


def test_parallel_checks_preserve_linked_package_pins_and_diagnostics(
    registry: Registry, tmp_path: Path
) -> None:
    root = _example(registry, tmp_path)
    workspace = Workspace(root)
    serial = workspace.lock()
    assert render_lockfile(workspace.plan_lock(jobs=2)) == render_lockfile(serial)
    assert render_lockfile(workspace.plan_lock(check=False, jobs=2)) == render_lockfile(
        serial
    )

    (root / "experiments" / "run.qvr").write_text("import missing\n", encoding="utf-8")
    with pytest.raises(ModuleError) as serial_error:
        workspace.plan_lock()
    with pytest.raises(ModuleError) as parallel_error:
        workspace.plan_lock(jobs=2)
    assert parallel_error.value.diagnostic == serial_error.value.diagnostic
    assert read_lockfile(root) == serial


def test_a_locked_build_needs_no_network(registry: Registry, tmp_path: Path) -> None:
    root = _example(registry, tmp_path)
    Workspace(root).lock()
    for bare in ("discourse.git", "worlds.git", "index.git"):
        (tmp_path / bare).rename(tmp_path / f"{bare}.gone")
    _locked, modules = Workspace(root).build()
    assert [module.path for module in modules] == ["experiments.run"]


def test_an_index_entry_whose_pins_disagree_with_its_source_is_refused(
    registry: Registry, tmp_path: Path
) -> None:
    root = _example(registry, tmp_path)
    entry = registry.index_work / "worlds" / "1.0.0.toml"
    text = entry.read_text()
    core = text.split('core = "')[1].split('"')[0]
    entry.write_text(text.replace(core, "0" * 64))
    commit_all(registry.index_work, "tamper")
    git(registry.index_work, "push", "--quiet", "origin", "HEAD")
    with pytest.raises(PackageError, match="index .* publishes core hash 0000"):
        Workspace(root).lock()


def _local(tmp_path: Path) -> Path:
    write_package(
        tmp_path / "worlds",
        package_manifest("worlds", "1.0.0", modules=("worlds.boolean",)),
        {"worlds.boolean": WORLDS, "worlds.internal": LIBRARY.format(value=1.0)},
    )
    write_package(
        tmp_path / "discourse",
        package_manifest(
            "discourse",
            "0.3.0",
            'worlds = { path = "../worlds" }\n',
            modules=("discourse.lib",),
        ),
        {
            "discourse.lib": "import worlds.boolean as W\n\nexport define d() : Real !{} =\n"
            "    let w <- W.weight(1)\n    return w\n"
        },
    )
    return tmp_path


def test_a_changed_module_under_a_pin_is_refused(tmp_path: Path) -> None:
    _local(tmp_path)
    root = write_package(
        tmp_path / "app",
        package_manifest("app", "0.1.0", 'worlds = { path = "../worlds" }\n'),
        {
            "app.lib": "import worlds.boolean as W\n\ndefine m() : Real !{} =\n"
            "    let w <- W.weight(2)\n    return w\n"
        },
    )
    Workspace(root).lock()
    Workspace(root).build()
    module = tmp_path / "worlds" / "worlds" / "boolean.qvr"
    module.write_text(WORLDS.replace("0.25", "0.75"))
    with pytest.raises(PackageError, match=r"package-pin-mismatch.*core hash"):
        Workspace(root).build()
    module.write_text(WORLDS + "\n# a comment changes no hash\n")
    Workspace(root).build()


def test_a_manifest_that_moved_away_from_its_lockfile_is_refused(
    tmp_path: Path,
) -> None:
    _local(tmp_path)
    root = write_package(
        tmp_path / "app",
        package_manifest("app", "0.1.0", 'worlds = { path = "../worlds" }\n'),
        {"app.lib": LIBRARY.format(value=0.0)},
    )
    with pytest.raises(PackageError, match="run `qvr lock` first"):
        Workspace(root).build()
    Workspace(root).lock()
    (root / "qvr.toml").write_text(
        package_manifest(
            "app",
            "0.1.0",
            'worlds = { path = "../worlds" }\ndiscourse = { path = "../discourse" }\n',
        )
    )
    with pytest.raises(PackageError, match="package-lock-stale.*discourse is new"):
        Workspace(root).build()


def test_a_private_module_of_a_dependency_is_refused_at_the_import(
    tmp_path: Path,
) -> None:
    _local(tmp_path)
    root = write_package(
        tmp_path / "app",
        package_manifest("app", "0.1.0", 'worlds = { path = "../worlds" }\n'),
        {
            "app.lib": "import worlds.internal\n\ndefine m() : Real !{} =\n    return 1.0\n"
        },
    )
    with pytest.raises(PackageError) as raised:
        Workspace(root).lock()
    assert raised.value.code == "package-module-private"
    assert raised.value.location is not None
    assert (raised.value.location.line, raised.value.location.column) == (1, 7)
    assert "it exposes worlds.boolean" in str(raised.value)


def test_a_module_of_a_package_that_is_no_dependency_is_refused(tmp_path: Path) -> None:
    _local(tmp_path)
    root = write_package(
        tmp_path / "app",
        package_manifest("app", "0.1.0", 'discourse = { path = "../discourse" }\n'),
        {
            "app.lib": "import worlds.boolean\n\ndefine m() : Real !{} =\n    return 1.0\n"
        },
    )
    with pytest.raises(PackageError) as raised:
        Workspace(root).lock()
    assert raised.value.code == "package-not-a-dependency"
    assert "package app does not depend on" in str(raised.value)


def test_nested_package_under_the_namespace_builds_separately(tmp_path: Path) -> None:
    root = write_package(
        tmp_path / "project",
        package_manifest("experiments", "0.1.0", modules=("experiments.main",)),
        {"experiments.main": WORLDS},
    )
    nested = write_package(
        root / "experiments" / "study",
        package_manifest("study", "0.1.0", modules=("study.model",)),
        {"study.model": WORLDS},
    )
    workspace = Workspace(root)
    locked = workspace.lock()
    _, modules = workspace.build(offline=True)
    assert tuple(module.path for module in modules) == ("experiments.main",)

    resolution = workspace.locked_build(locked)
    loader = workspace.loader(resolution)
    assert loader.find(("experiments", "study", "study", "model")) == ()

    child = Workspace(nested)
    child.lock()
    _, modules = child.build(offline=True)
    assert tuple(module.path for module in modules) == ("study.model",)


def _holed(tmp_path: Path, holes: str) -> Path:
    write_package(
        tmp_path / "worlds",
        package_manifest("worlds", "1.0.0", modules=("worlds.boolean",)),
        {"worlds.boolean": WORLDS},
    )
    return write_package(
        tmp_path / "discourse",
        package_manifest(
            "discourse",
            "0.3.0",
            'worlds = { path = "../worlds" }\n',
            modules=("discourse.score", "discourse.sigs"),
            extra=holes,
        ),
        {"discourse.sigs": SIGS, "discourse.score": SCORE},
    )


def test_a_hole_the_manifest_does_not_list_is_refused(tmp_path: Path) -> None:
    root = _holed(tmp_path, "")
    with pytest.raises(PackageError, match="package-hole-unlisted.*the hole Worlds"):
        Workspace(root).lock()


def test_a_listed_hole_no_module_declares_is_refused(tmp_path: Path) -> None:
    root = _holed(
        tmp_path,
        '[holes]\nWorlds = { default = "worlds.boolean" }\nLexicon = {}\n',
    )
    with pytest.raises(PackageError, match="package-hole-unknown.*Lexicon"):
        Workspace(root).lock()


def test_a_package_with_holes_checks_without_a_filling(tmp_path: Path) -> None:
    root = _holed(tmp_path, "[holes]\nWorlds = {}\n")
    locked = Workspace(root).lock()
    assert locked.package("worlds") is not None
    _locked, modules = Workspace(root).build()
    assert {module.path: module.holes for module in modules}["discourse.score"] == (
        "Worlds",
    )


def test_two_defaults_for_one_hole_need_the_root_to_link_it(tmp_path: Path) -> None:
    _holed(tmp_path, '[holes]\nWorlds = { default = "worlds.boolean" }\n')
    write_package(
        tmp_path / "other",
        package_manifest(
            "other",
            "1.0.0",
            'worlds = { path = "../worlds" }\n',
            modules=("other.sigs",),
            extra='[holes]\nWorlds = { default = "worlds.other" }\n',
        ),
        {"other.sigs": SIGS.replace("discourse", "other")},
    )
    dependencies = (
        'discourse = { path = "../discourse" }\nother = { path = "../other" }\n'
        'worlds = { path = "../worlds" }\n'
    )
    root = write_package(
        tmp_path / "app",
        package_manifest("app", "0.1.0", dependencies),
        {"app.lib": RUN.replace("define main", "export define main")},
    )
    workspace = Workspace(root)
    with pytest.raises(PackageError, match="package-link-conflict"):
        workspace.links(workspace.resolve())
    (root / "qvr.toml").write_text(
        package_manifest(
            "app",
            "0.1.0",
            dependencies,
            extra='[links]\nWorlds = "worlds.boolean"\n',
        )
    )
    assert Workspace(root).links(Workspace(root).resolve()) == {
        "Worlds": "worlds.boolean"
    }


def test_publishing_refuses_a_package_that_depends_outside_its_index(
    registry: Registry, tmp_path: Path
) -> None:
    registry.published(
        "worlds",
        "1.0.0",
        sources={"worlds.boolean": WORLDS},
        modules=("worlds.boolean",),
    )
    working = write_package(
        tmp_path / "loose-src",
        package_manifest("loose", "1.0.0", 'worlds = { path = "../worlds" }\n'),
        {"loose.lib": LIBRARY.format(value=1.0)},
    )
    commit_all(working, "loose", tag="v1.0.0")
    url = bare_clone(working, tmp_path / "loose.git")
    with pytest.raises(ValueError, match="depends only on packages of its index"):
        publish(registry.index_work, url, "v1.0.0", cache_at(tmp_path, "c"))
    with pytest.raises(ValueError, match="already lists worlds 1.0.0"):
        publish(
            registry.index_work,
            (tmp_path / "worlds.git").resolve().as_uri(),
            "v1.0.0",
            cache_at(tmp_path, "c"),
        )


def _lexicon_app(registry: Registry, tmp_path: Path) -> Path:
    registry.published(
        "lexicon",
        "1.0.0",
        value=1.0,
        data={"norms": "word,rt\nthe,312\n"},
    )
    return write_package(
        tmp_path / "app",
        package_manifest(
            "app",
            "0.1.0",
            'lexicon = { version = "1.0.0", index = "main" }\n',
            f'main = "{registry.index_url}"\n',
        ),
        {"app.lib": LIBRARY.format(value=0.0)},
    )


def test_an_index_entry_publishes_its_data_pins(
    registry: Registry, tmp_path: Path
) -> None:
    root = _lexicon_app(registry, tmp_path)
    text = (registry.index_work / "lexicon" / "1.0.0.toml").read_text()
    entry = parse_entry(text, where="lexicon/1.0.0.toml")
    [pin] = entry.data
    assert (pin.name, pin.source, pin.location) == ("norms", "file", "data/norms.csv")
    assert pin.blake3 == file_digest(b"word,rt\nthe,312\n")
    assert render_entry(entry) == text
    lock = Workspace(root).lock()
    locked = lock.package("lexicon")
    assert locked is not None
    assert locked.data == entry.data


def test_a_dependency_whose_data_disagrees_with_its_index_is_refused(
    registry: Registry, tmp_path: Path
) -> None:
    root = _lexicon_app(registry, tmp_path)
    path = registry.index_work / "lexicon" / "1.0.0.toml"
    text = path.read_text()
    digest = file_digest(b"word,rt\nthe,312\n")
    path.write_text(text.replace(digest, "0" * 64))
    commit_all(registry.index_work, "tamper")
    git(registry.index_work, "push", "--quiet", "origin", "HEAD")
    with pytest.raises(
        PackageError,
        match=r"package-data-mismatch.*publishes data norms of lexicon 1\.0\.0 .* as "
        r"file data/norms\.csv at 0000.*but its source pins",
    ):
        Workspace(root).lock()
    path.write_text(text.replace('name = "norms"', 'name = "other"'))
    commit_all(registry.index_work, "rename")
    git(registry.index_work, "push", "--quiet", "origin", "HEAD")
    with pytest.raises(
        PackageError,
        match=r"data other of lexicon 1\.0\.0 .*, which the package no longer",
    ):
        Workspace(root).lock()
    path.write_text(text.split("\n[[data]]")[0] + "\n")
    commit_all(registry.index_work, "drop")
    git(registry.index_work, "push", "--quiet", "origin", "HEAD")
    with pytest.raises(PackageError, match="declares data norms, which index"):
        Workspace(root).lock()


_ENTRY = '[package]\nname = "lexicon"\nversion = "1.0.0"\ngit = "u"\ncommit = "c"\n'


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (f'data = {{ name = "norms" }}\n\n{_ENTRY}', "data must be an array of tables"),
        (
            f'{_ENTRY}\n[[data]]\nname = "norms"\nsource = "file"\n',
            "location must be a string",
        ),
        (
            f'{_ENTRY}\n[[data]]\nname = "n"\nsource = "disk"\nlocation = "x"\n'
            'blake3 = "0"\n',
            "source 'disk' is not a data source kind",
        ),
    ],
)
def test_a_malformed_index_data_pin_is_refused(text: str, message: str) -> None:
    with pytest.raises(PackageIndexError, match=message):
        parse_entry(text, where="lexicon/1.0.0.toml")


def _with_fetched_library(tmp_path: Path, directory: Path) -> Path:
    """A package, ``app``, that depends on a library in a git repository."""
    library = write_package(
        tmp_path / "library",
        package_manifest("library", "1.0.0"),
        {"library.lib": LIBRARY.format(value="2.0")},
    )
    commit_all(library, "library", tag="v1.0.0")
    url = bare_clone(library, tmp_path / "library.git")
    return write_package(
        directory,
        package_manifest(
            "app", "0.1.0", f'library = {{ git = "{url}", rev = "v1.0.0" }}\n'
        ),
        {
            "app.lib": "import library.lib as L\n\n"
            "export define main() : Real !{} =\n    let v <- L.value()\n    return v\n"
        },
    )


def test_a_members_tests_find_offline_what_its_fetch_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Mutation caught: a cache chosen by the command and not by the package."""
    isolate_git(monkeypatch, tmp_path)
    root = tmp_path / "project"
    member = _with_fetched_library(tmp_path, root / "packages" / "app")
    (root / "qvr-workspace.toml").write_text(
        '[workspace]\nmembers = ["packages/app"]\n', encoding="utf-8"
    )
    monkeypatch.chdir(member)
    assert main(["lock", "--package", "."]) == 0
    assert main(["fetch", "--package", "."]) == 0
    assert (root / ".qvr" / "packages" / "git").is_dir()
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "")
    assert main(["test", "--no-cache", "app/lib.qvr"]) == 0, capsys.readouterr()
    assert not (member / ".qvr" / "packages").exists()


def test_a_package_no_workspace_lists_keeps_its_own_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A package outside every workspace, and one below a workspace that does not
    list it. Mutation caught: the cache of any workspace above the package."""
    isolate_git(monkeypatch, tmp_path)
    package = _with_fetched_library(tmp_path, tmp_path / "alone")
    monkeypatch.chdir(package)
    assert main(["lock"]) == 0
    assert (package / ".qvr" / "packages" / "git").is_dir()
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "")
    assert main(["test", "--no-cache", "app/lib.qvr"]) == 0, capsys.readouterr()

    (tmp_path / "qvr-workspace.toml").write_text(
        '[workspace]\nmembers = ["library"]\n', encoding="utf-8"
    )
    own = package.resolve() / ".qvr" / "packages"
    assert GitCache.for_package(package).directory == own
    shared = tmp_path.resolve() / ".qvr" / "packages"
    assert GitCache.for_package(tmp_path / "library").directory == shared
