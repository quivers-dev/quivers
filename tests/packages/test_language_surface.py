"""A dependency written at an earlier language surface is read at the running one:
its fetched files stay as published, and the lock and the build use a migrated copy."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path

import pytest
from packaging.utils import canonicalize_name

pytest.importorskip("lairs.atproto")

from quivers.cli import main  # noqa: E402
from quivers.cli import migrate as migrate_cli  # noqa: E402
from quivers.cli.migrations import CHAIN  # noqa: E402
from quivers.core.relations.engine.arcweight_backend import (  # noqa: E402
    arcweight_module,
)
from quivers.dsl.source_files import recorded_source_reads  # noqa: E402
from quivers.incremental import engine  # noqa: E402
from quivers.packages import surface  # noqa: E402
from quivers.packages._runtime import runtime_version  # noqa: E402
from quivers.packages.atindex import COLLECTION  # noqa: E402
from quivers.packages.index import parse_entry, render_entry  # noqa: E402
from quivers.packages.lockfile import (  # noqa: E402
    LOCKFILE_NAME,
    Lockfile,
    LockedPackage,
    parse_lockfile,
    read_lockfile,
    render_lockfile,
)
from quivers.packages.release import (  # noqa: E402
    ReleaseError,
    bump,
    previous_version,
    publish_record,
)
from quivers.packages.resolve import Resolution, ResolutionError  # noqa: E402
from quivers.packages.surface import (  # noqa: E402
    SurfaceError,
    require_released_surface,
    running_surface,
    written_surface,
)
from quivers.packages.workspace import PackageError, Workspace  # noqa: E402

from tests.packages._network import ALICE, FakeNetwork, fake_network  # noqa: E402
from tests.packages._support import (  # noqa: E402
    bare_clone,
    cache_at,
    commit_all,
    isolate_git,
    package_manifest,
    write_package,
)

RELEASE = "v0.97.0"
_RUNTIME_LINE = f"{runtime_version().major}.{runtime_version().minor}"

PAIRS = """export family Pair : Type
    constructor Both : Real * Real -> Pair

export define total(p : Pair) : Real !{} =
    case p motive => Real
        Both(x, y) =>
            return x + y
"""
"""A module whose constructor states its arity with a product, as `RELEASE` reads it."""

PAIRS_NOW = PAIRS.replace("Real * Real", "Real, Real")

LED = """export index Item = Easy | Hard

export define repeat(w : Real[Item]) : Real[Fin 2, Item] !{} =
    return for i : Fin 2. w
"""
"""A tabulation whose value `RELEASE` laid out in an order no migration can write."""

RUN = """import pairs.lib as P

define main() : Real !{} =
    let t <- P.total(P.Both(1.0, 2.0))
    return t
"""

WRAP = """import pairs.lib as P

export family Wrapped : Type
    constructor Wrap : P.Pair * Real -> Wrapped

export define unwrap(w : Wrapped) : Real !{} =
    case w motive => Real
        Wrap(p, z) =>
            let t <- P.total(p)
            return t + z
"""


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A private git configuration, and a private cache of migrated copies."""
    isolate_git(monkeypatch, tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "user-cache"))
    for memo in (surface._reads, surface._at_surface, surface._contents):
        memo.clear()


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


@pytest.fixture
def _own_identities() -> Iterator[None]:
    """Forget the dependency identities a test computes from its own environment."""
    engine.dependency_identities.cache_clear()
    yield
    engine.dependency_identities.cache_clear()


def _manifest(
    name: str,
    dependencies: str = "",
    *,
    quivers: str = "",
    language: str = "",
    version: str = "1.0.0",
) -> str:
    text = package_manifest(name, version, dependencies, language=language)
    if quivers:
        text = text.replace("modules =", f'quivers = "{quivers}"\nmodules =', 1)
    return text


def _repository(tmp_path: Path, name: str, manifest: str, source: str) -> str:
    working = tmp_path / f"{name}-src"
    write_package(working, manifest, {f"{name}.lib": source})
    commit_all(working, name, tag="v1.0.0")
    return bare_clone(working, tmp_path / f"{name}.git")


def _app(tmp_path: Path, dependencies: str, source: str = RUN) -> Workspace:
    root = write_package(
        tmp_path / "app",
        package_manifest("app", "0.1.0", dependencies, modules=("app.run",)),
        {"app.run": source},
    )
    return Workspace(root, cache=cache_at(tmp_path))


def _git_app(tmp_path: Path, manifest: str, source: str = PAIRS) -> Workspace:
    url = _repository(tmp_path, "pairs", manifest, source)
    return _app(tmp_path, f'pairs = {{ git = "{url}", rev = "v1.0.0" }}\n')


def _pinned(workspace: Workspace, name: str) -> LockedPackage:
    locked = read_lockfile(workspace.root)
    assert locked is not None
    return next(package for package in locked.packages if package.name == name)


def _write_lock(root: Path, locked: Lockfile) -> None:
    (root / LOCKFILE_NAME).write_text(render_lockfile(locked), encoding="utf-8")


def _with_package(locked: Lockfile, package: LockedPackage) -> Lockfile:
    return locked.with_(
        packages=tuple(
            package if pinned.name == package.name else pinned
            for pinned in locked.packages
        )
    )


def _copies(tmp_path: Path) -> list[Path]:
    store = tmp_path / "user-cache" / "quivers" / "surfaces"
    return sorted(path for path in store.glob("*") if path.is_dir())


def test_a_git_dependency_is_read_at_its_constraints_earliest_surface(
    tmp_path: Path,
) -> None:
    """Mutations caught: writing the migrated text over the fetched files, and
    pinning a surface the modules were not read at."""
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    workspace.lock()
    pinned = _pinned(workspace, "pairs")
    assert (pinned.language, pinned.surface) == (RELEASE, running_surface())

    package = workspace.resolve().package("pairs")
    assert package is not None
    fetched = Path(package.directory) / "pairs" / "lib.qvr"
    assert fetched.read_text(encoding="utf-8") == PAIRS
    read = workspace.read_package(package, workspace.resolve())
    copy = Path(read.directory) / "pairs" / "lib.qvr"
    assert copy.read_text(encoding="utf-8") == PAIRS_NOW

    current = tmp_path / "current"
    current.mkdir()
    same = _git_app(current, _manifest("pairs", language=running_surface()), PAIRS_NOW)
    same.lock()
    rewritten = _pinned(same, "pairs")
    assert rewritten.surface == ""
    assert rewritten.modules == pinned.modules


def test_a_build_and_a_run_use_the_migrated_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    workspace.lock()
    monkeypatch.chdir(workspace.root)
    assert main(["build"]) == 0
    assert main(["run", "app/run.qvr", "main"]) == 0
    assert "3.0" in capsys.readouterr().out


def test_migrating_a_dependent_leaves_its_fetched_dependency_migrated_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Mutation caught: taking the copy a build reads at the running surface for
    a dependency the run must migrate."""
    theory = (
        "export theory Pointed\n    sorts W\n    operations\n        origin : -> W\n"
    )
    url = _repository(
        tmp_path, "pairs", _manifest("pairs", quivers=">=0.97"), PAIRS + "\n" + theory
    )
    used = RUN + "\nfamily Own : Type\n    constructor Two : Real * Real -> Own\n"
    workspace = _app(tmp_path, f'pairs = {{ git = "{url}", rev = "v1.0.0" }}\n', used)
    monkeypatch.chdir(workspace.root)
    assert main(["migrate", "--from", RELEASE, "app"]) == 0, capsys.readouterr().err
    migrated = (workspace.root / "app" / "run.qvr").read_text(encoding="utf-8")
    assert "constructor Two : Real, Real -> Own" in migrated
    (copy,) = _copies(tmp_path)
    (read,) = copy.glob("tree/pairs/lib.qvr")
    assert "origin : W" in read.read_text(encoding="utf-8")
    reader = migrate_cli._RunItem(files=(workspace.root / "app" / "run.qvr",))
    span = migrate_cli._Span(source=RELEASE, target="HEAD")
    assert migrate_cli._dependency_item(read, reader, span) is None


def test_a_reader_reads_the_copy_and_never_the_fetched_files(tmp_path: Path) -> None:
    """Mutation caught: making the copy among the reader's own source reads, so
    that a migration run takes the fetched files for its inputs."""
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    with recorded_source_reads() as reads:
        workspace.lock()
    named = {path for path in reads if path.name == "lib.qvr"}
    (copy,) = _copies(tmp_path)
    assert named == {(copy / "tree" / "pairs" / "lib.qvr").resolve()}


def test_a_copy_is_migrated_once_for_every_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation caught: a key that depends on the reading project."""
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    workspace.lock()
    (copy,) = _copies(tmp_path)
    surface._reads.clear()

    def unexpected(*_arguments: Path) -> None:
        raise AssertionError("the package was migrated a second time")

    monkeypatch.setattr(surface, "_migrate_copy", unexpected)
    url = (tmp_path / "pairs.git").as_uri()
    root = write_package(
        tmp_path / "other",
        package_manifest(
            "other",
            "0.1.0",
            f'pairs = {{ git = "{url}", rev = "v1.0.0" }}\n',
            modules=("other.run",),
        ),
        {"other.run": RUN},
    )
    Workspace(root, cache=cache_at(tmp_path, "other-cache")).lock()
    assert _copies(tmp_path) == [copy]


def test_a_stale_process_shares_no_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process whose code may differ from the engine in the key makes a copy
    under a name of its own, whether or not the shared copy exists."""
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    with monkeypatch.context() as patch:
        patch.setattr(surface, "store_usable", lambda access: False)
        workspace.lock()
    (own,) = _copies(tmp_path)
    assert own.name.endswith(surface._OWN)
    surface._reads.clear()
    workspace.lock()
    (shared,) = set(_copies(tmp_path)) - {own}
    assert own.name == f"{shared.name}-{surface._OWN}"

    shutil.rmtree(own)
    surface._reads.clear()
    monkeypatch.setattr(surface, "store_usable", lambda access: False)
    workspace.lock()
    assert _copies(tmp_path) == [shared, own]


def test_a_copy_is_keyed_by_what_it_is_made_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutations caught: dropping the content, the surface read at, or the
    dependencies from the key."""
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    package = workspace.resolve().package("pairs")
    assert package is not None
    key = surface._copy_key(package, RELEASE, ())
    assert surface._copy_key(package, RELEASE, ()) == key

    moved = tmp_path / "moved"
    shutil.copytree(package.directory, moved)
    (moved / "pairs" / "lib.qvr").write_text(PAIRS + "\n", encoding="utf-8")
    assert surface._copy_key(package.with_(directory=str(moved)), RELEASE, ()) != key
    assert surface._copy_key(package, "v0.96.0", ()) != key
    assert surface._copy_key(package, RELEASE, (package,)) != key
    monkeypatch.setattr(surface, "running_surface", lambda: "v9.0.0")
    assert surface._copy_key(package, RELEASE, ()) != key


@pytest.mark.usefixtures("_own_identities")
def test_environments_that_differ_in_an_extras_package_share_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation caught: a key that covers every installed distribution."""
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    workspace.lock()
    (copy,) = _copies(tmp_path)
    whole = engine.engine_identity()
    present = engine.required_distributions
    base = set(present(optional=False))

    def another(*, optional: bool = True) -> dict[str, metadata.Distribution | None]:
        found = present(optional=optional)
        return {name: found[name] if name in base else None for name in found}

    monkeypatch.setattr(engine, "required_distributions", another)
    engine.dependency_identities.cache_clear()
    surface._reads.clear()
    assert engine.engine_identity() != whole
    workspace.lock()
    assert _copies(tmp_path) == [copy]

    def without_a_required_one(
        *, optional: bool = True
    ) -> dict[str, metadata.Distribution | None]:
        return {**present(optional=optional), "panproto": None}

    monkeypatch.setattr(engine, "required_distributions", without_a_required_one)
    engine.dependency_identities.cache_clear()
    surface._reads.clear()
    workspace.lock()
    assert len(_copies(tmp_path)) == 2


def test_a_migration_that_asks_for_arcweight_makes_no_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key says nothing of ArcWeight, so no copy may depend on it."""
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    migrate = migrate_cli.migrate_package

    def asking(
        sources: dict[Path, bytes], build: Resolution, written: str
    ) -> dict[Path, bytes]:
        arcweight_module()
        return migrate(sources, build, written)

    monkeypatch.setattr(migrate_cli, "migrate_package", asking)
    with pytest.raises(RuntimeError, match="asked whether arcweight is installed"):
        workspace.lock()
    assert not _copies(tmp_path)
    arcweight_module()


_BARE = """
import sys

absent = set(sys.argv[3].split())


class Absent:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in absent:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


assert not absent & {name.partition(".")[0] for name in sys.modules}
sys.meta_path.insert(0, Absent())

from pathlib import Path
from quivers.packages import GitCache, Workspace

Workspace(Path(sys.argv[1]), cache=GitCache(Path(sys.argv[2]))).lock()
"""
"""Locks a project where the named modules are not installed."""


def _contents(copy: Path) -> dict[str, bytes]:
    return {
        file.relative_to(copy).as_posix(): file.read_bytes()
        for file in copy.rglob("*")
        if file.is_file()
    }


def test_an_installation_without_extras_makes_the_same_copy(tmp_path: Path) -> None:
    """What the key leaves out changes neither a copy's name nor its bytes."""
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    workspace.lock()
    (copy,) = _copies(tmp_path)
    contents = _contents(copy)
    shutil.rmtree(copy)

    optional = set(engine.required_distributions())
    optional -= set(engine.required_distributions(optional=False))
    absent = {
        module
        for module, owners in metadata.packages_distributions().items()
        if {str(canonicalize_name(owner)) for owner in owners} <= optional
    }
    assert "lairs" in absent
    subprocess.run(
        [
            sys.executable,
            "-c",
            _BARE,
            str(workspace.root),
            str(tmp_path / "own-cache"),
            " ".join(absent),
        ],
        check=True,
    )
    assert _copies(tmp_path) == [copy]
    assert _contents(copy) == contents


def test_dependencies_are_migrated_before_their_dependents(tmp_path: Path) -> None:
    """Mutation caught: migrating a package over a dependency read as written."""
    pairs = _repository(tmp_path, "pairs", _manifest("pairs", quivers=">=0.97"), PAIRS)
    wrap = _repository(
        tmp_path,
        "wrap",
        _manifest(
            "wrap",
            f'pairs = {{ git = "{pairs}", rev = "v1.0.0" }}\n',
            quivers=">=0.97",
        ),
        WRAP,
    )
    workspace = _app(
        tmp_path,
        f'pairs = {{ git = "{pairs}", rev = "v1.0.0" }}\n'
        f'wrap = {{ git = "{wrap}", rev = "v1.0.0" }}\n',
        "import pairs.lib as P\nimport wrap.lib as W\n\n"
        "define main() : Real !{} =\n"
        "    let t <- W.unwrap(W.Wrap(P.Both(1.0, 2.0), 4.0))\n"
        "    return t\n",
    )
    workspace.lock()
    build = workspace.resolve()
    package = build.package("wrap")
    assert package is not None
    copy = Path(workspace.read_package(package, build).directory) / "wrap" / "lib.qvr"
    assert "Wrap : P.Pair, Real -> Wrapped" in copy.read_text(encoding="utf-8")


def test_a_module_that_does_not_parse_at_the_stated_surface_is_refused(
    tmp_path: Path,
) -> None:
    """Mutation caught: trying another surface when the stated one fails."""
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"), PAIRS_NOW)
    with pytest.raises(SurfaceError) as refused:
        workspace.lock()
    message = str(refused.value)
    assert "pairs/lib.qvr: " in message
    assert "'>=0.97'" in message
    assert f"does not parse under {RELEASE}" in message
    assert _copies(tmp_path) == []


def test_a_copy_holds_what_a_dependent_can_read(tmp_path: Path) -> None:
    """The exposed modules and what they import are migrated; an example that no
    release parses is no concern of a dependent. Mutations caught: migrating
    every file, and following no import."""
    working = tmp_path / "pairs-src"
    write_package(
        working,
        _manifest("pairs", quivers=">=0.97"),
        {
            "pairs.lib": "export import pairs.base (Pair, total)\n",
            "pairs.base": PAIRS,
            "pairs.examples.broken": "program (\n",
        },
    )
    commit_all(working, "pairs", tag="v1.0.0")
    url = bare_clone(working, tmp_path / "pairs.git")
    workspace = _app(
        tmp_path,
        f'pairs = {{ git = "{url}", rev = "v1.0.0" }}\n',
        "import pairs.lib as P\n\ndefine main(p : P.Pair) : Real !{} =\n"
        "    let t <- P.total(p)\n    return t\n",
    )
    workspace.lock()
    (copy,) = _copies(tmp_path)
    held = sorted(
        path.relative_to(copy / "tree").as_posix() for path in copy.rglob("*.qvr")
    )
    assert held == ["pairs/base.qvr", "pairs/lib.qvr"]
    assert "Real, Real" in (copy / "tree/pairs/base.qvr").read_text(encoding="utf-8")


def test_a_module_the_hop_refuses_names_its_package_and_file(tmp_path: Path) -> None:
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"), LED)
    with pytest.raises(SurfaceError) as refused:
        workspace.lock()
    message = str(refused.value)
    assert "pairs/lib.qvr: " in message
    assert f"is written at the QVR surface {RELEASE} and does not migrate" in message
    assert "this tabulation laid its value out" in message


def test_a_module_that_does_not_check_once_migrated_is_refused(tmp_path: Path) -> None:
    """Mutation caught: storing a copy that no build could read."""
    broken = PAIRS.replace("p : Pair", "p : Missing")
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"), broken)
    with pytest.raises(SurfaceError) as refused:
        workspace.lock()
    message = str(refused.value)
    assert "its modules do not check once migrated" in message
    assert "pairs/lib.qvr:4:24: " in message
    assert str(tmp_path / "user-cache") not in message
    assert _copies(tmp_path) == []


@pytest.mark.parametrize(
    ("quivers", "stated"),
    [("", "neither `language` nor a `quivers`"), ("<2", "has no lower bound")],
)
def test_a_dependency_that_names_no_surface_is_refused(
    tmp_path: Path, quivers: str, stated: str
) -> None:
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=quivers))
    with pytest.raises(
        ResolutionError, match="does not say which QVR surface"
    ) as error:
        workspace.lock()
    assert stated in str(error.value)


def test_a_surface_later_than_the_compilers_is_refused(tmp_path: Path) -> None:
    workspace = _git_app(tmp_path, _manifest("pairs", language="v99.0.0"))
    with pytest.raises(SurfaceError, match="v99.0.0, which this Quivers does not have"):
        workspace.lock()


@pytest.mark.parametrize(
    ("quivers", "expected"),
    [
        (">=0.87", "v0.87.0"),
        (">=0.87,<2", "v0.87.0"),
        (">=0.87.3", "v0.87.0"),
        ("~=0.96", "v0.96.0"),
        (f"=={_RUNTIME_LINE}.*", f"v{_RUNTIME_LINE}.0"),
        (">=0.87,>=0.97", "v0.97.0"),
    ],
)
def test_the_surface_is_the_constraints_lower_bound(
    tmp_path: Path, quivers: str, expected: str
) -> None:
    """Mutations caught: taking the latest admitted release, or the least of
    several lower bounds."""
    package = _git_app(tmp_path, _manifest("pairs", quivers=quivers)).resolve()
    found = package.package("pairs")
    assert found is not None
    assert written_surface(found) == expected


def test_a_stated_language_overrides_the_constraint(tmp_path: Path) -> None:
    workspace = _git_app(
        tmp_path, _manifest("pairs", quivers=">=0.87", language=RELEASE)
    )
    found = workspace.resolve().package("pairs")
    assert found is not None
    assert written_surface(found) == RELEASE


def test_a_path_dependency_is_read_as_written(tmp_path: Path) -> None:
    write_package(
        tmp_path / "pairs",
        _manifest("pairs", quivers=">=0.97"),
        {"pairs.lib": PAIRS_NOW},
    )
    workspace = _app(tmp_path, 'pairs = { path = "../pairs" }\n')
    workspace.lock()
    assert _pinned(workspace, "pairs").surface == ""
    assert _copies(tmp_path) == []


def test_a_lock_made_at_another_surface_is_stale(tmp_path: Path) -> None:
    """Mutation caught: checking only the commit of a migrated package."""
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    workspace.lock()
    locked = read_lockfile(workspace.root)
    assert locked is not None
    pinned = _pinned(workspace, "pairs")
    older = pinned.with_(surface="unreleased:0000000000000000")
    _write_lock(workspace.root, _with_package(locked, older))
    with pytest.raises(PackageError) as stale:
        workspace.build()
    message = str(stale.value)
    assert "the modules of pairs are pinned as read at the QVR surface" in message
    assert running_surface() in message
    assert "run `qvr lock`" in message
    workspace.lock()
    again = _pinned(workspace, "pairs")
    assert again == pinned


def test_a_changed_pin_of_a_migrated_module_is_refused(tmp_path: Path) -> None:
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    workspace.lock()
    locked = read_lockfile(workspace.root)
    assert locked is not None
    pinned = _pinned(workspace, "pairs")
    module = pinned.modules[0]
    forged = pinned.with_(modules=(module.with_(core="0" * len(module.core)),))
    _write_lock(workspace.root, _with_package(locked, forged))
    with pytest.raises(PackageError, match="pairs"):
        workspace.build()


def test_a_published_record_keeps_its_identity_when_its_modules_are_migrated(
    network: FakeNetwork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record names what was published; the lock's module hashes name what
    is read. Mutation caught: comparing a migrated module with the hashes its
    record publishes, or recording a changed commit."""
    url = _repository(
        tmp_path, "pairs", _manifest("pairs", quivers=">=0.97"), PAIRS_NOW
    )
    with monkeypatch.context() as at_release:
        at_release.setattr("quivers.packages.release.running_surface", lambda: "")
        at_release.setattr(surface, "read_copy", lambda *_arguments: None)
        entry, _uri = publish_record(
            f"at://{ALICE}",
            url,
            "v1.0.0",
            cache_at(tmp_path, "publisher"),
            repository=network.repository(ALICE),
        )
    assert entry.language == ""
    working = tmp_path / "pairs-src"
    (working / "pairs" / "lib.qvr").write_text(PAIRS, encoding="utf-8")
    commit = commit_all(working, "as written")
    shutil.rmtree(tmp_path / "pairs.git")
    bare_clone(working, tmp_path / "pairs.git")
    record = network.value(ALICE, COLLECTION, "pairs:1.0.0")
    network.put(ALICE, COLLECTION, "pairs:1.0.0", {**record, "commit": commit})
    workspace = _app(
        tmp_path, 'pairs = { version = "1.0.0", package = "@alice.test/pairs" }\n'
    )
    package = workspace.resolve().package("pairs")
    assert package is not None
    workspace.lock()
    pinned = _pinned(workspace, "pairs")
    assert (pinned.commit, pinned.record) == (commit, package.record)
    assert pinned.record
    assert (pinned.language, pinned.surface) == (RELEASE, running_surface())
    workspace.build()


def test_a_new_record_states_its_surface(network: FakeNetwork, tmp_path: Path) -> None:
    url = _repository(
        tmp_path, "pairs", _manifest("pairs", quivers=">=0.97"), PAIRS_NOW
    )
    entry, _uri = publish_record(
        f"at://{ALICE}",
        url,
        "v1.0.0",
        cache_at(tmp_path, "publisher"),
        repository=network.repository(ALICE),
    )
    assert entry.language == running_surface()
    record = network.value(ALICE, COLLECTION, "pairs:1.0.0")
    assert record["language"] == running_surface()
    assert parse_entry(render_entry(entry), where="pairs/1.0.0.toml") == entry
    workspace = _app(
        tmp_path, 'pairs = { version = "1.0.0", package = "@alice.test/pairs" }\n'
    )
    workspace.lock()
    pinned = _pinned(workspace, "pairs")
    assert (pinned.language, pinned.surface) == (running_surface(), "")
    assert _copies(tmp_path) == []


def test_publishing_refuses_a_manifest_that_names_another_surface(
    network: FakeNetwork, tmp_path: Path
) -> None:
    url = _repository(
        tmp_path, "pairs", _manifest("pairs", language=RELEASE), PAIRS_NOW
    )
    with pytest.raises(ReleaseError, match="migrate them with `qvr migrate`"):
        publish_record(
            f"at://{ALICE}",
            url,
            "v1.0.0",
            cache_at(tmp_path, "publisher"),
            repository=network.repository(ALICE),
        )


def test_only_a_released_surface_is_published(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        surface, "running_surface", lambda: "unreleased:0123456789abcdef"
    )
    with pytest.raises(SurfaceError, match="publish with a released Quivers"):
        require_released_surface()
    monkeypatch.setattr(surface, "running_surface", lambda: CHAIN[-2])
    require_released_surface()


def test_the_lock_records_both_surfaces(tmp_path: Path) -> None:
    workspace = _git_app(tmp_path, _manifest("pairs", quivers=">=0.97"))
    workspace.lock()
    locked = read_lockfile(workspace.root)
    assert locked is not None
    text = render_lockfile(locked)
    assert f'language = "{RELEASE}"' in text
    assert f'surface = "{running_surface()}"' in text
    assert parse_lockfile(text) == locked


def test_bump_reads_the_earlier_release_at_the_running_surface(tmp_path: Path) -> None:
    """Mutation caught: comparing with the earlier release's files as written,
    which no longer parse."""
    working = tmp_path / "pairs-src"
    _repository(tmp_path, "pairs", _manifest("pairs", quivers=">=0.97"), PAIRS)
    write_package(
        working,
        _manifest("pairs", language=running_surface(), version="1.0.1"),
        {"pairs.lib": PAIRS_NOW},
    )
    cache = cache_at(tmp_path)
    earlier = previous_version(working, "v1.0.0", cache)
    assert bump(working, earlier, cache).level == "none"
