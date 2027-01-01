"""``qvr migrate --manifests``: naming packages with their workspaces."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import quivers
from quivers.cli import main
from quivers.packages.atnames import (
    PACKAGE_COLLECTION,
    WORKSPACE_ENTRY_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
)
from quivers.packages.atrepo import JsonObject
from quivers.packages.lockfile import LOCK_FORMAT, read_lockfile
from quivers.packages.manifest import (
    DEFAULT_INDEX_URL,
    IndexSource,
    PackageSource,
    read_manifest,
    read_workspace_manifest,
)
from quivers.packages.manifest_migration import (
    ManifestMigrationError,
    SourceMigration,
    plan_source_migration,
)
from tests.packages._network import ALICE, BOB, FakeNetwork, fake_network
from tests.packages._support import write_package

LIB = "export define one() : Real !{} =\n    return 1.0\n"
INDEX_ACCOUNT = DEFAULT_INDEX_URL.removeprefix("at://")


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


def _package(directory: Path, name: str, dependencies: str = "") -> Path:
    """Write a package of one module."""
    table = f"\n[dependencies]\n{dependencies}" if dependencies else ""
    return write_package(
        directory,
        f'[package]\nname = "{name}"\nversion = "0.1.0"\nquivers = ">=0.90,<2"\n'
        f'modules = ["{name}"]\nsource = "src"\n{table}',
        {name: LIB},
    )


def _workspace(
    root: Path, name: str, *members: str, publisher: str = ALICE, handle: str = ""
) -> Path:
    """Write a workspace's own files around members of the given names."""
    listed = "".join(f'    "packages/{member}",\n' for member in members)
    root.mkdir(parents=True, exist_ok=True)
    (root / "qvr-workspace.toml").write_text(f"[workspace]\nmembers = [\n{listed}]\n")
    (root / ".github").mkdir()
    (root / ".github" / "qvr-ci.toml").write_text(
        f'[release]\npublisher = "{publisher}"  # the account\n'
        + (f'handle = "{handle}"\n' if handle else "")
        + f'index = "{INDEX_ACCOUNT}"\nworkspace = "{name}"\nexact_members = false\n'
    )
    for member in members:
        if not (root / "packages" / member).is_dir():
            _package(root / "packages" / member, member)
    return root


README = """# frames

Depends on `@did:plc:alice/worlds`, and the workspace is @alice.test/logics@0.1.0.
The record is at://did:plc:alice/dev.quivers.package.version/worlds:0.1.0.
`qvr add worlds` adds it; to qvr add worlds by hand, see below.

```sh
qvr add worlds@0.1.0
qvr add worlds --path ../worlds
qvr add --workspace @alice.test/logics
```

```toml
[dependencies]
worlds = "0.1.0"  # the model
local = { path = "../local" }
```

```qvr
# @alice.test/worlds
```
"""
REWRITTEN = """# frames

Depends on `@did:plc:alice/logics/worlds`, and the workspace is @alice.test/logics@0.1.0.
The record is at://did:plc:alice/dev.quivers.package.version/logics.worlds:0.1.0.
`qvr add logics/worlds` adds it; to qvr add worlds by hand, see below.

```sh
qvr add logics/worlds@0.1.0
qvr add worlds --path ../worlds
qvr add --workspace @alice.test/logics
```

```toml
[dependencies]
worlds = { version = "0.1.0", package = "logics/worlds" }  # the model
local = { path = "../local" }
```

```qvr
# @alice.test/worlds
```
"""
CLAIM = """{
  "kind": "package",
  "sources": ["@did:plc:alice/worlds@0.1.0"],
  "targets": [
    "frames@0.1.0"
  ],
  "witnesses": ["frames@0.1.0"]
}
"""


def _logics(root: Path) -> Path:
    """A workspace that names its packages in every place a source can."""
    _package(
        root / "packages" / "frames",
        "frames",
        f'worlds = {{ version = "0.1.0", package = "@{ALICE}/worlds" }}  # sibling\n',
    )
    _workspace(root, "logics", "worlds", "frames")
    (root / "packages" / "frames" / "README.md").write_text(README)
    (root / ".github" / "provenance").mkdir()
    (root / ".github" / "provenance" / "split.json").write_text(CLAIM)
    (root / ".github" / "other.json").write_text('{"kind": "package"}\n')
    return root


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and ".qvr" not in path.parts
    }


def _run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["qvr", "migrate", "--manifests", *arguments])
    return main()


def _after(plan: SourceMigration, name: str) -> str:
    (change,) = [item for item in plan.changes if item.path.endswith(name)]
    return change.after


def test_a_workspace_is_rewritten_once_wherever_it_names_a_package(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _logics(tmp_path / "logics")
    before = _snapshot(root)
    assert _run(monkeypatch, "--dry-run", str(root)) == 0
    planned = capsys.readouterr().out
    assert planned.count("would rewrite") == 5 and _snapshot(root) == before

    assert _run(monkeypatch, str(root)) == 0
    assert capsys.readouterr().out == planned.replace("would rewrite", "rewrote")
    workspace = (root / "qvr-workspace.toml").read_text()
    assert workspace.startswith('[workspace]\nname = "logics"\nmembers = [\n')
    assert read_workspace_manifest(root).name == "logics"
    release = (root / ".github" / "qvr-ci.toml").read_text()
    assert "workspace" not in release and f'"{ALICE}"  # the account' in release
    frames = (root / "packages" / "frames" / "qvr.toml").read_text()
    assert 'quivers = ">=0.100,<2"' in frames
    assert (
        f'worlds = {{ version = "0.1.0", package = "@{ALICE}/logics/worlds" }}'
        "  # sibling\n" in frames
    )
    assert (root / "packages" / "frames" / "README.md").read_text() == REWRITTEN
    assert (root / ".github" / "provenance" / "split.json").read_text() == (
        CLAIM.replace("alice/worlds", "alice/logics/worlds").replace(
            '[\n    "frames', '[\n    "logics/frames'
        )
    )
    unchanged = {"packages/worlds/qvr.toml", ".github/other.json"}
    after = _snapshot(root)
    assert all(after[name] == before[name] for name in unchanged)

    assert _run(monkeypatch, str(root)) == 0
    assert "nothing to rewrite" in capsys.readouterr().out
    assert _snapshot(root) == after


def test_an_indexed_dependency_keeps_its_index_and_takes_a_package(
    network: FakeNetwork, tmp_path: Path
) -> None:
    logics = _workspace(tmp_path / "logics", "logics", "worlds")
    app = _package(
        tmp_path / "app",
        "app",
        'worlds = { version = "0.1.0", index = "main" }\n\n'
        f'[indexes]\nmain = "{DEFAULT_INDEX_URL}"\n',
    )
    plan = plan_source_migration(app, from_workspaces=[logics])
    (app / "qvr.toml").write_text(_after(plan, "qvr.toml"))
    worlds = read_manifest(app).dependency("worlds")
    assert worlds is not None and isinstance(worlds.source, IndexSource)
    assert (worlds.source.index, worlds.source.workspace) == ("main", "logics")


def test_a_handle_and_a_did_name_one_publisher(
    network: FakeNetwork, tmp_path: Path
) -> None:
    logics = _workspace(tmp_path / "logics", "logics", "worlds")
    dependency = 'worlds = { version = "0.1.0", package = "@alice.test/worlds" }\n'
    app = _package(tmp_path / "app", "app", dependency)
    plan = plan_source_migration(app, from_workspaces=[logics])
    assert '"@alice.test/logics/worlds"' in _after(plan, "qvr.toml")

    other = _package(
        tmp_path / "other", "other", dependency.replace("alice.test", "bob.test")
    )
    with pytest.raises(ManifestMigrationError, match="no workspace lists @bob.test"):
        plan_source_migration(other, from_workspaces=[logics])


def _release(network: FakeNetwork, did: str, workspace: str, *keys: str) -> None:
    """Record a workspace release whose members' version records have the keys."""
    members: list[JsonObject] = [
        {"release": {"uri": f"at://{did}/dev.quivers.package.version/{key}:0.1.0"}}
        for key in keys
    ]
    network.put(
        did, WORKSPACE_RELEASE_COLLECTION, f"{workspace}:0.1.0", {"members": [*members]}
    )


@pytest.mark.parametrize("key", ["worlds", "logics.worlds"])
def test_published_releases_supply_the_workspace(
    network: FakeNetwork, tmp_path: Path, key: str
) -> None:
    network.handles["default.test"] = INDEX_ACCOUNT
    _release(network, ALICE, "logics", key)
    app = _package(
        tmp_path / "app",
        "app",
        f'worlds = {{ version = "0.1.0", package = "@{ALICE}/worlds" }}\n',
    )
    plan = plan_source_migration(app)
    assert f'"@{ALICE}/logics/worlds"' in _after(plan, "qvr.toml")


def test_a_package_two_workspaces_list_is_refused_with_nothing_written(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _release(network, ALICE, "logics", "worlds")
    _release(network, ALICE, "models", "worlds")
    app = _package(
        tmp_path / "app",
        "app",
        f'worlds = {{ version = "0.1.0", package = "@{ALICE}/worlds" }}\n'
        f'absent = {{ version = "0.1.0", package = "@{BOB}/absent" }}\n',
    )
    fine = _logics(tmp_path / "logics")
    before = _snapshot(tmp_path)
    assert _run(monkeypatch, str(fine), str(app)) == 2
    refused = capsys.readouterr().err
    assert "logics/worlds, models/worlds" in refused
    assert f"no workspace lists @{BOB}/absent" in refused
    assert _snapshot(tmp_path) == before


def test_a_published_package_of_no_workspace_keeps_its_name(
    network: FakeNetwork, tmp_path: Path
) -> None:
    network.put(ALICE, PACKAGE_COLLECTION, "counts", {"name": "counts"})
    app = _package(
        tmp_path / "app",
        "app",
        f'counts = {{ version = "0.1.0", package = "@{ALICE}/counts" }}\n',
    )
    plan = plan_source_migration(app)
    assert plan.changes == ()
    (note,) = plan.notes
    assert "belongs to no workspace and keeps its name" in note


@pytest.mark.parametrize(
    ("name", "stated", "refusal"),
    [
        ("", "", "names no workspace: give its name with --name"),
        ("models", "logics", "more than one name"),
        ("Bad-Name", "", "is not a workspace's name"),
    ],
)
def test_a_workspaces_name_is_known_and_one(
    tmp_path: Path, name: str, stated: str, refusal: str
) -> None:
    root = _workspace(tmp_path / "logics", stated, "worlds")
    with pytest.raises(ManifestMigrationError, match=refusal):
        plan_source_migration(root, name=name)
    if not stated:
        plan = plan_source_migration(root, name="logics")
        assert 'name = "logics"' in _after(plan, "qvr-workspace.toml")


def test_what_is_no_package_source_is_refused(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(ManifestMigrationError, match="has no qvr.toml below it"):
        plan_source_migration(tmp_path / "empty")
    with pytest.raises(ManifestMigrationError, match="is not a directory"):
        plan_source_migration(tmp_path / "absent")
    app = _package(tmp_path / "app", "app")
    with pytest.raises(ManifestMigrationError, match="is in none"):
        plan_source_migration(app, name="logics")
    with pytest.raises(ManifestMigrationError, match="has no qvr-workspace.toml"):
        plan_source_migration(app, from_workspaces=[app])


def test_a_claim_of_another_packages_target_is_refused(tmp_path: Path) -> None:
    root = _logics(tmp_path / "logics")
    claim = root / ".github" / "provenance" / "split.json"
    claim.write_text(CLAIM.replace("frames@0.1.0", "other@0.1.0"))
    with pytest.raises(ManifestMigrationError, match="other is no member"):
        plan_source_migration(root)


def test_a_workspace_claims_sources_are_workspaces(tmp_path: Path) -> None:
    root = _logics(tmp_path / "logics")
    claim = root / ".github" / "provenance" / "split.json"
    value = {
        "kind": "factored",
        "sources": [f"@{ALICE}/worlds@0.1.0"],
        "new": ["frames@0.1.0"],
    }
    claim.write_text(json.dumps(value))
    migrated = json.loads(_after(plan_source_migration(root), "split.json"))
    assert migrated == {**value, "new": ["logics/frames@0.1.0"]}


@pytest.mark.parametrize(
    "arguments",
    [
        ("--name", "logics", "a", "b"),
        (),
        ("--from", "v0.98.0", "a"),
        ("--dependency", "worlds@0.1.0..0.2.0", "a"),
    ],
)
def test_malformed_commands_are_refused(
    monkeypatch: pytest.MonkeyPatch, arguments: tuple[str, ...]
) -> None:
    assert _run(monkeypatch, *arguments) == 2


def test_the_options_of_manifests_need_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["qvr", "migrate", "--name", "logics", "a"])
    assert main() == 2


OLD_LOCK = """lock-version = {layout}
root = "app"
dependencies = ["lib", "std"]

[[package]]
name = "lib"
version = "0.1.0"
source = "path"
location = "../lib"
dependencies = ["std"]
"""


def test_an_old_lockfile_is_written_again_in_the_layout_that_is_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _package(tmp_path / "lib", "lib")
    app = _package(tmp_path / "app", "app", 'lib = { path = "../lib" }\n')
    (app / "qvr.lock").write_text(OLD_LOCK.format(layout=2))
    assert _run(monkeypatch, "--dry-run", str(app)) == 0
    assert "would lock" in capsys.readouterr().out
    assert (app / "qvr.lock").read_text() == OLD_LOCK.format(layout=2)
    assert _run(monkeypatch, str(app)) == 0
    text = (app / "qvr.lock").read_text()
    assert f"lock-version = {LOCK_FORMAT}" in text
    locked = read_lockfile(app)
    assert locked is not None and locked.package("lib") is not None
    assert _run(monkeypatch, str(app)) == 0
    assert (app / "qvr.lock").read_text() == text


def test_a_lockfile_that_cannot_be_written_again_restores_every_file(
    network: FakeNetwork, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(quivers, "__version__", "0.100.0")
    root = _logics(tmp_path / "logics")
    frames = root / "packages" / "frames"
    (frames / "qvr.lock").write_text(OLD_LOCK.format(layout=5))
    before = _snapshot(root)
    assert _run(monkeypatch, str(root)) == 2
    assert _snapshot(root) == before


def test_a_lockfile_of_an_unknown_layout_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _package(tmp_path / "app", "app")
    (app / "qvr.lock").write_text(OLD_LOCK.format(layout=LOCK_FORMAT + 1))
    assert _run(monkeypatch, str(app)) == 2


def test_a_migrated_reference_reads_as_a_publishers_member(
    network: FakeNetwork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _logics(tmp_path / "logics")
    assert _run(monkeypatch, str(root)) == 0
    worlds = read_manifest(root / "packages" / "frames").dependency("worlds")
    assert worlds is not None and isinstance(worlds.source, PackageSource)
    assert (worlds.source.publisher, worlds.source.workspace) == (ALICE, "logics")


def test_an_index_grant_of_a_workspace_names_its_members(
    network: FakeNetwork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = "did:plc:index"
    _release(network, ALICE, "logics", "worlds")
    network.put(
        index,
        WORKSPACE_ENTRY_COLLECTION,
        "logics",
        {"workspace": f"at://{ALICE}/dev.quivers.workspace.workspace/logics"},
    )
    app = _package(
        tmp_path / "app",
        "app",
        f'worlds = "0.1.0"\n\n[indexes]\ndefault = "at://{index}"\n',
    )
    assert 'package = "logics/worlds"' in _after(plan_source_migration(app), "qvr.toml")
