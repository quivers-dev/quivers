"""Depending on a published workspace, and workspace release versions.

A manifest's ``[workspaces]`` table depends on every member of a published
workspace release: resolution selects one release by minimal version
selection and expands it into one requirement per member, the pinned
version being the member's minimum. Each test names the mutation it must
reject.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.cli import main  # noqa: E402
from quivers.dsl.modules.errors import ModuleError  # noqa: E402
from quivers.packages._workspace_release import publish_workspace  # noqa: E402
from quivers.packages.atnames import COLLECTION, WORKSPACE_COLLECTION  # noqa: E402
from quivers.packages.atrepo import JsonObject, JsonValue  # noqa: E402
from quivers.packages.atworkspace import workspace_uri  # noqa: E402
from quivers.packages.bump import BumpError  # noqa: E402
from quivers.packages.index import PackageIndexError  # noqa: E402
from quivers.packages.lockfile import (  # noqa: E402
    LockedWorkspace,
    Lockfile,
    LockfileError,
    parse_lockfile,
    read_lockfile,
    render_lockfile,
)
from quivers.packages.manifest import (  # noqa: E402
    ManifestError,
    parse_manifest,
    parse_workspace_manifest,
    read_member_manifest,
)
from quivers.packages.release import ReleaseError, _publishable_entry, publish_record  # noqa: E402
from quivers.packages.resolve import ResolutionError  # noqa: E402
from quivers.packages.versions import Version  # noqa: E402
from quivers.packages.workspace import PackageError, Workspace  # noqa: E402
from quivers.packages.workspace_versions import diff_workspace_members  # noqa: E402

from tests.packages._network import (  # noqa: E402
    ALICE,
    BOB,
    FakeNetwork,
    fake_network,
)
from tests.packages._support import (  # noqa: E402
    bare_clone,
    cache_at,
    commit_all,
    isolate_git,
    package_manifest,
    push,
    write_package,
)

KIT_URI = workspace_uri(ALICE, "kit")
RELEASE_COLLECTION = "dev.quivers.workspace.release"

ALPHA = """export define alpha() : Real !{} =
    return 0.25
"""

ALPHA_WIDER = """export define alpha() : Real !{} =
    return 0.25

export define alpha_more() : Real !{} =
    return 0.5
"""

BETA = """export define beta() : Real !{} =
    return 0.5
"""

USES_BOTH = """import alpha.lib as A
import beta.lib as B

define main() : Real !{} =
    let a <- A.alpha()
    let b <- B.beta()
    return a
"""

USES_ALPHA = """import alpha.lib as A

export define main() : Real !{} =
    let a <- A.alpha()
    return a
"""

KIT = 'kit = { version = "0.1.0", workspace = "@alice.test/kit" }\n'


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


class KitRepository:
    """A workspace repository whose members alice publishes."""

    def __init__(self, network: FakeNetwork, tmp_path: Path) -> None:
        self.network = network
        self.root = tmp_path / "kit-src"
        self.bare = tmp_path / "kit.git"
        self.cache = cache_at(tmp_path, "kit-publisher")
        self.url = ""

    def commit(
        self, members: dict[str, tuple[str, str]], tag: str, extra: str = ""
    ) -> None:
        """Write the members (name to version and source) and commit them."""
        for name, (version, source) in members.items():
            write_package(
                self.root / "packages" / name,
                package_manifest(name, version),
                {f"{name}.lib": source},
            )
        listed = ", ".join(f'"packages/{name}"' for name in sorted(members))
        (self.root / "qvr-workspace.toml").write_text(
            f'[workspace]\nname = "kit"\nmembers = [{listed}]\n{extra}',
            encoding="utf-8",
        )
        commit_all(self.root, tag, tag=tag)
        if self.bare.exists():
            push(self.root, self.bare)
        else:
            self.url = bare_clone(self.root, self.bare)

    def publish_member(self, name: str, tag: str) -> None:
        publish_record(
            f"at://{ALICE}",
            self.url,
            tag,
            self.cache,
            repository=self.network.repository(ALICE),
            subdir=f"packages/{name}",
        )

    def release(self, version: str, tag: str) -> JsonObject:
        return publish_workspace(
            self.network.repository(ALICE),
            Version.parse(version),
            self.url,
            tag,
            self.cache,
        )


def _objects(value: JsonValue) -> list[JsonObject]:
    """The objects of a JSON array value."""
    assert isinstance(value, list)
    found: list[JsonObject] = []
    for item in value:
        assert isinstance(item, dict)
        found.append(item)
    return found


def _kit(network: FakeNetwork, tmp_path: Path) -> KitRepository:
    kit = KitRepository(network, tmp_path)
    kit.commit({"alpha": ("0.1.0", ALPHA), "beta": ("0.1.0", BETA)}, "v0.1.0")
    kit.publish_member("alpha", "v0.1.0")
    kit.publish_member("beta", "v0.1.0")
    kit.release("0.1.0", "v0.1.0")
    return kit


def _app(
    tmp_path: Path,
    workspaces: str = KIT,
    dependencies: str = "",
    run: str = USES_BOTH,
    name: str = "app",
) -> Path:
    return write_package(
        tmp_path / name,
        package_manifest(
            name,
            "0.1.0",
            dependencies,
            modules=(f"{name}.run",),
            extra=f"[workspaces]\n{workspaces}" if workspaces else "",
        ),
        {f"{name}.run": run.replace("define main", "export define main")},
    )


# -- manifests ------------------------------------------------------------------


def test_workspaces_table_parses_and_refuses_malformed_entries() -> None:
    manifest = parse_manifest(
        package_manifest("app", "0.1.0", extra=f"[workspaces]\n{KIT}")
    )
    (entry,) = manifest.workspaces
    assert (entry.label, entry.publisher, entry.name, entry.minimum) == (
        "kit",
        "alice.test",
        "kit",
        Version.parse("0.1.0"),
    )
    assert manifest.workspace("kit") == entry
    for table, message in (
        ('kit = "0.1.0"\n', "must be a table"),
        ('kit = { version = "0.1.0" }\n', "must give workspace"),
        ('kit = { workspace = "@alice.test/kit" }\n', "must give version"),
        ('kit = { version = "^0.1", workspace = "@alice.test/kit" }\n', "range"),
        ('kit = { version = "0.1.0", workspace = "alice.test/kit" }\n', "reference"),
        (
            'kit = { version = "0.1.0", workspace = "@alice.test/kit", rev = "x" }\n',
            "unknown key",
        ),
        ('Kit = { version = "0.1.0", workspace = "@alice.test/kit" }\n', "label"),
    ):
        with pytest.raises(ManifestError, match=message):
            parse_manifest(
                package_manifest("app", "0.1.0", extra=f"[workspaces]\n{table}")
            )


def test_workspace_manifest_tables_apply_to_listed_members(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    write_package(root / "packages" / "one", package_manifest("one", "0.1.0"), {})
    write_package(root / "outside", package_manifest("outside", "0.1.0"), {})
    (root / "qvr-workspace.toml").write_text(
        f'[workspace]\nmembers = ["packages/one"]\n\n[workspaces]\n{KIT}',
        encoding="utf-8",
    )
    assert [
        w.label for w in read_member_manifest(root / "packages" / "one").workspaces
    ] == ["kit"]
    # A package the workspace manifest does not list inherits nothing.
    assert read_member_manifest(root / "outside").workspaces == ()
    with pytest.raises(ManifestError, match="nonempty list"):
        parse_workspace_manifest("[workspace]\nmembers = []\n")
    with pytest.raises(ManifestError, match="unknown key"):
        parse_workspace_manifest('[workspace]\nmembers = ["a"]\n[other]\n')


def test_inherited_and_own_labels_must_name_one_workspace(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    own = 'kit = { version = "0.1.3", workspace = "@alice.test/kit" }\n'
    write_package(
        root / "one",
        package_manifest("one", "0.1.0", extra=f"[workspaces]\n{own}"),
        {},
    )
    path = root / "qvr-workspace.toml"
    path.write_text(f'[workspace]\nmembers = ["one"]\n[workspaces]\n{KIT}')
    # The larger minimum on one line stands for both.
    (merged,) = read_member_manifest(root / "one").workspaces
    assert merged.minimum == Version.parse("0.1.3")
    other = 'kit = { version = "0.1.0", workspace = "@bob.test/kit" }\n'
    path.write_text(f'[workspace]\nmembers = ["one"]\n[workspaces]\n{other}')
    with pytest.raises(ManifestError, match="gives the label to @alice.test/kit"):
        read_member_manifest(root / "one")
    line = 'kit = { version = "0.2.0", workspace = "@alice.test/kit" }\n'
    path.write_text(f'[workspace]\nmembers = ["one"]\n[workspaces]\n{line}')
    with pytest.raises(ManifestError, match="0.2.x"):
        read_member_manifest(root / "one")


# -- lockfiles ------------------------------------------------------------------


def test_workspace_lock_entries_round_trip() -> None:
    lock = Lockfile(
        root="app",
        workspaces=(
            LockedWorkspace(
                uri=KIT_URI,
                version=Version.parse("0.1.0"),
                record="bafyrelease",
                members=("alpha", "beta"),
            ),
        ),
    )
    text = render_lockfile(lock)
    assert "[[workspace]]" in text
    assert parse_lockfile(text) == lock
    with pytest.raises(LockfileError, match="version"):
        parse_lockfile(text.replace('version = "0.1.0"', 'version = "0.1"'))


# -- workspace versions -----------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new", "level"),
    [
        ({"a": "0.1.0"}, {"a": "0.1.0"}, "none"),
        ({"a": "0.1.0"}, {"a": "0.1.1"}, "patch"),
        ({"a": "1.1.0"}, {"a": "1.2.0"}, "minor"),
        ({"a": "1.1.0"}, {"a": "1.1.4"}, "patch"),
        ({"a": "0.1.0"}, {"a": "0.1.0", "b": "0.3.0"}, "minor"),
        ({"a": "0.1.0", "b": "0.3.0"}, {"a": "0.1.0"}, "major"),
        ({"a": "0.1.0"}, {"a": "0.2.0"}, "major"),
        ({"a": "1.4.0"}, {"a": "2.0.0"}, "major"),
        ({"a": "0.1.3"}, {"a": "0.1.2"}, "major"),
    ],
)
def test_workspace_version_rule_per_member_change(
    old: dict[str, str], new: dict[str, str], level: str
) -> None:
    diff = diff_workspace_members(
        "kit",
        Version.parse("1.0.0"),
        {name: Version.parse(text) for name, text in old.items()},
        {name: Version.parse(text) for name, text in new.items()},
    )
    assert diff.level == level


def test_understated_workspace_version_names_each_member_change() -> None:
    diff = diff_workspace_members(
        "kit",
        Version.parse("1.0.0"),
        {"a": Version.parse("1.0.0"), "b": Version.parse("1.0.0")},
        {"a": Version.parse("1.1.0"), "c": Version.parse("0.1.0")},
    )
    assert diff.required() == Version.parse("2.0.0")
    with pytest.raises(BumpError, match="major: b removed") as raised:
        diff.check(Version.parse("1.1.0"))
    assert "added" not in str(raised.value)  # a minor change 1.1.0 states
    diff.check(Version.parse("2.0.0"))
    with pytest.raises(BumpError, match="does not follow"):
        diff.check(Version.parse("1.0.0"))


def test_workspace_version_states_member_changes(
    network: FakeNetwork, tmp_path: Path
) -> None:
    kit = _kit(network, tmp_path)
    (kit.root / "packages" / "beta" / "qvr.toml").unlink()
    kit.commit({"alpha": ("0.1.0", ALPHA)}, "v0.1.1")
    with pytest.raises(BumpError, match="major: beta removed"):
        kit.release("0.1.1", "v0.1.1")
    assert (ALICE, RELEASE_COLLECTION, "kit:0.1.1") not in network.records
    result = kit.release("0.2.0", "v0.1.1")
    assert result["change"] == "major"


# -- resolution -------------------------------------------------------------------


def test_workspace_dependency_expands_to_members(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _kit(network, tmp_path)
    workspace = Workspace(_app(tmp_path))
    lock = workspace.lock()
    assert {"alpha", "beta"} <= set(lock.dependencies)
    assert {pin.name for pin in lock.packages} >= {"alpha", "beta"}
    (pinned,) = lock.workspaces
    assert (pinned.uri, pinned.version.render(), pinned.members) == (
        KIT_URI,
        "0.1.0",
        ("alpha", "beta"),
    )
    assert pinned.record == network.cid(ALICE, RELEASE_COLLECTION, "kit:0.1.0")
    assert read_lockfile(workspace.root) == lock
    workspace.build()
    # Without the workspace, the member it no longer reaches is refused.
    plain = Workspace(
        _app(
            tmp_path,
            workspaces="",
            dependencies='alpha = { version = "0.1.0", package = "@alice.test/kit/alpha" }\n',
            name="plain",
            run=USES_BOTH,
        )
    )
    with pytest.raises(ModuleError, match="no module beta.lib"):
        plain.lock()


def test_workspace_members_are_minima(network: FakeNetwork, tmp_path: Path) -> None:
    kit = _kit(network, tmp_path)
    kit.commit({"alpha": ("0.1.1", ALPHA_WIDER), "beta": ("0.1.0", BETA)}, "v0.1.1")
    kit.publish_member("alpha", "v0.1.1")
    later = 'alpha = { version = "0.1.1", package = "@alice.test/kit/alpha" }\n'
    lock = Workspace(_app(tmp_path, dependencies=later)).lock()
    alpha = next(pin for pin in lock.packages if pin.name == "alpha")
    assert alpha.version == Version.parse("0.1.1")
    assert lock.workspaces[0].version == Version.parse("0.1.0")


def test_a_later_requirement_selects_a_later_workspace_release(
    network: FakeNetwork, tmp_path: Path
) -> None:
    kit = _kit(network, tmp_path)
    kit.commit({"alpha": ("0.1.1", ALPHA_WIDER), "beta": ("0.1.0", BETA)}, "v0.1.1")
    kit.publish_member("alpha", "v0.1.1")
    kit.release("0.1.1", "v0.1.1")
    tool = KitTool(network, tmp_path, "0.1.1")
    lock = Workspace(
        _app(
            tmp_path,
            dependencies='tool = { version = "0.1.0", package = "@bob.test/tool" }\n',
        )
    ).lock()
    assert lock.workspaces[0].version == Version.parse("0.1.1")
    alpha = next(pin for pin in lock.packages if pin.name == "alpha")
    assert alpha.version == Version.parse("0.1.1")
    assert tool.entry_workspaces() == [
        {"workspace": KIT_URI, "name": "kit", "minimum": "0.1.1"}
    ]


class KitTool:
    """bob's package ``tool``, which uses the kit workspace."""

    def __init__(self, network: FakeNetwork, tmp_path: Path, minimum: str) -> None:
        self.network = network
        working = tmp_path / "tool-src"
        uses = f'kit = {{ version = "{minimum}", workspace = "@alice.test/kit" }}\n'
        write_package(
            working,
            package_manifest(
                "tool",
                "0.1.0",
                modules=("tool.lib",),
                extra=f"[workspaces]\n{uses}",
            ),
            {"tool.lib": USES_ALPHA},
        )
        commit_all(working, "tool", tag="v0.1.0")
        url = bare_clone(working, tmp_path / "tool.git")
        self.entry, _uri = publish_record(
            f"at://{BOB}",
            url,
            "v0.1.0",
            cache_at(tmp_path, "tool-publisher"),
            repository=network.repository(BOB),
        )

    def entry_workspaces(self) -> JsonValue:
        return self.network.value(BOB, COLLECTION, "tool:0.1.0").get("workspaces")


def test_published_version_lists_expansion(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _kit(network, tmp_path)
    tool = KitTool(network, tmp_path, "0.1.0")
    record = network.value(BOB, COLLECTION, "tool:0.1.0")
    assert record["workspaces"] == [
        {"workspace": KIT_URI, "name": "kit", "minimum": "0.1.0"}
    ]
    listed = {
        item["name"]: item["minimum"] for item in _objects(record["dependencies"])
    }
    assert listed == {"alpha": "0.1.0", "beta": "0.1.0"}
    assert [item.name for item in tool.entry.dependencies] == ["alpha", "beta"]
    # A record whose dependencies omit a member is refused when read.
    network.validate_writes = False
    record = dict(record)
    record["dependencies"] = [
        item for item in _objects(record["dependencies"]) if item["name"] != "beta"
    ]
    network.put(BOB, COLLECTION, "tool:0.1.0", record)
    app = _app(
        tmp_path,
        workspaces="",
        dependencies='tool = { version = "0.1.0", package = "@bob.test/tool" }\n',
        run=USES_ALPHA.replace("alpha.lib", "tool.lib").replace("A.alpha", "A.main"),
    )
    with pytest.raises(ResolutionError, match=r"omit beta \(pinned at 0.1.0\)"):
        Workspace(app).lock()


def test_a_git_index_version_cannot_use_a_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolate_git(monkeypatch, tmp_path)
    working = tmp_path / "w"
    write_package(
        working,
        package_manifest("w", "0.1.0", extra=f"[workspaces]\n{KIT}"),
        {"w.lib": ALPHA.replace("alpha", "w")},
    )
    commit_all(working, "w", tag="v0.1.0")
    url = bare_clone(working, tmp_path / "w.git")
    with pytest.raises(ReleaseError, match="git index"):
        _publishable_entry(
            url,
            "v0.1.0",
            cache_at(tmp_path),
            check=lambda _manifest, _dependency: None,
            pin=lambda _package: "",
            versions=lambda _name: (),
            earlier=lambda _name, _version: pytest.fail("no earlier version"),
            listed="the index already lists",
        )


def test_two_workspace_lines_conflict_through_the_workspace(
    network: FakeNetwork, tmp_path: Path
) -> None:
    kit = _kit(network, tmp_path)
    # A release that moves to another line without changing a member pin, so
    # only the workspace's lines conflict.
    kit.release("0.2.0", "v0.1.0")
    KitTool(network, tmp_path, "0.2.0")
    app = _app(
        tmp_path,
        dependencies='tool = { version = "0.1.0", package = "@bob.test/tool" }\n',
    )
    with pytest.raises(ResolutionError) as raised:
        Workspace(app).lock()
    message = str(raised.value)
    assert "no release of workspace kit is on both 0.1.x and 0.2.x" in message
    assert "app uses workspace kit 0.1.x from 0.1.0" in message
    assert "tool 0.1.0 uses workspace kit 0.2.x from 0.2.0" in message


def test_a_member_conflict_explains_through_the_workspace(
    network: FakeNetwork, tmp_path: Path
) -> None:
    kit = _kit(network, tmp_path)
    kit.commit({"alpha": ("0.2.0", ALPHA), "beta": ("0.1.0", BETA)}, "v0.2.0")
    kit.publish_member("alpha", "v0.2.0")
    newer = 'alpha = { version = "0.2.0", package = "@alice.test/kit/alpha" }\n'
    with pytest.raises(ResolutionError) as raised:
        Workspace(_app(tmp_path, dependencies=newer)).lock()
    message = str(raised.value)
    assert "workspace kit 0.1.0 pins kit/alpha 0.1.x from 0.1.0" in message
    assert "app uses workspace kit 0.1.x from 0.1.0" in message


def test_a_missing_workspace_release_is_refused(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _kit(network, tmp_path)
    later = 'kit = { version = "0.1.5", workspace = "@alice.test/kit" }\n'
    with pytest.raises(ResolutionError, match="has no release 0.1.5 .it has 0.1.0."):
        Workspace(_app(tmp_path, workspaces=later)).lock()


def test_workspace_lock_replays_offline_and_names_the_workspace(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _kit(network, tmp_path)
    workspace = Workspace(_app(tmp_path))
    lock = workspace.lock()
    workspace.fetch()
    network.records.clear()
    replayed, _modules = workspace.build(offline=True)
    assert replayed == lock
    monkeypatch.chdir(workspace.root)
    monkeypatch.setattr(sys, "argv", ["qvr", "why", "alpha"])
    assert main() == 0
    assert "alpha 0.1.0 (via workspace kit 0.1.0)" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["qvr", "tree"])
    assert main() == 0
    assert "beta 0.1.0 (via workspace kit 0.1.0)" in capsys.readouterr().out


def test_a_stale_workspace_pin_is_refused(network: FakeNetwork, tmp_path: Path) -> None:
    _kit(network, tmp_path)
    workspace = Workspace(_app(tmp_path))
    lock = workspace.lock()
    changed = lock.with_(
        workspaces=(lock.workspaces[0].with_(record="bafyanotherrecord"),)
    )
    workspace.write_lock(changed)
    with pytest.raises(PackageError, match="workspace .* resolves to release 0.1.0"):
        workspace.build()


def test_qvr_add_and_remove_a_workspace(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _kit(network, tmp_path)
    app = _app(tmp_path, workspaces="")
    monkeypatch.chdir(app)
    monkeypatch.setattr(
        sys, "argv", ["qvr", "add", "--workspace", "@alice.test/kit", "--as", "tools"]
    )
    assert main() == 0
    assert "added workspace tools (@alice.test/kit 0.1.0)" in capsys.readouterr().out
    manifest = parse_manifest((app / "qvr.toml").read_text())
    (entry,) = manifest.workspaces
    assert (entry.label, entry.minimum.render()) == ("tools", "0.1.0")
    lock = read_lockfile(app)
    assert lock is not None and lock.workspaces[0].uri == KIT_URI
    monkeypatch.setattr(
        sys, "argv", ["qvr", "add", "--workspace", "@alice.test/kit", "--as", "tools"]
    )
    assert main() == 1
    assert "already declares a workspace tools" in capsys.readouterr().err
    monkeypatch.setattr(
        sys, "argv", ["qvr", "remove", "--workspace", "tools", "--no-lock"]
    )
    assert main() == 0
    assert parse_manifest((app / "qvr.toml").read_text()).workspaces == ()
    monkeypatch.setattr(sys, "argv", ["qvr", "remove", "--workspace", "tools"])
    assert main() == 1
    assert "declares no workspace tools" in capsys.readouterr().err


def test_publish_workspace_reports_its_change_as_json(
    network: FakeNetwork, tmp_path: Path
) -> None:
    kit = _kit(network, tmp_path)
    kit.commit({"alpha": ("0.1.0", ALPHA), "beta": ("0.1.0", BETA)}, "v0.1.1")
    result = kit.release("0.1.1", "v0.1.1")
    assert (result["change"], result["required"]) == ("none", "0.1.0")
    json.dumps(result)
    with pytest.raises(PackageIndexError, match="does not exist"):
        publish_workspace(
            network.repository(ALICE),
            Version.parse("0.3.0"),
            kit.url,
            "v0.1.1",
            kit.cache,
            check=True,
        )


def test_member_from_another_repository(network: FakeNetwork, tmp_path: Path) -> None:
    # gamma is published by alice from its own repository.
    solo = tmp_path / "gamma-src"
    write_package(solo, package_manifest("gamma", "0.1.0"), {"gamma.lib": ALPHA})
    (solo / "qvr-workspace.toml").write_text(
        '[workspace]\nname = "kit"\nmembers = ["."]\n', encoding="utf-8"
    )
    commit_all(solo, "gamma", tag="v0.1.0")
    solo_url = bare_clone(solo, tmp_path / "gamma.git")
    publish_record(
        f"at://{ALICE}",
        solo_url,
        "v0.1.0",
        cache_at(tmp_path, "gamma-publisher"),
        repository=network.repository(ALICE),
    )
    record = network.value(ALICE, WORKSPACE_COLLECTION, "kit")
    assert record["source"] == solo_url
    # The workspace repository holds a content-equal copy of gamma.
    kit = KitRepository(network, tmp_path)
    kit.commit({"beta": ("0.1.0", BETA), "gamma": ("0.1.0", ALPHA)}, "v0.1.0")
    kit.publish_member("beta", "v0.1.0")
    result = kit.release("0.1.0", "v0.1.0")
    # The first release states the repository the workspace is released from.
    settled = network.value(ALICE, WORKSPACE_COLLECTION, "kit")
    assert settled == {**record, "source": kit.url}
    release = network.value(ALICE, RELEASE_COLLECTION, "kit:0.1.0")
    assert release["workspace"] == {
        "uri": KIT_URI,
        "cid": network.cid(ALICE, WORKSPACE_COLLECTION, "kit"),
    }
    pinned: dict[str, JsonValue] = {}
    for member in _objects(result["members"]):
        package, release = member["package"], member["release"]
        assert isinstance(package, dict) and isinstance(release, dict)
        uri = package["uri"]
        assert isinstance(uri, str)
        pinned[uri.rsplit("/", 1)[-1]] = release["cid"]
    assert pinned["kit.gamma"] == network.cid(ALICE, COLLECTION, "kit.gamma:0.1.0")
    # A copy whose content differs is refused, naming the difference.
    kit.commit({"beta": ("0.1.0", BETA), "gamma": ("0.1.0", ALPHA_WIDER)}, "v0.2.0")
    with pytest.raises(
        PackageIndexError, match="differs from packages/gamma"
    ) as raised:
        kit.release("0.2.0", "v0.2.0")
    assert "module gamma.lib" in str(raised.value)
    assert "publish an updated member version first" in str(raised.value)
    # --exact-members keeps requiring the release from the workspace's commit.
    kit.commit({"beta": ("0.1.0", BETA), "gamma": ("0.1.0", ALPHA)}, "v0.3.0")
    with pytest.raises(PackageIndexError, match="--exact-members"):
        publish_workspace(
            network.repository(ALICE),
            Version.parse("0.3.0"),
            kit.url,
            "v0.3.0",
            kit.cache,
            exact_members=True,
        )


def test_a_released_workspace_keeps_its_repository(
    network: FakeNetwork, tmp_path: Path
) -> None:
    # Mutation: settling the source of a workspace that has a release would
    # change the record its releases pin by CID.
    kit = _kit(network, tmp_path)
    before = network.cid(ALICE, WORKSPACE_COLLECTION, "kit")
    copied = bare_clone(kit.root, tmp_path / "copied.git")
    with pytest.raises(PackageIndexError, match="already exists with different"):
        publish_workspace(
            network.repository(ALICE),
            Version.parse("0.1.1"),
            copied,
            "v0.1.0",
            kit.cache,
        )
    assert network.cid(ALICE, WORKSPACE_COLLECTION, "kit") == before


def test_a_member_and_a_release_need_the_workspaces_name(
    network: FakeNetwork, tmp_path: Path
) -> None:
    kit = KitRepository(network, tmp_path)
    kit.commit({"alpha": ("0.1.0", ALPHA)}, "named")
    path = kit.root / "qvr-workspace.toml"
    path.write_text('[workspace]\nmembers = ["packages/alpha"]\n', encoding="utf-8")
    commit_all(kit.root, "unnamed", tag="unnamed")
    push(kit.root, kit.bare)
    with pytest.raises(ReleaseError, match="names no workspace"):
        kit.publish_member("alpha", "unnamed")
    with pytest.raises(PackageIndexError, match="names no workspace"):
        kit.release("0.1.0", "unnamed")
    assert not network.records
