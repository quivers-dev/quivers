"""Resolving, locking, and editing dependencies named with their workspaces."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

from quivers.cli import main  # noqa: E402
from quivers.packages.atindex import (  # noqa: E402
    Grant,
    Publisher,
    grant_record,
    record_key,
)
from quivers.packages.atlineage import (  # noqa: E402
    ProvenanceView,
    claim_succession,
    endorse,
)
from quivers.packages.atnames import (  # noqa: E402
    COLLECTION,
    ENTRY_COLLECTION,
    PACKAGE_COLLECTION,
    WORKSPACE_ENTRY_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    PackageName,
    package_uri,
)
from quivers.packages.atrepo import JsonValue  # noqa: E402
from quivers.packages.atworkspace import workspace_uri  # noqa: E402
from quivers.packages.git import GitCache  # noqa: E402
from quivers.packages.index import (  # noqa: E402
    IndexEntry,
    IndexRequirement,
    PackageIndexError,
    render_entry,
)
from quivers.packages.lineage import StrongRef  # noqa: E402
from quivers.packages.lockfile import (  # noqa: E402
    LockedGrant,
    LockedListing,
    Lockfile,
    LockfileError,
    parse_lockfile,
    render_lockfile,
)
from quivers.packages.manifest import read_manifest  # noqa: E402
from quivers.packages.registry import registry_entry, registry_info, search  # noqa: E402
from quivers.packages.release import content_entry, record_pin  # noqa: E402
from quivers.packages.resolve import Resolution, ResolutionError, Resolver  # noqa: E402
from quivers.packages.sources import PackageSources  # noqa: E402
from quivers.packages.versions import Version  # noqa: E402
from quivers.packages.workspace import Workspace  # noqa: E402

from tests.packages._network import (  # noqa: E402
    ALICE,
    BOB,
    INDEX,
    INDEX_DID,
    FakeNetwork,
    fake_network,
)
from tests.packages._support import (  # noqa: E402
    LIBRARY,
    Registry,
    bare_clone,
    cache_at,
    commit_all,
    isolate_git,
    package_manifest,
    push,
    write_package,
)

ONE = Version.parse("0.1.0")
TWO = Version.parse("0.1.1")
ALPHA = PackageName(member="alpha", workspace="kit")
BETA = PackageName(member="beta", workspace="kit")
KIT_URI = workspace_uri(ALICE, "kit")
RUN = "export define main() : Real !{} =\n    return 1.0\n"


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


class Kit:
    """A workspace repository whose members an account publishes."""

    def __init__(
        self,
        network: FakeNetwork,
        tmp_path: Path,
        did: str = ALICE,
        workspace: str = "kit",
    ) -> None:
        self.network = network
        self.did = did
        self.workspace = workspace
        label = f"{workspace}-{did.rpartition(':')[2]}"
        self.root = tmp_path / f"{label}-src"
        self.bare = tmp_path / f"{label}.git"
        self.url = ""
        self.attempts = 0

    def publish(
        self,
        member: str,
        version: Version = ONE,
        *,
        needs: tuple[PackageName, ...] = (),
        alone: bool = False,
        checked: GitCache | None = None,
    ) -> IndexEntry:
        """Commit a package and write its version record.

        With ``checked``, a cache, the record pins the package's modules.
        """
        written = version.render()
        dependencies = "".join(
            f'{name.member} = {{ version = "0.1.0", '
            f'package = "@{self.did}/{name.render()}" }}\n'
            for name in needs
        )
        write_package(
            self.root / member,
            package_manifest(member, written, dependencies),
            {f"{member}.lib": LIBRARY.format(value=1.0)},
        )
        self.attempts += 1
        commit = commit_all(self.root, f"{member} {written} {self.attempts}")
        if self.bare.exists():
            push(self.root, self.bare)
        else:
            self.url = bare_clone(self.root, self.bare)
        entry = IndexEntry(
            name=member,
            workspace="" if alone else self.workspace,
            version=version,
            url=self.url,
            commit=commit,
            subdir=member,
            dependencies=tuple(
                IndexRequirement(
                    name=name.member,
                    workspace=name.workspace,
                    minimum=ONE,
                    package=package_uri(self.did, name),
                )
                for name in needs
            ),
        )
        if checked is not None:
            content = content_entry(self.url, commit, member, checked, pin=record_pin)
            entry = entry.with_(modules=content.modules)
        Publisher(self.network.repository(self.did)).publish(entry)
        return entry

    def release(self, version: str, **members: Version) -> str:
        """Write a workspace release record pinning the members; its CID."""
        pins: list[JsonValue] = []
        for member, pinned in members.items():
            name = PackageName(member=member, workspace=self.workspace)
            key = record_key(name, pinned)
            pins.append(
                {
                    "package": {
                        "uri": package_uri(self.did, name),
                        "cid": self.network.cid(
                            self.did, PACKAGE_COLLECTION, name.key()
                        ),
                    },
                    "release": {
                        "uri": f"at://{self.did}/{COLLECTION}/{key}",
                        "cid": self.network.cid(self.did, COLLECTION, key),
                    },
                    "path": member,
                }
            )
        uri = workspace_uri(self.did, self.workspace)
        self.network.put(
            self.did,
            WORKSPACE_RELEASE_COLLECTION,
            f"{self.workspace}:{version}",
            {
                "$type": WORKSPACE_RELEASE_COLLECTION,
                "workspace": {
                    "uri": uri,
                    "cid": self.network.cid(
                        self.did, uri.split("/")[3], self.workspace
                    ),
                },
                "name": self.workspace,
                "version": version,
                "git": self.url,
                "commit": "0" * 40,
                "members": pins,
                "createdAt": "2026-12-09T14:00:00Z",
            },
        )
        return self.network.cid(
            self.did, WORKSPACE_RELEASE_COLLECTION, f"{self.workspace}:{version}"
        )


def _grant(network: FakeNetwork, name: str, subject: str) -> None:
    grant = Grant(name=name, subject=subject)
    collection = (
        WORKSPACE_ENTRY_COLLECTION if grant.kind() == "workspace" else ENTRY_COLLECTION
    )
    network.put(INDEX_DID, collection, name, grant_record(grant))


def _kit(network: FakeNetwork, tmp_path: Path) -> Kit:
    """alice's granted workspace ``kit``, whose release lists alpha and beta."""
    kit = Kit(network, tmp_path)
    kit.publish("alpha")
    kit.publish("beta", needs=(ALPHA,))
    kit.release("0.1.0", alpha=ONE, beta=ONE)
    _grant(network, "kit", KIT_URI)
    return kit


def _app(
    tmp_path: Path, dependencies: str = "", workspaces: str = "", name: str = "app"
) -> Path:
    return write_package(
        tmp_path / name,
        package_manifest(
            name,
            "0.1.0",
            dependencies,
            f'main = "{INDEX}"\n',
            modules=(f"{name}.run",),
            extra=f"[workspaces]\n{workspaces}" if workspaces else "",
        ),
        {f"{name}.run": RUN},
    )


OFFICIAL = 'alpha = { version = "0.1.0", index = "main", package = "kit/alpha" }\n'
PUBLISHED = 'alpha = { version = "0.1.0", package = "@alice.test/kit/alpha" }\n'


def _locations(build: Resolution) -> dict[str, str]:
    return {
        package.name: package.location
        for package in build.packages
        if package.source == "atproto"
    }


def _locked(build: Resolution) -> Lockfile:
    """The facts about the network a lockfile of a build records."""
    return Lockfile(
        root="app",
        grants=build.grants,
        listings=build.listings,
        successions=build.locked_successions(),
    )


# -- official members ------------------------------------------------------------


def test_a_member_is_reached_through_its_granted_workspace(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _kit(network, tmp_path)
    build = Workspace(_app(tmp_path, OFFICIAL)).resolve()
    alpha = package_uri(ALICE, ALPHA)
    assert _locations(build) == {"alpha": alpha}
    assert build.grants == (LockedGrant(index=INDEX, name="kit", subject=KIT_URI),)
    assert build.listings == (
        LockedListing(
            package=alpha,
            release=f"at://{ALICE}/{WORKSPACE_RELEASE_COLLECTION}/kit:0.1.0",
            record=network.cid(ALICE, WORKSPACE_RELEASE_COLLECTION, "kit:0.1.0"),
        ),
    )


def test_a_pinned_listing_outlives_the_release_and_a_fresh_one_keeps_it(
    network: FakeNetwork, tmp_path: Path
) -> None:
    kit = _kit(network, tmp_path)
    root = _app(tmp_path, OFFICIAL)
    sources = PackageSources(root, cache_at(tmp_path))
    first = Resolver(sources).resolve()
    kit.release("0.2.0", alpha=ONE, beta=ONE)
    kept = Resolver(sources, prior=_locked(first)).resolve()
    assert kept.listings == first.listings
    newest = Resolver(sources).resolve()
    assert newest.listings[0].release.endswith("/kit:0.2.0")

    # The release is gone, so only a build that pins it still has the listing.
    network.records.pop((ALICE, WORKSPACE_RELEASE_COLLECTION, "kit:0.1.0"))
    assert Resolver(sources, locked=_locked(first)).resolve().listings == first.listings
    moved = Resolver(sources, prior=_locked(first)).resolve()
    assert moved.listings == newest.listings


def test_a_strict_replay_needs_the_grant_and_the_listing(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _kit(network, tmp_path)
    sources = PackageSources(_app(tmp_path, OFFICIAL), cache_at(tmp_path))
    pins = _locked(Resolver(sources).resolve())
    with pytest.raises(ResolutionError, match="no grant for kit"):
        Resolver(sources, locked=Lockfile(root="app"), strict_pins=True).resolve()
    with pytest.raises(ResolutionError, match="no workspace release listing at://"):
        Resolver(sources, locked=pins.with_(listings=()), strict_pins=True).resolve()


def test_a_granted_workspace_is_followed_to_the_account_it_moved_to(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _kit(network, tmp_path)
    moved = Kit(network, tmp_path, BOB)
    moved.publish("alpha")
    moved.release("0.2.0", alpha=ONE)
    sources = PackageSources(_app(tmp_path, OFFICIAL), cache_at(tmp_path))
    before = Resolver(sources).resolve()
    release = f"at://{ALICE}/{WORKSPACE_RELEASE_COLLECTION}/kit:0.1.0"
    cid = network.cid(ALICE, WORKSPACE_RELEASE_COLLECTION, "kit:0.1.0")
    view = ProvenanceView()
    claim = claim_succession(
        network.repository(BOB),
        view,
        KIT_URI,
        workspace_uri(BOB, "kit"),
        carried=[StrongRef(uri=release, cid=cid)],
    )
    # A claim nobody has confirmed moves nothing.
    assert _locations(Resolver(sources).resolve()) == _locations(before)
    endorse(network.repository(ALICE), view, claim.claim.uri)
    after = Resolver(sources).resolve()
    assert _locations(after) == {"alpha": package_uri(BOB, ALPHA)}
    assert after.grants == before.grants
    assert [item.claim.uri for item in after.successions] == [claim.claim.uri]
    assert registry_info(INDEX, "kit/alpha", cache_at(tmp_path)).publisher == BOB

    # A locked build stays where it was locked, before the move and after it.
    locked = Resolver(sources, locked=_locked(before)).resolve()
    assert _locations(locked) == _locations(before)
    network.records = {
        key: value
        for key, value in network.records.items()
        if key[1] != claim.claim.uri.split("/")[3]
    }
    replayed = Resolver(sources, locked=_locked(after)).resolve()
    assert _locations(replayed) == _locations(after)


@pytest.mark.parametrize(
    ("dependency", "refusal"),
    [
        (
            OFFICIAL.replace("alpha", "gamma"),
            r"depends on kit/gamma, but .* lists gamma",
        ),
        (OFFICIAL.replace("kit/", "tools/"), "depends on tools, but"),
        (
            'alpha = { version = "0.1.0", index = "main" }\n',
            "granted workspaces list kit/alpha, tools/alpha: name the package with",
        ),
        (
            'kit = { version = "0.1.0", package = "@alice.test/kit" }\n',
            r"kit is a workspace there: .*--workspace @did:plc:alice/kit",
        ),
        (
            'alpha = { version = "0.1.0", package = "@alice.test/alpha" }\n',
            "it publishes @did:plc:alice/kit/alpha",
        ),
    ],
    ids=["unlisted", "ungranted", "bare", "workspace", "unqualified"],
)
def test_a_name_that_names_no_package_is_refused_with_what_it_may_mean(
    network: FakeNetwork, tmp_path: Path, dependency: str, refusal: str
) -> None:
    _kit(network, tmp_path)
    if "granted workspaces" in refusal:
        tools = Kit(network, tmp_path, BOB, "tools")
        tools.publish("alpha")
        tools.release("0.1.0", alpha=ONE)
        _grant(network, "tools", workspace_uri(BOB, "tools"))
    with pytest.raises(ResolutionError, match=refusal):
        Workspace(_app(tmp_path, dependency)).resolve()


def test_two_workspaces_members_of_one_name_are_two_packages(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _kit(network, tmp_path)
    Kit(network, tmp_path, BOB, "tools").publish("alpha")
    write_package(
        tmp_path / "helper",
        package_manifest(
            "helper",
            "0.1.0",
            'alpha = { version = "0.1.0", package = "@bob.test/tools/alpha" }\n',
            modules=("helper.lib",),
        ),
        {"helper.lib": RUN},
    )
    root = _app(tmp_path, PUBLISHED + 'helper = { path = "../helper" }\n')
    with pytest.raises(ResolutionError) as refused:
        Workspace(root).resolve()
    message = str(refused.value)
    assert "alpha resolves to two packages" in message
    assert f"kit/alpha ({package_uri(ALICE, ALPHA)})" in message
    assert "tools/alpha (at://did:plc:bob/" in message


# -- workspace dependencies ---------------------------------------------------------


@pytest.mark.parametrize(
    "label",
    [
        'kit = { version = "0.1.0", workspace = "@alice.test/kit" }\n',
        'kit = { version = "0.1.0", workspace = "kit" }\n',
    ],
    ids=["published", "granted"],
)
@pytest.mark.parametrize("member", [PUBLISHED, OFFICIAL], ids=["published", "official"])
def test_a_workspace_dependency_joins_an_explicit_member(
    network: FakeNetwork, tmp_path: Path, label: str, member: str
) -> None:
    kit = _kit(network, tmp_path)
    kit.publish("alpha", TWO)
    root = _app(tmp_path, member.replace("0.1.0", "0.1.1"), label)
    build = Workspace(root).resolve()
    assert set(_locations(build)) == {"alpha", "beta"}
    alpha = build.package("alpha")
    assert alpha is not None and alpha.version == TWO
    assert [item.name for item in build.grants] == (
        ["kit"] if '"kit"' in label or member == OFFICIAL else []
    )


def test_a_granted_workspace_label_needs_a_grant_of_a_workspace(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _kit(network, tmp_path)
    label = 'tools = { version = "0.1.0", workspace = "tools" }\n'
    with pytest.raises(ResolutionError, match="depends on tools, but"):
        Workspace(_app(tmp_path, workspaces=label)).resolve()


# -- a published root ---------------------------------------------------------------


def test_a_published_root_takes_its_requirements_from_its_record(
    network: FakeNetwork, tmp_path: Path
) -> None:
    kit = _kit(network, tmp_path)
    entry = kit.publish("beta", TWO, needs=(ALPHA,))
    manifest = kit.root / "beta" / "qvr.toml"
    manifest.write_text(manifest.read_text().replace("kit/alpha", "alpha"))
    sources = PackageSources(kit.root / "beta", cache_at(tmp_path))
    with pytest.raises(ResolutionError, match="it publishes @did:plc:alice/kit/alpha"):
        Resolver(sources).resolve()
    build = Resolver(sources, root_entry=entry).resolve()
    assert _locations(build) == {"alpha": package_uri(ALICE, ALPHA)}

    with pytest.raises(ResolutionError, match="is not of the package in"):
        Resolver(sources, root_entry=entry.with_(version=ONE)).resolve()
    (needed,) = entry.dependencies
    nameless = entry.with_(dependencies=(needed.with_(package=""),))
    with pytest.raises(ResolutionError, match="names no publication of its dependency"):
        Resolver(sources, root_entry=nameless).resolve()


# -- git indexes --------------------------------------------------------------------


def test_a_git_index_keeps_members_of_one_name_apart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolate_git(monkeypatch, tmp_path)
    registry = Registry(tmp_path)
    released = registry.release("alpha", "0.1.0")
    path = registry.index_work / "kit" / "alpha" / "0.1.0.toml"
    path.parent.mkdir(parents=True)
    path.write_text(render_entry(released.with_(workspace="kit")), encoding="utf-8")
    commit_all(registry.index_work, "index")
    bare_clone(registry.index_work, registry.index_bare)
    url = registry.index_location()
    written = package_manifest("app", "0.1.0", OFFICIAL, f'main = "{url}"\n')
    root = write_package(tmp_path / "app", written, {})
    build = Workspace(root).resolve()
    alpha = build.package("alpha")
    assert alpha is not None and alpha.workspace == "kit"
    assert alpha.identity() == ALPHA
    (root / "qvr.toml").write_text(written.replace("kit/alpha", "tools/alpha"))
    with pytest.raises(ResolutionError, match="lists no version of tools/alpha"):
        Workspace(root).resolve()
    assert registry_entry(url, "kit/alpha", cache_at(tmp_path)).identity() == ALPHA
    with pytest.raises(PackageIndexError, match="it lists kit/alpha"):
        registry_entry(url, "alpha", cache_at(tmp_path))


# -- lockfiles ----------------------------------------------------------------------


def test_a_lockfile_round_trips_listings() -> None:
    lock = Lockfile(
        root="app",
        grants=(LockedGrant(index=INDEX, name="kit", subject=KIT_URI),),
        listings=(
            LockedListing(
                package=package_uri(ALICE, ALPHA),
                release=f"at://{ALICE}/{WORKSPACE_RELEASE_COLLECTION}/kit:0.1.0",
                record="bafyrelease",
            ),
        ),
    )
    text = render_lockfile(lock)
    assert parse_lockfile(text) == lock
    with pytest.raises(LockfileError, match="record must be a string"):
        parse_lockfile(text.replace('record = "bafyrelease"\n', ""))
    with pytest.raises(LockfileError, match="subject must be a string"):
        parse_lockfile(text.replace("subject = ", "package = "))


# -- the registry and the commands ----------------------------------------------------


def test_the_registry_lists_members_by_their_qualified_names(
    network: FakeNetwork, tmp_path: Path
) -> None:
    kit = _kit(network, tmp_path)
    kit.publish("counts", alone=True)
    _grant(network, "counts", package_uri(ALICE, PackageName(member="counts")))
    cache = cache_at(tmp_path)
    assert [name for name, *_rest in search(INDEX, "", cache)] == [
        "counts",
        "kit/alpha",
        "kit/beta",
    ]
    assert [name for name, *_rest in search(INDEX, "KIT/A", cache)] == ["kit/alpha"]
    info = registry_info(INDEX, "kit/alpha", cache)
    assert info.name == ALPHA and info.listing is not None
    assert registry_info(INDEX, "counts", cache).listing is None


def test_a_members_default_version_is_the_one_its_workspace_pins(
    network: FakeNetwork, tmp_path: Path
) -> None:
    kit = _kit(network, tmp_path)
    kit.publish("alpha", TWO)
    cache = cache_at(tmp_path)
    assert registry_entry(INDEX, "kit/alpha", cache).version == ONE
    assert registry_entry(INDEX, "@alice.test/kit/alpha", cache).version == TWO
    kit.release("0.2.0", alpha=TWO)
    assert registry_entry(INDEX, "kit/alpha", cache).version == TWO
    publisher = Publisher(network.repository(ALICE))
    publisher.yank(ALPHA, TWO, yanked=True)
    assert registry_entry(INDEX, "kit/alpha", cache).version == ONE
    publisher.yank(ALPHA, ONE, yanked=True)
    with pytest.raises(PackageIndexError, match="has no available version"):
        registry_entry(INDEX, "kit/alpha", cache)


def _command(monkeypatch: pytest.MonkeyPatch, root: Path, *arguments: str) -> int:
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    return main()


@pytest.mark.parametrize(
    ("arguments", "line"),
    [
        (
            ("kit/alpha", "--index", "main"),
            'alpha = {version = "0.1.0", index = "main", package = "kit/alpha"}',
        ),
        (
            ("@alice.test/kit/alpha@0.1.0",),
            'alpha = {version = "0.1.0", package = "@alice.test/kit/alpha"}',
        ),
        (
            ("kit/alpha", "--publisher", "alice.test"),
            'alpha = {version = "0.1.0", package = "@alice.test/kit/alpha"}',
        ),
        (
            ("--workspace", "kit", "--index", "main"),
            'kit = {version = "0.1.0", index = "main", workspace = "kit"}',
        ),
        (
            ("--workspace", "@alice.test/kit", "--as", "tools"),
            'tools = {version = "0.1.0", workspace = "@alice.test/kit"}',
        ),
    ],
)
def test_add_writes_the_qualified_name(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: tuple[str, ...],
    line: str,
) -> None:
    _kit(network, tmp_path)
    root = _app(tmp_path)
    assert _command(monkeypatch, root, "add", *arguments, "--no-lock") == 0
    assert line in (root / "qvr.toml").read_text()


@pytest.mark.parametrize(
    "arguments",
    [
        ("alpha", "--index", "main"),
        ("kit/alpha", "--path", "../alpha"),
        ("kit/alpha@1.0",),
        ("@alice.test/kit/alpha", "--index", "main"),
        ("--workspace", "@alice.test/kit", "--index", "main"),
        ("--workspace", "kit/alpha", "--index", "main"),
        ("--workspace", "kit", "--path", "../kit"),
        ("--workspace", "tools", "--index", "main"),
    ],
)
def test_add_refuses_what_names_no_one_package(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: tuple[str, ...],
) -> None:
    _kit(network, tmp_path)
    root = _app(tmp_path)
    before = (root / "qvr.toml").read_text()
    assert _command(monkeypatch, root, "add", *arguments, "--no-lock") != 0
    assert (root / "qvr.toml").read_text() == before


@pytest.mark.parametrize("name", ["alpha", "kit/alpha"])
def test_remove_takes_the_import_name_or_the_qualified_name(
    network: FakeNetwork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    root = _app(tmp_path, OFFICIAL)
    for other in ("tools/alpha", "@alice.test/kit/alpha", "kit/beta"):
        assert _command(monkeypatch, root, "remove", other, "--no-lock") != 0
    assert read_manifest(root).dependency("alpha") is not None
    assert _command(monkeypatch, root, "remove", name, "--no-lock") == 0
    assert read_manifest(root).dependency("alpha") is None


def test_commands_print_and_take_qualified_names(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    kit = Kit(network, tmp_path)
    kit.publish("alpha", checked=cache_at(tmp_path))
    kit.release("0.1.0", alpha=ONE)
    _grant(network, "kit", KIT_URI)
    root = _app(tmp_path, OFFICIAL)
    assert _command(monkeypatch, root, "lock") == 0
    locked = capsys.readouterr().out
    assert "locked kit/alpha 0.1.0 (" in locked
    assert f"locked grant of kit to a workspace by {INDEX}: {KIT_URI}" in locked
    assert "locked listing of kit/alpha in at://" in locked
    assert _command(monkeypatch, root, "tree") == 0
    assert "── kit/alpha 0.1.0\n" in capsys.readouterr().out
    for name in ("alpha", "kit/alpha", f"@{ALICE}/kit/alpha"):
        assert _command(monkeypatch, root, "why", name) == 0
        assert "└── app\n" in capsys.readouterr().out.partition("kit/alpha 0.1.0\n")[2]
    assert _command(monkeypatch, root, "why", "tools/alpha") != 0
    assert f"from @{ALICE}/kit/alpha, not tools/alpha" in capsys.readouterr().err
    assert _command(monkeypatch, root, "info", "kit/alpha") == 0
    shown = capsys.readouterr().out
    assert shown.startswith(f"kit/alpha\npublisher  @{ALICE}/kit/alpha\n")
    assert "official   through kit 0.1.0 (active)" in shown


@pytest.mark.parametrize("reference", ["kit", "@alice.test/kit@0.1.0"])
def test_info_shows_a_workspace_and_its_members(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reference: str,
) -> None:
    _kit(network, tmp_path)
    root = _app(tmp_path)
    assert _command(monkeypatch, root, "info", "--workspace", reference) == 0
    shown = capsys.readouterr().out
    assert shown.startswith(f"workspace  kit\npublisher  @{ALICE}/kit\n")
    assert "\nmember     kit/alpha " in shown
    assert ("\ngrant      active\n" in shown) == (not reference.startswith("@"))
    for refused in (
        ("--workspace", "kit@9.0.0"),
        ("--workspace", "absent"),
        ("kit/alpha", "--workspace", "kit"),
        (),
    ):
        assert _command(monkeypatch, root, "info", *refused) != 0


def test_a_member_is_locked_and_built_from_its_listing(
    network: FakeNetwork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit = Kit(network, tmp_path)
    kit.publish("alpha", checked=cache_at(tmp_path))
    kit.release("0.1.0", alpha=ONE)
    _grant(network, "kit", KIT_URI)
    root = _app(tmp_path, OFFICIAL)
    workspace = Workspace(root)
    lock = workspace.lock()
    assert [item.package for item in lock.listings] == [package_uri(ALICE, ALPHA)]
    assert parse_lockfile((root / "qvr.lock").read_text()) == lock
    assert _command(monkeypatch, root, "update", "tools/alpha", "--dry-run") != 0
    assert _command(monkeypatch, root, "update", "kit/alpha", "--dry-run") == 0
    assert _command(monkeypatch, root, "fetch") == 0
    assert _command(monkeypatch, root, "build", "--offline") == 0
    unlisted = lock.with_(listings=())
    (root / "qvr.lock").write_text(render_lockfile(unlisted))
    assert _command(monkeypatch, root, "build", "--offline") != 0
    (root / "qvr.lock").write_text(render_lockfile(lock))
    assert _command(monkeypatch, root, "build", "--offline") == 0
