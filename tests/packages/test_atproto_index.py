"""Packages and indexes as atproto records: publishing, granting, resolving, locking.

A fake network of PDSes (an ``httpx.MockTransport``) stands in for three
accounts, so the records go through lairs' real XRPC clients: alice and bob
publish packages into their own repositories, and the index account grants
names to them. Dependents reach a package through a grant or by its
publisher's handle, and resolve, lock, and build from the records.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
import sys
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

import httpx  # noqa: E402
from lairs._aturi import is_valid_rkey  # noqa: E402
from lairs.atproto import Session  # noqa: E402

from quivers.cli import main  # noqa: E402
from quivers.packages import atindex, atrepo  # noqa: E402
from quivers.packages._atproto_transport import PdsRepository  # noqa: E402
from quivers.packages.atindex import (  # noqa: E402
    AtprotoIndex,
    Grant,
    PublishedPackage,
    Publisher,
    entry_record,
    grant_record,
    package_record,
    parse_grant,
    parse_record,
    record_key,
)
from quivers.packages.atnames import (  # noqa: E402
    COLLECTION,
    ENTRY_COLLECTION,
    GRANT_STATUSES,
    METADATA_COLLECTION,
    PACKAGE_COLLECTION,
    grant_status,
    is_actor,
    package_uri,
    parse_package_reference,
    split_package_uri,
)
from quivers.packages.atrepo import (  # noqa: E402
    JsonObject,
    JsonValue,
    actor_of,
)
from quivers.packages.bump import BumpError  # noqa: E402
from quivers.packages.git import GitCache  # noqa: E402
from quivers.packages.index import (  # noqa: E402
    IndexEntry,
    IndexRequirement,
    PackageIndexError,
)
from quivers.packages.lockfile import (  # noqa: E402
    LockedData,
    LockedGrant,
    LockedHandle,
    LockedModule,
    LockedPackage,
    Lockfile,
    LockfileError,
    parse_lockfile,
    read_lockfile,
    render_lockfile,
)
from quivers.packages.metadata import write_package_metadata  # noqa: E402
from quivers.packages.release import ReleaseError, grant, publish_record  # noqa: E402
from quivers.packages.resolve import Resolution, ResolutionError  # noqa: E402
from quivers.packages.versions import Version  # noqa: E402
from quivers.packages.workspace import (  # noqa: E402
    BuiltModule,
    PackageError,
    Workspace,
)

from tests.packages._lexicons import (  # noqa: E402
    assert_valid,
    content_cid,
    definitions,
)
from tests.packages._network import (  # noqa: E402
    ALICE,
    BOB,
    ENDPOINT,
    INDEX,
    INDEX_DID,
    FakeNetwork,
    fake_network,
)
from tests.packages._support import (  # noqa: E402
    LIBRARY,
    as_released_compiler,
    bare_clone,
    cache_at,
    commit_all,
    git,
    package_manifest,
    push,
    write_package,
)

WORLDS_URI = f"at://{ALICE}/{PACKAGE_COLLECTION}/worlds"
BOB_WORLDS_URI = f"at://{BOB}/{PACKAGE_COLLECTION}/worlds"

WORLDS = """export define weight(n : Int) : Real !{} =
    return 0.25
"""

WORLDS_WIDER = """export define weight(n : Int) : Real !{} =
    return 0.25

export define bias() : Real !{} =
    return 0.5
"""

RUN = """import worlds.boolean as W

define main() : Real !{} =
    let w <- W.weight(3)
    return w
"""

LIB = RUN.replace("define main", "export define main")

THROUGH_INDEX = 'worlds = { version = "1.0.0", index = "main" }\n'
BY_HANDLE = 'worlds = { version = "1.0.0", package = "@alice.test/worlds" }\n'


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeNetwork]:
    yield from fake_network(monkeypatch, tmp_path)


def _release(
    tmp_path: Path,
    name: str,
    version: str,
    sources: dict[str, str],
    *,
    label: str = "",
    modules: tuple[str, ...] = (),
    dependencies: str = "",
    indexes: str = "",
    data: dict[str, str] | None = None,
) -> str:
    working = tmp_path / f"{label or name}-src"
    bare = tmp_path / f"{label or name}.git"
    table = "".join(
        f'{entry} = {{ path = "data/{entry}.csv" }}\n' for entry in data or {}
    )
    write_package(
        working,
        package_manifest(
            name,
            version,
            dependencies,
            indexes,
            modules=modules,
            extra=f"[data]\n{table}" if table else "",
        ),
        sources,
    )
    for entry, content in (data or {}).items():
        path = working / "data" / f"{entry}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    commit_all(working, f"{name} {version}", tag=f"v{version}")
    if bare.exists():
        push(working, bare)
        return bare.resolve().as_uri()

    return bare_clone(working, bare)


def _publish_worlds(
    network: FakeNetwork,
    tmp_path: Path,
    version: str = "1.0.0",
    source: str = WORLDS,
    *,
    publisher: str = ALICE,
    data: dict[str, str] | None = None,
) -> tuple[IndexEntry, str]:
    url = _release(
        tmp_path,
        "worlds",
        version,
        {"worlds.boolean": source},
        label=f"worlds-{publisher.rsplit(':', 1)[-1]}",
        modules=("worlds.boolean",),
        data=data,
    )
    return publish_record(
        f"at://{publisher}",
        url,
        f"v{version}",
        cache_at(tmp_path, "publisher"),
        repository=network.repository(publisher),
    )


def _grant(network: FakeNetwork, reference: str, status: str = "active") -> str:
    _record, uri = grant(
        INDEX,
        reference,
        status=grant_status(status),
        repository=network.repository(INDEX_DID),
    )
    return uri


def _app(tmp_path: Path, dependencies: str, *, directory: str = "app") -> Path:
    return write_package(
        tmp_path / directory,
        package_manifest(
            "app",
            "0.1.0",
            dependencies,
            f'main = "{INDEX}"\n',
            modules=("app.run",),
        ),
        {"app.run": RUN},
    )


def _publish_discourse(network: FakeNetwork, tmp_path: Path) -> IndexEntry:
    url = _release(
        tmp_path,
        "discourse",
        "0.1.0",
        {"discourse.lib": LIB},
        modules=("discourse.lib",),
        dependencies=THROUGH_INDEX,
        indexes=f'main = "{INDEX}"\n',
    )
    entry, _uri = publish_record(
        f"at://{BOB}",
        url,
        "v0.1.0",
        cache_at(tmp_path, "publisher"),
        repository=network.repository(BOB),
    )
    return entry


_DATA = (
    LockedData(name="norms", source="file", location="data/norms.csv", blake3="7c2e"),
    LockedData(
        name="reading",
        source="layers",
        location="data/reading",
        blake3="b3a1",
        uri="at://did:web:example.org/pub.layers.corpus.corpus/reading",
        revision="c0ffee" * 10,
        schema="5c4e",
        records=10,
    ),
)

_WORLDS_PACKAGE = PublishedPackage(
    name="worlds",
    uri=WORLDS_URI,
    cid=content_cid({"package": "worlds"}),
    source="https://example.org/w.git",
)

_LOGIC = IndexRequirement(
    name="logic", minimum=Version.parse("1.0.0"), package=package_uri(BOB, "logic")
)


def test_package_references_and_uris_name_a_publisher_and_a_package() -> None:
    assert parse_package_reference("@alice.test/worlds") == ("alice.test", "worlds")
    assert parse_package_reference(f"@{ALICE}/worlds") == (ALICE, "worlds")
    for bad in ("alice.test/worlds", "@alice/worlds", "@alice.test/Worlds", "@/w"):
        with pytest.raises(ValueError, match="not a package reference"):
            parse_package_reference(bad)
    assert package_uri(ALICE, "worlds") == WORLDS_URI
    assert split_package_uri(WORLDS_URI) == (ALICE, "worlds")
    for bad in (
        f"at://alice.test/{PACKAGE_COLLECTION}/worlds",
        f"at://{ALICE}/{COLLECTION}/worlds",
        f"at://{ALICE}/{PACKAGE_COLLECTION}/Worlds",
    ):
        with pytest.raises(ValueError, match="not a package's AT-URI"):
            split_package_uri(bad)
    assert actor_of(f"at://{ALICE}") == ALICE
    assert actor_of("at://alice.test/") == "alice.test"
    with pytest.raises(PackageIndexError, match="naming the account alone"):
        actor_of(f"at://alice.test/{COLLECTION}")
    with pytest.raises(PackageIndexError, match="not an at:// URL"):
        actor_of("https://example.org/index.git")
    assert is_actor("index.test") and not is_actor("index")


def test_a_version_record_round_trips_an_entry_naming_dependencies_by_uri() -> None:
    entry = IndexEntry(
        name="worlds",
        version=Version.parse("1.2.0"),
        url="https://example.org/worlds.git",
        commit="3f0c" * 10,
        dependencies=(_LOGIC,),
        modules=(LockedModule(path="worlds.boolean", core="9a1f", interface="51c0"),),
        data=_DATA,
    )
    value = entry_record(entry, package=_WORLDS_PACKAGE)
    assert value["$type"] == COLLECTION
    assert value["package"] == {"uri": WORLDS_URI, "cid": _WORLDS_PACKAGE.cid}
    assert parse_record(value, where="t", package=WORLDS_URI) == entry
    with pytest.raises(PackageIndexError, match="belongs to .*worlds, not to"):
        parse_record(value, where="t", package=BOB_WORLDS_URI)
    dependencies = value["dependencies"]
    assert isinstance(dependencies, list) and isinstance(dependencies[0], dict)
    dependency = dependencies[0]
    renamed: list[JsonValue] = [{**dependency, "name": "logics"}]
    with pytest.raises(PackageIndexError, match="by its own name"):
        parse_record({**value, "dependencies": renamed}, where="t", package=WORLDS_URI)
    by_handle: list[JsonValue] = [
        {**dependency, "package": f"at://bob.test/{PACKAGE_COLLECTION}/logic"}
    ]
    with pytest.raises(PackageIndexError, match="not a package's AT-URI"):
        parse_record(
            {**value, "dependencies": by_handle}, where="t", package=WORLDS_URI
        )
    pins = value["data"]
    assert isinstance(pins, list)
    file_pin, layers_pin = pins
    assert isinstance(file_pin, dict) and isinstance(layers_pin, dict)
    assert set(file_pin) == {"name", "source", "location", "blake3"}
    with pytest.raises(PackageIndexError, match="data norms: source 'disk'"):
        parse_record(
            {**value, "data": [{**file_pin, "source": "disk"}]},
            where="t",
            package=WORLDS_URI,
        )
    with pytest.raises(PackageIndexError, match="data reading: records must be"):
        parse_record(
            {**value, "data": [{**layers_pin, "records": -1}]},
            where="t",
            package=WORLDS_URI,
        )
    with pytest.raises(PackageIndexError, match="must be a string"):
        parse_record({**value, "commit": 3}, where="t", package=WORLDS_URI)
    unnamed = entry.with_(dependencies=(_LOGIC.with_(package=""),))
    with pytest.raises(PackageIndexError, match="without its package's AT-URI"):
        entry_record(unnamed, package=_WORLDS_PACKAGE)
    assert record_key("worlds", entry.version) == "worlds:1.2.0"
    assert is_valid_rkey(record_key("my_pkg2", entry.version))


def test_a_grant_gives_a_package_its_own_name() -> None:
    granted = Grant(name="worlds", package=WORLDS_URI, status="deprecated")
    value = grant_record(granted)
    assert value["$type"] == ENTRY_COLLECTION
    assert parse_grant(value, where="t") == granted
    with pytest.raises(PackageIndexError, match="grants planets to"):
        parse_grant({**value, "name": "planets"}, where="t")
    with pytest.raises(PackageIndexError, match="status 'retired' is not one of"):
        parse_grant({**value, "status": "retired"}, where="t")
    with pytest.raises(PackageIndexError, match="a app.bsky.feed.post record"):
        parse_grant({**value, "$type": "app.bsky.feed.post"}, where="t")


def test_publishing_writes_the_package_record_then_a_record_per_version(
    network: FakeNetwork, tmp_path: Path
) -> None:
    entry, uri = _publish_worlds(network, tmp_path)
    assert uri == f"at://{ALICE}/{COLLECTION}/worlds:1.0.0"
    assert sorted(network.records) == [
        (ALICE, PACKAGE_COLLECTION, "worlds"),
        (ALICE, COLLECTION, "worlds:1.0.0"),
    ]
    package = network.value(ALICE, PACKAGE_COLLECTION, "worlds")
    assert (package["name"], package["$type"]) == ("worlds", PACKAGE_COLLECTION)
    package_cid = network.cid(ALICE, PACKAGE_COLLECTION, "worlds")
    value = network.value(ALICE, COLLECTION, "worlds:1.0.0")
    assert value["package"] == {"uri": WORLDS_URI, "cid": package_cid}
    assert parse_record(value, where="t", package=WORLDS_URI) == entry
    _publish_worlds(network, tmp_path, "1.1.0", WORLDS_WIDER)
    assert network.cid(ALICE, PACKAGE_COLLECTION, "worlds") == package_cid
    publisher = Publisher.open("alice.test")
    assert publisher.did == ALICE
    assert publisher.versions("worlds") == (
        Version.parse("1.0.0"),
        Version.parse("1.1.0"),
    )
    published = publisher.version("worlds", Version.parse("1.1.0"))
    assert published.cid == network.cid(ALICE, COLLECTION, "worlds:1.1.0")


def test_publishing_refuses_a_published_version_and_an_understated_change(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _publish_worlds(network, tmp_path)
    with pytest.raises(ReleaseError, match=f"at://{ALICE} already publishes worlds"):
        publish_record(
            f"at://{ALICE}",
            (tmp_path / "worlds-alice.git").resolve().as_uri(),
            "v1.0.0",
            cache_at(tmp_path, "publisher"),
            repository=network.repository(ALICE),
        )
    with pytest.raises(BumpError):
        _publish_worlds(network, tmp_path, "1.0.1", WORLDS_WIDER)
    entry, _uri = _publish_worlds(network, tmp_path, "1.1.0", WORLDS_WIDER)
    assert entry.version == Version.parse("1.1.0")


def test_two_publishers_each_own_their_package_of_one_name(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _publish_worlds(network, tmp_path)
    _publish_worlds(network, tmp_path, publisher=BOB)
    assert Publisher.open(ALICE).versions("worlds") == (Version.parse("1.0.0"),)
    assert Publisher.open(BOB).versions("worlds") == (Version.parse("1.0.0"),)
    alice = Publisher.open(ALICE).package("worlds")
    bob = Publisher.open(BOB).package("worlds")
    assert alice is not None and bob is not None
    assert (alice.uri, bob.uri) == (WORLDS_URI, BOB_WORLDS_URI)


@pytest.mark.parametrize("dependencies", [THROUGH_INDEX, BY_HANDLE])
def test_a_package_resolves_locks_and_builds_through_a_grant_or_its_publisher(
    network: FakeNetwork, tmp_path: Path, dependencies: str
) -> None:
    _publish_worlds(network, tmp_path)
    _publish_worlds(network, tmp_path, "1.1.0", WORLDS_WIDER)
    _grant(network, "@alice.test/worlds")
    root = _app(tmp_path, dependencies)
    resolution = Workspace(root).resolve()
    worlds = resolution.package("worlds")
    assert worlds is not None
    assert (worlds.version, worlds.source, worlds.location) == (
        Version.parse("1.0.0"),
        "atproto",
        WORLDS_URI,
    )
    assert worlds.record == network.cid(ALICE, COLLECTION, "worlds:1.0.0")
    lock = Workspace(root).lock()
    assert lock == read_lockfile(root)
    locked = lock.package("worlds")
    assert locked is not None
    assert (locked.source, locked.location, locked.record) == (
        "atproto",
        WORLDS_URI,
        worlds.record,
    )
    assert not lock.indexes
    if dependencies == THROUGH_INDEX:
        assert lock.grants == (
            LockedGrant(index=INDEX, name="worlds", package=WORLDS_URI),
        )
        assert not lock.handles
    else:
        assert not lock.grants
        assert lock.handles == (LockedHandle(handle="alice.test", did=ALICE),)
    text = (root / "qvr.lock").read_text(encoding="utf-8")
    assert "lock-version = 5" in text and f'record = "{worlds.record}"' in text
    _lock, built = Workspace(root).build()
    assert "app.run" in [module.path for module in built]
    rebuilt = Workspace(root).locked_build(lock).package("worlds")
    assert rebuilt is not None
    assert (rebuilt.source, rebuilt.record) == ("atproto", worlds.record)


def test_fast_atproto_lock_reuses_published_pins_and_replays_offline(
    network: FakeNetwork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _publish_worlds(network, tmp_path)
    root = _app(tmp_path, BY_HANDLE)
    workspace = Workspace(root)
    reference = workspace.lock()
    lockfile = root / "qvr.lock"
    original = lockfile.read_bytes()

    with monkeypatch.context() as patch:
        build_module = Workspace.build_module

        def own_module(
            self: Workspace, module: str, resolution: Resolution
        ) -> BuiltModule:
            if not module.startswith("app."):
                pytest.fail(f"a lock should not compile the published {module}")
            return build_module(self, module, resolution)

        patch.setattr(Workspace, "build_module", own_module)
        assert workspace.lock(check=False, jobs=2) == reference
        assert lockfile.read_bytes() == original
        workspace.fetch()

    def no_network(*_args: object, **_kwargs: object) -> None:
        pytest.fail("offline build must use cached records and sources")

    monkeypatch.setattr(atindex, "connect_repository", no_network)
    monkeypatch.setattr(GitCache, "fetch", no_network)
    locked, built = workspace.build(offline=True)
    assert locked == reference
    assert [module.path for module in built] == ["app.run"]


def test_an_index_that_grants_no_such_name_is_refused(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _publish_worlds(network, tmp_path)
    with pytest.raises(
        ResolutionError, match=r"app depends on worlds, but index main .* grants no"
    ):
        Workspace(_app(tmp_path, THROUGH_INDEX)).resolve()


def test_two_publishers_of_one_name_in_one_build_are_refused_naming_both(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _publish_worlds(network, tmp_path)
    _publish_worlds(network, tmp_path, publisher=BOB)
    _grant(network, "@alice.test/worlds")
    write_package(
        tmp_path / "helper",
        package_manifest(
            "helper",
            "0.1.0",
            'worlds = { version = "1.0.0", package = "@bob.test/worlds" }\n',
            modules=("helper.lib",),
        ),
        {"helper.lib": LIB},
    )
    root = _app(tmp_path, THROUGH_INDEX + 'helper = { path = "../helper" }\n')
    with pytest.raises(ResolutionError) as refused:
        Workspace(root).resolve()
    message = str(refused.value)
    assert "worlds resolves to two packages" in message
    assert WORLDS_URI in message and BOB_WORLDS_URI in message
    assert "a build has one package named worlds" in message
    assert "helper 0.1.0" in message


def test_a_locked_build_keeps_its_package_when_a_grant_or_a_handle_moves(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _publish_worlds(network, tmp_path)
    _publish_worlds(network, tmp_path, publisher=BOB)
    _grant(network, "@alice.test/worlds")
    through_index = _app(tmp_path, THROUGH_INDEX)
    by_handle = _app(tmp_path, BY_HANDLE, directory="direct")
    Workspace(through_index).lock()
    Workspace(by_handle).lock()
    _grant(network, "@bob.test/worlds", "transferred")
    network.handles["alice.test"] = BOB
    for root in (through_index, by_handle):
        lock, _built = Workspace(root).build()
        locked = lock.package("worlds")
        assert locked is not None and locked.location == WORLDS_URI
        rebuilt = Workspace(root).locked_build(lock).package("worlds")
        assert rebuilt is not None and rebuilt.location == WORLDS_URI
    moved = Workspace(by_handle).lock()
    assert moved.handles == (LockedHandle(handle="alice.test", did=BOB),)
    worlds = moved.package("worlds")
    assert worlds is not None and worlds.location == BOB_WORLDS_URI
    monkeypatch.setattr(sys, "argv", ["qvr", "lock", "--package", str(through_index)])
    assert main() == 0
    out = capsys.readouterr().out
    assert f"locked grant worlds by {INDEX}: {BOB_WORLDS_URI} (transferred)" in out
    relocked = read_lockfile(through_index)
    assert relocked is not None
    assert relocked.grants == (
        LockedGrant(
            index=INDEX, name="worlds", package=BOB_WORLDS_URI, status="transferred"
        ),
    )


def test_a_locked_build_refuses_a_rewritten_version_record(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _publish_worlds(network, tmp_path)
    root = _app(tmp_path, BY_HANDLE)
    lock = Workspace(root).lock()
    value = network.value(ALICE, COLLECTION, "worlds:1.0.0")
    network.put(
        ALICE, COLLECTION, "worlds:1.0.0", {**value, "createdAt": "2030-01-01T00:00Z"}
    )
    with pytest.raises(PackageError, match="package-lock-stale.*worlds 1.0.0"):
        Workspace(root).build()
    with pytest.raises(PackageError, match="a published version never changes"):
        Workspace(root).locked_build(lock)
    network.put(ALICE, COLLECTION, "worlds:1.0.0", {**value, "commit": "f" * 40})
    with pytest.raises(PackageError, match="a published version never changes"):
        Workspace(root).locked_build(lock)


def test_a_record_whose_pins_disagree_with_its_source_is_refused(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _publish_worlds(network, tmp_path)
    value = network.value(ALICE, COLLECTION, "worlds:1.0.0")
    published = value["modules"]
    assert isinstance(published, list)
    modules: list[JsonValue] = [
        {**module, "core": "0" * 64} for module in published if isinstance(module, dict)
    ]
    assert len(modules) == len(published)
    network.put(ALICE, COLLECTION, "worlds:1.0.0", {**value, "modules": modules})
    with pytest.raises(PackageError, match="publishes core hash 0000"):
        Workspace(_app(tmp_path, BY_HANDLE)).lock()


def test_a_published_version_names_its_dependencies_by_their_packages_uris(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _publish_worlds(network, tmp_path)
    _grant(network, "@alice.test/worlds")
    entry = _publish_discourse(network, tmp_path)
    assert entry.dependencies == (
        IndexRequirement(
            name="worlds", minimum=Version.parse("1.0.0"), package=WORLDS_URI
        ),
    )
    _publish_worlds(network, tmp_path, publisher=BOB)
    _grant(network, "@bob.test/worlds", "transferred")
    root = write_package(
        tmp_path / "reader",
        package_manifest(
            "reader",
            "0.1.0",
            'discourse = { version = "0.1.0", package = "@bob.test/discourse" }\n',
            modules=("reader.lib",),
        ),
        {"reader.lib": LIBRARY.format(value=1.0)},
    )
    lock = Workspace(root).lock()
    worlds = lock.package("worlds")
    assert worlds is not None and worlds.location == WORLDS_URI
    assert not lock.grants


@pytest.mark.parametrize(
    ("dependencies", "indexes", "refusal"),
    [
        (
            THROUGH_INDEX,
            'main = "https://example.org/index.git"\n',
            "from the git index https://example.org/index.git",
        ),
        ('worlds = { path = "../worlds" }\n', "", "through path"),
    ],
)
def test_a_version_record_depends_only_on_atproto_packages(
    network: FakeNetwork,
    tmp_path: Path,
    dependencies: str,
    indexes: str,
    refusal: str,
) -> None:
    url = _release(
        tmp_path,
        "discourse",
        "0.1.0",
        {"discourse.lib": LIB},
        modules=("discourse.lib",),
        dependencies=dependencies,
        indexes=indexes,
    )
    with pytest.raises(ReleaseError, match=refusal):
        publish_record(
            f"at://{BOB}",
            url,
            "v0.1.0",
            cache_at(tmp_path, "publisher"),
            repository=network.repository(BOB),
        )


def test_granting_needs_a_published_package_and_replaces_the_name(
    network: FakeNetwork, tmp_path: Path
) -> None:
    with pytest.raises(ReleaseError, match="is not published"):
        _grant(network, "@alice.test/worlds")
    _publish_worlds(network, tmp_path)
    uri = _grant(network, "@alice.test/worlds")
    assert uri == f"at://{INDEX_DID}/{ENTRY_COLLECTION}/worlds"
    index = AtprotoIndex.open("main", INDEX)
    assert index.grant("worlds") == Grant(name="worlds", package=WORLDS_URI)
    _grant(network, "@alice.test/worlds", "deprecated")
    assert index.grant("worlds").status == "deprecated"
    with pytest.raises(PackageIndexError, match="grants no planets"):
        index.grant("planets")
    with pytest.raises(ReleaseError, match="not a package reference"):
        _grant(network, "alice.test/worlds")


def test_listing_pages_through_every_version(
    network: FakeNetwork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("lairs.atproto.pds.DEFAULT_PAGE_SIZE", 1)
    for version in ("1.0.0", "1.1.0", "2.0.0"):
        network.put(
            ALICE,
            COLLECTION,
            f"worlds:{version}",
            entry_record(
                IndexEntry(
                    name="worlds",
                    version=Version.parse(version),
                    url="https://example.org/x.git",
                    commit="0" * 40,
                ),
                package=_WORLDS_PACKAGE,
            ),
        )
    assert [item.render() for item in Publisher.open(ALICE).versions("worlds")] == [
        "1.0.0",
        "1.1.0",
        "2.0.0",
    ]
    assert set(network.page_size_seen) == {1}


def test_a_lockfile_round_trips_atproto_packages_grants_and_handles() -> None:
    lock = Lockfile(
        root="app",
        dependencies=("std", "worlds"),
        packages=(
            LockedPackage(
                name="worlds",
                version=Version.parse("1.0.0"),
                source="atproto",
                location=WORLDS_URI,
                commit="a" * 40,
                record="bafyversion",
                dependencies=("std",),
            ),
        ),
        grants=(LockedGrant(index=INDEX, name="worlds", package=WORLDS_URI),),
        handles=(LockedHandle(handle="alice.test", did=ALICE),),
    )
    text = render_lockfile(lock)
    assert text.splitlines()[1] == "lock-version = 2"
    assert parse_lockfile(text) == lock
    with pytest.raises(LockfileError, match="pins no data and no atproto"):
        parse_lockfile(text.replace("lock-version = 2", "lock-version = 1"))
    with pytest.raises(LockfileError, match="status 'retired'"):
        parse_lockfile(text.replace('status = "active"', 'status = "retired"'))
    with pytest.raises(LockfileError, match="records its version record's CID"):
        parse_lockfile(text.replace('record = "bafyversion"\n', ""))


@pytest.mark.parametrize(
    ("name", "missing"),
    [
        ("lairs", True),
        ("lairs.atproto", True),
        ("httpx", True),
        ("quivers.packages.atrepo", False),
        ("lairsx", False),
        (None, False),
    ],
)
def test_only_the_layers_extra_counts_as_a_missing_transport(
    name: str | None, missing: bool
) -> None:
    error = ModuleNotFoundError(f"No module named {name!r}", name=name)
    assert atindex._transport_missing(error) is missing


def test_lairs_is_required_only_for_atproto_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    absent = ModuleNotFoundError("No module named 'lairs'", name="lairs")
    monkeypatch.setattr(atindex, "_TRANSPORT_UNAVAILABLE", absent)
    monkeypatch.setattr(atindex, "_open_repository", None)
    monkeypatch.setattr(atindex, "_open_owned_repository", None)
    with pytest.raises(PackageIndexError, match="need lairs") as reading:
        atindex.connect_repository(INDEX)
    assert reading.value.__cause__ is absent
    with pytest.raises(PackageIndexError, match="need lairs") as writing:
        atindex.connect_owned_repository(INDEX)
    assert writing.value.__cause__ is absent
    write_package(
        tmp_path / "plain",
        package_manifest("plain", "0.1.0"),
        {"plain.lib": LIBRARY.format(value=1.0)},
    )
    assert Workspace(tmp_path / "plain").resolve().root.name == "plain"


def test_qvr_publish_and_qvr_grant_write_records(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = _release(
        tmp_path,
        "worlds",
        "1.0.0",
        {"worlds.boolean": WORLDS},
        modules=("worlds.boolean",),
    )
    monkeypatch.setattr(
        "quivers.packages.release.connect_owned_repository",
        lambda target: network.repository(actor_of(target)),
    )
    as_released_compiler(monkeypatch)
    arguments = ["publish", "at://alice.test", "--git", url, "--rev", "v1.0.0"]
    arguments += ["--cache", str(tmp_path / "cli-cache")]
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    assert main() == 0
    assert f"to at://{ALICE}/{COLLECTION}/worlds:1.0.0" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    assert main() == 1
    assert "already publishes worlds 1.0.0" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["qvr", "grant", INDEX, "@alice.test/worlds"])
    assert main() == 0
    assert f"granted worlds to {WORLDS_URI} (active)" in capsys.readouterr().out
    assert (INDEX_DID, ENTRY_COLLECTION, "worlds") in network.records
    granting = ["qvr", "grant", INDEX, "@alice.test/worlds", "--status", "retired"]
    monkeypatch.setattr(sys, "argv", granting)
    assert main() == 2
    assert "--status: status 'retired' is not one of" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["qvr", "grant", INDEX, "@bob.test/worlds"])
    assert main() == 1
    assert "@bob.test/worlds is not published" in capsys.readouterr().err


def test_writing_needs_the_account_that_owns_the_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def login(identifier: str, password: str) -> Session:
        return Session(
            did=BOB,
            pds_endpoint=ENDPOINT,
            access_jwt="a",
            refresh_jwt="r",
            handle="bob.test",
            password=password,
        )

    monkeypatch.setattr("quivers.packages._atproto_transport.login", login)
    monkeypatch.setenv(atrepo.IDENTIFIER_VARIABLE, "bob.test")
    monkeypatch.setenv(atrepo.PASSWORD_VARIABLE, "app-password")
    with pytest.raises(PackageIndexError, match="not the signed-in account"):
        atindex.connect_owned_repository("at://alice.test")
    repository = atindex.connect_owned_repository("at://bob.test")
    assert repository.did == BOB


def test_records_validate_against_lexicons() -> None:
    entry = IndexEntry(
        name="worlds",
        version=Version.parse("1.0.0"),
        url="https://example.org/worlds.git",
        commit="0" * 40,
        dependencies=(_LOGIC,),
        data=_DATA,
        quivers=">=0.86,<1",
    )
    value = entry_record(entry, package=_WORLDS_PACKAGE)
    assert parse_record(value, where="version", package=WORLDS_URI) == entry
    assert value["dependencies"] and value["data"]
    assert_valid(COLLECTION, value)
    assert (
        package_record("worlds", "https://example.org/w.git")["registry"]
        == "https://quivers.dev/packages/"
    )
    assert_valid(
        PACKAGE_COLLECTION, package_record("worlds", "https://example.org/w.git")
    )
    assert_valid(
        ENTRY_COLLECTION, grant_record(Grant(name="worlds", package=WORLDS_URI))
    )
    entry_definition = definitions(ENTRY_COLLECTION)["main"]
    assert isinstance(entry_definition, dict)
    entry_definition = entry_definition["record"]
    assert isinstance(entry_definition, dict)
    properties = entry_definition["properties"]
    assert isinstance(properties, dict) and isinstance(properties["status"], dict)
    assert properties["status"]["knownValues"] == list(GRANT_STATUSES)


def test_a_record_carries_its_data_pins_into_dependents_lockfiles(
    network: FakeNetwork, tmp_path: Path
) -> None:
    entry, _uri = _publish_worlds(
        network, tmp_path, data={"norms": "word,rt\nthe,312\n"}
    )
    [pin] = entry.data
    assert (pin.name, pin.location) == ("norms", "data/norms.csv")
    root = _app(tmp_path, BY_HANDLE)
    lock = Workspace(root).lock()
    locked = lock.package("worlds")
    assert locked is not None and locked.data == entry.data
    value = network.value(ALICE, COLLECTION, "worlds:1.0.0")
    pins = value["data"]
    assert isinstance(pins, list) and isinstance(pins[0], dict)
    rewritten: list[JsonValue] = [{**pins[0], "blake3": "f" * 64}]
    network.put(ALICE, COLLECTION, "worlds:1.0.0", {**value, "data": rewritten})
    with pytest.raises(PackageError, match="a published version never changes"):
        Workspace(root).locked_build(lock)
    with pytest.raises(PackageError, match="package-data-mismatch"):
        Workspace(root).lock()


def test_default_registry_can_find_update_and_yank_a_published_version(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from quivers.packages.atnames import YANK_COLLECTION
    from quivers.packages.manifest import DEFAULT_INDEX_URL

    assert DEFAULT_INDEX_URL == "at://did:plc:f5ikyd5ukm7tugfwrqb5mbpq"
    monkeypatch.setattr(
        atindex,
        "connect_repository",
        lambda url: network.repository(
            INDEX_DID if url == DEFAULT_INDEX_URL else actor_of(url)
        ),
    )
    monkeypatch.setattr(
        "quivers.cli.packages.connect_owned_repository",
        lambda url: network.repository(ALICE),
    )
    _publish_worlds(network, tmp_path)
    _grant(network, "@alice.test/worlds")
    root = _app(tmp_path, 'worlds = "1.0.0"\n')
    manifest = root / "qvr.toml"
    manifest.write_text(manifest.read_text().split("[indexes]")[0])
    monkeypatch.chdir(root)
    assert main(["lock"]) == 0

    url = _release(
        tmp_path,
        "worlds",
        "1.1.0",
        {"worlds.boolean": WORLDS_WIDER},
        label="worlds-alice",
        modules=("worlds.boolean",),
    )
    monkeypatch.setattr(
        "quivers.packages.release.connect_owned_repository",
        lambda target: network.repository(ALICE),
    )
    source = tmp_path / "worlds-alice-src"
    git(source, "remote", "add", "origin", url)
    monkeypatch.chdir(source)
    docs = "https://docs.example.org/worlds/1.1.0/"
    as_released_compiler(monkeypatch)
    assert main(["publish", "--docs", docs, "--dry-run"]) == 0
    assert (ALICE, COLLECTION, "worlds:1.1.0") not in network.records
    assert main(["publish", "--docs", docs]) == 0

    monkeypatch.chdir(root)
    capsys.readouterr()
    assert main(["search", "world"]) == 0
    assert "worlds 1.1.0" in capsys.readouterr().out
    assert main(["docs", "worlds@1.1.0"]) == 0
    assert capsys.readouterr().out.strip() == docs
    before_update = (root / "qvr.lock").read_text()
    assert main(["update", "worlds", "--dry-run"]) == 0
    assert "update worlds 1.0.0 -> 1.1.0" in capsys.readouterr().out
    assert (root / "qvr.lock").read_text() == before_update
    assert main(["update", "worlds"]) == 0
    lock = (root / "qvr.lock").read_text()
    assert 'version = "1.1.0"' in lock
    cid = network.cid(ALICE, COLLECTION, "worlds:1.1.0")
    assert main(["yank", "worlds@1.1.0"]) == 0
    assert_valid(YANK_COLLECTION, network.value(ALICE, YANK_COLLECTION, "worlds:1.1.0"))
    assert network.cid(ALICE, COLLECTION, "worlds:1.1.0") == cid
    assert main(["build"]) == 0
    assert (root / "qvr.lock").read_text() == lock
    capsys.readouterr()
    assert main(["search", "world"]) == 0
    assert "worlds 1.0.0" in capsys.readouterr().out
    assert main(["docs", "worlds@1.1.0"]) == 0
    assert capsys.readouterr().out.strip() == docs
    assert main(["info", "worlds@1.1.0"]) == 0
    info = capsys.readouterr().out
    assert "yanked     1.1.0" in info
    assert "grant      active" in info
    assert f"publisher  @{ALICE}/worlds" in info
    assert f"docs       {docs}" in info
    assert main(["yank", "worlds@1.1.0", "--undo"]) == 0
    assert Publisher.open(ALICE).available("worlds")[-1] == Version.parse("1.1.0")


def test_login_saves_tokens_without_the_app_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from quivers.packages.atindex import save_publisher_login

    target = tmp_path / "auth.json"
    monkeypatch.setenv("LAIRS_AUTH_FILE", str(target))
    monkeypatch.delenv(atrepo.IDENTIFIER_VARIABLE, raising=False)
    monkeypatch.delenv(atrepo.PASSWORD_VARIABLE, raising=False)

    def login(identifier: str, password: str) -> Session:
        assert identifier == "alice.test"
        return Session(
            did=ALICE,
            pds_endpoint=ENDPOINT,
            handle="alice.test",
            access_jwt="access",
            refresh_jwt="refresh",
            password=password,
        )

    monkeypatch.setattr("quivers.packages._atproto_transport.login", login)
    assert save_publisher_login("alice.test", "synthetic-app-password") == ALICE
    assert "synthetic-app-password" not in target.read_text()
    assert target.stat().st_mode & 0o777 == 0o600
    assert atindex.connect_owned_repository().did == ALICE
    assert main(["whoami"]) == 0
    who = capsys.readouterr().out
    assert f"alice.test {ALICE}" in who and "saved session" in who
    assert "refresh" not in who
    assert main(["logout"]) == 0
    assert not target.exists()
    assert main(["whoami"]) == 1
    assert "no publisher is signed in" in capsys.readouterr().err


def test_a_fresh_lock_replaces_a_yanked_minimum_but_the_old_lock_builds(
    network: FakeNetwork, tmp_path: Path
) -> None:
    _publish_worlds(network, tmp_path)
    workspace = Workspace(_app(tmp_path, BY_HANDLE))
    original = workspace.lock()
    publisher = Publisher(network.repository(ALICE))
    publisher.yank("worlds", Version.parse("1.0.0"), yanked=True)
    assert workspace.build()[0] == original
    with pytest.raises(ResolutionError, match=r"1\.0\.0.*is yanked"):
        workspace.lock()
    assert workspace.build()[0] == original

    _publish_worlds(network, tmp_path, "1.1.0", WORLDS_WIDER)
    replacement = workspace.lock()
    pin = replacement.package("worlds")
    assert pin is not None and pin.version.render() == "1.1.0"
    publisher = Publisher(network.repository(ALICE))
    publisher.yank("worlds", Version.parse("1.0.0"), yanked=False)
    assert workspace.build()[0] == replacement


def test_offline_build_replays_publisher_records_and_checks_manifest(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from quivers.packages.git import GitCache

    _publish_worlds(network, tmp_path)
    _publish_worlds(network, tmp_path, "1.1.0", WORLDS_WIDER)
    root = _app(tmp_path, BY_HANDLE)
    monkeypatch.chdir(root)
    assert main(["lock"]) == 0
    assert main(["update", "worlds"]) == 0
    path = root / "qvr.lock"
    locked = path.read_bytes()
    assert main(["build", "--offline"]) == 1
    assert "worlds:1.0.0 is missing from the release cache" in capsys.readouterr().err
    assert main(["fetch"]) == 0

    def no_network(*args: object) -> None:
        pytest.fail("an offline build attempted a network operation")

    monkeypatch.setattr(atindex, "connect_repository", no_network)
    monkeypatch.setattr(GitCache, "fetch", no_network)
    assert main(["build", "--offline"]) == 0
    assert path.read_bytes() == locked
    manifest = root / "qvr.toml"
    manifest.write_text(manifest.read_text().replace("alice.test", "bob.test"))
    assert main(["build", "--offline"]) == 1
    assert "has no DID pin for bob.test" in capsys.readouterr().err


def test_request_grant_and_notify_maintainers(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from unittest.mock import patch
    from lairs._aturi import is_tid
    from quivers.packages._grant_requests import REQUEST

    monkeypatch.setattr(
        atindex,
        "connect_owned_repository",
        lambda url=None: network.repository(actor_of(url) if url else ALICE),
    )
    monkeypatch.setattr(
        sys, "argv", ["qvr", "request-grant", "worlds", "--index", INDEX]
    )
    assert main() == 1
    assert "needs an available release" in capsys.readouterr().err
    _publish_worlds(network, tmp_path)
    assert main() == 0
    [key] = [key for key in network.records if key[1] == REQUEST]
    request = network.value(*key)
    assert_valid(REQUEST, request)
    assert request["index"] == INDEX_DID
    assert request["package"] == {
        "uri": WORLDS_URI,
        "cid": network.cid(ALICE, PACKAGE_COLLECTION, "worlds"),
    }
    assert main() == 0
    assert request == network.value(*key)
    assert (INDEX_DID, ENTRY_COLLECTION, "worlds") not in network.records

    state = tmp_path / "reviews.sqlite"
    args = [
        "qvr",
        "notify-grants",
        "--index",
        INDEX,
        "--publisher",
        ALICE,
        "--state",
        str(state),
        "--email",
        "grants@quivers.dev",
        "--mention",
        "index.test",
        "--bot",
        "at://bob.test",
    ]
    monkeypatch.setattr(sys, "argv", [*args, "--dry-run"])
    assert main() == 0
    assert f"pending @{ALICE}/worlds 1.0.0" in capsys.readouterr().out
    assert not state.exists()
    monkeypatch.setenv("QVR_SMTP_HOST", "mail.test")
    monkeypatch.setenv("QVR_SMTP_FROM", "registry@quivers.dev")
    monkeypatch.setenv("QVR_SMTP_USERNAME", "registry")
    monkeypatch.setenv("QVR_SMTP_PASSWORD", "test-password")
    monkeypatch.setattr(sys, "argv", args)
    with patch("smtplib.SMTP_SSL") as tls:
        smtp = tls.return_value.__enter__.return_value
        smtp.send_message.side_effect = [OSError("test-password"), None]
        assert main() == 1
        assert "test-password" not in capsys.readouterr().err
        [post] = [k for k in network.records if k[1] == "app.bsky.feed.post"]
        assert post[0] == BOB and is_tid(post[2])
        value = network.value(*post)
        assert value["text"].startswith(f"@index.test Please review @{ALICE}/worlds")
        assert value["facets"][0]["features"][0] == {
            "$type": "app.bsky.richtext.facet#mention",
            "did": INDEX_DID,
        }
        assert value["facets"][0]["index"] == {
            "byteStart": 0,
            "byteEnd": len("@index.test"),
        }
        assert main() == main() == 0
        assert smtp.send_message.call_count == 2
        smtp.login.assert_called_with("registry", "test-password")
        first, second = [call.args[0] for call in smtp.send_message.call_args_list]
        assert first["Message-ID"] == second["Message-ID"]
        assert str(second["To"]) == "grants@quivers.dev"
        assert f"qvr grant at://{INDEX_DID} @{ALICE}/worlds" in second.get_content()
        assert [k for k in network.records if k[1] == "app.bsky.feed.post"] == [post]
        _grant(network, "@alice.test/worlds")
        monkeypatch.setattr(sys, "argv", [*args, "--email", "another@test.example"])
        assert main() == 0
        assert smtp.send_message.call_count == 2


def test_review_queue_verifies_ownership_identity_and_availability(
    network: FakeNetwork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quivers.packages._grant_requests import REQUEST, pending_reviews, request_grant

    _publish_worlds(network, tmp_path)
    owner = network.repository(ALICE)
    index = network.repository(INDEX_DID)
    monkeypatch.setattr(atindex, "connect_owned_repository", lambda: owner)
    uri = request_grant(INDEX, "worlds")
    key = uri.rsplit("/", 1)[-1]
    record = network.value(ALICE, REQUEST, key)
    network.put(BOB, REQUEST, key, record)
    assert not list(pending_reviews(index, network.repository(BOB)))
    assert not list(pending_reviews(network.repository(BOB), owner))
    for changed in (
        {"package": {"uri": WORLDS_URI, "cid": "stale"}},
        {"createdAt": "invalid"},
        {"package": False},
    ):
        network.put(ALICE, REQUEST, key, {**record, **changed})
        assert not list(pending_reviews(index, owner))
    network.put(ALICE, REQUEST, key, record)
    assert len(list(pending_reviews(index, owner))) == 1
    Publisher(owner).yank("worlds", Version.parse("1.0.0"), yanked=True)
    assert not list(pending_reviews(index, owner))


def test_scan_grant_requests_follows_relay_cursors_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quivers.packages._grant_discovery import discover
    from quivers.packages._grant_requests import REQUEST

    def page(
        client: httpx.Client, url: str, *, params: dict[str, str]
    ) -> httpx.Response:
        assert url.endswith("/xrpc/com.atproto.sync.listReposByCollection")
        assert params["collection"] == REQUEST
        data = {"repos": [{"did": ALICE}], "cursor": "next"}
        if "cursor" in params:
            assert params["cursor"] == "next"
            data = {"repos": [{"did": ALICE}, {"did": "not-a-did"}, {"did": BOB}]}
        return httpx.Response(200, json=data, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.Client, "get", page)
    assert list(discover("https://relay.test")) == [ALICE, BOB]


def test_relay_publishers_cannot_redirect_scans_to_private_services(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket
    from quivers.packages._grant_discovery import _PublicTransport

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(2, 1, 6, "", ("169.254.169.254", 443))],
    )
    with httpx.Client(transport=_PublicTransport()) as client:
        with pytest.raises(PackageIndexError, match="non-public"):
            client.get("https://pds.test/")


def test_relay_review_retries_only_the_unacknowledged_mention(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from contextlib import nullcontext
    from unittest.mock import patch

    from quivers.packages import _grant_discovery
    from quivers.packages._grant_requests import request_grant

    monkeypatch.setattr(
        atindex,
        "connect_owned_repository",
        lambda url=None: network.repository(actor_of(url) if url else ALICE),
    )
    monkeypatch.setattr(_grant_discovery, "discover", lambda relay: iter([ALICE]))
    monkeypatch.setattr(
        _grant_discovery,
        "discovered_repository",
        lambda did: nullcontext(network.repository(did)),
    )
    _publish_worlds(network, tmp_path)
    request_grant(INDEX, "worlds")
    monkeypatch.setenv("QVR_SMTP_HOST", "mail.test")
    monkeypatch.setenv("QVR_SMTP_FROM", "alerts@quivers.dev")
    monkeypatch.delenv("QVR_SMTP_USERNAME", raising=False)
    monkeypatch.delenv("QVR_SMTP_PASSWORD", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qvr",
            "notify-grants",
            "--index",
            INDEX,
            "--email",
            "grants@quivers.dev",
            "--mention",
            "index.test",
            "--bot",
            "at://bob.test",
            "--state",
            str(tmp_path / "notify.db"),
        ],
    )
    create = PdsRepository.create_record

    def lose_reply(
        repo: PdsRepository, collection: str, key: str, record: JsonObject
    ) -> None:
        create(repo, collection, key, record)
        raise PackageIndexError("response interrupted")

    monkeypatch.setattr(PdsRepository, "create_record", lose_reply)
    with patch("smtplib.SMTP_SSL") as tls:
        assert main() == 1
        assert "response interrupted" in capsys.readouterr().err
        assert main() == 0
        tls.return_value.__enter__.return_value.send_message.assert_called_once()
    assert sum(kind == "app.bsky.feed.post" for _, kind, _ in network.records) == 1


def test_literate_signatures_round_trip_through_the_index(
    network: FakeNetwork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A downstream grammar can extend an entirely literate dependency."""
    from quivers.dsl import load, load_deduction
    from quivers.packages.git import GitCache
    from quivers.packages.manifest import DEFAULT_INDEX_URL
    from quivers.testing.runner import run_paths

    monkeypatch.setattr(
        atindex,
        "connect_repository",
        lambda url: network.repository(
            INDEX_DID if url == DEFAULT_INDEX_URL else actor_of(url)
        ),
    )
    src = tmp_path / "charts"
    modules = {
        "charts": """export deduction signature Chart
    atoms S, span
""",
        "charts.rules": """import charts as C

export deduction signature Predicate
    extends C.Chart
    atoms NP, VP
    rule predication : span(I, K, NP), span(K, J, VP) |- span(I, J, S)
""",
    }
    manifest = package_manifest("charts", "0.1.0", modules=tuple(modules))
    plain = Workspace(write_package(tmp_path / "plain", manifest, modules))
    resolved = plain.resolve()
    expected = tuple(m.pin() for m in plain.build_package(resolved.root, resolved))
    write_package(src, manifest, {})
    for name, code in modules.items():
        file = src.joinpath(*name.split(".")).with_suffix(".qvr.md")
        file.parent.mkdir(exist_ok=True)
        file.write_text(
            f"# {name}\n\nA span covers a half-open interval.\n\n```qvr\n{code}```\n"
        )
    commit = commit_all(src, "Literate charts")
    entry, _ = publish_record(
        f"at://{ALICE}",
        bare_clone(src, tmp_path / "charts.git"),
        commit,
        cache_at(tmp_path, "publisher"),
        repository=network.repository(ALICE),
    )
    assert entry.modules == expected
    _grant(network, "@alice.test/charts")
    consumer = """import charts as C
import charts.rules as R
import std.semiring

object Word : FinSet 4
object Score : Real 1

deduction signature Local
    extends C.Chart, R.Predicate
    atoms N
    rule bare : span(I, J, N) |- span(I, J, NP)

lexicon Words for Local
    atoms birds, fly
    "birds" : N = birds
    "birds" : NP = birds
    "fly" : VP = fly

deduction Count[W = std.semiring.Counting] : Word -> Word [start=S, depth=4]
    extends Local
    lexicon Words

deduction Best[W = std.semiring.Viterbi] : Word -> Word [start=S, depth=4]
    extends Local
    lexicon Words

program count : Word -> Score
    let chart = parse(Count, sentence)
    score value = chart.goal_weight()
    return value

program best : Word -> Score
    let chart = parse(Best, sentence)
    score ok = chart.goal_weight()
    return ok

test "only the counting semiring distinguishes the two derivations" [numbers=float64] =
    expect count(sentence=["birds", "fly"]) == 2 within 1e-9
    expect best(sentence=["birds", "fly"]) == 0 within 1e-9
    expect count(sentence=["fly", "birds"]) == 0 within 1e-9
"""
    app = write_package(
        tmp_path / "app",
        package_manifest("app", "0.1.0", 'charts = "0.1.0"\n'),
        {"app.lib": consumer},
    )
    ws = Workspace(app)
    lock = ws.lock()
    charts = lock.package("charts")
    assert charts is not None and charts.modules == expected
    assert ws.fetch() == lock

    def no_network(*args: object) -> None:
        pytest.fail("an offline build attempted a network operation")

    monkeypatch.setattr(atindex, "connect_repository", no_network)
    monkeypatch.setattr(GitCache, "fetch", no_network)
    rebuilt, checked = Workspace(app).build(offline=True)
    assert rebuilt == lock
    assert [module.path for module in checked] == ["app.lib"]
    source = app / "app/lib.qvr.md"
    (app / "app/lib.qvr").rename(source)
    source.write_text(f"# A local lexicon\n\n```qvr\n{consumer}```\n")
    assert "Count" in load(source).deductions
    count = load_deduction(source, "Count")
    assert float(count(["birds", "fly"]).goal_weight()) == 2
    report = run_paths([source])
    assert report.ok and report.counts()["passed"] == 1, report.modules[0].to_data()


def _metadata_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repo: atrepo.RecordRepository
) -> None:
    """Run ``qvr metadata`` as the publisher, outside any package."""
    outside = tmp_path / "outside"
    outside.mkdir(exist_ok=True)
    monkeypatch.chdir(outside)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr("quivers.cli.packages.connect_owned_repository", lambda _: repo)


def test_package_metadata_edit_preserves_version_refs_and_unedited_fields(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from quivers.packages.atnames import METADATA_COLLECTION

    repo = network.repository(ALICE)
    _publish_worlds(network, tmp_path)
    identity = repo.get_record(PACKAGE_COLLECTION, "worlds")
    release = repo.get_record(COLLECTION, "worlds:1.0.0")
    assert identity is not None and release is not None
    _metadata_cli(monkeypatch, tmp_path, repo)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qvr",
            "metadata",
            "worlds",
            "--description",
            "A finite world model",
            "--tag",
            "logic",
            "--grounded-tag",
            "Possible world",
            "https://www.wikidata.org/entity/Q3021321",
        ],
    )
    assert main() == 0
    assert f"at://{ALICE}/{METADATA_COLLECTION}/worlds" in capsys.readouterr().out
    metadata = network.value(ALICE, METADATA_COLLECTION, "worlds")
    assert metadata["package"] == WORLDS_URI
    assert metadata["description"] == "A finite world model"
    assert metadata["tags"] == [
        {"label": "logic"},
        {"label": "Possible world", "uri": "https://www.wikidata.org/entity/Q3021321"},
    ]
    metadata["futureField"] = "preserved"
    network.put(ALICE, METADATA_COLLECTION, "worlds", metadata)
    # The record carries a field of a later lexicon version, which an edit
    # keeps; this lexicon does not declare it.
    network.validate_writes = False
    monkeypatch.setattr(
        sys, "argv", ["qvr", "metadata", "worlds", "--description", "Revised"]
    )
    assert main() == 0
    new = network.value(ALICE, METADATA_COLLECTION, "worlds")
    assert new == {**metadata, "description": "Revised"}
    assert network.cid(ALICE, PACKAGE_COLLECTION, "worlds") == identity.cid
    assert network.cid(ALICE, COLLECTION, "worlds:1.0.0") == release.cid

    monkeypatch.setattr(sys, "argv", ["qvr", "metadata", "worlds", "--clear-tags"])
    assert main() == 0
    assert network.value(ALICE, METADATA_COLLECTION, "worlds")["tags"] == []
    with pytest.raises(PackageIndexError, match="record changed"):
        repo.put_record(METADATA_COLLECTION, "worlds", new, swap_record=identity.cid)


EXAMPLE_PAGE = "# {title}\n\nThe {title} example.\n"


def _publish_with_examples(
    network: FakeNetwork,
    tmp_path: Path,
    version: str,
    examples: tuple[str, ...],
    *,
    keys: str = "",
) -> None:
    working = tmp_path / "catalog-src"
    manifest = package_manifest("worlds", version, modules=("worlds.boolean",))
    if keys:
        manifest = manifest.replace(
            f'version = "{version}"\n', f'version = "{version}"\n{keys}', 1
        )
    write_package(working, manifest, {"worlds.boolean": WORLDS})
    folder = working / "worlds" / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    for name in examples:
        (folder / f"{name}.qvr.md").write_text(
            EXAMPLE_PAGE.format(title=name), encoding="utf-8"
        )
    commit_all(working, f"worlds {version}", tag=f"v{version}")
    bare = tmp_path / "catalog.git"
    if bare.exists():
        push(working, bare)
        url = bare.resolve().as_uri()
    else:
        url = bare_clone(working, bare)
    publish_record(
        f"at://{ALICE}",
        url,
        f"v{version}",
        cache_at(tmp_path, "catalog-publisher"),
        repository=network.repository(ALICE),
    )


def test_package_metadata_examples_follow_the_shown_release(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from quivers.packages.atnames import METADATA_COLLECTION

    repo = network.repository(ALICE)
    _publish_with_examples(network, tmp_path, "1.0.0", ("questions", "answers"))
    _metadata_cli(monkeypatch, tmp_path, repo)

    def metadata(*arguments: str) -> int:
        monkeypatch.setattr(sys, "argv", ["qvr", "metadata", "worlds", *arguments])
        return main()

    def refused(message: str, *arguments: str) -> None:
        capsys.readouterr()
        assert metadata(*arguments) == 1
        assert message in capsys.readouterr().err

    assert metadata("--example", "answers", "--example", "questions") == 0
    record = network.value(ALICE, METADATA_COLLECTION, "worlds")
    assert record["examples"] == ["answers", "questions"]
    assert_valid(METADATA_COLLECTION, record)
    refused("worlds 1.0.0 has no example charts", "--example", "charts")
    refused("is not an example name", "--example", "2nd")
    refused("lists 'answers' twice", "--example", "answers", "--example", "answers")
    refused("cannot be combined", "--example", "answers", "--clear-examples")
    assert metadata("--description", "Finite worlds.", "--tag", "logic") == 0
    record = network.value(ALICE, METADATA_COLLECTION, "worlds")
    assert record["examples"] == ["answers", "questions"]
    assert metadata("--clear-examples") == 0
    record = network.value(ALICE, METADATA_COLLECTION, "worlds")
    assert "examples" not in record
    assert record["description"] == "Finite worlds."
    assert record["tags"] == [{"label": "logic"}]

    # A release whose manifest sets the fields decides them; the record keeps
    # its own values and its other fields stay editable.
    monkeypatch.setattr(
        "quivers.packages._runtime.runtime_version", lambda: Version.parse("0.91.0")
    )
    _publish_with_examples(
        network,
        tmp_path,
        "1.0.1",
        ("questions", "answers"),
        keys='description = "Worlds from the manifest."\n'
        'examples = ["questions", "answers"]\nquivers = ">=0.91"\n',
    )
    refused("worlds 1.0.1 sets its description in qvr.toml", "--description", "No.")
    refused("worlds 1.0.1 lists its examples in qvr.toml", "--example", "answers")
    refused("worlds 1.0.1 lists its examples in qvr.toml", "--clear-examples")
    assert metadata("--tag", "worlds") == 0
    record = network.value(ALICE, METADATA_COLLECTION, "worlds")
    assert record["description"] == "Finite worlds."
    assert record["tags"] == [{"label": "worlds"}]


def test_package_metadata_records_the_current_source(
    network: FakeNetwork,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo = network.repository(ALICE)
    identity = repo.create_record(
        PACKAGE_COLLECTION,
        "worlds",
        package_record("worlds", "https://git.test/worlds"),
    )
    network.put(
        ALICE,
        COLLECTION,
        "worlds:1.0.0",
        {"name": "worlds", "package": {"uri": WORLDS_URI, "cid": identity.cid}},
    )
    _metadata_cli(monkeypatch, tmp_path, repo)
    moved = "https://example.org/lab/worlds.git"
    monkeypatch.setattr(sys, "argv", ["qvr", "metadata", "worlds", "--source", moved])
    assert main() == 0
    metadata = network.value(ALICE, METADATA_COLLECTION, "worlds")
    assert metadata["source"] == moved
    assert_valid(METADATA_COLLECTION, metadata)
    assert network.cid(ALICE, PACKAGE_COLLECTION, "worlds") == identity.cid
    monkeypatch.setattr(sys, "argv", ["qvr", "metadata", "worlds", "--source", ""])
    assert main() == 0
    assert "source" not in network.value(ALICE, METADATA_COLLECTION, "worlds")
    for refused in ("javascript:alert(1)", "lab/worlds", "https://a.test/x\ny"):
        with pytest.raises(PackageIndexError, match="source"):
            write_package_metadata(
                repo,
                "worlds",
                description=None,
                tags=None,
                cache=cache_at(tmp_path),
                source=refused,
            )
    with pytest.raises(PackageIndexError, match="a source"):
        write_package_metadata(
            repo, "worlds", description=None, tags=None, cache=cache_at(tmp_path)
        )


@pytest.mark.parametrize(
    "uri",
    [
        "javascript:alert(1)",
        "https://somebody@example.org/id",
        "at://alice.test/chive.example.node/tag",
    ],
)
def test_package_metadata_rejects_unsafe_or_handle_based_tag_uris(
    network: FakeNetwork,
    uri: str,
    tmp_path: Path,
) -> None:
    from quivers.packages.metadata import write_package_metadata

    repo = network.repository(ALICE)
    with pytest.raises(
        PackageIndexError, match="HTTPS concept URL or a DID-based AT URI"
    ):
        write_package_metadata(
            repo,
            "worlds",
            description=None,
            tags=[("Topic", uri)],
            cache=cache_at(tmp_path),
        )


def test_publish_workspace_reads_public_member_pins_and_retries(
    network: FakeNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from quivers.packages._workspace_release import publish_workspace

    root = tmp_path / "workspace-source"
    members = {"state_measures": "0.3.0", "parser_observers": "1.1.0"}
    for name, version in members.items():
        write_package(
            root / "packages" / name,
            package_manifest(name, version),
            {name + ".lib": WORLDS},
        )
    (root / "qvr-workspace.toml").write_text(
        '[workspace]\nmembers = ["packages/state_measures", "packages/parser_observers"]\n',
        encoding="utf-8",
    )
    bare = tmp_path / "workspace.git"
    commit_all(root, "sample workspace", tag="v0.1.0")
    url = bare_clone(root, bare)
    repo = network.repository(ALICE)
    cache = cache_at(tmp_path, "workspace-publisher")
    version = Version.parse("0.1.0")
    workspace_collection = "dev.quivers.workspace.workspace"
    release_collection = "dev.quivers.workspace.release"
    metadata_collection = "dev.quivers.workspace.metadata"
    key = (ALICE, release_collection, "parser_linking:0.1.0")
    with pytest.raises(PackageIndexError, match="before releasing the workspace"):
        publish_workspace(repo, "parser_linking", version, url, "v0.1.0", cache)
    assert network.records == {}

    for name in members:
        publish_record(
            f"at://{ALICE}",
            url,
            "v0.1.0",
            cache,
            repository=repo,
            subdir=f"packages/{name}",
        )
    before = dict(network.records)
    monkeypatch.setattr(
        "quivers.cli.packages.connect_repository",
        lambda target: network.repository(actor_of(target)),
    )

    def no_auth(_target):
        pytest.fail("public workspace checks do not sign in")

    monkeypatch.setattr("quivers.cli.packages.connect_owned_repository", no_auth)
    argv = [
        "qvr",
        "publish-workspace",
        "parser_linking",
        "0.1.0",
        "--git",
        url,
        "--rev",
        "v0.1.0",
        "--publisher",
        f"at://{ALICE}",
        "--cache",
        str(cache.directory),
        "--json",
        "--exact-members",
    ]
    monkeypatch.setattr(sys, "argv", argv + ["--dry-run"])
    assert main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "would publish"
    assert network.records == before

    result = publish_workspace(
        repo,
        "parser_linking",
        version,
        url,
        "v0.1.0",
        cache,
        display_name="Parser linking",
        description="Measures for reading-time models.",
        exact_members=True,
    )
    assert result["members"] == plan["members"]
    assert len(result["members"]) == 2
    assert result["status"] == "published"
    workspace = network.value(ALICE, workspace_collection, "parser_linking")
    assert workspace["registry"] == "https://quivers.dev/packages/"
    assert not any(
        collection == ENTRY_COLLECTION for _, collection, _ in network.records
    )
    for member in result["members"]:
        name = member["package"]["uri"].rsplit("/", 1)[-1]
        release_key = f"{name}:{members[name]}"
        assert member["path"] == f"packages/{name}"
        assert member["release"]["cid"] == network.cid(ALICE, COLLECTION, release_key)
    assert all(network.records[k] == v for k, v in before.items())

    monkeypatch.setattr(sys, "argv", argv + ["--check"])
    assert main() == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["status"] == "verified"
    assert checked["cid"] == result["cid"]
    local = dict(network.records)
    retry = publish_workspace(repo, "parser_linking", version, url, "v0.1.0", cache)
    assert retry["status"] == "already published" and retry["cid"] == result["cid"]
    assert network.records == local
    assert (
        network.value(ALICE, metadata_collection, "parser_linking")["displayName"]
        == "Parser linking"
    )

    (root / "README.md").write_text("A changed workspace overview.", encoding="utf-8")
    commit_all(root, "Update workspace overview", tag="v0.2.0")
    push(root, bare)
    with pytest.raises(PackageIndexError, match="publish an updated member version"):
        publish_workspace(
            repo,
            "parser_linking",
            Version.parse("0.2.0"),
            url,
            "v0.2.0",
            cache,
            exact_members=True,
        )
    with pytest.raises(
        PackageIndexError, match="already exists with different content"
    ):
        publish_workspace(repo, "parser_linking", version, url, "v0.2.0", cache)
    next_release = publish_workspace(
        repo, "parser_linking", Version.parse("0.2.0"), url, "v0.2.0", cache
    )
    assert next_release["members"] == result["members"]
    assert next_release["commit"] != result["commit"]
    assert network.records[key] == local[key]

    (root / "packages/parser_observers/parser_observers/lib.qvr").write_text(
        WORLDS_WIDER, encoding="utf-8"
    )
    commit_all(root, "Change a member without publishing", tag="v0.3.0")
    push(root, bare)
    with pytest.raises(PackageIndexError, match="publish an updated member version"):
        publish_workspace(
            repo, "parser_linking", Version.parse("0.3.0"), url, "v0.3.0", cache
        )
    assert (ALICE, release_collection, "parser_linking:0.3.0") not in network.records
