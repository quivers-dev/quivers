"""Package indexes as atproto records: publishing, resolving, and locking.

A fake PDS (an ``httpx.MockTransport``) stands in for the publisher's
repository, so the records go through lairs' real XRPC clients. ``worlds``
and ``logic`` are published to it as records; ``app`` depends on ``worlds``
from ``at://alice.test`` and resolves, locks, and builds from those records.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from importlib.resources import files
from pathlib import Path

import pytest

pytest.importorskip("lairs.atproto")

import httpx  # noqa: E402
from lairs._aturi import is_valid_rkey  # noqa: E402
from lairs.atproto import Session  # noqa: E402

from quivers.cli import main  # noqa: E402
from quivers.packages import atindex, atrepo  # noqa: E402
from quivers.packages.atindex import (  # noqa: E402
    AtprotoIndex,
    entry_record,
    listing_digest,
    parse_record,
    record_key,
)
from quivers.packages._atproto_transport import PdsRepository  # noqa: E402
from quivers.packages.atrepo import (  # noqa: E402
    COLLECTION,
    JsonObject,
    JsonValue,
    RecordRepository,
    actor_of,
)
from quivers.packages.bump import BumpError  # noqa: E402
from quivers.packages.index import IndexEntry, PackageIndexError  # noqa: E402
from quivers.packages.lockfile import (  # noqa: E402
    LockedData,
    LockedModule,
    read_lockfile,
)
from quivers.packages.release import ReleaseError, publish_record  # noqa: E402
from quivers.packages.versions import Version  # noqa: E402
from quivers.packages.workspace import PackageError, Workspace  # noqa: E402

from tests.packages._support import (  # noqa: E402
    LIBRARY,
    bare_clone,
    cache_at,
    commit_all,
    isolate_git,
    package_manifest,
    push,
    write_package,
)

DID = "did:plc:alice"
HANDLE = "alice.test"
INDEX = f"at://{HANDLE}"
ENDPOINT = "https://pds.test"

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


class FakePds:
    """One repository's records, served over XRPC."""

    def __init__(self) -> None:
        self.records: dict[tuple[str, str], tuple[str, JsonObject]] = {}
        self.page_size_seen: list[int] = []

    def _owns(self, repo: str | None) -> bool:
        return repo in (DID, HANDLE)

    def handle(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.removeprefix("/xrpc/")
        params = request.url.params
        if method == "com.atproto.repo.listRecords":
            if not self._owns(params.get("repo")):
                return httpx.Response(400, json={"error": "RepoNotFound"})
            collection = params["collection"]
            limit = int(params.get("limit", "50"))
            self.page_size_seen.append(limit)
            keys = sorted(rkey for kind, rkey in self.records if kind == collection)
            cursor = params.get("cursor")
            if cursor is not None:
                keys = [key for key in keys if key > cursor]
            page = keys[:limit]
            body: JsonObject = {
                "records": [self._record(collection, rkey) for rkey in page]
            }
            if len(keys) > limit:
                body["cursor"] = page[-1]
            return httpx.Response(200, json=body)
        if method == "com.atproto.repo.getRecord":
            key = (params["collection"], params["rkey"])
            if not self._owns(params.get("repo")) or key not in self.records:
                return httpx.Response(400, json={"error": "RecordNotFound"})
            return httpx.Response(200, json=self._record(*key))
        if method == "com.atproto.repo.createRecord":
            payload = json.loads(request.content)
            if payload["repo"] != DID:
                return httpx.Response(401, json={"error": "AuthRequired"})
            key = (payload["collection"], payload["rkey"])
            if key in self.records:
                return httpx.Response(400, json={"error": "InvalidRequest"})
            self.put(*key, payload["record"])
            return httpx.Response(200, json=self._record(*key))
        return httpx.Response(501, json={"error": "MethodNotImplemented"})

    def put(self, collection: str, rkey: str, value: JsonObject) -> None:
        text = json.dumps(value, sort_keys=True).encode("utf-8")
        self.records[(collection, rkey)] = (
            "bafy" + hashlib.sha256(text).hexdigest()[:32],
            value,
        )

    def _record(self, collection: str, rkey: str) -> JsonObject:
        cid, value = self.records[(collection, rkey)]
        return {"uri": f"at://{DID}/{collection}/{rkey}", "cid": cid, "value": value}


@pytest.fixture
def pds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakePds]:
    isolate_git(monkeypatch, tmp_path)
    fake = FakePds()
    client = httpx.Client(transport=httpx.MockTransport(fake.handle))

    def connect(url: str) -> PdsRepository:
        assert actor_of(url) in (DID, HANDLE)
        return PdsRepository(DID, ENDPOINT, handle=HANDLE, client=client)

    monkeypatch.setattr(atindex, "connect_repository", connect)
    yield fake
    client.close()


def _repository() -> RecordRepository:
    return atindex.connect_repository(INDEX)


def _release(
    tmp_path: Path,
    name: str,
    version: str,
    sources: dict[str, str],
    *,
    modules: tuple[str, ...] = (),
    dependencies: str = "",
    indexes: str = "",
    data: dict[str, str] | None = None,
) -> str:
    working = tmp_path / f"{name}-src"
    bare = tmp_path / f"{name}.git"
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
            modules=modules,
            extra=f"[data]\n{table}" if table else "",
        ),
        sources,
    )
    for label, content in (data or {}).items():
        path = working / "data" / f"{label}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    commit_all(working, f"{name} {version}", tag=f"v{version}")
    if bare.exists():
        push(working, bare)
        return bare.resolve().as_uri()

    return bare_clone(working, bare)


def _publish_worlds(
    tmp_path: Path,
    version: str = "1.0.0",
    source: str = WORLDS,
    data: dict[str, str] | None = None,
):
    url = _release(
        tmp_path,
        "worlds",
        version,
        {"worlds.boolean": source},
        modules=("worlds.boolean",),
        data=data,
    )
    return publish_record(
        INDEX,
        url,
        f"v{version}",
        cache_at(tmp_path, "publisher"),
        repository=_repository(),
    )


def _app(tmp_path: Path, index: str = INDEX) -> Path:
    return write_package(
        tmp_path / "app",
        package_manifest(
            "app",
            "0.1.0",
            'worlds = { version = "1.0.0", index = "main" }\n',
            f'main = "{index}"\n',
            modules=("app.run",),
        ),
        {"app.run": RUN},
    )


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


def test_a_record_round_trips_an_index_entry() -> None:
    entry = IndexEntry(
        name="worlds",
        version=Version.parse("1.2.0"),
        url="https://example.org/worlds.git",
        commit="3f0c" * 10,
        modules=(LockedModule(path="worlds.boolean", core="9a1f", interface="51c0"),),
        data=_DATA,
    )
    value = entry_record(entry)
    assert value["$type"] == COLLECTION
    assert parse_record(value, where="test") == entry
    pins = value["data"]
    assert isinstance(pins, list)
    file_pin, layers_pin = pins
    assert isinstance(file_pin, dict) and isinstance(layers_pin, dict)
    assert set(file_pin) == {"name", "source", "location", "blake3"}
    assert layers_pin["records"] == 10
    with pytest.raises(PackageIndexError, match="data norms: source 'disk'"):
        parse_record({**value, "data": [{**file_pin, "source": "disk"}]}, where="t")
    with pytest.raises(PackageIndexError, match="data reading: records must be"):
        parse_record({**value, "data": [{**layers_pin, "records": -1}]}, where="t")
    assert record_key("worlds", entry.version) == "worlds:1.2.0"
    assert is_valid_rkey(record_key("my_pkg2", entry.version))
    with pytest.raises(PackageIndexError, match="must be a string"):
        parse_record({**value, "commit": 3}, where="test")


def test_an_index_url_names_an_actor_and_optionally_the_collection() -> None:
    assert actor_of("at://did:plc:alice") == "did:plc:alice"
    assert actor_of(f"at://alice.test/{COLLECTION}") == "alice.test"
    with pytest.raises(PackageIndexError, match="optionally followed"):
        actor_of("at://alice.test/app.bsky.feed.post")
    with pytest.raises(PackageIndexError, match="not an at:// index"):
        actor_of("https://example.org/index.git")


def test_publishing_writes_one_record_keyed_by_name_and_version(
    pds: FakePds, tmp_path: Path
) -> None:
    entry, uri = _publish_worlds(tmp_path)
    assert uri == f"at://{DID}/{COLLECTION}/worlds:1.0.0"
    assert list(pds.records) == [(COLLECTION, "worlds:1.0.0")]
    _cid, value = pds.records[(COLLECTION, "worlds:1.0.0")]
    assert parse_record(value, where="test") == entry
    assert [module.path for module in entry.modules] == ["worlds.boolean"]
    index = AtprotoIndex.open("main", INDEX)
    assert index.packages() == ("worlds",)
    assert index.versions("worlds") == (Version.parse("1.0.0"),)


def test_publishing_refuses_a_listed_version_and_an_understated_change(
    pds: FakePds, tmp_path: Path
) -> None:
    _publish_worlds(tmp_path)
    with pytest.raises(ReleaseError, match="already lists worlds 1.0.0"):
        publish_record(
            INDEX,
            (tmp_path / "worlds.git").resolve().as_uri(),
            "v1.0.0",
            cache_at(tmp_path, "publisher"),
            repository=_repository(),
        )
    with pytest.raises(BumpError):
        _publish_worlds(tmp_path, "1.0.1", WORLDS_WIDER)
    entry, _uri = _publish_worlds(tmp_path, "1.1.0", WORLDS_WIDER)
    assert entry.version == Version.parse("1.1.0")
    assert AtprotoIndex.open("main", INDEX).versions("worlds") == (
        Version.parse("1.0.0"),
        Version.parse("1.1.0"),
    )


def test_a_published_package_may_depend_on_its_index_by_did_or_handle(
    pds: FakePds, tmp_path: Path
) -> None:
    _publish_worlds(tmp_path)
    url = _release(
        tmp_path,
        "discourse",
        "0.1.0",
        {"discourse.lib": RUN.replace("define main", "export define main")},
        modules=("discourse.lib",),
        dependencies='worlds = { version = "1.0.0", index = "main" }\n',
        indexes=f'main = "at://{DID}"\n',
    )
    entry, _uri = publish_record(
        INDEX, url, "v0.1.0", cache_at(tmp_path, "publisher"), repository=_repository()
    )
    assert [(item.name, item.minimum.render()) for item in entry.dependencies] == [
        ("worlds", "1.0.0")
    ]
    foreign = _release(
        tmp_path,
        "foreign",
        "0.1.0",
        {"foreign.lib": RUN.replace("define main", "export define main")},
        modules=("foreign.lib",),
        dependencies='worlds = { version = "1.0.0", index = "main" }\n',
        indexes='main = "at://bob.test"\n',
    )
    with pytest.raises(ReleaseError, match="not from this index"):
        publish_record(
            INDEX,
            foreign,
            "v0.1.0",
            cache_at(tmp_path, "publisher"),
            repository=_repository(),
        )


def test_a_package_resolves_locks_and_builds_from_records(
    pds: FakePds, tmp_path: Path
) -> None:
    _publish_worlds(tmp_path)
    _publish_worlds(tmp_path, "1.1.0", WORLDS_WIDER)
    root = _app(tmp_path)
    workspace = Workspace(root)
    resolution = workspace.resolve()
    worlds = next(item for item in resolution.packages if item.name == "worlds")
    assert worlds.version == Version.parse("1.0.0")
    assert worlds.source == "index"
    workspace.lock()
    lock = read_lockfile(root)
    assert lock is not None
    [index] = lock.indexes
    assert index.url == INDEX
    assert index.commit == listing_digest(
        {rkey: cid for (_kind, rkey), (cid, _value) in pds.records.items()}
    )
    _lock, built = Workspace(root).build()
    assert "app.run" in [module.path for module in built]
    locked = Workspace(root).locked_build(lock)
    assert [item.name for item in locked.packages if item.source == "index"] == [
        "worlds"
    ]


def test_listing_pages_through_every_record(
    pds: FakePds, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("lairs.atproto.pds.DEFAULT_PAGE_SIZE", 1)
    for rkey in ("a:1.0.0", "b:1.0.0", "c:1.0.0"):
        name, _, version = rkey.partition(":")
        pds.put(
            COLLECTION,
            rkey,
            entry_record(
                IndexEntry(
                    name=name,
                    version=Version.parse(version),
                    url="https://example.org/x.git",
                    commit="0" * 40,
                )
            ),
        )
    index = AtprotoIndex.open("main", INDEX)
    assert index.packages() == ("a", "b", "c")
    assert set(pds.page_size_seen) == {1}


def test_a_locked_build_refuses_a_record_rewritten_to_another_commit(
    pds: FakePds, tmp_path: Path
) -> None:
    _publish_worlds(tmp_path)
    root = _app(tmp_path)
    lock = Workspace(root).lock()
    _cid, value = pds.records[(COLLECTION, "worlds:1.0.0")]
    pds.put(COLLECTION, "worlds:1.0.0", {**value, "commit": "f" * 40})
    with pytest.raises(PackageError, match="now lists it at ffffffffffff"):
        Workspace(root).locked_build(lock)


def test_a_record_whose_pins_disagree_with_its_source_is_refused(
    pds: FakePds, tmp_path: Path
) -> None:
    _publish_worlds(tmp_path)
    _cid, value = pds.records[(COLLECTION, "worlds:1.0.0")]
    published = value["modules"]
    assert isinstance(published, list)
    modules: list[JsonValue] = [
        {**module, "core": "0" * 64} for module in published if isinstance(module, dict)
    ]
    assert len(modules) == len(published)
    pds.put(COLLECTION, "worlds:1.0.0", {**value, "modules": modules})
    with pytest.raises(PackageError, match="publishes core hash 0000"):
        Workspace(_app(tmp_path)).lock()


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


def test_lairs_is_required_only_for_atproto_indexes(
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


def test_qvr_publish_writes_a_record_for_an_at_index(
    pds: FakePds,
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
        "quivers.packages.release.connect_owned_repository", lambda _url: _repository()
    )
    arguments = ["publish", INDEX, "--git", url, "--rev", "v1.0.0"]
    arguments += ["--cache", str(tmp_path / "cli-cache")]
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    assert main() == 0
    assert f"to at://{DID}/{COLLECTION}/worlds:1.0.0" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    assert main() == 1
    assert "already lists worlds 1.0.0" in capsys.readouterr().err


def test_writing_needs_the_account_that_owns_the_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def login(identifier: str, password: str) -> Session:
        return Session(
            did="did:plc:bob",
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
        atindex.connect_owned_repository(INDEX)
    repository = atindex.connect_owned_repository("at://bob.test")
    assert repository.did == "did:plc:bob"


def test_records_match_the_shipped_lexicon() -> None:
    text = (
        files("quivers.packages")
        .joinpath("lexicons", f"{COLLECTION}.json")
        .read_text(encoding="utf-8")
    )
    lexicon = json.loads(text)
    assert lexicon["id"] == COLLECTION
    record = lexicon["defs"]["main"]["record"]
    value = entry_record(
        IndexEntry(
            name="worlds",
            version=Version.parse("1.0.0"),
            url="https://example.org/worlds.git",
            commit="0" * 40,
            data=_DATA,
        )
    )
    assert set(record["required"]) <= set(value)
    assert set(value) - {"$type"} <= set(record["properties"])
    data = lexicon["defs"]["data"]
    pins = value["data"]
    assert isinstance(pins, list)
    for pin in pins:
        assert isinstance(pin, dict)
        assert set(data["required"]) <= set(pin) <= set(data["properties"])


def test_a_record_carries_its_data_pins_into_dependents_lockfiles(
    pds: FakePds, tmp_path: Path
) -> None:
    entry, _uri = _publish_worlds(tmp_path, data={"norms": "word,rt\nthe,312\n"})
    [pin] = entry.data
    assert (pin.name, pin.location) == ("norms", "data/norms.csv")
    root = _app(tmp_path)
    lock = Workspace(root).lock()
    locked = lock.package("worlds")
    assert locked is not None and locked.data == entry.data
    _cid, value = pds.records[(COLLECTION, "worlds:1.0.0")]
    pins = value["data"]
    assert isinstance(pins, list) and isinstance(pins[0], dict)
    rewritten: list[JsonValue] = [{**pins[0], "blake3": "f" * 64}]
    pds.put(COLLECTION, "worlds:1.0.0", {**value, "data": rewritten})
    with pytest.raises(
        PackageError, match=r"package-lock-stale.*now publishes norms at ffffffffffff"
    ):
        Workspace(root).locked_build(lock)
    with pytest.raises(PackageError, match="package-data-mismatch"):
        Workspace(root).lock()
