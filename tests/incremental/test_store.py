"""The persistent project store: addressing, integrity, limits, and eviction."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from quivers.incremental.store import (
    CACHE_DIRECTORY_VARIABLE,
    DEFAULT_MAX_BYTES,
    ArtifactStore,
    StoreError,
    default_cache_directory,
    find_project_root,
)
from quivers.qiec.content_hash import content_digest


def key(text: str) -> str:
    return content_digest(text.encode())


def test_an_entry_round_trips_and_is_listed(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "cache")
    entry = store.put("fit", key("a"), b"payload", label="first")
    assert store.get("fit", key("a")) == b"payload"
    assert store.get("fit", key("b")) is None
    assert entry.size == 7 and entry.digest == content_digest(b"payload")
    assert [item.key for item in store.entries()] == [key("a")]
    assert store.entries("run") == ()
    assert store.usage().entries == 1 and store.usage().size == 7


def test_a_corrupt_payload_is_refused_not_served(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.put("check", key("a"), b"original")
    payload = next((tmp_path / "v1" / "check").rglob("*.bin"))
    payload.write_bytes(b"tampered")
    with pytest.raises(StoreError, match="does not match its recorded digest"):
        store.get("check", key("a"))


@pytest.mark.parametrize(
    ("namespace", "digest"),
    [
        ("Fit", key("a")),
        ("../escape", key("a")),
        ("fit", "not-a-digest"),
        ("fit", key("a")[:-1]),
    ],
)
def test_malformed_addresses_are_refused(
    tmp_path: Path, namespace: str, digest: str
) -> None:
    with pytest.raises(StoreError, match="invalid cache"):
        ArtifactStore(tmp_path).put(namespace, digest, b"x")


def test_writing_past_the_limit_evicts_the_least_recently_used(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.set_max_bytes(25)
    for index, name in enumerate(("a", "b", "c")):
        store.put("fit", key(name), b"x" * 10)
        payload = next(path for path in tmp_path.rglob(f"{key(name)}.bin"))
        os.utime(payload, (1000.0 + index, 1000.0 + index))
    assert {entry.key for entry in store.entries()} == {key("b"), key("c")}
    store.get("fit", key("b"))
    store.put("fit", key("d"), b"x" * 10)
    assert {entry.key for entry in store.entries()} == {key("b"), key("d")}


def test_an_artifact_larger_than_the_limit_is_refused(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.set_max_bytes(4)
    with pytest.raises(StoreError, match="exceeds the cache limit"):
        store.put("fit", key("a"), b"12345")
    assert store.entries() == ()


def test_prune_by_age_then_size(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    for index, name in enumerate(("old", "new", "newest")):
        store.put("run", key(name), b"y" * 8)
        payload = next(tmp_path.rglob(f"{key(name)}.bin"))
        stamp = 1.0 if name == "old" else 4.0e9 + index
        os.utime(payload, (stamp, stamp))
    evicted = store.prune(older_than=3600.0, max_bytes=10**9)
    assert [entry.key for entry in evicted] == [key("old")]
    evicted = store.prune(max_bytes=8)
    assert [entry.key for entry in evicted] == [key("new")]
    assert [entry.key for entry in store.entries()] == [key("newest")]


def test_limits_persist_and_must_be_positive(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    assert store.max_bytes == DEFAULT_MAX_BYTES
    store.set_max_bytes(1234)
    assert ArtifactStore(tmp_path).max_bytes == 1234
    with pytest.raises(StoreError, match="positive"):
        store.set_max_bytes(0)


def test_clear_one_namespace_or_all(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.put("fit", key("a"), b"1")
    store.put("run", key("b"), b"2")
    assert store.clear("fit") == 1
    assert [entry.namespace for entry in store.entries()] == ["run"]
    assert store.clear() == 1
    assert store.entries() == ()


def test_the_project_root_is_the_nearest_marked_directory(tmp_path: Path) -> None:
    root = tmp_path / "project"
    nested = root / "models" / "deep"
    nested.mkdir(parents=True)
    (root / "qvr.toml").write_text("")
    assert find_project_root(nested) == root
    assert find_project_root(nested / "model.qvr") == root


def test_no_project_root_is_guessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare = tmp_path / "bare"
    bare.mkdir()
    for directory in (bare, *bare.parents):
        if any(
            (directory / marker).exists() for marker in ("qvr.toml", ".qvr", ".git")
        ):
            pytest.fail(
                f"test directory {directory} unexpectedly holds a project marker"
            )
    monkeypatch.delenv(CACHE_DIRECTORY_VARIABLE, raising=False)
    with pytest.raises(StoreError, match="no project root"):
        default_cache_directory(bare)


def test_the_cache_directory_defaults_to_the_project_and_can_be_overridden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".qvr").mkdir()
    monkeypatch.delenv(CACHE_DIRECTORY_VARIABLE, raising=False)
    assert default_cache_directory(tmp_path) == tmp_path.resolve() / ".qvr" / "cache"
    monkeypatch.setenv(CACHE_DIRECTORY_VARIABLE, str(tmp_path / "elsewhere"))
    assert default_cache_directory(tmp_path) == (tmp_path / "elsewhere").resolve()


def test_refreshing_a_pointer_never_exposes_a_mixed_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path)
    address = key("point")
    store.put("experiment", address, b"first")
    choices = (b"first", b"second", b"third")

    def replace(index: int) -> None:
        store.put("experiment", address, choices[index % len(choices)])
        assert store.get("experiment", address) in choices

    if sys.platform == "emscripten":
        from tests._concurrent import overlapping, suspend

        write = Path.write_bytes

        def write_and_suspend(path, payload):
            count = write(path, payload)
            suspend()
            return count

        monkeypatch.setattr(Path, "write_bytes", write_and_suspend)
        overlapping(replace, 4, 32)
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(replace, range(32)))


def _foreign_files(store: ArtifactStore) -> list[Path]:
    """Write files the store never writes, beside the ones it does.

    Parameters
    ----------
    store : ArtifactStore
        A store holding at least one ``fit`` entry.

    Returns
    -------
    list[Path]
        The foreign files, including binary sidecars named after an entry.
    """
    metadata = next((store.root / "v1" / "fit").rglob("*.json"))
    shard = metadata.parent
    foreign = [
        shard / f"._{metadata.name}",
        shard / f"._{metadata.stem}.bin",
        shard / "notes.json",
        shard / f"{key('elsewhere')}.json",
        store.root / "v1" / "._fit",
        store.root / "v1" / "fit" / "xx" / f"{key('misplaced')}.json",
        store.root / "v1" / "Upper" / shard.name / metadata.name,
    ]
    for path in foreign:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x00\x05\x16\x07\xb0 not utf-8 \xff")
    return foreign


def test_files_the_store_did_not_write_are_not_entries(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.put("fit", key("a"), b"payload")
    foreign = _foreign_files(store)
    assert [entry.key for entry in store.entries()] == [key("a")]
    assert store.usage().entries == 1
    store.put("fit", key("b"), b"other")
    assert store.prune(max_bytes=10**9) == ()
    assert {entry.key for entry in store.entries("fit")} == {key("a"), key("b")}
    assert store.clear() == 2
    assert store.entries() == ()
    assert all(path.exists() for path in foreign)


def test_clearing_removes_a_corrupt_entry(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.put("fit", key("a"), b"payload")
    next((tmp_path / "v1" / "fit").rglob("*.json")).write_text("{")
    with pytest.raises(StoreError, match="corrupt cache entry"):
        store.entries()
    assert store.clear("fit") == 1
    assert store.entries() == ()
    assert not (tmp_path / "v1" / "fit").exists()
