"""A process whose code may differ from its engine identity uses no stored entry."""

from __future__ import annotations

from collections.abc import Iterator
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

import quivers
from quivers import _engine_files
from quivers._engine_files import EngineFiles, skipped_accesses, store_usable
from quivers.incremental import engine
from quivers.incremental.engine import engine_identity, source_fingerprint
from quivers.incremental.store import ArtifactStore
from quivers.qiec.content_hash import content_digest
from quivers.testing import ResultCache

_KEY = "0" * 64
_LATER_NS = 60 * 10**9


@pytest.fixture
def module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A module of an engine that this process began to import after writing it.

    Parameters
    ----------
    tmp_path : Path
        A per-test directory.
    monkeypatch : pytest.MonkeyPatch
        Restores the engine afterwards.

    Yields
    ------
    Path
        The module's file.
    """
    root = tmp_path / "engine"
    root.mkdir()
    path = root / "checker.py"
    path.write_text("SCALE = 2.0\n")
    monkeypatch.setattr(engine, "_SOURCE_ROOT", root)
    monkeypatch.setattr(
        _engine_files, "ENGINE_FILES", EngineFiles(time.time_ns() + _LATER_NS)
    )
    source_fingerprint.cache_clear()
    engine.dependency_identities.cache_clear()
    engine_identity()
    yield path
    source_fingerprint.cache_clear()
    engine.dependency_identities.cache_clear()


def test_a_source_edited_while_the_process_runs_ends_its_use_of_the_store(
    module: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The entry of the unedited engine stays, and is neither read nor replaced."""
    store = ArtifactStore(tmp_path / "store")
    store.put("verdict", _KEY, b"old")
    assert store.get("verdict", _KEY) == b"old"
    assert skipped_accesses() == {}
    module.write_text("SCALE = 3.0\n")
    with caplog.at_level(logging.DEBUG, logger="quivers._engine_files"):
        assert store.get("verdict", _KEY) is None
        assert store.put("verdict", _KEY, b"new").digest == content_digest(b"new")
        assert store.get("another", _KEY) is None
    assert skipped_accesses() == {"read verdict": 1, "write verdict": 1}
    assert [record.levelno for record in caplog.records] == [logging.DEBUG] * 2
    assert str(module) in caplog.text
    (entry,) = store.entries()
    assert entry.digest == content_digest(b"old")


def test_a_touched_source_ends_it_too(module: Path) -> None:
    """The process cannot tell whether it imported another text in between."""
    assert store_usable("read")
    status = module.stat()
    os.utime(module, ns=(status.st_atime_ns, status.st_mtime_ns + 10**9))
    assert not store_usable("read")


def test_an_edit_that_is_undone_is_seen(module: Path) -> None:
    """The text, the size and the modification time are as before; the time of
    the change is not, and code imported in between may be the edited one."""
    status = module.stat()
    module.write_text("SCALE = 3.0\n")
    module.write_text("SCALE = 2.0\n")
    os.utime(module, ns=(status.st_atime_ns, status.st_mtime_ns))
    after = module.stat()
    assert (after.st_size, after.st_mtime_ns) == (status.st_size, status.st_mtime_ns)
    assert not store_usable("read")


def test_a_stale_process_stays_stale(module: Path) -> None:
    module.rename(module.with_suffix(".aside"))
    assert not store_usable("read")
    module.with_suffix(".aside").rename(module)
    assert not store_usable("read")


def test_a_source_edited_before_its_identity_is_read_is_seen(tmp_path: Path) -> None:
    """The process may hold the text the file had when it was imported."""
    path = tmp_path / "checker.py"
    path.write_text("SCALE = 2.0\n")
    files = EngineFiles(time.time_ns() - _LATER_NS)
    files.watch(path, path.stat())
    assert not files.usable("read")


def test_an_entry_named_by_its_own_content_is_kept(
    module: Path, tmp_path: Path
) -> None:
    """No engine can have another value for it, so a record is never lost."""
    store = ArtifactStore(tmp_path / "store")
    module.write_text("SCALE = 3.0\n")
    key = content_digest(b"record")
    store.put("record", key, b"record", immutable=True)
    assert store.get("record", key, immutable=True) == b"record"
    assert skipped_accesses() == {}


def test_a_dependency_without_a_record_ends_it(
    module: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del module
    assert store_usable("read")
    (installed,) = [
        item
        for name, item in engine.required_distributions().items()
        if name == "blake3"
    ]
    assert installed is not None
    monkeypatch.setattr(engine, "_record_file", lambda distribution: None)
    monkeypatch.setattr(
        type(installed),
        "read_text",
        lambda self, name: (
            "Metadata-Version: 2.1\nName: blake3\nVersion: 1.0\n"
            if name == "METADATA"
            else None
        ),
    )
    engine._distribution_identity(installed)
    assert not store_usable("read")


def test_every_recorded_dependency_is_watched(module: Path) -> None:
    """An upgrade of a dependency while the process runs is seen as well."""
    del module
    watched = _engine_files.ENGINE_FILES.seen
    for name, item in engine.required_distributions().items():
        if item is not None and item.read_text("RECORD") is not None:
            record = engine._record_file(item)
            assert record is not None and str(record) in watched, name


def test_a_pass_is_neither_found_nor_kept(module: Path, tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "passes")
    cache.record("test", "code", "settings")
    assert cache.passed("test", "code", "settings")
    module.write_text("SCALE = 3.0\n")
    assert not cache.passed("test", "code", "settings")
    cache.record("another", "code", "settings")
    assert len(list((tmp_path / "passes").rglob("*.pass"))) == 1


def test_the_start_is_read_before_any_other_module_of_the_package() -> None:
    """A module imported earlier could change unseen."""
    source = Path(quivers.__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "order = []\n"
        "class Watch:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.startswith('quivers.'):\n"
        "            order.append(name)\n"
        "sys.meta_path.insert(0, Watch())\n"
        "import quivers\n"
        "print(order[0])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=str(source)),
        check=True,
    )
    assert done.stdout.strip() == "quivers._started"
