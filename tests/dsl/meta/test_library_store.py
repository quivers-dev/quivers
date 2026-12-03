"""The checked meta-phase library persists in the project store."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

import quivers
import quivers.dsl.meta.phase as phase
from quivers.dsl.meta import (
    LIBRARY_NAMESPACE,
    checked_library,
    library_key,
    meta_library,
    persisting_meta_library,
)
from quivers.incremental import ArtifactStore, engine_identity
from quivers.qiec.module import QiecModule

LATER_PROCESS = textwrap.dedent(
    """
    import sys
    from pathlib import Path

    import quivers.dsl.meta.phase as phase
    from quivers.dsl import parse
    from quivers.dsl.meta import persisting_meta_library
    from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
    from quivers.incremental import ArtifactStore, engine_identity
    from quivers.qiec.execution import run_named


    def refuse():
        raise AssertionError("the library was checked again")


    phase._check_library = refuse
    source = '''family Shape : Type deriving (Eq, Show)
        constructor Dot : Shape
        constructor Box : Int * Int -> Shape

    define same(x : Shape, y : Shape) : Bool !{} =
        let result <- Shape.eq(x, y)
        return result

    define picture() : String !{} =
        let shown <- Shape.show(Box(2, 3))
        return shown
    '''
    store = ArtifactStore(Path(sys.argv[1]))
    with persisting_meta_library(store, engine=engine_identity()):
        module = lower_qvr_to_qiec(parse(source), file_path="shapes.qvr")
    print(run_named(module, "picture", ()).value)
    """
)


def _store(tmp_path: Path) -> ArtifactStore:
    return ArtifactStore(tmp_path / "cache")


def _checked(store: ArtifactStore, engine: str | None = None) -> QiecModule:
    """Check the library inside a persisting block."""
    with persisting_meta_library(store, engine=engine or engine_identity()):
        return checked_library()


def _fresh_process(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Forget the process's checked library and count the checks that follow."""
    checks: list[int] = []
    check = phase._check_library

    def counted() -> QiecModule:
        checks.append(1)
        return check()

    monkeypatch.setattr(phase, "_LIBRARY_CHECKS", {})
    monkeypatch.setattr(phase, "_LIBRARY_PERSISTED", set())
    monkeypatch.setattr(phase, "_check_library", counted)
    return checks


def test_the_checked_library_is_written_under_its_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    checks = _fresh_process(monkeypatch)
    checked = _checked(store)
    assert checks == [1]
    (entry,) = store.entries(LIBRARY_NAMESPACE)
    assert entry.key == library_key(engine_identity())
    assert _checked(store) is checked
    assert checks == [1]


def test_a_later_process_reuses_the_persisted_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    _fresh_process(monkeypatch)
    _checked(store)
    source = Path(quivers.__file__).resolve().parents[1]
    environment = dict(os.environ, PYTHONPATH=str(source))
    completed = subprocess.run(
        [sys.executable, "-c", LATER_PROCESS, str(store.root)],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "Box(2, 3)"


def test_a_persisted_library_is_read_without_checking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    _fresh_process(monkeypatch)
    written = _checked(store)
    checks = _fresh_process(monkeypatch)
    read = _checked(store)
    assert checks == []
    assert read == written


def test_another_engine_misses_the_persisted_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    _fresh_process(monkeypatch)
    _checked(store)
    checks = _fresh_process(monkeypatch)
    _checked(store, "another engine")
    assert checks == [1]
    assert {entry.key for entry in store.entries(LIBRARY_NAMESPACE)} == {
        library_key(engine_identity()),
        library_key("another engine"),
    }


def test_an_edited_library_misses_the_persisted_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    _fresh_process(monkeypatch)
    _checked(store)
    original = library_key(engine_identity())
    checks = _fresh_process(monkeypatch)
    edited = meta_library().with_(digest="an edited library")
    monkeypatch.setattr(phase, "meta_library", lambda: edited)
    assert library_key(engine_identity()) != original
    _checked(store)
    assert checks == [1]
    assert len(store.entries(LIBRARY_NAMESPACE)) == 2
