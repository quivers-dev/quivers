"""A lazy module imports its module once, on the first read of a name.

Each test writes a fresh module whose body appends a line to a log file
each time it executes, so the log counts the executions of the module.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

from quivers._lazy import LazyModule, lazy_module


def _write_module(root: Path, name: str, delay: float = 0.0) -> Path:
    log = root / f"{name}.log"
    pause = (
        "from tests._concurrent import suspend"
        if sys.platform == "emscripten" and delay
        else "from time import sleep as suspend"
    )
    (root / f"{name}.py").write_text(
        f"{pause}\n"
        f"with open({str(log)!r}, 'a') as handle:\n"
        "    handle.write('run\\n')\n"
        f"suspend({delay})\n"
        "VALUE = 41\n"
        "def answer():\n"
        "    return VALUE + 1\n"
    )
    return log


def _runs(log: Path) -> int:
    return len(log.read_text().splitlines()) if log.exists() else 0


@pytest.fixture
def module_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def test_declaring_a_lazy_module_imports_nothing(module_root: Path) -> None:
    log = _write_module(module_root, "lazy_declared")
    module = lazy_module("lazy_declared")
    assert isinstance(module, LazyModule)
    assert not module.imported
    assert "lazy_declared" not in sys.modules
    assert _runs(log) == 0
    assert "not imported" in repr(module)


def test_the_first_read_imports_the_module_once(module_root: Path) -> None:
    log = _write_module(module_root, "lazy_read")
    module = lazy_module("lazy_read")
    assert module.answer() == 42
    assert module.VALUE == 41
    assert module.imported
    assert _runs(log) == 1
    # the module in sys.modules is the one every ordinary import shares
    real = sys.modules["lazy_read"]
    assert module.answer is real.answer
    assert "VALUE" in dir(module)


def test_a_rebound_global_is_seen_through_the_placeholder(module_root: Path) -> None:
    _write_module(module_root, "lazy_rebound")
    module = lazy_module("lazy_rebound")
    module.VALUE = 1
    assert sys.modules["lazy_rebound"].VALUE == 1
    assert module.answer() == 2
    del module.VALUE
    with pytest.raises(AttributeError):
        module.VALUE  # noqa: B018


def test_two_threads_reading_at_once_execute_the_module_once(
    module_root: Path,
) -> None:
    # the module sleeps while it executes, so the second thread reads
    # while the first is still importing
    log = _write_module(module_root, "lazy_raced", delay=0.3)
    module = lazy_module("lazy_raced")
    if sys.platform == "emscripten":
        from tests._concurrent import overlapping

        assert overlapping(lambda _: module.answer(), 2, 2) == [42, 42]
        assert _runs(log) == 1
        return
    start = threading.Barrier(2)
    answers: list[int] = []
    failures: list[BaseException] = []

    def read() -> None:
        start.wait()
        try:
            answers.append(module.answer())
        except BaseException as error:  # noqa: BLE001
            failures.append(error)

    threads = [threading.Thread(target=read) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert failures == []
    assert answers == [42, 42]
    assert _runs(log) == 1


def test_a_missing_module_fails_when_read_not_when_declared() -> None:
    module = lazy_module("lazy_absent_module")
    with pytest.raises(ModuleNotFoundError):
        module.anything  # noqa: B018
    assert not module.imported


@pytest.mark.parametrize("name", ["", ".relative"])
def test_a_lazy_module_needs_an_absolute_name(name: str) -> None:
    with pytest.raises(ValueError, match="absolute name"):
        lazy_module(name)
