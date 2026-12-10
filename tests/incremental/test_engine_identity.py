"""The engine identity reads source content and the build of every numerical backend."""

from __future__ import annotations

from collections.abc import Iterator
from types import ModuleType
import os
from pathlib import Path
import sys

import pytest

from quivers.core.relations.engine.interchange import SCHEMA_VERSION
from quivers.incremental import engine
from quivers.incremental.engine import (
    backend_identities,
    engine_identity,
    source_fingerprint,
)


def _write_tree(root: Path) -> Path:
    """Write a small source tree and return its compiler file.

    Parameters
    ----------
    root : Path
        The directory to write under.

    Returns
    -------
    Path
        The tree's ``compiler.py``.
    """
    (root / "quivers" / "stdlib").mkdir(parents=True)
    compiler = root / "quivers" / "compiler.py"
    compiler.write_text("SCALE = 2.0\n")
    (root / "quivers" / "stdlib" / "prelude.qvr").write_text("object A : FinSet 2\n")
    return compiler


@pytest.fixture
def source_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point the engine's source root at a fresh tree.

    Parameters
    ----------
    tmp_path : Path
        A per-test directory.
    monkeypatch : pytest.MonkeyPatch
        Restores the root and the fingerprint cache afterwards.

    Yields
    ------
    Path
        The tree's ``compiler.py``.
    """
    compiler = _write_tree(tmp_path)
    monkeypatch.setattr(engine, "_SOURCE_ROOT", tmp_path)
    source_fingerprint.cache_clear()
    yield compiler
    source_fingerprint.cache_clear()


def _identity_after_restart() -> str:
    """The engine identity as a new process would compute it.

    Returns
    -------
    str
        The identity with the per-process fingerprint recomputed.
    """
    source_fingerprint.cache_clear()
    return engine_identity()


def test_a_touched_but_unchanged_file_keeps_the_identity(source_tree: Path) -> None:
    """Touching a source file without changing its bytes keeps every cached artifact.

    Parameters
    ----------
    source_tree : Path
        The tree's compiler file.
    """
    before = _identity_after_restart()
    status = source_tree.stat()
    os.utime(source_tree, ns=(status.st_atime_ns, status.st_mtime_ns + 10**9))
    assert source_tree.stat().st_mtime_ns != status.st_mtime_ns
    assert _identity_after_restart() == before


def test_a_one_byte_edit_changes_the_identity(source_tree: Path) -> None:
    """Editing one byte of a source file misses every artifact the old source computed.

    Parameters
    ----------
    source_tree : Path
        The tree's compiler file.
    """
    before = _identity_after_restart()
    source_tree.write_text("SCALE = 3.0\n")
    assert _identity_after_restart() != before


def test_an_edit_that_keeps_size_and_time_changes_the_identity_in_a_new_process(
    source_tree: Path,
) -> None:
    """An edit restoring the size and modification time is still read by content.

    Parameters
    ----------
    source_tree : Path
        The tree's compiler file.
    """
    before = _identity_after_restart()
    status = source_tree.stat()
    source_tree.write_text("SCALE = 3.0\n")
    os.utime(source_tree, ns=(status.st_atime_ns, status.st_mtime_ns))
    engine._file_digest.cache_clear()
    assert _identity_after_restart() != before


def test_a_filesystem_metadata_file_beside_a_module_keeps_the_identity(
    source_tree: Path,
) -> None:
    """An AppleDouble ``._x.py`` or a ``.DS_Store`` beside a module is not package content.

    Parameters
    ----------
    source_tree : Path
        The tree's compiler file.
    """
    before = _identity_after_restart()
    package = source_tree.parent
    (package / "._x.py").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X")
    (package / "._compiler.py").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X")
    (package / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    (package / "stdlib" / "._prelude.qvr").write_bytes(b"\x00\x05\x16\x07")
    assert _identity_after_restart() == before


def test_bytecode_caches_are_not_package_content(source_tree: Path) -> None:
    """A module's bytecode cache is derived from it and does not enter the identity.

    Parameters
    ----------
    source_tree : Path
        The tree's compiler file.
    """
    before = _identity_after_restart()
    cache = source_tree.parent / "__pycache__"
    cache.mkdir()
    (cache / "compiler.cpython-314.pyc").write_bytes(b"\xcb\r\r\n bytecode")
    assert _identity_after_restart() == before


def test_package_data_of_any_kind_enters_the_identity(source_tree: Path) -> None:
    """A data file the package reads, such as a transpiler runtime, is package content.

    Parameters
    ----------
    source_tree : Path
        The tree's compiler file.
    """
    before = _identity_after_restart()
    runtime = source_tree.parent / "runtime_probability.js"
    runtime.write_text("function draw() { return 0; }\n")
    with_runtime = _identity_after_restart()
    assert with_runtime != before
    runtime.write_text("function draw() { return 1; }\n")
    assert _identity_after_restart() != with_runtime


def test_the_fingerprint_is_cached_per_process(source_tree: Path) -> None:
    """Within a process the fingerprint is read once; a later edit needs a new process.

    Parameters
    ----------
    source_tree : Path
        The tree's compiler file.
    """
    first = source_fingerprint()
    source_tree.write_text("SCALE = 3.0\n")
    assert source_fingerprint() == first
    source_fingerprint.cache_clear()
    assert source_fingerprint() != first


def _install_arcweight(root: Path, version: str, build: bytes) -> None:
    """Write a package named `arcweight` with a version and a build file.

    It declares the interchange schema Quivers reads, as an installed
    ArcWeight the engine can load does.

    Parameters
    ----------
    root : Path
        The directory put on the import path.
    version : str
        The package's ``__version__``.
    build : bytes
        The bytes of its compiled extension file.
    """
    package = root / "arcweight"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(
        f"__version__ = {version!r}\nARRAY_SCHEMA_VERSION = {SCHEMA_VERSION}\n"
    )
    (package / "_arcweight.abi3.so").write_bytes(build)


@pytest.fixture
def isolated_arcweight(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """Forget any imported `arcweight` for the test, and restore it afterwards.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores the import path afterwards.

    Yields
    ------
    pytest.MonkeyPatch
        The same monkeypatch.
    """
    original: ModuleType | None = sys.modules.pop("arcweight", None)
    try:
        yield monkeypatch
    finally:
        sys.modules.pop("arcweight", None)
        if original is not None:
            sys.modules["arcweight"] = original


def test_the_identity_differs_between_arcweight_importable_and_not(
    tmp_path: Path, isolated_arcweight: pytest.MonkeyPatch
) -> None:
    """An engine that can load ArcWeight and one that cannot never share an artifact.

    Parameters
    ----------
    tmp_path : Path
        Holds the installed package.
    isolated_arcweight : pytest.MonkeyPatch
        Controls the import path; the module table is restored after the test.
    """
    _install_arcweight(tmp_path, "0.3.0", b"\x7fELF build one")
    isolated_arcweight.syspath_prepend(str(tmp_path))
    importable = engine_identity()
    loaded = backend_identities()["arcweight"]
    assert loaded.startswith("0.3.0+")

    del sys.modules["arcweight"]
    unloadable = tmp_path / "unloadable" / "arcweight"
    unloadable.mkdir(parents=True)
    (unloadable / "__init__.py").write_text(
        'raise ImportError("no compiled extension")\n'
    )
    isolated_arcweight.syspath_prepend(str(unloadable.parent))
    assert backend_identities()["arcweight"] == "absent"
    assert engine_identity() != importable


def test_the_identity_names_the_arcweight_build(
    tmp_path: Path, isolated_arcweight: pytest.MonkeyPatch
) -> None:
    """Two builds of one ArcWeight version are different engines.

    Parameters
    ----------
    tmp_path : Path
        Holds the two installs.
    isolated_arcweight : pytest.MonkeyPatch
        Controls the import path; the module table is restored after the test.
    """
    _install_arcweight(tmp_path / "one", "0.3.0", b"\x7fELF build one")
    _install_arcweight(tmp_path / "two", "0.3.0", b"\x7fELF build two")
    isolated_arcweight.syspath_prepend(str(tmp_path / "one"))
    first = backend_identities()["arcweight"]
    del sys.modules["arcweight"]
    isolated_arcweight.syspath_prepend(str(tmp_path / "two"))
    second = backend_identities()["arcweight"]
    assert first.startswith("0.3.0+") and second.startswith("0.3.0+")
    assert first != second


def test_the_identity_names_the_numerical_backends() -> None:
    """The torch and NumPy versions enter the identity next to ArcWeight's."""
    identities = backend_identities()
    assert set(identities) == {"torch", "numpy", "arcweight"}
