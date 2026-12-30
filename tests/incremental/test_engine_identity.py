"""The engine identity reads source content and the build of every numerical backend."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from importlib import metadata
import json
from types import ModuleType
import os
from pathlib import Path
import sys

from packaging.utils import canonicalize_name
import pytest

import quivers
from quivers import _engine_files

from quivers.core.relations.engine.interchange import SCHEMA_VERSION
from quivers.incremental import engine
from quivers.incremental.engine import (
    backend_identities,
    compiler_identity,
    dependency_identities,
    engine_identity,
    source_fingerprint,
)


@pytest.fixture(autouse=True)
def _own_engine_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the trees a test writes out of what this process watches."""
    monkeypatch.setattr(_engine_files, "ENGINE_FILES", _engine_files.EngineFiles(0))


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


def _install(
    root: Path,
    name: str,
    *,
    version: str = "1.0",
    requires: tuple[str, ...] = (),
    extras: tuple[str, ...] = (),
    code: str = "VALUE = 1\n",
    record: str | None = "installed",
    direct_url: str | None = None,
) -> Path:
    """Write an installed distribution of one module.

    Parameters
    ----------
    root : Path
        The directory on the import path.
    name : str
        The distribution and its module.
    version : str
        The version.
    requires : tuple of str
        The ``Requires-Dist`` lines.
    extras : tuple of str
        The ``Provides-Extra`` names.
    code : str
        The module's text.
    record : str or None
        The digest the record states for the module, or None for no record.
    direct_url : str or None
        The text of ``direct_url.json``, when the distribution has one.

    Returns
    -------
    Path
        The module's file.
    """
    module = root / f"{name}.py"
    module.write_text(code)
    info = root / f"{name}-{version}.dist-info"
    info.mkdir()
    lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    lines += [f"Provides-Extra: {extra}" for extra in extras]
    lines += [f"Requires-Dist: {line}" for line in requires]
    (info / "METADATA").write_text("\n".join(lines) + "\n")
    if record is not None:
        (info / "RECORD").write_text(f"{name}.py,sha256={record},{len(code)}\n")
    if direct_url is not None:
        (info / "direct_url.json").write_text(direct_url)
    return module


@pytest.fixture
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An import path that holds only what the test installs.

    Parameters
    ----------
    tmp_path : Path
        A per-test directory.
    monkeypatch : pytest.MonkeyPatch
        Restores the import path afterwards.

    Yields
    ------
    Path
        The directory to install into.
    """
    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.setattr(sys, "path", [str(site)])
    dependency_identities.cache_clear()
    yield site
    dependency_identities.cache_clear()


def _dependencies() -> dict[str, str]:
    """The dependency identities as a new process would compute them."""
    dependency_identities.cache_clear()
    engine._file_digest.cache_clear()
    return dependency_identities()


def test_what_a_dependency_requires_is_a_dependency(environment: Path) -> None:
    """A requirement is followed through others, extras and markers included."""
    _install(
        environment,
        "quivers",
        requires=(
            "Direct_One[fast]>=1",
            'optional ; extra == "models"',
            'linter ; extra == "dev"',
            'elsewhere ; sys_platform == "no-such-platform"',
        ),
        extras=("models", "dev"),
    )
    _install(
        environment,
        "direct_one",
        requires=(
            "deep",
            'quick ; extra == "fast"',
            'unasked ; extra == "other"',
        ),
        extras=("fast", "other"),
    )
    # The cycle back to `direct_one` ends.
    _install(environment, "deep", version="2.0", requires=("direct-one",))
    _install(environment, "quick")
    _install(environment, "unasked")
    _install(environment, "linter")
    found = _dependencies()
    assert set(found) == {"direct-one", "deep", "quick", "optional", "linter"}
    assert found["optional"] == "absent"
    assert found["deep"].startswith("2.0+")


def test_another_build_of_a_dependency_changes_its_identity(environment: Path) -> None:
    """A build with the version of the last one has another record."""
    _install(environment, "quivers", requires=("checker",))
    _install(environment, "checker", record="first")
    first = _dependencies()
    (environment / "checker-1.0.dist-info" / "RECORD").write_text(
        "checker.py,sha256=second,10\n"
    )
    second = _dependencies()
    assert first["checker"].startswith("1.0+")
    assert second["checker"].startswith("1.0+")
    assert first != second


def test_an_editable_dependency_is_read_where_it_is_written(
    environment: Path, tmp_path: Path
) -> None:
    """The record of an editable install names no module, so its source is read."""
    source = tmp_path / "a checkout"
    source.mkdir()
    module = source / "checker.py"
    module.write_text("VALUE = 1\n")
    _install(environment, "quivers", requires=("checker",))
    _install(
        environment,
        "checker",
        direct_url=json.dumps({"url": source.as_uri(), "dir_info": {"editable": True}}),
    )
    first = _dependencies()
    module.write_text("VALUE = 2\n")
    assert _dependencies() != first


def test_a_dependency_installed_from_a_directory_is_read_by_content(
    environment: Path, tmp_path: Path
) -> None:
    """Editing the installed module is seen though the record stays as it was."""
    _install(environment, "quivers", requires=("checker",))
    module = _install(
        environment,
        "checker",
        direct_url=json.dumps({"url": tmp_path.as_uri(), "dir_info": {}}),
    )
    first = _dependencies()
    module.write_text("VALUE = 2\n")
    assert _dependencies() != first


def test_a_dependency_without_a_record_shares_no_entry(
    environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its files cannot be compared, so another process has another identity."""
    _install(environment, "quivers", requires=("checker",))
    _install(environment, "checker", record=None)
    first = _dependencies()
    assert _dependencies() == first
    monkeypatch.setattr(engine, "_UNRECORDED", "another process")
    assert _dependencies() != first


def test_the_identity_covers_the_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another build of one dependency is another engine."""
    before = engine_identity()
    others = {**dependency_identities(), "didactic": "another build"}
    monkeypatch.setattr(engine, "dependency_identities", lambda: others)
    assert engine_identity() != before


def _imported_modules() -> dict[str, str]:
    """Every top-level module the package imports, with a file that does."""
    found: dict[str, str] = {}
    root = Path(quivers.__file__).resolve().parent
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            else:
                continue
            for name in names:
                found.setdefault(name.split(".")[0], path.relative_to(root).as_posix())
    return found


def test_every_distribution_the_package_imports_is_in_the_identity() -> None:
    """An import of a distribution the identity omits fails here."""
    identities = dependency_identities()
    owners = metadata.packages_distributions()
    missing = {
        name: path
        for name, path in _imported_modules().items()
        if name != "quivers"
        and name not in sys.stdlib_module_names
        and not {str(canonicalize_name(owner)) for owner in owners.get(name, ())}
        & set(identities)
    }
    # This module is written out for a program that runs in NumPyro's own
    # environment. Quivers never imports it.
    assert missing == {
        "jax": "transpile/runtime_numpyro.py",
        "numpyro": "transpile/runtime_numpyro.py",
    }


def test_the_compiler_identity_leaves_out_the_packages_of_the_extras(
    environment: Path,
) -> None:
    """A package that only an extra asks for is no part of what compiles a module."""
    _install(
        environment,
        "quivers",
        requires=("checker", 'model ; extra == "models"'),
        extras=("models",),
    )
    _install(environment, "checker", requires=("deep",), record="first")
    _install(environment, "deep", record="first")
    compiler, whole = compiler_identity(), engine_identity()

    _install(environment, "model")
    dependency_identities.cache_clear()
    assert compiler_identity() == compiler
    assert engine_identity() != whole

    for name in ("checker", "deep"):
        dependency_identities.cache_clear()
        before = compiler_identity()
        (environment / f"{name}-1.0.dist-info" / "RECORD").write_text(
            f"{name}.py,sha256=second,10\n"
        )
        dependency_identities.cache_clear()
        assert compiler_identity() != before


@pytest.mark.parametrize(
    "path",
    ["compiler.py", "cli/migrations/hop.py", "_grammar_manifest.py"],
    ids=["checker", "hop", "grammar snapshot pins"],
)
def test_the_compiler_identity_covers_what_a_migration_runs(
    source_tree: Path, path: str
) -> None:
    file = source_tree.parent / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("VALUE = 1\n")
    source_fingerprint.cache_clear()
    before = compiler_identity()
    file.write_text("VALUE = 2\n")
    source_fingerprint.cache_clear()
    assert compiler_identity() != before
