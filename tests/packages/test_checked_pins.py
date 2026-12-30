"""A dependency pin may stand in for its check only at its signed address."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from shutil import copytree
from unittest.mock import Mock

import pytest

from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.incremental._signing import sign
from quivers.incremental.store import ArtifactStore
from quivers.packages import _checked_pins, workspace
from quivers.packages.workspace import PackageError, Workspace

from tests.packages._support import (
    Registry,
    isolate_git,
    package_manifest,
    write_package,
)


@pytest.fixture
def checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setenv("QVR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "private"))
    count = Mock(wraps=workspace.check_flat_program)
    monkeypatch.setattr(workspace, "check_flat_program", count)
    return count


def _checked(checks: Mock) -> Counter[str]:
    names = Counter(call.kwargs["module_name"] for call in checks.call_args_list)
    checks.reset_mock()
    return names


def _sources(directory: Path, count: int = 3) -> Path:
    names = tuple(f"dep{i}" for i in range(count))
    imports = "".join(f'{name} = {{ path = "../{name}" }}\n' for name in names)
    copy = "import dep0 as D\nexport define n() : Int !{} =\n    D.n()\n"
    for i, name in enumerate(names):
        # Dep1 imports dep0. An edit to dep0 should affect both, even if
        # the interface of dep0 remains the same.
        write_package(
            directory / name,
            package_manifest(
                name,
                "1.0.0",
                'dep0 = { path = "../dep0" }\n' if i == 1 else "",
                modules=(name,),
            ),
            {
                name: copy
                if i == 1
                else f"export define n() : Int !{{}} =\n    return {i}\n"
            },
        )
    for root in ("app", "client"):
        write_package(
            directory / root,
            package_manifest(
                root, "1.0.0", imports, modules=(root,), extra="[features]\nfull = []\n"
            ),
            {root: copy},
        )
    return directory / "app"


def test_twenty_dependencies_are_checked_once_across_roots_and_checkouts(
    tmp_path: Path, checks: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _sources(tmp_path / "first", 20)
    dependencies = Counter(f"dep{i}" for i in range(20))
    lock = Workspace(app).lock()
    assert _checked(checks) == dependencies + Counter(["app"])
    assert Workspace(app).build(offline=True)[0] == lock
    assert _checked(checks) == Counter(["app"])

    client = app.parent / "client"
    other = Workspace(client).lock()
    assert Workspace(client).build(offline=True)[0] == other
    assert _checked(checks) == Counter(["client", "client"])

    restored = copytree(tmp_path / "cache", tmp_path / "restored")
    monkeypatch.setenv("QVR_CACHE_DIR", str(restored))
    fresh = copytree(app.parent, tmp_path / "second") / "client"
    app.parent.rename(tmp_path / "moved")
    assert Workspace(fresh).build(offline=True)[0] == other
    assert Workspace(fresh).lock() == other
    assert _checked(checks) == Counter(["client", "client"])

    monkeypatch.setenv("QVR_CACHE_DIR", str(tmp_path / "empty"))
    assert Workspace(fresh).lock() == other
    assert _checked(checks) == dependencies + Counter(["client"])


def test_engine_features_and_import_closures_invalidate_checks(
    tmp_path: Path, checks: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _sources(tmp_path)
    original = Workspace(root).lock()
    all_modules = Counter(["dep0", "dep1", "dep2", "app"])
    assert _checked(checks) == all_modules
    with monkeypatch.context() as patch:
        patch.setattr(_checked_pins, "engine_identity", lambda: "another compiler")
        assert Workspace(root).plan_lock() == original
        assert _checked(checks) == all_modules

    Workspace(root).plan_lock(features=("full",))
    assert _checked(checks) == all_modules
    assert Workspace(root).plan_lock() == original
    assert _checked(checks) == Counter(["app"])
    source = tmp_path / "dep0" / "dep0.qvr"
    source.write_text(source.read_text().replace("return 0", "return 99"))
    assert Workspace(root).plan_lock() != original
    assert _checked(checks) == Counter(["dep0", "dep1", "app"])
    with pytest.raises(PackageError, match="package-pin-mismatch"):
        Workspace(root).build(offline=True)
    assert not _checked(checks)


def test_failed_checks_repeat_with_the_same_diagnostic_as_an_empty_store(
    tmp_path: Path, checks: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _sources(tmp_path)
    Workspace(root).lock()
    checks.reset_mock()
    source = tmp_path / "dep2" / "dep2.qvr"
    source.write_text(source.read_text().replace("return 2", "return false"))
    diagnostics = []
    for cache in ("cache", "cache", "empty"):
        monkeypatch.setenv("QVR_CACHE_DIR", str(tmp_path / cache))
        with pytest.raises(
            QiecDiagnosticError, match="computation body returns Bool, expected Int"
        ) as raised:
            Workspace(root).plan_lock()
        diagnostics.append(str(raised.value))
        assert _checked(checks)["dep2"] == 1
    assert diagnostics[0] == diagnostics[1] == diagnostics[2]
    source.unlink()
    monkeypatch.setenv("QVR_CACHE_DIR", str(tmp_path / "cache"))
    with pytest.raises(PackageError, match="package-module-missing"):
        Workspace(root).build(offline=True)


def test_only_the_right_signer_address_and_payload_permit_reuse(
    tmp_path: Path, checks: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _sources(tmp_path)
    original = Workspace(root).lock()
    checks.reset_mock()
    store = ArtifactStore.for_project(root)
    entries = {entry.label: entry for entry in store.entries("checked-pin")}
    target = entries["dep2"]
    swapped = store.get(target.namespace, entries["dep0"].key)
    assert swapped is not None
    for entry in (
        swapped,
        b"0" * 64,
        sign(f"checked-pin/v1\0{target.key}\0".encode() + b"z" * 64),
    ):
        store.put(target.namespace, target.key, entry)
        assert Workspace(root).plan_lock() == original
        assert _checked(checks) == Counter(["dep2", "app"])
    path = store.payload_path(target.namespace, target.key)
    assert path is not None
    path.write_bytes(b"corrupt")
    assert Workspace(root).plan_lock() == original
    assert _checked(checks) == Counter(["dep2", "app"])
    assert Workspace(root).plan_lock() == original
    assert _checked(checks) == Counter(["app"])
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "another-account"))
    assert Workspace(root).plan_lock() == original
    assert _checked(checks) == Counter(["dep0", "dep1", "dep2", "app"])


def test_workers_read_the_same_signed_results_as_a_serial_lock(
    tmp_path: Path, checks: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quivers.packages import _lock_workers

    project = Workspace(_sources(tmp_path))
    locked = project.lock()
    checks.reset_mock()
    # Exercise the worker entry points without spawning extra interpreters.
    for name in ("_workspace", "_read", "_bodies"):
        monkeypatch.setattr(_lock_workers, name, None, raising=False)
    monkeypatch.setattr(_lock_workers.torch, "set_num_threads", lambda n: None)
    _lock_workers._initialize(
        project.root, project.standard_library_root, project.resolve().model_dump_json()
    )
    package = locked.package("dep1")
    assert package is not None
    assert _lock_workers._check("dep1") == ((), package.modules[0].model_dump_json())
    assert _lock_workers._check("app") is not None
    assert _checked(checks) == Counter(["app"])


def test_offline_build_reuses_restored_pins_and_sources(
    tmp_path: Path, checks: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolate_git(monkeypatch, tmp_path)
    registry = Registry(tmp_path)
    registry.published("words", "1.0.0")
    root = write_package(
        tmp_path / "app",
        package_manifest(
            "app",
            "1.0.0",
            'words = { version = "1.0.0", index = "main" }\n',
            f'main = "{registry.index_url}"\n',
        ),
        {
            "app.lib": "import words.lib as W\nexport define n() : Int !{} =\n    return 1\n"
        },
    )
    checks.reset_mock()
    lock = Workspace(root).lock()
    assert _checked(checks) == Counter(["app.lib", "words.lib"])
    fresh = copytree(root, tmp_path / "fresh")
    restored = copytree(tmp_path / "cache", tmp_path / "restored")
    monkeypatch.setenv("QVR_CACHE_DIR", str(restored))
    for path in ("app", "index.git", "words.git"):
        (tmp_path / path).rename(tmp_path / f"moved-{path}")

    def refuse_fetch(*args: object, **kwargs: object) -> None:
        pytest.fail("offline check attempted to fetch a package")

    monkeypatch.setattr(workspace.GitCache, "fetch", refuse_fetch)
    locked, modules = Workspace(fresh).build(offline=True)
    assert locked == lock
    assert modules[0].qiec is not None
    assert _checked(checks) == Counter(["app.lib"])
