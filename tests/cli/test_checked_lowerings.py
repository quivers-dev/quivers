"""`qvr check` keeps compilers' checked lowerings in the project cache.

A lowering is keyed by the flat program's text (every imported module is in
it), the names it is lowered under, the tables it reads, and the engine
identity. A second check of an unchanged program reads the lowering; an edit
to the root or to an imported module, another engine, a corrupt entry, and
``--no-cache`` each lower again. Within one command, two compilers of one
program lower it once, and a module with typed holes is never kept.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path

import pytest

import quivers.cli._project_cache as project
import quivers.dsl.compiler.core as compiler_core
from quivers.cli import main
from quivers.cli._module_cache import LOWERING_NAMESPACE, StoredCheckedLowerings
from quivers.dsl.compiler import Compiler
from quivers.dsl.compiler._checked_lowerings import (
    decode_lowering,
    encode_lowering,
    using_checked_lowerings,
)
from quivers.dsl.modules import interpret_source
from quivers.incremental import ArtifactStore
from quivers.qiec.serialization import SerializationError

ROOT = """import std.semiring
import lib.facts as F

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, a, b
    rule left : need(a) |- need(b)
    rule finish : need(b) |- done(a)

define closure() : G.WeightedItems !{} =
    G.closure(G.weighted_cons(G.need(G.a), true, G.weighted_nil))

define size() : Int !{} =
    F.size()
"""

FACTS = """export define size() : Int !{} =
    return 1
"""


def _project(tmp_path: Path) -> Path:
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "facts.qvr").write_text(FACTS, encoding="utf-8")
    module = tmp_path / "model.qvr"
    module.write_text(ROOT, encoding="utf-8")
    return module


def _counted[**P, R](function: Callable[P, R], counted: list[str]) -> Callable[P, R]:
    """Wrap a function so each call is recorded before it runs.

    Parameters
    ----------
    function : Callable[P, R]
        The function to count.
    counted : list[str]
        The record each call appends to.

    Returns
    -------
    Callable[P, R]
        The function with the same signature, counting its calls.
    """

    def counting(*args: P.args, **kwargs: P.kwargs) -> R:
        counted.append("lower")
        return function(*args, **kwargs)

    return counting


@pytest.fixture
def lowerings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Count the lowerings compilers make."""
    counted: list[str] = []
    monkeypatch.setattr(
        compiler_core,
        "_lower_qvr_with_companions",
        _counted(compiler_core._lower_qvr_with_companions, counted),
    )
    return counted


def _check(module: Path, *options: str) -> None:
    assert main(["check", str(module), "--root", str(module.parent), *options]) == 0


def _store(tmp_path: Path) -> ArtifactStore:
    return ArtifactStore(tmp_path / ".qvr" / "cache")


def test_an_unchanged_program_is_checked_from_its_kept_lowering(
    tmp_path: Path, lowerings: list[str]
) -> None:
    module = _project(tmp_path)
    _check(module)
    made = len(lowerings)
    assert made >= 1
    assert _store(tmp_path).entries(LOWERING_NAMESPACE)
    _check(module)
    assert len(lowerings) == made


@pytest.mark.parametrize("edit", ["root", "import"])
def test_an_edit_to_the_root_or_an_import_lowers_again(
    tmp_path: Path, lowerings: list[str], edit: str
) -> None:
    module = _project(tmp_path)
    _check(module)
    made = len(lowerings)
    if edit == "root":
        module.write_text(
            ROOT.replace("atoms need, done, a, b", "atoms need, done, a, b, c")
        )
    else:
        (tmp_path / "lib" / "facts.qvr").write_text(FACTS.replace("1", "2"))
    _check(module)
    assert len(lowerings) > made
    again = len(lowerings)
    _check(module)
    assert len(lowerings) == again


def test_no_cache_lowers_afresh_and_keeps_nothing(
    tmp_path: Path, lowerings: list[str]
) -> None:
    module = _project(tmp_path)
    _check(module, "--no-cache")
    made = len(lowerings)
    assert not _store(tmp_path).entries(LOWERING_NAMESPACE)
    _check(module)
    assert len(lowerings) == 2 * made
    _check(module, "--no-cache")
    assert len(lowerings) == 3 * made


def test_another_engine_lowers_again(
    tmp_path: Path, lowerings: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _project(tmp_path)
    _check(module)
    made = len(lowerings)
    monkeypatch.setattr(project, "engine_identity", lambda: "0" * 64)
    _check(module)
    assert len(lowerings) == 2 * made


def test_a_corrupt_entry_is_rebuilt(tmp_path: Path, lowerings: list[str]) -> None:
    module = _project(tmp_path)
    _check(module)
    made = len(lowerings)
    store = _store(tmp_path)
    for entry in store.entries(LOWERING_NAMESPACE):
        payload = store.payload_path(LOWERING_NAMESPACE, entry.key)
        assert payload is not None
        payload.write_bytes(b"not a lowering")
    _check(module)
    assert len(lowerings) == 2 * made
    _check(module)
    assert len(lowerings) == 2 * made


def test_two_compilers_of_one_program_lower_it_once(lowerings: list[str]) -> None:
    flat = interpret_source(
        ROOT.replace("import lib.facts as F\n", "").replace(
            "    F.size()", "    return 1"
        )
    )
    with using_checked_lowerings(StoredCheckedLowerings(None, "engine")):
        first = Compiler(flat.module, module_name="m", file_path="m.qvr").qiec_module
        second = Compiler(flat.module, module_name="m", file_path="m.qvr").qiec_module
    assert lowerings == ["lower"]
    assert first is second
    Compiler(flat.module, module_name="m", file_path="m.qvr").qiec_module
    assert lowerings == ["lower", "lower"]


def test_a_program_with_holes_is_not_kept(tmp_path: Path, lowerings: list[str]) -> None:
    module = _project(tmp_path)
    module.write_text(ROOT.replace("    F.size()", "    return ?count"))
    _check(module)
    assert not _store(tmp_path).entries(LOWERING_NAMESPACE)


class _Planted:
    """A pickle that touches a file when it is unpickled."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[Callable[..., None], tuple[Path]]:
        return Path.touch, (self.marker,)


def test_an_entry_is_read_as_data_and_never_runs_code(
    tmp_path: Path, lowerings: list[str]
) -> None:
    """Mutation caught: a reader that unpickles would touch the marker. An
    entry holding a pickle, stored under a matching digest, is refused as
    data that is no stored lowering, removed, and made again."""
    module = _project(tmp_path)
    _check(module)
    made = len(lowerings)
    store = _store(tmp_path)
    marker = tmp_path / "unpickled"
    for entry in store.entries(LOWERING_NAMESPACE):
        store.put(
            LOWERING_NAMESPACE,
            entry.key,
            pickle.dumps(_Planted(marker)),
            label="planted",
        )
    _check(module)
    assert not marker.exists()
    assert len(lowerings) == 2 * made


def test_the_stored_form_reads_back_as_the_lowering() -> None:
    flat = interpret_source(
        ROOT.replace("import lib.facts as F\n", "").replace(
            "    F.size()", "    return 1"
        )
    )
    lowering = compiler_core._lower_qvr_with_companions(
        flat.module, module_name="m", file_path="m.qvr"
    )
    payload = encode_lowering(lowering)
    assert decode_lowering(payload) == lowering
    assert b"pickle" not in payload


def test_a_payload_of_another_layout_is_refused() -> None:
    with pytest.raises(SerializationError, match="layout"):
        decode_lowering(b'{"format": "checked-lowering/v0"}')
