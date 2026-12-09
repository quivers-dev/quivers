"""Derived declarations persist in the project store, one entry per request.

A module whose meta phase only derives instances is served from the store
when every derivation of it is stored under the same sources and engine:
the meta module is then not checked and no handler runs. A changed family,
a changed engine, and a corrupt entry each miss; a module whose lines move
finds its derivations again with their positions moved.
"""

from __future__ import annotations


import pytest

import quivers.dsl.meta.phase as phase
from quivers.cli import main
from quivers.dsl import parse
from quivers.dsl.meta import persisting_meta_library
from quivers.dsl.meta.phase import DERIVATION_NAMESPACE, expand_meta
from quivers.incremental import ArtifactStore, engine_identity

SOURCE = """family Shape : Type deriving (Eq, Show)
    constructor Dot : Shape
    constructor Box : Int * Int -> Shape

export define same(x : Shape, y : Shape) : Bool !{} =
    let result <- Shape.eq(x, y)
    return result
"""


def _expand(source: str, store: ArtifactStore | None, engine: str | None = None):
    module = parse(source)
    if store is None:
        return expand_meta(module, module_name="shapes", file_path="shapes.qvr")
    with persisting_meta_library(store, engine=engine or engine_identity()):
        return expand_meta(module, module_name="shapes", file_path="shapes.qvr")


def _entries(store: ArtifactStore) -> int:
    return len(store.entries(DERIVATION_NAMESPACE))


@pytest.fixture
def no_meta_check(monkeypatch: pytest.MonkeyPatch):
    """Make a check of the meta module, or a handler run, fail the test."""

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("the meta phase ran instead of reading the store")

    def arm() -> None:
        monkeypatch.setattr(phase, "_check_meta_module", refuse)
        monkeypatch.setattr(phase._MetaPhase, "_evaluate", refuse)

    return arm


def test_a_stored_derivation_is_read_instead_of_derived(tmp_path, no_meta_check):
    store = ArtifactStore(tmp_path / "cache")
    cold = _expand(SOURCE, None)
    first = _expand(SOURCE, store)
    assert _entries(store) == 2
    assert first.module == cold.module
    no_meta_check()
    warm = _expand(SOURCE, store)
    assert warm.module == cold.module
    assert [item.provenance for item in warm.generated] == [
        item.provenance for item in cold.generated
    ]


def test_moved_lines_find_the_stored_derivations_at_their_new_site(
    tmp_path, no_meta_check
):
    store = ArtifactStore(tmp_path / "cache")
    _expand(SOURCE, store)
    moved = "# a comment\n# and another\n\n" + SOURCE
    cold = _expand(moved, None)
    no_meta_check()
    warm = _expand(moved, store)
    assert warm.module == cold.module
    assert {item.provenance.site_line for item in warm.generated} == {4}


def test_a_changed_family_or_engine_misses(tmp_path):
    store = ArtifactStore(tmp_path / "cache")
    _expand(SOURCE, store)
    assert _entries(store) == 2
    changed = SOURCE.replace(
        "constructor Dot : Shape", "constructor Dot : Int -> Shape"
    )
    expansion = _expand(changed, store)
    assert _entries(store) == 4
    assert expansion.module == _expand(changed, None).module
    _expand(SOURCE, store, engine="0" * 64)
    assert _entries(store) == 6


def test_a_corrupt_entry_is_discarded_and_derived_again(tmp_path, no_meta_check):
    store = ArtifactStore(tmp_path / "cache")
    cold = _expand(SOURCE, store)
    for entry in store.entries(DERIVATION_NAMESPACE):
        path = store.payload_path(DERIVATION_NAMESPACE, entry.key)
        assert path is not None
        path.write_bytes(b'{"site": [1, 0], "generated": "not a list"}')
    again = _expand(SOURCE, store)
    assert again.module == cold.module
    assert _entries(store) == 2
    # the rewritten entries read: the next run is served from the store
    no_meta_check()
    assert _expand(SOURCE, store).module == cold.module


def test_the_engine_identity_covers_version_grammar_and_sources(monkeypatch):
    import quivers.incremental.engine as engine

    base = engine.engine_identity()
    monkeypatch.setattr(engine, "__version__", "0.0.0-other")
    assert engine.engine_identity() != base
    monkeypatch.undo()
    assert engine.engine_identity() == base
    head = engine.GRAMMAR_ASSETS["HEAD"]
    monkeypatch.setitem(
        engine.GRAMMAR_ASSETS, "HEAD", head.with_(compiled_inputs_sha256="0" * 64)
    )
    assert engine.engine_identity() != base
    monkeypatch.undo()
    monkeypatch.setattr(engine, "source_fingerprint", lambda: "edited")
    assert engine.engine_identity() != base


def test_qvr_check_keeps_derivations_in_the_project(tmp_path, capsys, no_meta_check):
    (tmp_path / ".qvr").mkdir()
    module = tmp_path / "shapes.qvr"
    module.write_text(SOURCE, encoding="utf-8")
    assert main(["check", str(module)]) == 0
    store = ArtifactStore(tmp_path / ".qvr" / "cache")
    assert _entries(store) == 2
    assert (tmp_path / ".qvr" / "cache" / ".gitignore").read_text() == "*\n"
    no_meta_check()
    assert main(["check", str(module)]) == 0
    assert "OK" in capsys.readouterr().out
