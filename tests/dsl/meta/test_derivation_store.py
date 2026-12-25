"""Derived declarations persist in the project store, one entry per request.

A module whose meta phase only derives instances is served from the store
when every derivation of it is stored under the same sources and engine:
the meta module is then not checked and no handler runs. A changed family,
a changed engine, and a corrupt entry each miss; a module whose lines move
finds its derivations again, placed where its clauses are.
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
    constructor Box : Int, Int -> Shape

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


@pytest.mark.parametrize("persisted", [True, False], ids=["store", "process"])
def test_a_spacing_edit_reads_the_derivations_at_their_new_column(
    tmp_path, monkeypatch, no_meta_check, persisted
):
    monkeypatch.setattr(phase, "_DERIVED", type(phase._DERIVED)())
    spaced = SOURCE.replace("Type deriving", "Type   deriving", 1)
    fresh = _expand(spaced, None)
    phase._DERIVED.clear()
    store = ArtifactStore(tmp_path / "cache") if persisted else None
    first = _expand(SOURCE, store)
    no_meta_check()
    second = _expand(spaced, store)
    # the text is that of a fresh derivation, every position included
    assert second.module.model_dump_json() == fresh.module.model_dump_json()
    assert second.generated == fresh.generated
    columns = [
        {item.provenance.site_col for item in expansion.generated}
        for expansion in (first, second)
    ]
    assert columns[1] == {column + 2 for column in columns[0]}
    assert _expand(SOURCE, store).generated == first.generated
    if store is not None:
        assert _entries(store) == 2


def test_a_moved_handler_is_reported_where_it_is(tmp_path, no_meta_check):
    store = ArtifactStore(tmp_path / "cache")
    first = _expand(PROBE, store)
    moved = PROBE.replace("meta define Count", "\n\nmeta define Count", 1)
    phase._DERIVED.clear()
    fresh = _expand(moved, None)
    no_meta_check()
    second = _expand(moved, store)
    assert second.module.model_dump_json() == fresh.module.model_dump_json()
    assert second.generated == fresh.generated
    lines = [
        {
            item.provenance.generator_line
            for item in expansion.generated
            if item.provenance.generator == "Count"
        }
        for expansion in (first, second)
    ]
    assert lines[1] == {line + 2 for line in lines[0]}


def test_a_stored_derivation_holds_no_position(tmp_path):
    def stored(source: str, name: str) -> dict[str, bytes]:
        store = ArtifactStore(tmp_path / name)
        _expand(source, store)
        return {
            entry.key: store.get(DERIVATION_NAMESPACE, entry.key)
            for entry in store.entries(DERIVATION_NAMESPACE)
        }

    spaced = "\n\n" + SOURCE.replace("Type deriving", "Type   deriving", 1)
    plain = stored(SOURCE, "plain")
    assert len(plain) == 2
    assert plain == stored(spaced, "spaced")


def test_a_generated_node_away_from_its_site_is_not_stored():
    node = {"line": 3, "col": 4, "body": [{"line": 3, "col": 5}]}
    with pytest.raises(ValueError, match="line 3, col 5 is not at its site"):
        phase._unplaced(node, 3, 4)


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
        path.write_bytes(b'{"queried": null, "generated": "not a list"}')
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
    monkeypatch.setattr(engine, "QIEC_WIRE_FORMAT", "qiec-json/other")
    assert engine.engine_identity() != base
    monkeypatch.undo()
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


PROBE = """meta define Probe(d : Desc, instances : Seq[String]) : Seq[SynDecl] !{} =
    case d
        Desc(family, parameters, _, _) =>
            let present <- seq_contains(instances, "helper")
            let name <- instance_name(family, "probe")
            let t <- family_type(family, parameters, (SeqNil : Seq[SynIndex]))
            let answer <- as_count(present)
            let declaration : SynDecl = DeclComputation(name, parameters, SeqCons(Param("x", t), SeqNil), TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(answer)))
            return SeqCons(declaration, SeqNil)

meta define as_count(present : Bool) : Int !{} =
    if present then
        return 1
    else
        return 0

meta define Count(d : Desc, instances : Seq[String]) : Seq[SynDecl] !{} =
    case d
        Desc(family, parameters, _, _) =>
            let n <- count_names(instances)
            let name <- instance_name(family, "count")
            let t <- family_type(family, parameters, (SeqNil : Seq[SynIndex]))
            let declaration : SynDecl = DeclComputation(name, parameters, SeqCons(Param("x", t), SeqNil), TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(n)))
            return SeqCons(declaration, SeqNil)

meta define count_names(xs : Seq[String]) : Int !{} =
    case xs
        SeqNil =>
            return 0
        SeqCons(_, tail) =>
            let rest <- count_names(tail)
            return rest + 1

family Token : Type deriving (Probe, Count, Eq)
    constructor Mark : Token
"""


def _generated_answer(expansion, member: str) -> str:
    (statement,) = [
        item.statement for item in expansion.generated if item.name == member
    ]
    return statement.body.model_dump_json()


def test_a_handler_reads_every_instance_name_and_the_store_keeps_up(tmp_path):
    store = ArtifactStore(tmp_path / "cache")
    without = PROBE
    with_helper = PROBE + "\ndefine helper : Int !{} =\n    return 0\n"
    unrelated = PROBE + "\ndefine other : Int !{} =\n    return 0\n"
    for source in (without, with_helper, without, unrelated, with_helper):
        cold = _expand(source, None)
        warm = _expand(source, store)
        assert warm.module == cold.module
        again = _expand(source, store)
        assert again.module == cold.module
    # the handler sees a name that is no family's member
    assert _generated_answer(_expand(with_helper, None), "Token.probe") != (
        _generated_answer(_expand(without, None), "Token.probe")
    )
    # and a handler that enumerates the names sees every one of them
    assert _generated_answer(_expand(unrelated, None), "Token.count") != (
        _generated_answer(_expand(without, None), "Token.count")
    )


def test_membership_reads_are_keyed_on_their_answers(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "cache")
    plain = SOURCE.replace("deriving (Eq, Show)", "deriving (Eq)")
    _expand(plain, store)
    runs: list[str] = []
    evaluate = phase._MetaPhase._evaluate

    def counted(self, checked, name, arguments, **kwargs):
        runs.append(name)
        return evaluate(self, checked, name, arguments, **kwargs)

    monkeypatch.setattr(phase._MetaPhase, "_evaluate", counted)
    # a define that no derivation asks about leaves Eq's derivation stored
    edited = plain + "\ndefine unrelated : Int !{} =\n    return 1\n"
    assert _expand(edited, store).module == _expand(edited, None).module
    runs.clear()
    _expand(edited, store)
    assert runs == []


def test_membership_only_reads_are_found_through_calls():
    module = parse(PROBE)
    meta = phase._MetaPhase(module, module_name="probe", file_path="probe.qvr")
    assert meta._membership_only("Probe", 1)
    assert not meta._membership_only("Count", 1)
    assert not meta._membership_only("count_names", 0)
    assert meta._membership_only("Probe", 0) is False
