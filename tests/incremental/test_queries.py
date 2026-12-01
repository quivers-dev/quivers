"""The query engine: red-green verification, early cutoff, persistence."""

from __future__ import annotations

from pathlib import Path

import didactic.api as dx
import pytest

from quivers.incremental.queries import (
    Input,
    Query,
    QueryCodec,
    QueryEngine,
    QueryError,
    bytes_fingerprint,
)
from quivers.incremental.store import ArtifactStore
from quivers.qiec.content_hash import content_digest


def text_fingerprint(value: str) -> str:
    return content_digest(value.encode())


class Pipeline(dx.Model):
    """A word count per file and its parity.

    ``words`` ignores spacing, so a spacing edit is cut off there and
    ``parity`` stays green.
    """

    engine: QueryEngine = dx.field(opaque=True)
    source: Input[bytes] = dx.field(opaque=True)
    words: Query[str] = dx.field(opaque=True)
    parity: Query[str] = dx.field(opaque=True)
    calls: list[str] = dx.field(opaque=True)


def build(store: ArtifactStore | None = None) -> Pipeline:
    engine = QueryEngine(store=store)
    calls: list[str] = []
    source: Input[bytes] = engine.input("source", bytes_fingerprint)
    codec: QueryCodec[str] = QueryCodec(str.encode, bytes.decode, "1")

    def count(key: str) -> str:
        calls.append(f"words:{key}")
        return " ".join(source.get(key).decode().split())

    words = engine.query("words", count, text_fingerprint, codec=codec)

    def parity_of(key: str) -> str:
        calls.append(f"parity:{key}")
        return str(len(words.get(key).split()) % 2)

    parity = engine.query("parity", parity_of, text_fingerprint, codec=codec)
    return Pipeline(
        engine=engine, source=source, words=words, parity=parity, calls=calls
    )


def actions(engine: QueryEngine, since: int) -> list[tuple[str, str, str]]:
    return [
        (event.action, event.query, event.key) for event in engine.events(since=since)
    ]


def test_a_query_runs_once_and_is_then_reused() -> None:
    p = build()
    p.source.set("f", b"a b c")
    assert p.parity.get("f") == "1"
    assert p.parity.get("f") == "1"
    assert p.calls == ["parity:f", "words:f"]


def test_an_unchanged_input_starts_no_revision() -> None:
    p = build()
    assert p.source.set("f", b"a b")
    revision = p.engine.revision
    assert not p.source.set("f", b"a b")
    assert p.engine.revision == revision


def test_a_cut_off_result_keeps_its_dependents_green() -> None:
    p = build()
    p.source.set("f", b"a b c")
    p.parity.get("f")
    mark = len(p.engine.log)
    p.calls.clear()
    p.source.set("f", b"a   b\nc")
    assert p.parity.get("f") == "1"
    assert p.calls == ["words:f"]
    assert actions(p.engine, mark)[1:] == [
        ("cutoff", "words", "f"),
        ("green", "parity", "f"),
    ]


def test_a_changed_result_reruns_its_dependents() -> None:
    p = build()
    p.source.set("f", b"a b c")
    p.parity.get("f")
    mark = len(p.engine.log)
    p.calls.clear()
    p.source.set("f", b"a b")
    assert p.parity.get("f") == "0"
    assert p.calls == ["words:f", "parity:f"]
    assert ("execute", "words", "f") in actions(p.engine, mark)
    assert ("execute", "parity", "f") in actions(p.engine, mark)


def test_keys_are_independent() -> None:
    p = build()
    p.source.set("f", b"a")
    p.source.set("g", b"a b")
    p.parity.get("f")
    p.parity.get("g")
    p.calls.clear()
    p.source.set("g", b"a b c")
    p.parity.get("f")
    p.parity.get("g")
    assert p.calls == ["words:g", "parity:g"]


def test_an_unset_input_is_an_error() -> None:
    with pytest.raises(QueryError, match="has no value"):
        build().parity.get("missing")


def test_a_dependency_cycle_is_an_error() -> None:
    engine = QueryEngine()
    queries: list[Query[str]] = []
    queries.append(
        engine.query("loop", lambda key: queries[0].get(key), text_fingerprint)
    )
    with pytest.raises(QueryError, match="query cycle: loop"):
        queries[0].get("k")


def test_duplicate_names_are_refused() -> None:
    engine = QueryEngine()
    engine.input("source", bytes_fingerprint)
    with pytest.raises(QueryError, match="already exists"):
        engine.query("source", lambda key: key, text_fingerprint)


def test_persisted_results_are_loaded_by_a_fresh_engine(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    first = build(store)
    first.source.set("f", b"a b c")
    assert first.parity.get("f") == "1"
    second = build(store)
    second.source.set("f", b"a b c")
    assert second.parity.get("f") == "1"
    assert second.calls == []
    assert ("load", "parity", "f") in actions(second.engine, 0)
    third = build(store)
    third.source.set("f", b"a b")
    assert third.parity.get("f") == "0"
    assert third.calls == ["words:f", "parity:f"]
