"""Source files read through scopes that stand in for them and record reads."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl.literate.tangle import read_module_text, tangle
from quivers.dsl.meta.library import LIBRARY_DIRECTORY, meta_library
from quivers.dsl.source_files import (
    observe_source,
    read_source_text,
    recorded_source_reads,
    source_overrides,
    sources_loaded,
)


def test_a_file_reads_from_disk_outside_every_scope(tmp_path: Path) -> None:
    path = tmp_path / "a.qvr"
    path.write_bytes(b"one\r\ntwo\rthree\n")
    assert read_source_text(path) == path.read_text(encoding="utf-8")
    assert read_source_text(path) == "one\ntwo\nthree\n"
    assert observe_source(path) is None


def test_standing_bytes_read_as_the_disk_text_would(tmp_path: Path) -> None:
    """Universal newlines apply to the standing bytes as to the file."""
    path = tmp_path / "a.qvr"
    path.write_bytes(b"old\n")
    with source_overrides({path: b"new\r\nlines\r"}):
        assert read_source_text(path) == "new\nlines\n"
    assert read_source_text(path) == "old\n"


def test_a_file_is_matched_by_its_resolved_path(tmp_path: Path) -> None:
    (tmp_path / "dir").mkdir()
    path = tmp_path / "a.qvr"
    path.write_bytes(b"old\n")
    with source_overrides({tmp_path / "dir" / ".." / "a.qvr": b"new\n"}):
        assert read_source_text(path) == "new\n"


def test_an_inner_scope_adds_to_and_replaces_the_outer_one(tmp_path: Path) -> None:
    first = tmp_path / "a.qvr"
    second = tmp_path / "b.qvr"
    first.write_bytes(b"disk a\n")
    second.write_bytes(b"disk b\n")
    with source_overrides({first: b"outer a\n"}):
        with source_overrides({second: b"inner b\n"}):
            assert read_source_text(first) == "outer a\n"
            assert read_source_text(second) == "inner b\n"
        with source_overrides({first: b"inner a\n"}):
            assert read_source_text(first) == "inner a\n"
        assert read_source_text(first) == "outer a\n"
        assert read_source_text(second) == "disk b\n"


def test_a_literate_module_tangles_its_standing_text(tmp_path: Path) -> None:
    path = tmp_path / "m.qvr.md"
    old = "# Old\n\n```qvr\nold\n```\n"
    new = "# New\n\n```qvr\nnew\n```\n"
    path.write_text(old)
    with source_overrides({path: new.encode("utf-8")}):
        assert read_module_text(path) == tangle(new)
    assert read_module_text(path) == tangle(old)
    assert "new" in tangle(new)


def test_reads_are_recorded_by_resolved_path_in_each_scope(tmp_path: Path) -> None:
    first = tmp_path / "a.qvr"
    second = tmp_path / "b.qvr"
    first.write_bytes(b"a\n")
    second.write_bytes(b"b\n")
    with recorded_source_reads() as outer:
        read_module_text(first)
        with recorded_source_reads() as inner:
            read_source_text(tmp_path / "." / "b.qvr")
        assert inner == {second.resolve()}
    assert outer == {first.resolve(), second.resolve()}
    read_source_text(first)
    assert outer == {first.resolve(), second.resolve()}


def test_a_loaded_graph_is_announced_to_the_innermost_scope(tmp_path: Path) -> None:
    source = tmp_path / "a.qvr"
    source.write_bytes(b"a\n")

    def ended(reads: set[Path]) -> None:
        """End the scope, saying what it read.

        Parameters
        ----------
        reads : set[Path]
            The files read.

        Raises
        ------
        LookupError
            Always.
        """
        raise LookupError(sorted(reads))

    sources_loaded()
    with recorded_source_reads(ended) as reads:
        read_source_text(source)
        with recorded_source_reads():
            sources_loaded()
        with pytest.raises(LookupError) as ending:
            sources_loaded()
    assert ending.value.args == ([source.resolve()],)
    assert reads == {source.resolve()}
    sources_loaded()


def test_the_meta_library_reads_its_files_through_the_scope() -> None:
    prelude = LIBRARY_DIRECTORY / "prelude.qvr"
    shipped = meta_library()
    extra = b"\nfamily ScopedProbe : Type\n    constructor ScopedProbe : ScopedProbe\n"
    with recorded_source_reads() as reads:
        with source_overrides({prelude: prelude.read_bytes() + extra}):
            standing = meta_library()
    assert prelude.resolve() in reads
    assert "ScopedProbe" in standing.names
    assert "ScopedProbe" not in shipped.names
    assert standing.digest != shipped.digest
    assert meta_library() is shipped
