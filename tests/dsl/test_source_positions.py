"""The line and column the parser gives each byte offset of a source."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import pytest

from quivers.dsl.parser._registry import NameView, ParseTree, _registry

ROOT = Path(__file__).resolve().parents[2]
PROGRAM = "object Año : FinSet 2\n#! naïve ∀ x ⊢ y 𝔘\nobject B : FinSet 3\n"
SOURCES = {
    "characters of several bytes": PROGRAM.encode(),
    "no final newline": PROGRAM.rstrip("\n").encode(),
    "carriage returns before line feeds": PROGRAM.replace("\n", "\r\n").encode(),
    "carriage returns alone": PROGRAM.replace("\n", "\r").encode(),
    "blank lines": b"\n\n" + PROGRAM.encode() + b"\n\n",
    "empty": b"",
}


def _tree(source: bytes) -> ParseTree:
    return ParseTree(_registry().lens("qvr").parse(source), source)


def _counted(source: bytes, byte: int) -> tuple[int, int]:
    """The position by its definition: the line feeds before the offset."""
    before = source[:byte]
    return before.count(b"\n") + 1, byte - (before.rfind(b"\n") + 1)


@pytest.mark.parametrize("name", sorted(SOURCES))
@pytest.mark.parametrize("offset", [0, 40])
def test_every_offset_has_the_counted_position(name: str, offset: int) -> None:
    source = SOURCES[name]
    tree = _tree(source)
    tree.set_view(NameView(line_offset=offset))
    for byte in range(len(source) + 2):
        line, column = _counted(source, byte)
        assert tree.line_col_at(byte) == (line + offset, column), byte


def test_every_offset_of_the_library_has_the_counted_position() -> None:
    paths = sorted((ROOT / "src/quivers/dsl/meta").glob("*.qvr"))
    assert len(paths) >= 4
    for path in paths:
        source = path.read_bytes()
        tree = _tree(source)
        line, start = 1, 0
        for byte in range(len(source) + 1):
            assert tree.line_col_at(byte) == (line, byte - start), (path, byte)
            if source[byte : byte + 1] == b"\n":
                line, start = line + 1, byte + 1


def test_the_cost_of_positions_grows_with_the_source_not_its_square() -> None:
    schema = _registry().lens("qvr").parse(b"")
    # Emscripten's process clock returns zero in a browser worker.
    clock = time.perf_counter if sys.platform == "emscripten" else time.process_time

    def seconds(lines: int) -> float:
        source = b"object A : FinSet 3 # comment\n" * lines
        best = float("inf")
        for _ in range(3):
            began = clock()
            tree = ParseTree(schema, source)
            for byte in range(0, len(source), 30):
                tree.line_col_at(byte)
            best = min(best, clock() - began)
        return best

    # four times the source: four times the work, or sixteen if each
    # position reads everything before it
    assert 0 < seconds(16_000) < 8 * seconds(4_000)
