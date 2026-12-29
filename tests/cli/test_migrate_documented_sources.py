"""Each hop migrates a documented source as it migrates the plain one.

A declaration's docs are part of its vertex, so a row that finds a
declaration by a place the compiler reports must use the place the docs
start on. Every example a row of a hop states is migrated twice, once with a
doc comment on each declaration that can carry one, and the two results are
compared: the text without the added lines, or the refusal with its places
read in the plain source. Each is migrated as a block of a page too, whose
places the compiler reports in the page.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest

from quivers.cli.migrate import _migrate_all, _walk_inputs
from quivers.cli.migrations import MigrationError
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as to_98
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as to_99
from quivers.cli.migrations._common import SchemaView, parse_validated_source

_HOPS = (to_98, to_99)
_GRAMMARS = Path(__file__).parents[2] / "grammars/qvr/vcs/parsers"
_LINE = b"#! Added docs."

Grammar = dict[str, "Grammar"] | list["Grammar"] | str | int | float | bool | None


def _carries_docs(rule: Grammar) -> bool:
    """Whether a grammar rule has a ``docs`` field."""
    if isinstance(rule, dict):
        if rule.get("type") == "FIELD" and rule.get("name") == "docs":
            return True
        return any(map(_carries_docs, rule.values()))
    return isinstance(rule, list) and any(map(_carries_docs, rule))


def _documentable(revision: str) -> frozenset[str]:
    """The rules of a released grammar whose declaration takes docs."""
    grammar = json.loads(
        (_GRAMMARS / revision / "source/src/grammar.json").read_text(encoding="utf-8")
    )
    return frozenset(
        name for name, rule in grammar["rules"].items() if _carries_docs(rule)
    )


_KINDS = {hop.SOURCE_REVISION: _documentable(hop.SOURCE_REVISION) for hop in _HOPS}


def _documented(source: bytes, revision: str) -> bytes:
    """Write two doc lines above each undocumented declaration of a source.

    Parameters
    ----------
    source : bytes
        A source of the revision.
    revision : str
        A release with a frozen grammar.

    Returns
    -------
    bytes
        The source, the same when no declaration takes docs.
    """
    view = SchemaView(parse_validated_source(revision, source), source)
    lines: dict[int, bytes] = {}
    taken: set[int] = set()
    for vertex in view.schema.vertices:
        if view.kind(vertex.id) not in _KINDS[revision]:
            continue
        start = view.span(vertex.id)[0]
        line = source.rfind(b"\n", 0, start) + 1
        before = source[line:start]
        if before.strip() not in (b"", b"export"):
            continue
        if view.field(vertex.id, "docs") is not None:
            taken.add(line)
        lines[line] = before[: len(before) - len(before.lstrip())]
    written = source
    for line in sorted(set(lines) - taken, reverse=True):
        docs = (lines[line] + _LINE + b"\n") * 2
        written = written[:line] + docs + written[line:]
    return written


def _plain_lines(documented: bytes) -> list[int]:
    """The plain source's line of each line of a documented one, from 1.

    An added line stands for the declaration below it.
    """
    found = [0]
    plain = 1
    for line in documented.split(b"\n"):
        found.append(plain)
        plain += line.strip() != _LINE
    return found


_FURTHER = (
    (
        "module_name_clashes",
        b"module Race\n    export define one() : Real !{} =\n        return 1.0\n\n"
        b"record Race {position : Int, total : Real}\n",
    ),
    (
        "positional_concats",
        b"define joined(a : Real[Fin 2], b : Real[Fin 3]) : Real[Fin 5] !{} =\n"
        b"    return concat(a, b)\n",
    ),
    (
        "selection_order",
        (Path(__file__).parents[1] / "fixtures/axes/functor_axis_order/column_sums.qvr")
        .read_bytes()
        .replace(b": FinSet", b": Type"),
    ),
)
"""A source for each row of the first hop that states no example."""


def _cases() -> Iterator[tuple[ModuleType, str, bytes]]:
    """Each example of each row: its hop, its name and its source."""
    for name, source in _FURTHER:
        yield to_98, f"{name}: further", source
    for hop in _HOPS:
        for feature in hop.FEATURES:
            for example in (*feature.probes, *feature.rewrites, *feature.cuts):
                yield hop, f"{feature.name}: {example.name}", example.source


def _outcome(migrate: Callable[[bytes], bytes], source: bytes) -> str:
    """The migrated text, or the refusal, with places read without added docs."""
    lines = _plain_lines(source)

    def plain(match: re.Match[str]) -> str:
        return f"{match[1]}{lines[int(match[2])]}"

    try:
        migrated = migrate(source)
    except MigrationError as error:
        return "refused: " + re.sub(r"(\bline |<source>:)(\d+)", plain, str(error))
    return b"\n".join(
        line for line in migrated.split(b"\n") if line.strip() != _LINE
    ).decode("utf-8")


@pytest.mark.parametrize(
    ("hop", "source"),
    [
        pytest.param(hop, source, id=f"{hop.TARGET_REVISION} {name}")
        for hop, name, source in _cases()
    ],
)
def test_a_row_reads_a_documented_source_as_the_plain_one(
    hop: ModuleType, source: bytes
) -> None:
    documented = _documented(source, hop.SOURCE_REVISION)
    assert _outcome(hop.migrate, documented) == _outcome(hop.migrate, source)


_FENCE = "```qvr\n"


def _page_outcome(hop: ModuleType, page: Path, source: bytes) -> str:
    """The migrated text of a page's one block, or the refusal of the page."""
    page.write_text(f"{_FENCE}{source.decode('utf-8')}```\n", encoding="utf-8")
    inputs = _walk_inputs([str(page)])
    try:
        migrated, _notes = _migrate_all(
            inputs, {page: page.read_bytes()}, hop.migrate_unit
        )
    except MigrationError as error:
        return "refused: " + str(error).replace(f"{page}#block", "<source>")
    return migrated[page].decode("utf-8").removeprefix(_FENCE).removesuffix("```\n")


@pytest.mark.parametrize(
    ("hop", "source"),
    [
        pytest.param(hop, source, id=f"{hop.TARGET_REVISION} {name}")
        for hop, name, source in _cases()
    ],
)
def test_a_row_reads_a_block_of_a_page_as_the_plain_source(
    hop: ModuleType, source: bytes, tmp_path: Path
) -> None:
    """The compiler reports a block's places in the page, and a row finds them."""
    plain = _outcome(hop.migrate, source)
    page = _page_outcome(hop, tmp_path / "page.md", source)
    if plain.startswith("refused: "):
        assert page.startswith("refused: ")
        assert plain.removeprefix("refused: ") in page
    else:
        assert page == plain


def test_every_row_is_run_on_documented_declarations() -> None:
    """A row none of whose examples takes docs would pass the test unread."""
    documented: dict[tuple[str, str], bool] = {
        (hop.TARGET_REVISION, feature.name): False
        for hop in _HOPS
        for feature in hop.FEATURES
    }
    for hop, name, source in _cases():
        key = (hop.TARGET_REVISION, name.partition(":")[0])
        documented[key] |= _documented(source, hop.SOURCE_REVISION) != source
    assert [key for key, found in documented.items() if not found] == []
