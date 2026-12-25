"""The 0.98.0 hop writes each tensor type and tabulation in v0.97.0's layout."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import (
    Feature,
    IdentityProbe,
    RewriteExample,
    migrate_unit_with,
)
from quivers.cli.migrations._unit import MigrationUnit, UnitMigration
from quivers.cli.migrations.v0_97_0_to_v0_98_0.written_axis_order import FEATURE
from quivers.dsl import Compiler, loads, parse
from quivers.qiec import run_named
from quivers.qiec.entries import invoke_entry

_SHAPE = """\
signature Shape
    family Rows : Type

index Item = Easy | Hard

module Spread(S : Shape)
    export define widen(m : Real[S.Rows, Item]) : Real[S.Rows, Item] !{} =
        return m
"""


def _run(
    path: Path, text: bytes, features: tuple[Feature, ...] = hop.FEATURES
) -> UnitMigration:
    path.write_bytes(text)
    return migrate_unit_with(
        features,
        MigrationUnit.of(((str(path), text),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )


def _migrate(
    path: Path, text: bytes, features: tuple[Feature, ...] = hop.FEATURES
) -> bytes:
    return _run(path, text, features).files[0].source


@pytest.mark.parametrize(
    "example", FEATURE.rewrites, ids=[item.name for item in FEATURE.rewrites]
)
def test_a_site_is_written_in_the_released_layout(
    tmp_path: Path, example: RewriteExample
) -> None:
    migrated = _migrate(tmp_path / "site.qvr", example.source)
    assert migrated == example.expected
    assert _migrate(tmp_path / "again.qvr", migrated) == migrated


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_site_in_the_released_layout_is_unchanged(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    assert _migrate(tmp_path / "probe.qvr", probe.source) == probe.source


def test_without_the_row_the_site_keeps_its_written_order(tmp_path: Path) -> None:
    """The row, and nothing else in the hop, moves the axes."""
    (example, *_) = FEATURE.rewrites
    others = tuple(item for item in hop.FEATURES if item.name != FEATURE.name)
    assert _migrate(tmp_path / "site.qvr", example.source, others) == example.source


def test_an_instance_laid_out_otherwise_than_written_is_refused(tmp_path: Path) -> None:
    text = _SHAPE + (
        "\nmodule Pair : Shape\n"
        "    export family Rows : Type = Fin 2\n\n"
        "module P = Spread(Pair)\n"
    )
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "mixed.qvr", text.encode())
    message = str(caught.value)
    assert (
        "line 7, column 29: an axis of this site is over an abstract family" in message
    )
    assert "an instance laid the site out in the order (1, 0)" in message


def test_a_site_no_instance_reads_is_noted(tmp_path: Path) -> None:
    result = _run(tmp_path / "open.qvr", _SHAPE.encode())
    assert (
        result.files[0].source
        == _SHAPE.replace("Rows : Type", "Rows : FinSet").encode()
    )
    lines = sorted((note.line, note.column) for note in result.notes)
    assert lines == [(7, 29), (7, 51)]
    assert all(
        "no instance in the unit reads it; the written order is kept" in note.message
        for note in result.notes
    )


def test_a_tabulation_whose_body_axis_led_is_refused(tmp_path: Path) -> None:
    text = (
        "index Item = Easy | Hard\n\n"
        "define repeat(w : Real[Item]) : Real[Fin 2, Item] !{} =\n"
        "    return for i : Fin 2. w\n"
    )
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "led.qvr", text.encode())
    message = str(caught.value)
    assert "line 4, column 12: at v0.97.0 this tabulation laid its value out" in message
    assert "putting an axis of its body before a binder's" in message


_PAGE = Path(__file__).resolve().parents[2] / "docs/reference/qvr/finite-axes.md"
_FENCE = re.compile(r"^```qvr[^\n]*\n(.*?)^```", re.M | re.S)
_DEFINED = re.compile(r"^(?:export )?define (\w+)", re.M)
_D = torch.float64
_SCORES = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=_D)

_ELEMENTS = ("weights", "table")
_SELECTIONS = ("predict", "hardest", "bo")
_REDUCTIONS = ("normalize", "marginal")

_RELEASED_VALUES = (
    (_ELEMENTS, "weights", (), [0.13999999999999999, 0.06, 0.5599999999999999, 0.24]),
    (_ELEMENTS, "table", (), [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
    (
        _SELECTIONS,
        "predict",
        (
            torch.tensor([0.5, -1.0, 2.0], dtype=_D),
            torch.tensor([0.25, -0.75], dtype=_D),
        ),
        [[0.25, -1.25, 1.75], [1.25, -0.25, 2.75]],
    ),
    (_SELECTIONS, "hardest", (_SCORES,), [4.0, 5.0, 6.0]),
    (_SELECTIONS, "bo", (_SCORES,), 2.0),
    (
        _REDUCTIONS,
        "marginal",
        (torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], dtype=_D),),
        [1.0, 2.6],
    ),
)
"""Computations of the finite-axes page, each with the names its block defines, which
name the block wherever the page has it, its arguments in the layout v0.97.0
gave them, and the value v0.97.0 computed (recorded with the released package)."""


def _page_block(defined: tuple[str, ...]) -> str:
    """The one block of the page that defines exactly these computations."""
    (block,) = (
        text
        for text in _FENCE.findall(_PAGE.read_text(encoding="utf-8"))
        if tuple(_DEFINED.findall(text)) == defined
    )
    return block


@pytest.mark.parametrize(
    ("defined", "name", "arguments", "released"),
    _RELEASED_VALUES,
    ids=[name for _, name, _, _ in _RELEASED_VALUES],
)
def test_a_migrated_page_block_computes_the_released_values(
    tmp_path: Path,
    defined: tuple[str, ...],
    name: str,
    arguments: tuple[torch.Tensor, ...],
    released: float | list[float] | list[list[float]],
) -> None:
    migrated = _migrate(tmp_path / "block.qvr", _page_block(defined).encode())
    module = Compiler(parse(migrated.decode("utf-8"))).qiec_module
    assert module is not None
    value = run_named(module, name, arguments).value
    assert isinstance(value, torch.Tensor)
    assert torch.equal(value, torch.tensor(released, dtype=_D))


_RELATION = """object Sigma : {a, b}
object Alpha : {p, q, r}

relation pair [algebra=markov]
    input Sigma
    output Alpha
    state s
    initial s [weight=1.0]
    for x BINDS Sigma, y BINDS Alpha
        arc s -> s [labels=(x, y), weight=EMIT]
    final s [weight=1.0]

relation steps [algebra=markov]
    input Sigma
    output Sigma
    state s
    initial s [weight=1.0]
    for k BINDS 0..2, x BINDS Sigma
        arc s -> s [labels=(x, x), weight=KEEP]
        arc s -> s [labels=(x, x), weight=KEEP]
    for x BINDS Sigma, z BINDS Sigma
        arc s -> s [labels=(x, z), weight=swap[x, z]]
    final s [weight=1.0]
"""
"""Two relations at v0.97.0 (``BINDS`` is ``in``) or at the target (``:``):
``emit`` over two objects, ``keep`` over a range and an object and written
twice, and ``swap`` over one object twice, which keeps its written order."""

_RELEASED_WEIGHTS = """
export define one(x : String, y : String) : Real !{} =
    let lim <- S.limits()
    let w : pair.Weights = {emit = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]}
    pair.weight(pair.tape0(x), pair.tape1(y), w, lim)
"""
"""A computation that reads ``emit`` as v0.97.0 laid it out, over
``Real[Alpha, Sigma]``."""


def _relation(binds: str, emit: str, keep: str) -> bytes:
    return (
        _RELATION.replace("BINDS", binds).replace("EMIT", emit).replace("KEEP", keep)
    ).encode()


def test_a_relation_weight_is_written_in_the_released_layout(tmp_path: Path) -> None:
    released = _relation("in", "emit[x, y]", "keep[k, x]")
    expected = _relation(":", "emit[y, x]", "keep[x, k]")
    assert _migrate(tmp_path / "weights.qvr", released) == expected


_NUMBERED = """object Symbols : FinSet 2

relation counts [algebra=markov, states=2]
    input Symbols
    initial 0 [weight=1.0]
    for i BINDS 0..2, j BINDS 0..3
        arc 0 -> 1 [labels=(i), weight=pair[j, i]]
    final 1 [weight=1.0]
"""
"""A relation over a numbered alphabet, whose tapes are no enumerated object."""


def test_a_relation_over_a_numbered_alphabet_reads_its_weight_axes(
    tmp_path: Path,
) -> None:
    """Positional axes kept their written order, so the weight is unchanged."""
    released = _NUMBERED.replace("BINDS", "in").encode()
    assert _migrate(tmp_path / "numbered.qvr", released) == (
        _NUMBERED.replace("BINDS", ":").encode()
    )


def test_without_the_row_a_relation_weight_keeps_its_written_order(
    tmp_path: Path,
) -> None:
    others = tuple(item for item in hop.FEATURES if item.name != FEATURE.name)
    released = _relation("in", "emit[x, y]", "keep[k, x]")
    assert _migrate(tmp_path / "weights.qvr", released, others) == _relation(
        ":", "emit[x, y]", "keep[k, x]"
    )


def test_a_relation_weight_in_the_released_layout_is_unchanged(tmp_path: Path) -> None:
    released = _relation("in", "emit[y, x]", "keep[x, k]")
    assert _migrate(tmp_path / "weights.qvr", released) == _relation(
        ":", "emit[y, x]", "keep[x, k]"
    )


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    (("a", "p", 0.1), ("a", "r", 0.5), ("b", "q", 0.4), ("b", "r", 0.6)),
)
def test_a_migrated_relation_reads_its_released_weights(
    tmp_path: Path, x: str, y: str, expected: float
) -> None:
    released = (
        b"import std.strings as S\n\n"
        + _relation("in", "emit[x, y]", "keep[k, x]")
        + _RELEASED_WEIGHTS.encode()
    )
    migrated = _migrate(tmp_path / "weights.qvr", released)
    module = loads(migrated.decode("utf-8")).qiec
    assert module is not None
    value = invoke_entry(module, "one", (x, y)).value
    assert isinstance(value, torch.Tensor)
    assert value.item() == pytest.approx(expected, rel=1e-12)
