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
from quivers.dsl import Compiler, parse
from quivers.qiec import run_named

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
    assert result.files[0].source == _SHAPE.encode()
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
_D = torch.float64
_SCORES = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=_D)

_RELEASED_VALUES = (
    (112, "weights", (), [0.13999999999999999, 0.06, 0.5599999999999999, 0.24]),
    (112, "table", (), [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
    (
        136,
        "predict",
        (
            torch.tensor([0.5, -1.0, 2.0], dtype=_D),
            torch.tensor([0.25, -0.75], dtype=_D),
        ),
        [[0.25, -1.25, 1.75], [1.25, -0.25, 2.75]],
    ),
    (136, "hardest", (_SCORES,), [4.0, 5.0, 6.0]),
    (136, "bo", (_SCORES,), 2.0),
    (
        232,
        "marginal",
        (torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], dtype=_D),),
        [1.0, 2.6],
    ),
)
"""Each computation of the finite-axes page, its arguments in the layout v0.97.0
gave them, and the value v0.97.0 computed (recorded with the released package)."""


def _page_block(line: int) -> str:
    text = _PAGE.read_text()
    for match in _FENCE.finditer(text):
        if text[: match.start()].count("\n") + 2 == line:
            return match.group(1)
    raise AssertionError(f"no qvr block at line {line}")


@pytest.mark.parametrize(
    ("line", "name", "arguments", "released"),
    _RELEASED_VALUES,
    ids=[f"{line}-{name}" for line, name, _, _ in _RELEASED_VALUES],
)
def test_a_migrated_page_block_computes_the_released_values(
    tmp_path: Path,
    line: int,
    name: str,
    arguments: tuple[torch.Tensor, ...],
    released: float | list[float] | list[list[float]],
) -> None:
    migrated = _migrate(tmp_path / f"block_{line}.qvr", _page_block(line).encode())
    module = Compiler(parse(migrated.decode("utf-8"))).qiec_module
    assert module is not None
    value = run_named(module, name, arguments).value
    assert isinstance(value, torch.Tensor)
    assert torch.equal(value, torch.tensor(released, dtype=_D))
