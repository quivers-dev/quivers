"""The 0.98.0 hop writes each tensor type and tabulation in v0.97.0's layout."""

from __future__ import annotations

from pathlib import Path

import pytest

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
