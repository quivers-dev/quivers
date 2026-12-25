"""A kron of positional axes is reindexed to the axes v0.97.0 gave it."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import (
    IdentityProbe,
    apply_edits,
    migrate_unit_with,
)
from quivers.cli.migrations._unit import (
    CheckedFile,
    FileContext,
    LocatedObservation,
    MigrationUnit,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.kron_products import (
    FEATURE,
    paired_axes,
)
from quivers.dsl._axis_elaboration import KernelCallObservation
from quivers.qiec.types import BOOL, NAT, AxisExtent, IndexLiteral, IndexTerm

KRON = """define k(x : Real[Fin 2, Fin 3], y : Real[Fin 4, Fin 5]) : Real[Fin 8, Fin 15] !{} =
    return kron(x, y)
"""
_HUE = AxisExtent(value=2, sort=NAT, axis=BOOL)


def _fin(value: int) -> IndexLiteral:
    return IndexLiteral(value=value, sort=NAT)


def _observed(
    text: str, *readings: tuple[tuple[IndexTerm, ...], tuple[IndexTerm, ...]]
) -> CheckedFile:
    """The check of a file whose one kron call each reading elaborates."""
    offset = text.index("kron(")
    line = text.count("\n", 0, offset) + 1
    column = offset - (text.rfind("\n", 0, offset) + 1)
    return CheckedFile(
        observations=tuple(
            LocatedObservation(
                line=line,
                column=column,
                observation=KernelCallObservation(
                    line=line,
                    col=column,
                    written="kron",
                    kernel="kron",
                    arguments=reading,
                ),
            )
            for reading in readings
        )
    )


def _round(
    path: Path,
    text: str,
    *readings: tuple[tuple[IndexTerm, ...], tuple[IndexTerm, ...]],
) -> str:
    """Run the row once over a file whose kron call is elaborated as given."""
    path.write_text(text, encoding="utf-8")
    source = text.encode("utf-8")
    unit = MigrationUnit.of(((str(path), source),))
    unit.reads[str(path)] = _observed(text, *readings)
    view = SchemaView(parse_validated_source("HEAD", source), source)
    edits = paired_axes(view, FileContext(unit=unit, path=str(path), notes=[]))
    return apply_edits(source, edits).decode("utf-8")


def _settled(
    path: Path,
    text: str,
    reading: tuple[tuple[IndexTerm, ...], tuple[IndexTerm, ...]],
) -> list[str]:
    """Each text the row writes, round by round, until it writes nothing new."""
    seen = [text]
    for _ in range(4):
        following = _round(path, seen[-1], reading)
        if following == seen[-1]:
            return seen
        seen.append(following)
    raise AssertionError("the row did not settle")


def test_both_positional_pairs_are_reindexed(tmp_path: Path) -> None:
    rounds = _settled(
        tmp_path / "k.qvr", KRON, ((_fin(2), _fin(3)), (_fin(4), _fin(5)))
    )
    assert rounds[-1] == KRON.replace(
        "kron(x, y)",
        "reindex_axis[Fin 8](reindex_axis[Fin 15](kron(x, y)), axis=0)",
    )
    assert len(rounds) == 3


def test_a_batched_call_reindexes_its_row_after_the_batch(tmp_path: Path) -> None:
    rounds = _settled(
        tmp_path / "k.qvr", KRON, ((_fin(7), _fin(2), _fin(3)), (_fin(4), _fin(5)))
    )
    assert rounds[-1].endswith(
        "reindex_axis[Fin 8](reindex_axis[Fin 15](kron(x, y)), axis=1)\n"
    )


def test_a_named_column_pair_keeps_its_product(tmp_path: Path) -> None:
    rounds = _settled(tmp_path / "k.qvr", KRON, ((_fin(2), _HUE), (_fin(4), _HUE)))
    assert rounds[-1] == KRON.replace(
        "kron(x, y)", "reindex_axis[Fin 8](kron(x, y), axis=0)"
    )


def test_a_mixed_pair_is_left_alone(tmp_path: Path) -> None:
    rounds = _settled(tmp_path / "k.qvr", KRON, ((_HUE, _fin(3)), (_fin(4), _fin(5))))
    assert rounds[-1] == KRON.replace("kron(x, y)", "reindex_axis[Fin 15](kron(x, y))")


def test_instances_pairing_different_axes_are_refused(tmp_path: Path) -> None:
    with pytest.raises(MigrationError, match="pair different axes"):
        _round(
            tmp_path / "k.qvr",
            KRON,
            ((_fin(2), _fin(3)), (_fin(4), _fin(5))),
            ((_fin(2), _fin(3)), (_fin(4), _fin(6))),
        )


def test_an_unobserved_call_is_left_alone(tmp_path: Path) -> None:
    assert _round(tmp_path / "k.qvr", KRON) == KRON


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_named_pairs_migrate_unchanged(tmp_path: Path, probe: IdentityProbe) -> None:
    path = tmp_path / "paired.qvr"
    path.write_bytes(probe.source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    assert result.files[0].source == probe.source


def test_the_row_emits_reindex_axis() -> None:
    assert FEATURE.emits == ("reindex_axis",)
    assert FEATURE.semantic
