"""A selection refused for its index order is written in the order of its axes."""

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
from quivers.cli.migrations.v0_97_0_to_v0_98_0.selection_order import (
    FEATURE,
    written_order,
)
from quivers.dsl._axis_elaboration import SelectedIndex, SelectionObservation
from quivers.qiec.types import NAT, IndexLiteral

COLUMN_SUMS = """signature Shape
    family Rows : Type
    family Cols : Type

module Sums(S : Shape)
    export define col_sums(m : Real[S.Rows, S.Cols]) : Real[S.Cols] !{} =
        return for c : S.Cols. sum over r : S.Rows. m[c, r]
"""
# `m[c, r]` starts at line 7, character column 52.
_LINE, _COLUMN = 7, 52
_REFUSAL = (
    "column_sums.qvr:7:54: [qiec-axis] the index selects the axis S.Cols of this "
    "tensor's axes [S.Rows, S.Cols] after passing S.Rows; write the indices in "
    "the order of the tensor's axes"
)


def _refused(path: Path, *readings: tuple[int, ...]) -> CheckedFile:
    """A check refusing the selection, with the axis each reading gave each index."""
    return CheckedFile(
        observations=tuple(
            LocatedObservation(
                line=_LINE,
                column=_COLUMN,
                observation=SelectionObservation(
                    line=_LINE,
                    col=_COLUMN,
                    dimensions=(
                        IndexLiteral(value=2, sort=NAT),
                        IndexLiteral(value=2, sort=NAT),
                    ),
                    indices=tuple(
                        SelectedIndex(position=position) for position in reading
                    ),
                ),
            )
            for reading in readings
        ),
        failure=_REFUSAL,
        failure_code="qiec-axis",
        failure_file=str(path),
        failure_line=_LINE,
    )


def _written_order(path: Path, reads: CheckedFile, text: str = COLUMN_SUMS) -> str:
    """Run the row once over a file whose check is given."""
    path.write_text(text, encoding="utf-8")
    unit = MigrationUnit.of(((str(path), text.encode("utf-8")),))
    unit.reads[str(path)] = reads
    source = text.encode("utf-8")
    view = SchemaView(parse_validated_source("HEAD", source), source)
    edits = written_order(view, FileContext(unit=unit, path=str(path), notes=[]))
    return apply_edits(source, edits).decode("utf-8")


def test_the_indices_move_to_the_slots_of_the_axes_they_select(tmp_path: Path) -> None:
    path = tmp_path / "column_sums.qvr"
    assert COLUMN_SUMS[COLUMN_SUMS.index("m[c, r]") :].startswith("m[c, r]")
    assert _written_order(path, _refused(path, (1, 0))) == COLUMN_SUMS.replace(
        "m[c, r]", "m[r, c]"
    )


@pytest.mark.parametrize(
    "readings",
    [(), ((1, 0), (0, 1)), ((1,),), ((0, 0),)],
    ids=["unobserved", "disagreeing", "unmatched", "repeated"],
)
def test_an_undetermined_selection_is_refused_at_it(
    tmp_path: Path, readings: tuple[tuple[int, ...], ...]
) -> None:
    path = tmp_path / "column_sums.qvr"
    with pytest.raises(MigrationError) as caught:
        _written_order(path, _refused(path, *readings))
    message = str(caught.value)
    assert message.startswith(
        f"line {_LINE}, column {_COLUMN + 1}: the compiler refuses this selection: "
        f"{_REFUSAL}"
    )
    assert message.endswith("write the indices in the order of the tensor's axes")


def test_a_refusal_on_another_line_is_not_the_rows(tmp_path: Path) -> None:
    path = tmp_path / "column_sums.qvr"
    reads = _refused(path, (1, 0)).with_(failure_line=_LINE - 1)
    assert _written_order(path, reads) == COLUMN_SUMS


def test_a_file_that_checks_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "column_sums.qvr"
    reads = CheckedFile(observations=_refused(path, (1, 0)).observations)
    assert _written_order(path, reads) == COLUMN_SUMS


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_selection_in_axis_order_migrates_unchanged(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    path = tmp_path / "ordered.qvr"
    path.write_bytes(probe.source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    assert result.files[0].source == probe.source


def test_the_row_adds_no_name_and_no_keyword() -> None:
    assert not FEATURE.keywords
    assert not FEATURE.emits
    assert FEATURE.semantic == ""
