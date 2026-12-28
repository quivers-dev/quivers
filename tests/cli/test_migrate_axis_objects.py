"""The hop refuses the released forms that name no one axis of a draw."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_98_0_to_v0_99_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, Feature, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_98_0_to_v0_99_0.axis_objects import FEATURE


def _migrate(
    path: Path, source: bytes, features: tuple[Feature, ...] = hop.FEATURES
) -> bytes:
    """Migrate one file as a unit.

    Parameters
    ----------
    path : Path
        Where to write it.
    source : bytes
        The released source.
    features : tuple[Feature, ...]
        The features to run; the hop's by default.

    Returns
    -------
    bytes
        The migrated file.
    """
    path.write_bytes(source)
    result = migrate_unit_with(
        features,
        MigrationUnit.of(((str(path), source),)),
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )
    return result.files[0].source


def test_the_hop_lists_the_row() -> None:
    """The row is one of the hop's."""
    assert FEATURE in hop.FEATURES


def test_a_parameter_over_its_draws_objects_is_kept(tmp_path: Path) -> None:
    """A program whose axes the declarations name keeps every byte."""
    (probe,) = FEATURE.probes
    assert _migrate(tmp_path / "own.qvr", probe.source) == probe.source


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=lambda cut: cut.name)
def test_an_axis_of_no_one_object_is_refused_at_its_step(
    cut: Cut, tmp_path: Path
) -> None:
    """The refusal is at the step, and carries the compiler's reason and a route."""
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "refused.qvr", cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}: a parameter is now read" in message
    assert "qiec-axis" in message
    assert cut.replacement in message


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=lambda cut: cut.name)
def test_the_refusal_is_the_rows(cut: Cut, tmp_path: Path) -> None:
    """Without the row the hop returns a program the compiler refuses."""
    others = tuple(feature for feature in hop.FEATURES if feature is not FEATURE)
    assert _migrate(tmp_path / "kept.qvr", cut.source, others) == cut.source
