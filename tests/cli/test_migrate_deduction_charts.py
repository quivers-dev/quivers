"""The hop refuses a file that names a deduction's family of chart cells."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_98_0_to_v0_99_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_98_0_to_v0_99_0.deduction_charts import (
    FEATURE,
    RETIRED_MEMBERS,
)
from quivers.dsl.deduction_interface import PROGRAM_MEMBERS


def _migrate(path: Path, source: bytes) -> bytes:
    """Migrate one file as a unit.

    Parameters
    ----------
    path : Path
        Where to write it.
    source : bytes
        The released source.

    Returns
    -------
    bytes
        The migrated file.
    """
    path.write_bytes(source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), source),)),
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )
    return result.files[0].source


def test_the_hop_lists_the_row_and_the_compiler_provides_none_of_its_names() -> None:
    assert FEATURE in hop.FEATURES
    assert not RETIRED_MEMBERS & set(PROGRAM_MEMBERS)


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_file_that_names_no_chart_cell_is_kept(
    probe: IdentityProbe, tmp_path: Path
) -> None:
    assert _migrate(tmp_path / "kept.qvr", probe.source) == probe.source


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=lambda cut: cut.name)
def test_a_chart_cell_is_refused_at_its_reference(cut: Cut, tmp_path: Path) -> None:
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "named.qvr", cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert cut.replacement in message
