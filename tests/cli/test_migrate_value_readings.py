"""Released sizes, program returns and calls migrate unchanged and compute as before."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._features import IdentityProbe, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.value_readings import FEATURE
from quivers.testing import run_module
from tests.cli._chain_support import at_head


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_released_reading_migrates_unchanged_and_its_tests_pass(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    """Each probe's tests passed under v0.97.0's ``run_module``, and pass at HEAD."""
    path = tmp_path / f"{probe.name.replace('-', '_')}.qvr"
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )
    assert result.files[0].source == probe.source
    path.write_text(at_head(probe.source))
    report = run_module(path, roots=(tmp_path,))
    assert report.error == ""
    assert report.results
    assert {item.status for item in report.results} == {"passed"}


def test_the_row_rewrites_nothing() -> None:
    assert not FEATURE.rewrites
    assert not FEATURE.keywords
