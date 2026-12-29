"""Released rule guards migrate unchanged and prove what they proved."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._features import IdentityProbe, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.rule_guards import FEATURE
from quivers.testing import run_module
from tests.cli._migration_support import from_v0_98


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_released_guard_migrates_unchanged_and_its_tests_pass(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    """Each probe's tests passed under v0.97.0's ``qvr test``, and pass at HEAD."""
    path = tmp_path / f"{probe.name.replace('-', '_')}.qvr"
    path.write_bytes(probe.source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    assert result.files[0].source == probe.source
    path.write_bytes(from_v0_98(str(path), result.files[0].source))
    report = run_module(path, roots=(tmp_path,))
    assert report.error == ""
    assert [item.status for item in report.results] == ["passed"]


def test_the_row_rewrites_nothing() -> None:
    assert not FEATURE.rewrites
    assert not FEATURE.keywords
