"""Released uses of ``Complex`` migrate unchanged."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._features import IdentityProbe, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.complex_spaces import FEATURE


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_released_use_of_complex_migrates_unchanged(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    path = tmp_path / "complex.qvr"
    path.write_bytes(probe.source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    assert result.files[0].source == probe.source


def test_complex_stays_a_contextual_keyword() -> None:
    assert [(item.word, item.policy) for item in FEATURE.keywords] == [
        ("Complex", "contextual")
    ]
    assert not FEATURE.rewrites
