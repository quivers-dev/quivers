"""A released map of a function value migrates unchanged and computes as it did."""

from __future__ import annotations

from pathlib import Path

import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._features import migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.function_value_maps import (
    FEATURE,
    LITERAL_MAPS,
)
from quivers.dsl import Compiler, parse
from quivers.qiec import run_named

# The values v0.97.0 computed for the probe, recorded with the released
# environment under `qvr test`.
_RELEASED = {
    "rates_literal": [[3.0, 5.0], [9.0, 11.0]],
    "halves_literal": [1.0, 2.0, 3.0],
}


def test_a_literal_extent_map_migrates_unchanged_and_computes_its_released_value(
    tmp_path: Path,
) -> None:
    path = tmp_path / "maps.qvr"
    path.write_bytes(LITERAL_MAPS)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), LITERAL_MAPS),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    migrated = result.files[0].source
    assert migrated == LITERAL_MAPS
    module = Compiler(parse(migrated.decode("utf-8"))).qiec_module
    assert module is not None
    for name, released in _RELEASED.items():
        value = run_named(module, name, ()).value
        assert isinstance(value, torch.Tensor)
        assert value.tolist() == released


def test_the_row_rewrites_nothing() -> None:
    assert [probe.name for probe in FEATURE.probes] == ["literal-extent-maps"]
    assert not FEATURE.rewrites
    assert not FEATURE.cuts
    assert not FEATURE.keywords
