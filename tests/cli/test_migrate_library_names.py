"""A released declaration named like a new library computation stays in force."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._features import IdentityProbe, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.library_names import FEATURE
from quivers.dsl import Compiler, parse
from quivers.qiec import run_named


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_declaration_of_a_new_library_name_migrates_and_still_runs(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    path = tmp_path / "declared.qvr"
    path.write_bytes(probe.source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    migrated = result.files[0].source
    assert migrated == probe.source
    module = Compiler(parse(migrated.decode("utf-8"))).qiec_module
    assert module is not None
    value = run_named(module, "twice", (torch.tensor(1.0, dtype=torch.float64),)).value
    assert isinstance(value, torch.Tensor)
    assert value.item() == 3.0


def test_the_row_rewrites_nothing() -> None:
    assert not FEATURE.rewrites
    assert not FEATURE.cuts
    assert not FEATURE.keywords
    assert [probe.name for probe in FEATURE.probes] == [
        "declared-inj",
        "declared-from-int",
        "declared-ordinal",
        "declared-reindex-axis",
    ]
