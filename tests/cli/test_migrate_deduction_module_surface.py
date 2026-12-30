"""Deductions as functor arguments, their families as field types, and the
families of a structural step keep every released file's text.

Each row of the hop is an identity: a program written with the form has the
tree the released grammar gave it, migrates byte for byte, and runs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._features import (
    Feature,
    IdentityProbe,
    migrate_unit_with,
    tree_signature,
)
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0 import (
    bound_interpretations,
    deduction_functors,
    generated_field_types,
    signature_folds,
    structural_step_families,
)
from tests.cli._migration_support import from_v0_98, parse_at
from tests.dsl.deductions.test_deduction_bounds import _outcomes

FEATURES = (
    bound_interpretations.FEATURE,
    deduction_functors.FEATURE,
    generated_field_types.FEATURE,
    signature_folds.FEATURE,
    structural_step_families.FEATURE,
)

PROBES = tuple(probe for feature in FEATURES for probe in feature.probes)


@pytest.mark.parametrize("probe", PROBES, ids=[probe.name for probe in PROBES])
def test_the_form_has_one_tree_and_one_text(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    """The two grammars agree on the program and the hop returns it."""
    released = tree_signature(parse_at(hop.SOURCE_REVISION, probe.source))
    assert released == tree_signature(parse_at(hop.TARGET_REVISION, probe.source))
    path = tmp_path / "root.qvr"
    path.write_bytes(probe.source)
    migrated = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )
    assert migrated.files[0].source == probe.source


@pytest.mark.parametrize("probe", PROBES, ids=[probe.name for probe in PROBES])
def test_the_form_runs(probe: IdentityProbe) -> None:
    """A probe is a program of the language, with its tests holding."""
    outcomes = _outcomes(from_v0_98("root.qvr", probe.source).decode(), {})
    assert set(outcomes.values()) <= {"passed"}


@pytest.mark.parametrize("feature", FEATURES, ids=[item.name for item in FEATURES])
def test_the_row_is_found_and_rewrites_nothing(feature: Feature) -> None:
    """The hop lists the row, which has no collector, cut or keyword."""
    assert feature in hop.FEATURES
    assert not (*feature.file_collectors, *feature.unit_collectors)
    assert not (*feature.rewrites, *feature.cuts, *feature.keywords)
