"""The release hop identifies applications whose name can change meaning."""

import pytest

from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, tree_signature
from quivers.cli.migrations.v0_89_0_to_v0_90_0 import (
    SOURCE_REVISION,
    TARGET_REVISION,
    migrate,
)
from quivers.cli.migrations.v0_89_0_to_v0_90_0.computation_names import FEATURE
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_unambiguous_applications_keep_their_source(probe: IdentityProbe) -> None:
    """Migrate a complete program whose application keeps its meaning.

    Parameters
    ----------
    probe
        An unaffected binding, builtin, or computation operand.
    """
    assert migrate(probe.source) == probe.source
    assert tree_signature(parse_at(SOURCE_REVISION, probe.source)) == tree_signature(
        parse_at(TARGET_REVISION, probe.source)
    )


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_collision_reports_the_callee_and_its_replacement(cut: Cut) -> None:
    """Require a choice at the application whose resolution changes.

    Parameters
    ----------
    cut
        The ambiguous source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        migrate(cut.source)
    assert f"line {cut.line}, column {cut.column}:" in str(caught.value)
    assert cut.replacement in str(caught.value)
