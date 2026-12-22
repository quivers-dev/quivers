"""The open release hop keeps record relation weights and refuses a dotted
arc or boundary weight, whose meaning changed.
"""

import pytest

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, tree_signature
from quivers.cli.migrations.v0_96_0_to_v0_97_0.relation_weight_families import (
    FEATURE,
)
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_record_of_weights_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate ``weights : {a : Real}`` and a field weight unchanged.

    Parameters
    ----------
    probe
        The released source.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


def test_weights_typed_by_a_family_parse_only_at_the_working_revision() -> None:
    source = b"""signature Session
    alphabet Input
    family Parameters : Type
    relation answer [algebra=markov]
        input Input
        output Input
        weights : Parameters
"""
    with pytest.raises(MigrationError):
        parse_at(release.SOURCE_REVISION, source)
    parse_at(release.TARGET_REVISION, source)


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_dotted_weight_is_refused_where_written(cut: Cut) -> None:
    """Refuse the path, whose released field reading no rewrite keeps.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        release.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert "names a module member in the working grammar" in message
    assert cut.replacement in message
