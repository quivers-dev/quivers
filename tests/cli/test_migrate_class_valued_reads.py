"""The open release hop refuses a cell's read off its entry's object."""

import pytest

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, tree_signature
from quivers.cli.migrations.v0_96_0_to_v0_97_0.class_valued_reads import FEATURE
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from tests.cli._chain_support import at_head
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_an_entry_read_within_its_object_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate a binder entry and an agreeing literal entry unchanged.

    Parameters
    ----------
    probe
        The released source.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))
    loads(at_head(probe.source)).qiec


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_an_entry_over_a_smaller_object_is_refused_at_the_index(cut: Cut) -> None:
    """Refuse the index, naming both extents and both readings.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        release.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert (
        "'k' ranges over 'Position', of extent 1, and reads axis 0 of 'logits', "
        "which the scanning program declares at extent 3"
    ) in message
    assert cut.replacement in message
    with pytest.raises(QiecDiagnosticError) as checked:
        loads(cut.source.decode()).qiec
    assert (
        "an index of type Fin 1 selects none of this tensor's axes "
        "[Fin 3, Fin 2, Fin 2]"
    ) in str(checked.value)


def test_the_feature_rewrites_nothing() -> None:
    assert not FEATURE.rewrites
    assert FEATURE.semantic == ""
