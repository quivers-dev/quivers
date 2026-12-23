"""The open release hop refuses an annotation on a draw from a program."""

import pytest

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, tree_signature
from quivers.cli.migrations.v0_96_0_to_v0_97_0.program_draw_plates import FEATURE
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_an_unannotated_program_draw_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate a plain program draw and a plated distribution draw unchanged.

    Parameters
    ----------
    probe
        The released source.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_an_annotated_program_draw_is_refused_at_the_annotation(cut: Cut) -> None:
    """Refuse the annotation, naming the single run and ``traverse``.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        release.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert "runs it once" in message
    assert cut.replacement in message


def test_the_feature_rewrites_nothing() -> None:
    assert not FEATURE.rewrites
    assert FEATURE.semantic == ""
