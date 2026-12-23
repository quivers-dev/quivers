"""Relaxed checks of released forms keep every released meaning."""

import pytest

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.cli.migrations.v0_96_0_to_v0_97_0.checked_extensions import FEATURE
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_every_released_form_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    """Migrate numeric conversions and a released property unchanged.

    Parameters
    ----------
    probe
        The released source.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


def test_the_feature_rewrites_and_cuts_nothing() -> None:
    assert not FEATURE.vertex_collectors
    assert not FEATURE.file_collectors
    assert not FEATURE.rewrites
    assert not FEATURE.cuts
    assert FEATURE.semantic == ""
