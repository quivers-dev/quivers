"""The hop keeps a released item constructor, which has no option block."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.cli.migrations.v0_97_0_to_v0_98_0.deduction_item_options import (
    FEATURE,
)
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_released_item_constructor_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate item constructors of each slot kind unchanged, tree for tree.

    Parameters
    ----------
    probe
        The released source.
    """
    assert hop.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(hop.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(hop.TARGET_REVISION, probe.source))


def test_item_options_parse_only_at_the_working_revision() -> None:
    source = FEATURE.probes[0].source.replace(
        b"constructor leaf : String -> Item\n",
        b"constructor leaf : String -> Item [terms=built]\n",
    )
    assert source != FEATURE.probes[0].source
    with pytest.raises(MigrationError):
        parse_at(hop.SOURCE_REVISION, source)
    parse_at(hop.TARGET_REVISION, source)
