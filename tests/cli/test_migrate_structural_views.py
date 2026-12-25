"""The structural-views feature of the v0.97.0 release hop keeps released meaning.

The grammar is unchanged: every probe parses to the same tree at both
revisions and migrates byte for byte. A view into a deduction signature
and an ``extends`` naming it check at the working grammar, and the views
between theories keep their meaning.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations import CHAIN, IDENTITY_PAIRS, MIGRATORS
from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature

from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "structural_views"
)


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


def test_the_hop_is_the_release_edge_and_not_an_identity_migrator() -> None:
    pair = (release.SOURCE_REVISION, release.TARGET_REVISION)
    assert pair in zip(CHAIN, CHAIN[1:])
    assert MIGRATORS[pair] is release.migrate
    assert pair not in IDENTITY_PAIRS


def test_the_feature_rewrites_and_cuts_nothing_and_keeps_meaning() -> None:
    assert not _FEATURE.vertex_collectors
    assert not _FEATURE.file_collectors
    assert not _FEATURE.rewrites
    assert not _FEATURE.cuts
    assert not _FEATURE.keywords
    assert _FEATURE.semantic == ""
