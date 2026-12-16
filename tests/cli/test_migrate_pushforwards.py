"""The pushforward feature of the open release hop keeps released meaning.

Every probe migrates byte for byte with an unchanged tree, the feature's
contextual keywords are exactly the bijector names the release adds, and a
computation named like a bijector keeps its meaning.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.dsl import loads
from quivers.qiec.bijectors import registered_bijectors

from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "pushforwards"
)
_PROBES = {probe.name: probe for probe in _FEATURE.probes}

#: The bijector names a v0.89.0 pushforward could apply.
_RELEASED = frozenset({"Identity", "Exp", "Log", "Sigmoid", "Logit", "Softplus"})


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


def test_the_keywords_are_the_bijector_names_the_release_adds() -> None:
    added = {keyword.word for keyword in _FEATURE.keywords}
    registered = set(registered_bijectors())
    assert _RELEASED <= registered
    assert added == registered - _RELEASED
    assert {keyword.policy for keyword in _FEATURE.keywords} == {"contextual"}


def test_a_computation_named_like_a_bijector_keeps_its_meaning() -> None:
    module = loads(_PROBES["computation-named-like-a-bijector"].source.decode())
    assert float(module.run("use", 1.5).value) == pytest.approx(3.0)
