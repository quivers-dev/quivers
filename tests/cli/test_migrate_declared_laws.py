"""The declared-laws feature of the open release hop keeps released meaning.

Every probe migrates byte for byte with an unchanged tree, the two new
words are contextual keywords, a computation named ``distribution`` keeps
its meaning, and a declaration of either kind parses only at the working
grammar.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_89_0_to_v0_90_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.dsl import loads

from tests.cli._migration_support import parse_at

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "declared_laws"
)
_PROBES = {probe.name: probe for probe in _FEATURE.probes}

_DECLARATION = b"""instance random : Random

distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        return 0.0 - (y - loc) * (y - loc) / (2.0 * scale * scale)
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))
        return loc + scale * e
"""


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    before = parse_at(release.SOURCE_REVISION, probe.source)
    after = parse_at(release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert release.migrate(probe.source) == probe.source


def test_the_keywords_are_contextual() -> None:
    assert {keyword.word for keyword in _FEATURE.keywords} == {
        "distribution",
        "bijector",
    }
    assert {keyword.policy for keyword in _FEATURE.keywords} == {"contextual"}


def test_a_computation_named_distribution_keeps_its_meaning() -> None:
    module = loads(_PROBES["computation-named-distribution"].source.decode())
    assert float(module.run("use", 1.5).value) == pytest.approx(3.0)


def test_a_declaration_parses_only_at_the_working_grammar() -> None:
    parse_at(release.TARGET_REVISION, _DECLARATION)
    with pytest.raises(MigrationError):
        parse_at(release.SOURCE_REVISION, _DECLARATION)
