"""The open release hop refuses the lexical leaf of a deduction with no lexicon."""

import pytest

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, tree_signature
from quivers.cli.migrations.v0_96_0_to_v0_97_0.certificate_leaves import FEATURE
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_leaf_the_deduction_has_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate a program naming a leaf its deduction declares.

    Parameters
    ----------
    probe
        A fact leaf, or the lexical leaf of a lexical deduction.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_lexical_leaf_without_a_lexicon_is_refused_where_named(cut: Cut) -> None:
    """Refuse the reference, at its position, with the leaf to write instead.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        release.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert "deduction 'G' has no lexicon" in message
    assert cut.replacement in message


def test_a_deduction_whose_lexicon_may_be_inherited_is_left_to_the_checker() -> None:
    """A deduction that extends a signature may take a lexicon from it, which
    the file alone does not show, so the hop does not refuse its leaf.
    """
    source = b"""import std.semiring

object Word : FinSet 1

deduction signature Base
    atoms need, done

deduction G[W = std.semiring.Boolean] : Word -> Word [start=done]
    extends Base
    rule r : need |- done

define leaf() : G.Certificate !{} =
    G.Certificate.lexical(G.need, 0, 0)
"""
    assert release.migrate(source) == source
