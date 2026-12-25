"""A released constructor named ``clashes`` keeps its meaning beside the
generated ``Σ.S.clashes.V``.
"""

import pytest
import torch

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as next_hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.cli.migrations.v0_96_0_to_v0_97_0.term_operations import (
    CLASHING_SYNTAX,
    FEATURE,
)
from quivers.dsl import loads
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_constructor_named_clashes_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate the syntax unchanged.

    Parameters
    ----------
    probe
        The released source.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


def test_only_the_generated_operation_is_retired() -> None:
    """The constructor still builds and matches. A use of the retired
    cross-sort operation is refused at its call by the next hop."""
    source = (
        CLASHING_SYNTAX
        + b"""
define built() : Int !{} =
    let t <- make()
    let u <- bare()
    let a <- depth(t)
    let b <- depth(u)
    return a + b
"""
    )
    program = loads(next_hop.migrate(source).decode())
    built = program.run("built").value
    assert isinstance(built, torch.Tensor)
    assert built.item() == 14
    checked = program.qiec
    assert checked is not None
    names = {computation.name for computation in checked.computations}
    assert not {"Lambda.Term.clashes.Type", "Lambda.Type.clashes.Term"} & names
    with pytest.raises(MigrationError, match="indices of different sorts"):
        next_hop.migrate(
            source
            + b"""
define clash() : Bool !{} =
    let t <- make()
    Lambda.Term.clashes.Type(t, 0)
"""
        )


def test_the_feature_rewrites_nothing() -> None:
    assert not FEATURE.file_collectors
    assert not FEATURE.vertex_collectors
    assert not FEATURE.cuts
