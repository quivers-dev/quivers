"""A released constructor named ``clashes`` keeps its meaning beside the
generated ``Σ.S.clashes.V``.
"""

import pytest
import torch

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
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


def test_the_constructor_and_the_generated_operation_stand_side_by_side() -> None:
    """Both released spellings build the constructor, a ``case`` matches it,
    and the generated operation is declared and callable. Mutation caught:
    a generated operation that took the constructor's name, so building or
    matching ``clashes`` reached the operation."""
    program = loads(
        CLASHING_SYNTAX.decode()
        + """
define built() : Int !{} =
    let t <- make()
    let u <- bare()
    let a <- depth(t)
    let b <- depth(u)
    return a + b

define clash() : Bool !{} =
    let t <- make()
    Lambda.Term.clashes.Type(t, 0)
"""
    )
    built = program.run("built").value
    clash = program.run("clash").value
    assert isinstance(built, torch.Tensor)
    assert isinstance(clash, torch.Tensor)
    assert built.item() == 14
    assert not clash.item()
    checked = program.qiec
    assert checked is not None
    names = {computation.name for computation in checked.computations}
    assert {"Lambda.Term.clashes.Type", "Lambda.Type.clashes.Term"} <= names
    assert "Lambda.Term.clashes" not in names


def test_the_feature_rewrites_nothing() -> None:
    assert not FEATURE.file_collectors
    assert not FEATURE.vertex_collectors
    assert not FEATURE.cuts
