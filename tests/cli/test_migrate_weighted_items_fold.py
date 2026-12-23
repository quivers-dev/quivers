"""The open release hop removes a fold derived for a deduction's fact list."""

import pytest
import torch

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import (
    Cut,
    IdentityProbe,
    RewriteExample,
    tree_signature,
)
from quivers.cli.migrations.v0_96_0_to_v0_97_0.weighted_items_fold import FEATURE
from quivers.dsl import loads
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_derivation_for_another_family_keeps_its_source(
    probe: IdentityProbe,
) -> None:
    """Migrate a ``Fold`` derived for a declared family unchanged.

    Parameters
    ----------
    probe
        The released source.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


@pytest.mark.parametrize(
    "example", FEATURE.rewrites, ids=[item.name for item in FEATURE.rewrites]
)
def test_the_derived_fold_is_removed(example: RewriteExample) -> None:
    """Delete the declaration, or ``Fold`` from its classes.

    Parameters
    ----------
    example
        The released source and the expected output.
    """
    assert release.migrate(example.source) == example.expected


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_fold_with_arguments_is_refused(cut: Cut) -> None:
    """Refuse a ``Fold`` the provided fold does not match.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        release.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert cut.replacement in message


def test_a_call_of_the_derived_fold_reaches_the_provided_one() -> None:
    """The migrated file loads, and the fold counts the list's cells."""
    source = (
        FEATURE.rewrites[0].source
        + b"""
define counted() : Int !{} =
    let two = G.weighted_cons(G.need, true, G.weighted_cons(G.done, true, G.weighted_nil))
    G.WeightedItems.fold[Int](u -> 0, p -> p[2] + 1, two)
"""
    )
    migrated = release.migrate(source)
    assert b"deriving" not in migrated
    value = loads(migrated.decode()).run("counted").value
    assert isinstance(value, torch.Tensor)
    assert value.item() == 2


def test_a_fact_list_of_a_deduction_declared_elsewhere_is_left_alone() -> None:
    source = b"import grammars as L\n\nderiving (Fold) for L.G.WeightedItems\n"
    assert release.migrate(source) == source
