"""The open release hop rewrites a deduction's equality call and refuses its
other hidden helpers.
"""

import json
from pathlib import Path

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
from quivers.cli.migrations.v0_96_0_to_v0_97_0._deductions import PROVIDED_MEMBERS
from quivers.cli.migrations.v0_96_0_to_v0_97_0.hidden_helpers import FEATURE
from quivers.cli.migrations.v0_97_0_to_v0_98_0.structural_step_families import (
    FEATURE as STRUCTURAL_STEP_FAMILIES,
)
from quivers.cli.migrations.v0_98_0_to_v0_99_0.deduction_charts import RETIRED_MEMBERS
from quivers.cli.migrations.v0_98_0_to_v0_99_0.search_orders import (
    FEATURE as SEARCH_ORDERS,
)
from quivers.dsl import loads
from quivers.dsl.deduction_interface import PROGRAM_MEMBERS
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_named_member_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate a provided member, a symbol named as a helper, and a syntax's
    own equality unchanged.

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
def test_an_equality_call_becomes_a_comparison(example: RewriteExample) -> None:
    """Rewrite ``D.eq(a, b)`` to ``a == b``, a bind of it to a binding.

    Parameters
    ----------
    example
        The released source and the expected output.
    """
    assert release.migrate(example.source) == example.expected


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_another_hidden_helper_is_refused_where_named(cut: Cut) -> None:
    """Refuse the reference at its position, with what to write instead.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        release.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert "which the working grammar hides" in message
    assert cut.replacement in message


def test_the_rewritten_comparison_computes_the_released_equality() -> None:
    """The migrated file loads, and ``==`` answers as the helper did."""
    source = (
        FEATURE.rewrites[0].source
        + b"""
define answers() : Int !{} =
    let same <- same((G.need() : G.Item), (G.need() : G.Item))
    let other <- same((G.need() : G.Item), (G.done() : G.Item))
    let direct <- G.eq((G.done() : G.Item), (G.done() : G.Item))
    if same && direct then
        if other then
            return 2
        else
            return 1
    else
        return 0
"""
    )
    migrated = release.migrate(source)
    assert b"G.eq" not in migrated
    value = loads(migrated.decode()).run("answers").value
    assert isinstance(value, torch.Tensor)
    assert value.item() == 1


def test_a_deduction_whose_symbols_may_come_from_elsewhere_is_left_alone() -> None:
    """A deduction extending an imported signature may have a symbol named
    ``goal``, which the file does not show, so the hop does not read it."""
    source = b"""import std.semiring
import steps as S

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    extends S.Core
    rule r : need |- done

define reached(a : G.Item) : Bool !{} =
    let b <- G.goal(a)
    return b
"""
    assert release.migrate(source) == source


def test_the_provided_members_are_the_ones_of_the_release() -> None:
    """The hop ends at v0.97.0, so it reads the members v0.97.0 provides.

    The compiler's table may gain a member after that release, or lose one,
    which its own hop then answers for.
    """
    recorded = json.loads(
        (
            Path(__file__).resolve().parent
            / "fixtures/released-v0.97.0/deduction-members.json"
        ).read_text(encoding="utf-8")
    )
    assert recorded["package"] == "quivers 0.97.0"
    assert PROVIDED_MEMBERS == frozenset(recorded["members"])
    added = frozenset(PROGRAM_MEMBERS) - PROVIDED_MEMBERS
    assert PROVIDED_MEMBERS - frozenset(PROGRAM_MEMBERS) == RETIRED_MEMBERS
    assert added == {"SearchOrder", "StructuralPosition", "StructuralSubstitution"}
    stated = b"".join(
        (
            *(probe.source for probe in STRUCTURAL_STEP_FAMILIES.probes),
            *(rewrite.expected for rewrite in SEARCH_ORDERS.rewrites),
        )
    )
    assert all(member.encode() in stated for member in added)
