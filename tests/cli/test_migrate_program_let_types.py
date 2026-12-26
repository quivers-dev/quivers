"""The hop keeps a released let step, which states no type."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.cli.migrations.v0_97_0_to_v0_98_0.program_let_types import FEATURE
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_released_let_step_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate let steps unchanged, with one tree at both revisions.

    The step that returns is `return_values`' own, reshaped by that row, so
    the trees are compared for the file up to it. The Normal draw uses
    the names the target grammar gives ordinary named arguments and
    numeric literals.

    Parameters
    ----------
    probe
        The released source.
    """
    assert hop.migrate(probe.source) == probe.source
    stop = probe.source.index(b"    return ")
    released, working = (
        {
            ("name", *entry[1:])
            if entry[:2] == ("parameter", "let_named_argument")
            else entry
            for entry in tree_signature(
                parse_at(revision, probe.source),
                {
                    "named_draw_arg": "let_named_argument",
                    "signed_number": "let_literal",
                },
            )
            if entry[5] < stop
        }
        for revision in (hop.SOURCE_REVISION, hop.TARGET_REVISION)
    )
    assert sum(entry[4] == "let_step" for entry in released) >= 3
    assert released == working


@pytest.mark.parametrize(
    "step",
    [
        b"let s : Real = 2",
        b"let s : Real + Int = inj[1](3)",
        b"let c : Coin = Coin.Heads",
    ],
)
def test_a_stated_type_parses_only_at_the_working_revision(step: bytes) -> None:
    """Refuse each stated type at v0.97.0 and read it now.

    Parameters
    ----------
    step
        The let step with its type.
    """
    released = FEATURE.probes[0].source
    source = released.replace(b"let s = a + 1.0", step)
    assert source != released
    with pytest.raises(MigrationError):
        parse_at(hop.SOURCE_REVISION, source)
    parse_at(hop.TARGET_REVISION, source)
