"""The hop keeps a released program header, which names objects only."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import tree_signature
from quivers.cli.migrations.v0_97_0_to_v0_98_0.program_header_types import FEATURE
from tests.cli._migration_support import parse_at


def test_a_released_header_keeps_its_source_and_its_tree() -> None:
    """The first header, its option block included, has one tree at both."""
    (probe,) = FEATURE.probes
    assert hop.migrate(probe.source) == probe.source
    stop = probe.source.index(b"    let y")
    released, working = (
        {
            entry
            for entry in tree_signature(parse_at(revision, probe.source))
            if entry[6] <= stop
        }
        for revision in (hop.SOURCE_REVISION, hop.TARGET_REVISION)
    )
    assert any(entry[4] == "option_entry" for entry in released)
    assert released == working


@pytest.mark.parametrize(
    "codomain", [b"Weights[2, 3]", b"Weights[2, 3] [effects = [Sample]]"]
)
def test_an_applied_type_parses_only_at_the_working_revision(codomain: bytes) -> None:
    """Refuse each applied codomain at v0.97.0 and read it now.

    Parameters
    ----------
    codomain
        The type at its arguments.
    """
    released = FEATURE.probes[0].source
    source = released.replace(b"Row -> Out\n", b"Row -> " + codomain + b"\n")
    assert source != released
    with pytest.raises(MigrationError):
        parse_at(hop.SOURCE_REVISION, source)
    parse_at(hop.TARGET_REVISION, source)
