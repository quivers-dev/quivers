"""The hop leaves distributions and draw arguments of the released language alone."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import tree_signature
from quivers.cli.migrations.v0_97_0_to_v0_98_0.distribution_items import FEATURE
from tests.cli._migration_support import parse_at

_SOURCE = FEATURE.probes[0].source


def test_released_declarations_keep_their_source_and_tree() -> None:
    """A full item and a body after a blank line are kept."""
    assert hop.migrate(_SOURCE) == _SOURCE
    # The program's draws and return are read by other changes of the hop.
    program = _SOURCE.index(b"program score")
    released, working = (
        {
            entry
            for entry in tree_signature(parse_at(revision, _SOURCE))
            if entry[3] <= program
        }
        for revision in (hop.SOURCE_REVISION, hop.TARGET_REVISION)
    )
    assert released
    assert released == working


@pytest.mark.parametrize(
    "source",
    [
        b"signature S\n    distribution Flip(p : Real) : Int\n",
        b"signature S\n    distribution Flip(p : Real) : Int\n"
        b"        define sample() : Int !{random}\n",
        b"program g(y : Int) : T -> T\n    observe y <- Flip(p={bias = 0.25})\n"
        b"    return y\n",
    ],
    ids=["header", "members", "record"],
)
def test_the_new_forms_parse_only_at_the_working_revision(source: bytes) -> None:
    """Refuse each form at v0.97.0 and read it now.

    Parameters
    ----------
    source
        A program holding the form.
    """
    with pytest.raises(MigrationError):
        parse_at(hop.SOURCE_REVISION, source)
    parse_at(hop.TARGET_REVISION, source)
