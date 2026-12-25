"""The hop keeps a released index in a draw's argument, which is one name."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import tree_signature
from quivers.cli.migrations.v0_97_0_to_v0_98_0.draw_argument_indices import FEATURE
from tests.cli._migration_support import parse_at

_SOURCE = FEATURE.probes[0].source


def _arguments(revision: str) -> set[tuple[str, str, int, int, str, int, int]]:
    """Read the edges inside the indexed draw's arguments at one revision.

    Parameters
    ----------
    revision
        The grammar revision that parses the released source.

    Returns
    -------
    set[tuple[str, str, int, int, str, int, int]]
        The located edges below the draw's arguments.
    """
    low = _SOURCE.index(b"loc=w[i]")
    high = _SOURCE.index(b"s[i]") + len(b"s[i]")
    return {
        entry
        for entry in tree_signature(parse_at(revision, _SOURCE))
        if low <= entry[2] and entry[3] <= high
    }


def test_a_released_index_keeps_its_source_and_names_the_same_index() -> None:
    """Migrate an indexed argument unchanged; only the index's rule differs."""
    assert hop.migrate(_SOURCE) == _SOURCE
    released, working = (
        _arguments(revision) for revision in (hop.SOURCE_REVISION, hop.TARGET_REVISION)
    )
    spans = [
        {entry[5:] for entry in tree if (entry[0], entry[4]) == edge}
        for tree, edge in (
            (released, ("index", "object_atom")),
            (working, ("indices", "let_var")),
        )
    ]
    assert spans[0] == spans[1]
    assert {_SOURCE[start:end] for start, end in spans[0]} == {b"i"}
    assert len(spans[0]) == 2

    def neutral(
        tree: set[tuple[str, str, int, int, str, int, int]],
    ) -> set[tuple[str, int, int]]:
        # Another change of the hop reads the argument as an expression, whose
        # rules name the same parts.
        names = {
            "object_atom": "name",
            "let_var": "name",
            "identifier": "name",
            "bracket_index_arg": "let_index",
            "named_draw_arg": "let_named_argument",
        }
        return {(names.get(row[4], row[4]), row[5], row[6]) for row in tree}

    assert neutral(released) == neutral(working)


@pytest.mark.parametrize("index", [b"2", b"i - 1", b"i, i"])
def test_an_index_expression_parses_only_at_the_working_revision(index: bytes) -> None:
    """Refuse each index expression at v0.97.0 and read it now.

    Parameters
    ----------
    index
        The index written in the draw argument.
    """
    source = _SOURCE.replace(b"w[i]", b"w[" + index + b"]")
    assert source != _SOURCE
    with pytest.raises(MigrationError):
        parse_at(hop.SOURCE_REVISION, source)
    parse_at(hop.TARGET_REVISION, source)
