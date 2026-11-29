"""Keep score operations contextual across the additive grammar hop."""

import pytest

from quivers.cli.migrations import MigrationError, compose_migration


def test_score_binding_migration_preserves_released_spellings_and_source_bytes():
    released = (
        b"# Keep this comment and the CRLF line endings.\r\n"
        b"define pair_weight(x : Real) : Real !{} =\r\n"
        b"    return x\r\n"
        b"\r\n"
        b"define run(x : Real) : Real !{} =\r\n"
        b"    pair_weight(x)\r\n"
    )
    migrate = compose_migration("v0.70.0", "HEAD")
    assert migrate(released) == released

    check_head = compose_migration("HEAD", "HEAD")
    alias = b"define pair : Real = pair_weight()\n"
    legacy = b"relation_score pair : Real [operation=pair_weight]\n"
    assert check_head(alias) == alias
    assert check_head(legacy) == legacy
    with pytest.raises(MigrationError, match=r"v0\.70\.0"):
        migrate(alias)
