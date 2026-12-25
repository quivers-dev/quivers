"""Keep the new scoped-operation keyword contextual across migration."""

import pytest

from quivers.cli.migrations import MigrationError, compose_migration
from quivers.cli.migrations._common import parse_validated_source


def test_scope_keyword_migrates_existing_names_and_new_source_requires_head():
    old = (
        b"effect Reader\r\n"
        b"    scoped_operation : Unit -> Real\r\n"
        b"\r\n"
        b"instance scoped_operation : Reader\r\n"
        b"\r\n"
        b"define scoped_operation(captured : Real) : Real !{scoped_operation} =\r\n"
        b"    let kept <- perform scoped_operation.scoped_operation()\r\n"
        b"    return kept + captured\r\n"
    )
    migrate = compose_migration("v0.70.0", "HEAD")
    assert migrate(old) == old.replace(b": Unit -> Real\r\n", b": Real\r\n")

    new = b"scoped_operation local [instance=reader, elaborator=fixed, body_effects=[reader]]\n"
    parse_validated_source("HEAD", new)
    with pytest.raises(MigrationError, match=r"v0\.70\.0"):
        migrate(new)
