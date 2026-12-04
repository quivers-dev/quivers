"""Validate legacy deduction rules against the grammar with inline guards."""

from quivers.cli.migrations._features import migrate_with


SOURCE_REVISION = "v0.74.0"
TARGET_REVISION = "v0.75.0"
SOURCE_RULE_COVERAGE: frozenset[str] = frozenset()


def migrate(source: bytes) -> bytes:
    """Read a v0.74.0 document and preserve its bytes under v0.75.0."""
    return migrate_with(
        (),
        source,
        source_revision=SOURCE_REVISION,
        target_revision=TARGET_REVISION,
    )
