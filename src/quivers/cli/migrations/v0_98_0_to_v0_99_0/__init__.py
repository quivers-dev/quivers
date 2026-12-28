"""Migrate 0.98 programs and relation schemas to the 0.99 grammar."""

from quivers.cli.migrations._features import (
    discover_features,
    migrate_unit_with,
    migrate_with,
)
from quivers.cli.migrations._unit import MigrationUnit, UnitMigration

SOURCE_REVISION = "v0.98.0"
TARGET_REVISION = "v0.99.0"
FEATURES = discover_features(__name__, __path__)
SOURCE_RULE_COVERAGE: frozenset[str] = frozenset().union(
    *(feature.source_rule_coverage for feature in FEATURES)
)


def migrate(source: bytes) -> bytes:
    """Migrate one file on its own.

    Parameters
    ----------
    source : bytes
        One QVR file at v0.98.0.

    Returns
    -------
    bytes
        The validated file.
    """
    return migrate_with(
        FEATURES,
        source,
        source_revision=SOURCE_REVISION,
        target_revision=TARGET_REVISION,
    )


def migrate_unit(unit: MigrationUnit) -> UnitMigration:
    """Migrate files together, each name read where the unit defines it.

    Parameters
    ----------
    unit : MigrationUnit
        QVR files at v0.98.0.

    Returns
    -------
    UnitMigration
        The migrated files.
    """
    return migrate_unit_with(
        FEATURES,
        unit,
        source_revision=SOURCE_REVISION,
        target_revision=TARGET_REVISION,
    )


__all__: list[str] = []
