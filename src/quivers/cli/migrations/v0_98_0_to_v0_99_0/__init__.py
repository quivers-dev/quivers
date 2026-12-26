"""Validate 0.98 programs and relation schemas against the 0.99 grammar."""

from quivers.cli.migrations._features import discover_features, migrate_with

SOURCE_REVISION = "v0.98.0"
TARGET_REVISION = "v0.99.0"
FEATURES = discover_features(__name__, __path__)
SOURCE_RULE_COVERAGE: frozenset[str] = frozenset().union(
    *(feature.source_rule_coverage for feature in FEATURES)
)


def migrate(source: bytes) -> bytes:
    """Check both parsers and keep the released spelling.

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


__all__: list[str] = []
