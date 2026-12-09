"""Migrate released v0.79.0 QVR to the working grammar of the next release."""

from quivers.cli.migrations._features import discover_features, migrate_with

SOURCE_REVISION = "v0.79.0"
TARGET_REVISION = "HEAD"
FEATURES = discover_features(__name__, __path__)
SOURCE_RULE_COVERAGE: frozenset[str] = frozenset().union(
    *(feature.source_rule_coverage for feature in FEATURES)
)


def migrate(source: bytes) -> bytes:
    """Validate both revisions and apply the release's feature rewrites."""
    return migrate_with(
        FEATURES,
        source,
        source_revision=SOURCE_REVISION,
        target_revision=TARGET_REVISION,
    )


__all__: list[str] = []
