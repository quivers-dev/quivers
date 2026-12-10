"""Migrate released v0.85.0 QVR to v0.86.0."""

from quivers.cli.migrations._features import discover_features, migrate_with

SOURCE_REVISION = "v0.85.0"
TARGET_REVISION = "v0.86.0"
FEATURES = discover_features(__name__, __path__)
SOURCE_RULE_COVERAGE: frozenset[str] = frozenset().union(
    *(feature.source_rule_coverage for feature in FEATURES)
)


def migrate(source: bytes) -> bytes:
    """Validate both revisions and apply the release's feature rewrites.

    Parameters
    ----------
    source : bytes
        A whole file of v0.85.0 source.

    Returns
    -------
    bytes
        The file in the v0.86.0 grammar, every feature's rewrites applied.

    Raises
    ------
    MigrationError
        If the source does not parse at v0.85.0, a feature refuses a
        construct, two edits overlap, the output ends a line in whitespace,
        or the output does not parse at v0.86.0.
    """
    return migrate_with(
        FEATURES,
        source,
        source_revision=SOURCE_REVISION,
        target_revision=TARGET_REVISION,
    )


__all__: list[str] = []
