"""Migrate released v0.84.0 QVR to the working grammar of the next release."""

from quivers.cli.migrations._features import discover_features, migrate_with

SOURCE_REVISION = "v0.84.0"
TARGET_REVISION = "HEAD"
FEATURES = discover_features(__name__, __path__)
SOURCE_RULE_COVERAGE: frozenset[str] = frozenset().union(
    *(feature.source_rule_coverage for feature in FEATURES)
)


def migrate(source: bytes) -> bytes:
    """Validate both revisions and apply the release's feature rewrites.

    Parameters
    ----------
    source : bytes
        A whole file of v0.84.0 source.

    Returns
    -------
    bytes
        The file in the working grammar, every feature's rewrites applied.

    Raises
    ------
    MigrationError
        If the source does not parse at v0.84.0, a feature refuses a
        construct, two edits overlap, the output ends a line in whitespace,
        or the output does not parse in the working grammar.
    """
    return migrate_with(
        FEATURES,
        source,
        source_revision=SOURCE_REVISION,
        target_revision=TARGET_REVISION,
    )


__all__: list[str] = []
