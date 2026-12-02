"""Migrate v0.72.0 source to the current grammar through every feature's rewrites.

The modules of this package each describe one language feature as a
`quivers.cli.migrations._features.Feature`: the span-edit collectors that
rewrite the feature's v0.72.0 surface, the v0.72.0 rules they translate, the
released forms that keep their spelling and meaning, the exact rewrites and
refusals the feature promises, and the keywords it adds. The hop loads every
module that defines ``FEATURE``, in module-name order, and runs all of their
collectors over one v0.72.0 parse of each file. Edits from different features
never overlap; an overlap is refused rather than ordered.

A file is migrated in four steps. It must parse at v0.72.0 without recovery
vertices. Every feature's collectors then return byte span edits, or refuse a
construct with its line, column, and replacement. The edits are checked
pairwise and applied. The result must parse at the target revision without
recovery vertices and must not end a line in whitespace that the source did
not. Source that uses none of the rewritten constructs is returned byte for
byte.
"""

from __future__ import annotations

from quivers.cli.migrations._features import (
    Feature,
    discover_features,
    migrate_with,
)


SOURCE_REVISION = "v0.72.0"
"""The released grammar revision the hop migrates from."""

TARGET_REVISION = "HEAD"
"""The grammar revision the hop migrates to: the grammar of the source tree."""

FEATURES: tuple[Feature, ...] = discover_features(__name__, __path__)
"""Every feature of the hop, in composition order."""

SOURCE_RULE_COVERAGE: frozenset[str] = frozenset().union(
    *(feature.source_rule_coverage for feature in FEATURES)
)
"""The v0.72.0 rules translated by some feature's collectors."""

SEMANTIC_REASONS: dict[str, str] = {
    feature.name: feature.semantic for feature in FEATURES if feature.semantic
}
"""Each feature whose rewrites change checked meaning, with the reason."""


def migrate(source: bytes) -> bytes:
    """Migrate one v0.72.0 file through every feature's rewrites.

    Parameters
    ----------
    source : bytes
        A complete file in the v0.72.0 surface.

    Returns
    -------
    bytes
        The complete file in the target surface.

    Raises
    ------
    quivers.cli.migrations._common.MigrationError
        If the source is not v0.72.0 surface, a feature refuses one of its
        constructs, two features' edits overlap, or the output does not
        parse at the target revision.
    """
    return migrate_with(
        FEATURES,
        source,
        source_revision=SOURCE_REVISION,
        target_revision=TARGET_REVISION,
    )


__all__ = [
    "FEATURES",
    "SEMANTIC_REASONS",
    "SOURCE_REVISION",
    "SOURCE_RULE_COVERAGE",
    "TARGET_REVISION",
    "migrate",
]
