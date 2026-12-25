"""Migrate released v0.97.0 QVR to v0.98.0.

Every change of the release is a feature of this package, each module
stating its probe or its rewrite and refusal.

The hop migrates a unit at a time (`quivers.cli.migrations._unit`): the
modules of a package workspace, the files below one directory, or one
documentation block. Syntactic features rewrite each file's v0.97.0 parse;
features that read what the source means then run on the rewritten unit,
round by round, until none has an edit left, and nothing is written unless
the whole unit migrates.

A feature that changes how clients use a declaration finds the declaration
by resolution, never by a name alone: a name the module system resolves to
a module's declaration refers to it, so a file's own declaration shadows a
library's, and a name no module declares in meta-phase code is the
meta-phase library's. The unit that declares the changed interface (the
library's own files, or a unit holding a copy of the declaration) is its
implementation, changed by its owner, so such a feature does not run on
it; it migrates the clients in every other unit, and every other feature
runs on the declaring unit as on any other.

A feature whose rewrite depends on a type reads it from the target
compiler: the unit checks each file's program with the axis observer set
(`quivers.cli.migrations._unit.MigrationUnit.checked`), and the feature
applies the released rule to the dimensions the compiler elaborated at
each site, at every program that elaborates it. It never infers a type
from text. A file holding such a site must check once migrated, or the
hop refuses it, since its sites could not all be read.
"""

from quivers.cli.migrations._features import (
    discover_features,
    migrate_unit_with,
    migrate_with,
)
from quivers.cli.migrations._unit import MigrationUnit, UnitMigration

SOURCE_REVISION = "v0.97.0"
TARGET_REVISION = "v0.98.0"
FEATURES = discover_features(__name__, __path__)
SOURCE_RULE_COVERAGE: frozenset[str] = frozenset().union(
    *(feature.source_rule_coverage for feature in FEATURES)
)
"""The v0.97.0 rules translated by some feature's collectors."""

SEMANTIC_REASONS: dict[str, str] = {
    feature.name: feature.semantic for feature in FEATURES if feature.semantic
}
"""Each feature whose rewrites change checked meaning, with the reason."""


def migrate(source: bytes) -> bytes:
    """Validate both revisions and apply the release's feature rewrites.

    Parameters
    ----------
    source : bytes
        A whole file of v0.97.0 source.

    Returns
    -------
    bytes
        The file in the working grammar, every feature's rewrites applied.

    Raises
    ------
    MigrationError
        If the source does not parse at v0.97.0, a feature refuses a
        construct, two edits overlap, the output ends a line in whitespace,
        or the output does not parse at HEAD.
    """
    return migrate_with(
        FEATURES,
        source,
        source_revision=SOURCE_REVISION,
        target_revision=TARGET_REVISION,
    )


def migrate_unit(unit: MigrationUnit) -> UnitMigration:
    """Migrate a whole unit of v0.97.0 source.

    Parameters
    ----------
    unit : MigrationUnit
        The files migrated together.

    Returns
    -------
    UnitMigration
        Every file in the working grammar, and the notes of sites left for
        review.

    Raises
    ------
    FileMigrationError
        If any file does not migrate; it names the file.
    """
    return migrate_unit_with(
        FEATURES,
        unit,
        source_revision=SOURCE_REVISION,
        target_revision=TARGET_REVISION,
    )


__all__: list[str] = []
