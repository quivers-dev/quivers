"""Carry a hop's output through the later hops to the compiler's language."""

from __future__ import annotations

from quivers.cli.migrations import compose_unit_migration
from quivers.cli.migrations._unit import MigrationUnit, UnitFile

RELEASE = "v0.98.0"
"""The last release before the compiler's language whose sources it reads."""


def unit_at_head(unit: MigrationUnit) -> tuple[UnitFile, ...]:
    """Migrate a unit in the release's language to the compiler's.

    Parameters
    ----------
    unit : MigrationUnit
        Files the release accepts.

    Returns
    -------
    tuple[UnitFile, ...]
        The files at the head of the migration chain.

    Raises
    ------
    AssertionError
        If the release refuses a file, so that the unit is no output of a
        hop to it.
    """
    released = unit.at(RELEASE)
    for item in released.files:
        failure = released.checked(item.path).failure
        assert failure is None, f"{item.path} does not check at {RELEASE}: {failure}"
    return compose_unit_migration(RELEASE, "HEAD")(unit).files


def at_head(source: str | bytes) -> str:
    """Migrate one file in the release's language to the compiler's.

    Parameters
    ----------
    source : str or bytes
        A complete file the release accepts.

    Returns
    -------
    str
        The file at the head of the migration chain.
    """
    text = source.encode("utf-8") if isinstance(source, str) else source
    (migrated,) = unit_at_head(MigrationUnit.of((("<source>", text),)))
    return migrated.source.decode("utf-8")
