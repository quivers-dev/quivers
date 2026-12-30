"""Helpers for testing the features of the current release migration hop."""

from __future__ import annotations

import panproto
import pytest

from quivers.cli.migrations import MigrationError
from quivers.cli.migrations import v0_72_0_to_v0_73_0 as release
from quivers.cli.migrations import v0_98_0_to_v0_99_0
from quivers.cli.migrations._common import parse_validated_source
from quivers.cli.migrations._features import (
    Feature,
    migrate_unit_with,
    migrate_with,
    tree_signature,
)
from quivers.cli.migrations._unit import MigrationUnit


def _bytes(source: str | bytes) -> bytes:
    return source.encode("utf-8") if isinstance(source, str) else source


def feature(name: str) -> Feature:
    """Return one feature of the release hop by name.

    Parameters
    ----------
    name : str
        The feature module's name.

    Returns
    -------
    Feature
        The feature.

    Raises
    ------
    KeyError
        If the hop has no such feature.
    """
    for candidate in release.FEATURES:
        if candidate.name == name:
            return candidate
    known = ", ".join(item.name for item in release.FEATURES) or "none"
    raise KeyError(f"the release hop has no feature {name!r}; it has {known}")


def migrate_release(source: str | bytes) -> bytes:
    """Migrate released source through every feature of the hop.

    Parameters
    ----------
    source : str or bytes
        A complete file in the released surface.

    Returns
    -------
    bytes
        The migrated file.
    """
    return release.migrate(_bytes(source))


def migrate_feature(name: str, source: str | bytes) -> bytes:
    """Migrate released source through one feature, with every hop gate.

    Parameters
    ----------
    name : str
        The feature module's name.
    source : str or bytes
        A complete file in the released surface.

    Returns
    -------
    bytes
        The migrated file.
    """
    return migrate_with(
        (feature(name),),
        _bytes(source),
        source_revision=release.SOURCE_REVISION,
        target_revision=release.TARGET_REVISION,
    )


def _migrate(source: bytes, name: str | None) -> bytes:
    return migrate_release(source) if name is None else migrate_feature(name, source)


def from_v0_98(path: str, source: bytes) -> bytes:
    """Migrate a file from v0.98.0 to the surface the compiler reads.

    Parameters
    ----------
    path : str
        The file's name in its unit.
    source : bytes
        A complete file in the v0.98.0 surface.

    Returns
    -------
    bytes
        The migrated file.
    """
    result = migrate_unit_with(
        v0_98_0_to_v0_99_0.FEATURES,
        MigrationUnit.of(((path, source),)),
        source_revision=v0_98_0_to_v0_99_0.SOURCE_REVISION,
        target_revision=v0_98_0_to_v0_99_0.TARGET_REVISION,
    )
    return result.files[0].source


def parse_at(revision: str, source: str | bytes) -> panproto.Schema:
    """Parse at a grammar revision, rejecting recovery vertices.

    Parameters
    ----------
    revision : str
        A revision of the migration chain, such as ``"v0.72.0"`` or ``"HEAD"``.
    source : str or bytes
        A complete file.

    Returns
    -------
    panproto.Schema
        The parse.
    """
    return parse_validated_source(revision, _bytes(source))


def assert_migrates(
    source: str | bytes, expected: str | bytes, *, feature: str | None = None
) -> None:
    """Assert the exact migrated bytes of released source.

    Parameters
    ----------
    source : str or bytes
        A complete file in the released surface.
    expected : str or bytes
        The exact expected output.
    feature : str or None
        Migrate through this feature alone instead of the whole hop.
    """
    released = _bytes(source)
    parse_at(release.SOURCE_REVISION, released)
    migrated = _migrate(released, feature)
    assert migrated == _bytes(expected)
    parse_at(release.TARGET_REVISION, migrated)


def assert_identity(
    source: str | bytes, *, renamed_kinds: dict[str, str] | None = None
) -> None:
    """Assert released source keeps its bytes and its parse tree.

    Parameters
    ----------
    source : str or bytes
        A complete file in the released surface.
    renamed_kinds : dict[str, str] or None
        Released rule names that the target grammar spells differently.
    """
    released = _bytes(source)
    before = parse_at(release.SOURCE_REVISION, released)
    after = parse_at(release.TARGET_REVISION, released)
    assert tree_signature(before, renamed_kinds) == tree_signature(after)
    assert migrate_release(released) == released


def assert_refused(
    source: str | bytes,
    *,
    line: int,
    column: int,
    contains: str,
    feature: str | None = None,
) -> None:
    """Assert the hop refuses released source at a location.

    Parameters
    ----------
    source : str or bytes
        A complete file in the released surface.
    line : int
        The expected 1-based line.
    column : int
        The expected 1-based column.
    contains : str
        Text the message must contain, typically the replacement.
    feature : str or None
        Migrate through this feature alone instead of the whole hop.
    """
    released = _bytes(source)
    parse_at(release.SOURCE_REVISION, released)
    with pytest.raises(MigrationError) as raised:
        _migrate(released, feature)
    message = str(raised.value)
    assert message.startswith(f"line {line}, column {column}:"), message
    assert contains in message, message


__all__ = [
    "assert_identity",
    "assert_migrates",
    "assert_refused",
    "feature",
    "from_v0_98",
    "migrate_feature",
    "migrate_release",
    "parse_at",
]
