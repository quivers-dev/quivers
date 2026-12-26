"""Helpers for testing the features of the v0.97.0 to v0.98.0 hop."""

from __future__ import annotations

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as release
from quivers.cli.migrations._common import SchemaView, parse_validated_source
from quivers.cli.migrations._features import (
    Feature,
    TaggedEdit,
    apply_edits,
    check_overlaps,
    collect_edits,
)


def feature(name: str) -> Feature:
    """Return one feature of the hop by name.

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
    raise KeyError(f"the 0.98.0 hop has no feature {name!r}")


def released_view(source: bytes) -> SchemaView:
    """Parse released source at the hop's source revision.

    Parameters
    ----------
    source : bytes
        A complete v0.97.0 file.

    Returns
    -------
    SchemaView
        The view of its parse.

    Raises
    ------
    MigrationError
        If the source does not parse at v0.97.0.
    """
    return SchemaView(parse_validated_source(release.SOURCE_REVISION, source), source)


def released_edits(
    source: bytes, features: tuple[Feature, ...] = release.FEATURES
) -> tuple[TaggedEdit, ...]:
    """Collect the edits some features make to released source.

    Parameters
    ----------
    source : bytes
        A complete v0.97.0 file.
    features : tuple[Feature, ...]
        The features; every feature of the hop by default.

    Returns
    -------
    tuple[TaggedEdit, ...]
        Their edits, checked not to overlap.

    Raises
    ------
    MigrationError
        If the source does not parse at v0.97.0, a feature refuses it, or
        two edits overlap.
    """
    edits = collect_edits(features, released_view(source))
    check_overlaps(source, edits)
    return edits


def rewrite_released(
    source: bytes, features: tuple[Feature, ...] = release.FEATURES
) -> bytes:
    """Apply the edits of some features to released source.

    The result is not parsed: the rewrite reads only the released parse,
    and the gate at the working grammar is tested where that grammar has
    the rewritten forms.

    Parameters
    ----------
    source : bytes
        A complete v0.97.0 file.
    features : tuple[Feature, ...]
        The features; every feature of the hop by default.

    Returns
    -------
    bytes
        The rewritten file.

    Raises
    ------
    MigrationError
        If the source does not parse at v0.97.0, a feature refuses it, or
        two edits overlap.
    """
    return apply_edits(
        source, (tagged.edit for tagged in released_edits(source, features))
    )
