"""Validate the additive proof, relation, effect-law and weighted-clause grammar."""

from __future__ import annotations

from quivers.cli.migrations._common import parse_validated_source


def migrate(source: bytes) -> bytes:
    """Check both grammar revisions and preserve the source bytes."""
    parse_validated_source("v0.70.0", source)
    parse_validated_source("HEAD", source, role="additive target")
    return source


SOURCE_RULE_COVERAGE: frozenset[str] = frozenset()

__all__ = []
