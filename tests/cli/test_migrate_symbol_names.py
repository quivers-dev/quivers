"""A released ``.`` before a string literal is separated from it.

The working grammar reads ``Sigma."tʃ"`` as one symbol name, so the
release hop writes a space after a released binder's ``.`` that a string
literal follows directly. Every declared rewrite and probe is checked
through the whole hop, and each migrated form is checked to parse at the
working grammar to the released tree rather than to a symbol name.
"""

from __future__ import annotations

from typing import cast

import panproto
import pytest

from quivers.cli.migrations import v0_84_0_to_v0_85_0 as release
from quivers.cli.migrations._features import IdentityProbe, RewriteExample
from quivers.cli.migrations._grammar import parse

_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "symbol_names"
)


def _kinds(revision: str, source: bytes) -> set[str]:
    """The rule names of a parse at a grammar revision."""
    schema = cast(panproto.Schema, parse(revision, source))
    return {vertex.kind for vertex in schema.vertices}


@pytest.mark.parametrize("example", _FEATURE.rewrites, ids=lambda item: item.name)
def test_every_rewrite_migrates_exactly(example: RewriteExample) -> None:
    assert release.migrate(example.source) == example.expected


@pytest.mark.parametrize("example", _FEATURE.rewrites, ids=lambda item: item.name)
def test_a_migrated_form_keeps_its_released_tree_at_head(
    example: RewriteExample,
) -> None:
    released = _kinds("v0.84.0", example.source)
    migrated = _kinds("HEAD", example.expected)
    assert "ERROR" not in migrated
    assert "qiec_symbol_pattern" not in migrated
    assert "let_symbol" not in migrated
    assert released == migrated


def test_the_unseparated_form_would_change_meaning_at_head() -> None:
    # the reason for the rewrite: unmigrated, the binder is read as a symbol
    source = _FEATURE.rewrites[0].source
    assert "qiec_binder_pattern" in _kinds("v0.84.0", source)
    assert "qiec_symbol_pattern" in _kinds("HEAD", source)


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_a_separated_or_qualified_form_is_unchanged(probe: IdentityProbe) -> None:
    assert release.migrate(probe.source) == probe.source
