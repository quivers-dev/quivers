"""The composable-deductions feature of the release hop is an identity.

Every v0.72.0 deduction of the gallery and the test fixtures passes through
the feature unchanged and parses at HEAD to the same tree, and composing it
changes nothing: a deduction with no signature, lexicon module, extension,
or schema is its own composition.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import parse
from quivers.dsl.deduction_composition import compose_deductions

from tests.cli._migration_support import assert_identity, migrate_feature

_ROOT = Path(__file__).resolve().parents[2]

SOURCES = (
    "docs/examples/source/ccg.qvr",
    "docs/examples/source/pcfg.qvr",
    "docs/examples/source/type_logical.qvr",
    "docs/examples/source/multimodal_tlg.qvr",
    "docs/examples/source/wmcfg.qvr",
    "docs/examples/source/custom_rules.qvr",
    "tests/fixtures/qiec/ambiguous_deduction.qvr",
)


@pytest.mark.parametrize("relative", SOURCES)
def test_a_released_deduction_passes_through_unchanged(relative: str) -> None:
    source = (_ROOT / relative).read_bytes()
    assert migrate_feature("composable_deductions", source) == source


@pytest.mark.parametrize("relative", SOURCES)
def test_a_released_deduction_is_its_own_composition(relative: str) -> None:
    module = parse((_ROOT / relative).read_text())
    assert compose_deductions(module) is module


def test_a_rule_whose_name_is_followed_by_a_bracket_was_no_released_form() -> None:
    # The telescope position after a rule's name admitted only ':' in
    # v0.72.0, so the new form cannot capture a released rule.
    assert_identity(
        b"""object Word : FinSet 2

deduction G : Word -> Word [start=S]
    atoms S
    rule r : |- S
"""
    )
