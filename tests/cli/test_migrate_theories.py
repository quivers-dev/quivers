"""The theories feature of the release hop, beyond its declared cases.

Released files that use ``theory``, ``view``, ``model``, or the words of a
theory expression as names pass through unchanged, and the new
declarations are new surface: they do not parse at the released revision
and do parse at the current one.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import MigrationError
from tests.cli._migration_support import (
    assert_identity,
    migrate_feature,
    migrate_release,
    parse_at,
)

_ROOT = Path(__file__).resolve().parents[2]

_DECLARATIONS = b"""theory Carrier
  sorts S

theory Monoid[C : Carrier]
  operations
    unit : -> S
    mul : S, S -> S
  equations
    assoc : mul(mul(x, y), z) = mul(x, mul(y, z))

theory Renamed = Monoid renaming (mul => plus) hiding (unit)

view identity : Monoid -> Monoid
  mul(x, y) => mul(x, y)

model Reduced = reduct Source along identity
"""


def test_a_released_program_named_model_is_left_unchanged() -> None:
    source = (_ROOT / "regression.qvr").read_bytes()
    assert b"program model" in source
    assert b"export model" in source
    assert migrate_feature("theories", source) == source
    assert migrate_release(source) == source


@pytest.mark.parametrize(
    "fixture",
    [
        "tests/transpile/fixtures/families/exgaussian.qvr",
        "tests/transpile/fixtures/steps/observe_alr_reference.qvr",
    ],
)
def test_released_fixtures_exporting_model_keep_their_tree(fixture: str) -> None:
    assert_identity((_ROOT / fixture).read_bytes())


def test_the_declarations_are_new_surface() -> None:
    with pytest.raises(MigrationError):
        migrate_release(_DECLARATIONS)
    parse_at("HEAD", _DECLARATIONS)


def test_names_spelled_like_the_new_words_keep_their_tree_in_every_position() -> None:
    assert_identity(
        b"""define include(of : Real, along : Real) : Real !{} =
    let free = of + along
    let reduct <- include(free, of)
    return reduct

define operations(over : Real) : Real !{} =
    let renaming = over * 2.0
    return renaming
"""
    )
