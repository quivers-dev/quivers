"""The hop refuses a functor whose body misses its ascription, applied or not."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Feature, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.functor_ascriptions import FEATURE


def _migrate(
    path: Path, source: bytes, features: tuple[Feature, ...] = hop.FEATURES
) -> bytes:
    path.write_bytes(source)
    result = migrate_unit_with(
        features,
        MigrationUnit.of(((str(path), source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    return result.files[0].source


def test_a_matching_functor_migrates_unchanged(tmp_path: Path) -> None:
    (probe,) = FEATURE.probes
    assert _migrate(tmp_path / "matching.qvr", probe.source) == probe.source


def test_an_unapplied_functor_missing_its_ascription_is_refused_at_it(
    tmp_path: Path,
) -> None:
    (cut,) = FEATURE.cuts
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "unmatched.qvr", cut.source)
    message = str(caught.value)
    assert (
        "line 8, column 1: a functor's body is now matched against its "
        "ascription where the functor is declared"
    ) in message
    assert "error[signature-mismatch]" in message
    assert "'Component' is a family, and the signature specifies a object" in message
    assert (
        "correct the body or the ascription so that they match at the "
        "parameters' signatures, or remove the ascription"
    ) in message


def test_an_unapplied_functor_ascribed_no_signature_is_refused_at_it(
    tmp_path: Path,
) -> None:
    source = b"""family Letter : Type
    constructor P : Letter

signature Values
    family V : Type

module Copy(M : Values) : Letter
    export family V : Type = M.V
"""
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "ascribed.qvr", source)
    message = str(caught.value)
    assert "line 7, column 1: a functor's body is now matched" in message
    assert "error[signature-item]: 'Letter' is not a signature" in message


def test_a_mismatch_off_the_ascription_line_is_not_the_rows(tmp_path: Path) -> None:
    """A mismatch of another module is the compiler's refusal, not the row's."""
    (cut,) = FEATURE.cuts
    source = (
        cut.source.replace(
            b"module Joined(A : Axis, B : Axis) : Indexed\n",
            b"module Joined(A : Axis, B : Axis)\n",
        )
        + b"\nmodule Bad : Indexed\n    export object Component : {a}\n"
    )
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "elsewhere.qvr", source)
    message = str(caught.value)
    assert "module Bad does not match signature Indexed" in message
    assert "a functor's body is now matched" not in message


def test_without_the_row_the_refusal_does_not_name_the_change(tmp_path: Path) -> None:
    """Other rows refuse the file as unread; only this one names the change."""
    (cut,) = FEATURE.cuts
    others = tuple(item for item in hop.FEATURES if item.name != FEATURE.name)
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "unrefused.qvr", cut.source, others)
    assert "a functor's body is now matched" not in str(caught.value)


def test_the_row_rewrites_nothing() -> None:
    assert not FEATURE.rewrites
    assert not FEATURE.keywords
    assert FEATURE.semantic == ""
