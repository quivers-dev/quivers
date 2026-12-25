"""A case over an open deduction bound with no last case is refused at the case."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Feature, IdentityProbe, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.open_bound_cases import FEATURE

_CHANGE = (
    "a case over the items of an open deduction bound is now judged once, at the "
    "definition, against the bound, and v0.97.0 ran this one at each instance, "
    "where no instance added a constructor"
)
_REMEDY = "add a last `_ =>` case, which the definition's bound requires"

_WITHOUT_LAST_CASE = b"""# Generic code over an open deduction bound without a last case, applied only to a deduction that
# adds no constructor.
import std.semiring
import std.data as D

object Domain : FinSet 1

deduction signature Core
    atoms need, done
    constructor leaf : String -> Item
    constructor pair : Item * Item -> Item
    rule demand : need(X) |- done(X)

deduction Plain[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

define leaves(module K : Deduction[W = std.semiring.Boolean] extends Core, x : K.Item) : Int !{} =
    case x
        K.leaf(_) =>
            return 1
        K.pair(l, r) =>
            let a <- leaves(K, l)
            let b <- leaves(K, r)
            return a + b
        K.need(_) =>
            return 0
        K.done(_) =>
            return 0

test "the case at the bound's own constructors" =
    expect leaves(Plain, Plain.pair(Plain.leaf("a"), Plain.leaf("b"))) == 2
"""
"""Released source v0.97.0's ``qvr check`` refused and its ``qvr test`` ran."""

_WITH_LAST_CASE = b"""# Generic code over an open deduction bound with a last case, applied to a deduction that adds
# nothing and to one that adds a constructor.
import std.semiring
import std.data as D

object Domain : FinSet 1

deduction signature Core
    atoms need, done
    constructor leaf : String -> Item
    constructor pair : Item * Item -> Item
    rule demand : need(X) |- done(X)

deduction Plain[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

deduction Marked[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    constructor mark : String -> Item
    rule marked : need(mark(S)) |- done(mark(S))

define leaves(module K : Deduction[W = std.semiring.Boolean] extends Core, x : K.Item) : Int !{} =
    case x
        K.leaf(_) =>
            return 1
        K.pair(l, r) =>
            let a <- leaves(K, l)
            let b <- leaves(K, r)
            return a + b
        K.need(_) =>
            return 0
        K.done(_) =>
            return 0
        _ =>
            return 0

test "the case at the bound's own constructors" =
    expect leaves(Plain, Plain.pair(Plain.leaf("a"), Plain.leaf("b"))) == 2

test "the same case at a constructor that only the extension has" =
    expect leaves(Marked, Marked.pair(Marked.leaf("a"), Marked.mark("m"))) == 1
"""
"""Released source v0.97.0 refused, which the bound now accepts."""


def _migrate(path: Path, source: bytes, features: tuple[Feature, ...]) -> bytes:
    """Migrate one file with the given rows."""
    path.write_bytes(source)
    unit = MigrationUnit.of(((str(path), source),))
    result = migrate_unit_with(
        features, unit, source_revision="v0.97.0", target_revision="HEAD"
    )
    return result.files[0].source


def test_a_case_without_a_last_case_is_refused_at_the_case(tmp_path: Path) -> None:
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "plain.qvr", _WITHOUT_LAST_CASE, hop.FEATURES)
    message = str(caught.value)
    assert f"line 18, column 5: {_CHANGE}: " in message
    assert "[qiec-coverage] case is not exhaustive" in message
    assert message.endswith(f"; {_REMEDY}")


def test_without_the_row_the_case_migrates_silently(tmp_path: Path) -> None:
    """The other rows leave a file that does not check to ``qvr check``.

    So without the row, the file v0.97.0's ``qvr test`` ran would migrate
    and only then fail to check, at no construct the hop names.
    """
    others = tuple(item for item in hop.FEATURES if item.name != FEATURE.name)
    migrated = _migrate(tmp_path / "plain.qvr", _WITHOUT_LAST_CASE, others)
    assert migrated == _WITHOUT_LAST_CASE.replace(
        b"constructor pair : Item * Item -> Item",
        b"constructor pair : Item, Item -> Item",
    )


def test_a_case_with_a_last_case_keeps_its_text(tmp_path: Path) -> None:
    expected = _WITH_LAST_CASE.replace(
        b"constructor pair : Item * Item -> Item",
        b"constructor pair : Item, Item -> Item",
    )
    assert expected != _WITH_LAST_CASE
    assert _migrate(tmp_path / "last.qvr", _WITH_LAST_CASE, hop.FEATURES) == expected


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_the_probe_migrates_unchanged(tmp_path: Path, probe: IdentityProbe) -> None:
    assert _migrate(tmp_path / "probe.qvr", probe.source, hop.FEATURES) == (
        probe.source
    )


def test_the_row_rewrites_nothing() -> None:
    assert not FEATURE.keywords
    assert not FEATURE.emits
    assert FEATURE.semantic == ""
    assert not FEATURE.rewrites
