"""A selection refused for its index order is refused at the selection."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import Feature, migrate_unit_with
from quivers.cli.migrations._unit import FileContext, MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.selection_order import FEATURE

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/axes/functor_axis_order"
_RELEASED = (_FIXTURE / "column_sums.qvr").read_bytes().replace(b": FinSet", b": Type")
"""The fixture as v0.97.0 wrote it: a signature stated no type finite."""
_CHANGE = (
    "a selection's indices now select the tensor's axes in written order, and "
    "v0.97.0 read this selection by the types each instance gave its axes, which "
    "differ by instance where two families are realized alike"
)
_REMEDY = "write the indices in the order of the axes they must select"


def _migrate(path: Path, source: bytes, features: tuple[Feature, ...]) -> bytes:
    """Migrate one file with the given rows."""
    path.write_bytes(source)
    unit = MigrationUnit.of(((str(path), source),))
    result = migrate_unit_with(
        features, unit, source_revision="v0.97.0", target_revision="HEAD"
    )
    return result.files[0].source


def test_column_sums_is_refused_at_its_selection(tmp_path: Path) -> None:
    """The fixture's selection is refused, since v0.97.0 read it by instance.

    The fixture's test expects the column sums ``[4.0, 6.0]``. Its released
    run, ``qvr test`` with the v0.97.0 environment, computed ``(3.0, 7.0)``,
    the row sums: ``Square`` realizes ``Rows`` and ``Cols`` alike as ``Fin 2``,
    so ``m[c, r]`` read the axes positionally. Writing ``m[r, c]`` would
    compute ``[4.0, 6.0]`` and change what the released program computed, so
    no rewrite keeps its meaning.
    """
    source = _RELEASED
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "column_sums.qvr", source, hop.FEATURES)
    message = str(caught.value)
    assert f"line 7, column 53: {_CHANGE}: " in message
    assert "[qiec-axis]" in message
    assert f"; {_REMEDY}" in message


def test_without_the_row_the_refusal_does_not_name_the_change(tmp_path: Path) -> None:
    source = _RELEASED
    others = tuple(item for item in hop.FEATURES if item.name != FEATURE.name)
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "column_sums.qvr", source, others)
    assert _CHANGE not in str(caught.value)


def test_an_axis_refusal_off_the_selection_is_not_the_rows(tmp_path: Path) -> None:
    """The compiler refuses a tabulation that binds one name twice."""
    source = b"""define f(m : Real[Fin 2, Fin 3]) : Real !{} =
    let a = m[1, 2]
    let b = for i : Fin 2, i : Fin 2. 1.0
    return a
"""
    path = tmp_path / "axis.qvr"
    path.write_bytes(source)
    unit = MigrationUnit.of(((str(path), source),))
    checked = unit.checked(str(path))
    assert (checked.failure_code, checked.failure_line) == ("qiec-axis", 3)
    view = SchemaView(parse_validated_source("HEAD", source), source)
    (collect,) = FEATURE.unit_collectors
    assert collect(view, FileContext(unit=unit, path=str(path), notes=[])) == []


def test_the_row_rewrites_nothing() -> None:
    assert not FEATURE.keywords
    assert not FEATURE.emits
    assert FEATURE.semantic == ""
    assert not FEATURE.rewrites
