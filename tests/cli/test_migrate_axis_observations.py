"""Rewrites that read the axes the target compiler elaborated at each site."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import (
    MigrationError,
)
from quivers.cli.migrations._features import Feature, migrate_unit_with
from quivers.cli.migrations._unit import (
    MigrationUnit,
)
from quivers.dsl._axis_elaboration import SelectedIndex, SelectionObservation
from quivers.qiec.types import NAT, IndexLiteral, fin_type
from quivers.cli.migrations.v0_97_0_to_v0_98_0._axis_reads import released_selection
from quivers.dsl import Compiler, loads, parse
from quivers.qiec import run_named
from tests.cli._chain_support import at_head
from tests.cli._release_0_98_support import feature

FLATTENS = feature("positional_flattens")
CONCATS = feature("positional_concats")
SELECTIONS = feature("fin_selections")


def _unit(path: Path, text: str) -> MigrationUnit:
    path.write_text(text, encoding="utf-8")
    return MigrationUnit.of(((str(path), path.read_bytes()),))


def _migrate(features: tuple[Feature, ...], unit: MigrationUnit) -> str:
    result = migrate_unit_with(
        features, unit, source_revision="v0.97.0", target_revision="HEAD"
    )
    return result.files[0].source.decode("utf-8")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "define f(x : Real[Fin 2, Fin 3]) : Real[Fin 6] !{} =\n"
            "    return flatten(x)\n",
            "define f(x : Real[Fin 2, Fin 3]) : Real[Fin 6] !{} =\n"
            "    return reindex_axis[Fin 6](flatten(x))\n",
        ),
        (
            "define round[n : Nat, m : Nat](x : Real[Fin n, Fin m]) : "
            "Real[Fin n, Fin m] !{} =\n"
            "    return unflatten(flatten(x), inner=m)\n",
            "define round[n : Nat, m : Nat](x : Real[Fin n, Fin m]) : "
            "Real[Fin n, Fin m] !{} =\n"
            "    return unflatten(reindex_axis[Fin nat_mul(m, n)](flatten(x)), inner=m)\n",
        ),
    ],
    ids=["closed", "generic-inside-unflatten"],
)
def test_a_flatten_of_positional_axes_is_reindexed_to_the_released_axis(
    tmp_path: Path, source: str, expected: str
) -> None:
    assert _migrate((FLATTENS,), _unit(tmp_path / "f.qvr", source)) == expected


def test_a_flatten_the_program_declares_is_not_the_builtin(tmp_path: Path) -> None:
    source = (
        "define flatten(x : Real[Fin 2, Fin 3]) : Real !{} =\n"
        "    return x[0, 0]\n\n"
        "define g(x : Real[Fin 2, Fin 3]) : Real !{} =\n"
        "    return flatten(x)\n"
    )
    assert _migrate((FLATTENS,), _unit(tmp_path / "own.qvr", source)) == source


def test_reindexing_twice_wraps_once(tmp_path: Path) -> None:
    source = (
        "define f(x : Real[Fin 2, Fin 3]) : Real[Fin 6] !{} =\n    return flatten(x)\n"
    )
    once = _migrate((FLATTENS,), _unit(tmp_path / "f.qvr", source))
    assert _migrate((FLATTENS,), _unit(tmp_path / "f.qvr", once)) == once


def test_a_file_that_does_not_check_is_refused(tmp_path: Path) -> None:
    source = (
        "define f(x : Real[Fin 2, Fin 3]) : Real[Fin 7] !{} =\n    return flatten(x)\n"
    )
    with pytest.raises(
        MigrationError, match=r"f\.qvr:2:\d+: the hop reads the axes of each flatten"
    ):
        _migrate((FLATTENS,), _unit(tmp_path / "f.qvr", source))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "define joined(a : Real[Fin 2], b : Real[Fin 3]) : Real[Fin 5] !{} =\n"
            "    return concat(a, b)\n",
            "define joined(a : Real[Fin 2], b : Real[Fin 3]) : Real[Fin 5] !{} =\n"
            "    return reindex_axis[Fin 5](concat(a, b))\n",
        ),
        (
            "define grown[n : Nat](a : Real[Fin n], b : Real[Fin 2]) : "
            "Real[Fin nat_add(n, 2)] !{} =\n"
            "    return concat(a, b)\n",
            "define grown[n : Nat](a : Real[Fin n], b : Real[Fin 2]) : "
            "Real[Fin nat_add(n, 2)] !{} =\n"
            "    return reindex_axis[Fin nat_add(n, 2)](concat(a, b))\n",
        ),
    ],
    ids=["closed", "generic"],
)
def test_a_concat_is_reindexed_to_the_released_axis(
    tmp_path: Path, source: str, expected: str
) -> None:
    assert _migrate((CONCATS,), _unit(tmp_path / "c.qvr", source)) == expected


def _literal(value: int) -> IndexLiteral:
    return IndexLiteral(value=value, sort=NAT)


def _selection(
    positions: tuple[int, ...], binders: tuple[int | None, ...]
) -> SelectionObservation:
    return SelectionObservation(
        line=2,
        col=26,
        dimensions=(_literal(3), _literal(2)),
        indices=tuple(
            SelectedIndex(
                position=position,
                binder_axis=None if extent is None else fin_type(_literal(extent)),
            )
            for position, extent in zip(positions, binders, strict=True)
        ),
    )


def test_the_released_rule_gives_an_int_index_the_next_positional_axis() -> None:
    assert released_selection(_selection((1,), (2,))) == (0,)
    assert released_selection(_selection((1, 0), (2, None))) == (0, 1)
    assert released_selection(_selection((0, 1), (3, 2))) == (0, 1)


MATRIX = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
CUBE = torch.arange(12.0, dtype=torch.float64).reshape(3, 2, 2)
SELECTIONS_READ: dict[str, tuple[str, str, float]] = {
    "row-by-a-column-index": ("sum(m[j])", "sum(m[int(j)])", 3.0 + 7.0),
    "beside-an-integer": ("m[j, 1]", "m[int(j), 1]", 2.0 + 4.0),
    "after-an-integer": ("m[1, j]", "m[1, j]", 3.0 + 4.0),
    "two-selections": (
        "m[j, 1] + m[2, j]",
        "m[int(j), 1] + m[2, j]",
        (2.0 + 5.0) + (4.0 + 6.0),
    ),
    "beside-two-integers": ("c[j, 1, 0]", "c[int(j), 1, 0]", 2.0 + 6.0),
    "own-axis": ("sum(for i : Fin 3. m[i, j])", "sum(for i : Fin 3. m[i, j])", 21.0),
}
"""Selections by ``j : Fin 2``, their migrations, and their sums over ``j``.

At v0.97.0 an index selected the first free positional axis, whatever its type.
"""


@pytest.mark.parametrize(
    ("before", "after", "value"), SELECTIONS_READ.values(), ids=SELECTIONS_READ
)
def test_a_binder_selection_keeps_its_released_value(
    before: str, after: str, value: float
) -> None:
    """The released values were recorded with the released environment."""
    source = (
        "define f(m : Real[Fin 3, Fin 2], c : Real[Fin 3, Fin 2, Fin 2]) : Real !{}"
        f" =\n    let k = for j : Fin 2. {before}\n    return sum(k)\n"
    )
    migrated = hop.migrate(source.encode())
    assert migrated.decode() == source.replace(before, after)
    assert hop.migrate(migrated) == migrated
    found = loads(at_head(migrated)).run("f", MATRIX, CUBE).value
    assert found == pytest.approx(value, abs=1e-12)


def test_a_binder_beside_an_index_of_a_named_axis_keeps_its_spelling() -> None:
    """The first free positional axis is the second one of ``m``."""
    source = (
        "index Side = L | R\n\n"
        "define f(m : Real[Side, Fin 2]) : Real !{} =\n"
        "    let k = for j : Fin 2. sum(for s : Side. m[j, s])\n    return k[1]\n"
    ).encode()
    assert hop.migrate(source) == source
    table = {
        "dims": ["Side", "Fin 2"],
        "coords": {"Side": ["L", "R"]},
        "data": [[1.0, 2.0], [3.0, 4.0]],
    }
    assert loads(source.decode()).run("f", table).value == pytest.approx(2.0 + 4.0)


def test_a_binder_index_no_program_elaborates_is_written_as_a_position() -> None:
    """The body of a function nothing applies has no selection to observe."""
    source = (
        "define f(m : Real[Fin 3, Fin 2]) : Real !{} =\n"
        "    let h = t -> sum(for j : Fin 2. sum(t[j]))\n    return 1.0\n"
    )
    assert hop.migrate(source.encode()).decode() == source.replace("t[j]", "t[int(j)]")


_ROWS = b"""define rows(m : Real[Fin 3, Fin 2]) : Real[Fin 2, Fin 2] !{} =
    return for j : Fin 2. m[j]
"""


def test_a_fin_binder_selection_computes_its_released_value(tmp_path: Path) -> None:
    """The migrated selection reads the rows v0.97.0 read.

    At v0.97.0 ``m[j]`` selected the leading axis whatever ``j``'s type,
    so ``rows`` returned the first two rows, recorded with the released
    environment. Where the binder selects the axis of its type the hop
    writes ``m[int(j)]``; either way the migrated program returns them.
    """
    path = tmp_path / "rows.qvr"
    path.write_bytes(_ROWS)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), _ROWS),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    module = Compiler(parse(result.files[0].source.decode("utf-8"))).qiec_module
    assert module is not None
    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
    value = run_named(module, "rows", (matrix,)).value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [[1.0, 2.0], [3.0, 4.0]]
