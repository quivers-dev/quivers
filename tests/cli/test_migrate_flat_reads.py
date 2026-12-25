"""Reads of a flattened or Kronecker product keep the positions v0.97.0 gave them.

At v0.97.0 `flatten(x)` returned one positional axis and `kron(x, y)` a
matrix over positional rows and columns, laid out row-major. Both now return
product axes, so a selection or an annotation written against the flat
positions no longer checks. The hop writes `reindex_axis[...]` around each
call, and the migrated program computes the value v0.97.0 computed, as the
released package recorded it (``fixtures/released-v0.97.0/flat-reads.json``,
from ``quivers`` 0.97.0) and as the row-major flattening and Kronecker
product give it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._features import migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.dsl import Compiler, parse
from quivers.qiec import run_named

_RECORDED = json.loads(
    (
        Path(__file__).resolve().parent
        / "fixtures"
        / "released-v0.97.0"
        / "flat-reads.json"
    ).read_text(encoding="utf-8")
)
"""Each program's source, argument and value, recorded on the released package."""

_SQUARE = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
_WIDE = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64)
_KRON = "reindex_axis[Fin 4](reindex_axis[Fin 4](kron(x, x)), axis=0)"

CASES = (
    (
        "kron-selection",
        "define read(x : Real[Fin 2, Fin 2]) : Real !{} =\n"
        "    let r = kron(x, x)\n"
        "    return r[0, 3]\n",
        ("kron(x, x)", _KRON),
        _SQUARE,
        torch.kron(_SQUARE, _SQUARE)[0, 3],
    ),
    (
        "flatten-selection",
        "define read(x : Real[Fin 2, Fin 3]) : Real !{} =\n"
        "    let r = flatten(x)\n"
        "    return r[4]\n",
        ("flatten(x)", "reindex_axis[Fin 6](flatten(x))"),
        _WIDE,
        _WIDE.reshape(6)[4],
    ),
    (
        "kron-annotation",
        "define read(x : Real[Fin 2, Fin 2]) : Real[Fin 4, Fin 4] !{} =\n"
        "    let r : Real[Fin 4, Fin 4] = kron(x, x)\n"
        "    return r\n",
        ("kron(x, x)", _KRON),
        _SQUARE,
        torch.kron(_SQUARE, _SQUARE),
    ),
    (
        "flatten-annotation",
        "define read(x : Real[Fin 2, Fin 3]) : Real[Fin 6] !{} =\n"
        "    let r : Real[Fin 6] = flatten(x)\n"
        "    return r\n",
        ("flatten(x)", "reindex_axis[Fin 6](flatten(x))"),
        _WIDE,
        _WIDE.reshape(6),
    ),
)


@pytest.mark.parametrize(
    ("name", "released", "rewrite", "argument", "expected"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_a_flat_read_migrates_to_the_released_value(
    tmp_path: Path,
    name: str,
    released: str,
    rewrite: tuple[str, str],
    argument: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    recorded = _RECORDED["cases"][name]
    assert _RECORDED["package"] == "quivers 0.97.0"
    assert recorded["source"] == released
    assert torch.equal(
        torch.tensor(recorded["argument"], dtype=torch.float64), argument
    )
    path = tmp_path / "read.qvr"
    path.write_text(released, encoding="utf-8")
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), released.encode("utf-8")),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    migrated = result.files[0].source.decode("utf-8")
    assert migrated == released.replace(*rewrite)
    module = Compiler(parse(migrated)).qiec_module
    assert module is not None
    value = run_named(module, "read", (argument,)).value
    assert isinstance(value, torch.Tensor)
    assert recorded["dtype"] == str(value.dtype)
    assert torch.equal(value, torch.tensor(recorded["value"], dtype=value.dtype))
    assert torch.equal(value, expected)
