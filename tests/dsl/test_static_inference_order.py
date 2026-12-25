"""A call's static arguments are solved from all its equations at once.

The type a call's context expects and the types of its operands give one
system of equations over the callee's static binders. An equation that
cannot be solved alone, such as ``nat_add(?n, ?m) = 5`` from the expected
result, waits until the operands fix ``n`` and ``m``; it is then checked
like any other, so a result that disagrees is still refused. Pinned under
``qvr test``, ``qvr check``, ``load`` and ``loads``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from quivers.cli.check import check_file
from quivers.dsl import load, loads
from quivers.testing import run_module

_SIZES = """\
define positions[n : Nat, m : Nat](a : Real[Fin n], b : Real[Fin m]) : Real[Fin nat_add(n, m)] !{} =
    return for k : Fin nat_add(n, m). real(int(k))

define grid[n : Nat, m : Nat](a : Real[Fin n], b : Real[Fin m]) : Real[Fin nat_mul(n, m)] !{} =
    return for k : Fin nat_mul(n, m). real(int(k))

define five() : Real[Fin 5] !{} =
    positions([1.0, 2.0, 3.0], [4.0, 5.0])

define six() : Real[Fin 6] !{} =
    grid([1.0, 2.0, 3.0], [4.0, 5.0])

test "the result's sum is solved once the operands fix its terms" =
    expect five() == [0.0, 1.0, 2.0, 3.0, 4.0] exactly

test "the result's product is solved once the operands fix its factors" =
    expect six() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0] exactly
"""


def test_every_entry_point_solves_the_result_after_the_operands(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sizes.qvr"
    path.write_text(_SIZES, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed", "passed"], [
        result.message for result in report.results
    ]
    assert check_file(path) == []
    load(path)
    value = loads(_SIZES).run("six").value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_a_result_the_operands_contradict_is_refused(tmp_path: Path) -> None:
    source = _SIZES.replace(
        "define five() : Real[Fin 5] !{} =", "define five() : Real[Fin 6] !{} ="
    ).split("\ntest ")[0]
    path = tmp_path / "sizes.qvr"
    path.write_text(source, encoding="utf-8")
    (diagnostic,) = check_file(path)
    assert (diagnostic.line, diagnostic.col) == (7, 0)
    assert diagnostic.message == (
        "computation body returns Real[Fin 5], expected Real[Fin 6]"
    )
