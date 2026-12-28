"""An input with no declared type, read at a position in a draw's argument.

``loc=t[p]`` declares ``t`` as the ``let`` expression ``t[p]`` does: an axis
for each index, whose extent the data fix.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.distributions import Normal

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._features import migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.qiec.execution import ExecutionFailure

_TABLE = torch.tensor([[1.0, 2.0], [3.0, 4.0], [7.0, 8.0]], dtype=torch.float64)

_SOURCE = """object Trial : FinSet 1

family Measurement : Type = Real

export program fit(x : Real, q : Int) : Trial -> Measurement
    let p = q + 1
    observe y <- Normal(loc={read}, scale=1.0)
    return y
"""


@pytest.mark.parametrize(
    ("read", "table", "location"),
    [
        ("t[p]", _TABLE[:, 1], 8.0),
        ("t[q]", _TABLE[:, 0], 3.0),
        ("t[2]", _TABLE[:, 0], 7.0),
        ("t[p, q]", _TABLE, 8.0),
        ("t[p, 0]", _TABLE, 7.0),
    ],
)
def test_an_undeclared_table_is_read_at_a_position(
    read: str, table: torch.Tensor, location: float
) -> None:
    """Both runtimes score the entry the position selects."""
    program = loads(_SOURCE.format(read=read))
    y = torch.tensor(0.4, dtype=torch.float64)
    expected = float(
        Normal(torch.tensor(location, dtype=torch.float64), 1.0).log_prob(y)
    )
    run = program.run("fit", data={"x": 0.0, "q": 1, "y": 0.4, "t": table}, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-12)
    compiled = program.morphism
    assert type(compiled) is MonadicProgram
    density = compiled.log_joint(
        torch.zeros(1, 1, dtype=torch.float64),
        {"q": torch.tensor([1]), "y": y[None], "t": table},
    )
    assert density.tolist() == pytest.approx([expected], abs=1e-12)


def test_a_position_outside_the_table_is_refused() -> None:
    """The extent is the data's, so a position past it is no entry."""
    program = loads(_SOURCE.format(read="t[p]"))
    data = {"x": 0.0, "q": 2, "y": 0.4, "t": _TABLE[:, 0]}
    with pytest.raises(ExecutionFailure, match="outside 3 slices"):
        program.run("fit", data=data, seed=0)


def test_a_migrated_read_at_a_kernels_draw_compiles(tmp_path: Path) -> None:
    """The released position a migration binds indexes the table it read."""
    head = (
        "object In : Real 2\nobject Out : FinSet 4\nobject Trial : FinSet 1\n"
        "morphism k : In -> Out ~ Categorical\n\n"
        "export program fit : In -> Trial\n    let x <- sample k\n"
    )
    tail = "    observe y <- Normal(loc=t[{}], scale=1.0)\n    return y\n"
    path = tmp_path / "drawn.qvr"
    source = (head + tail.format("x")).encode("utf-8")
    path.write_bytes(source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    migrated = result.files[0].source.decode("utf-8")
    assert migrated == (
        head + "    let x_position = int(x)\n" + tail.format("x_position")
    )
    loads(migrated)
