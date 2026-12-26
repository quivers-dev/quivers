"""A named latent or parameter is read at the position it was released with.

Each program is one the released compiler accepts, reading the class value
as its ``Int`` position. The migrated program binds that position first, in
the block or the program, and has the log joint of the released reading.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as current
from quivers.cli.migrations._features import migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.dsl import loads

HEAD = "object Side : {low, high}\nobject Trial : FinSet 1\n\n"


def _migrated(tmp_path: Path, source: str) -> str:
    path = tmp_path / "named.qvr"
    path.write_text(source, encoding="utf-8")
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), source.encode("utf-8")),)),
        source_revision="v0.97.0",
        target_revision=hop.TARGET_REVISION,
    )
    return result.files[0].source.decode("utf-8")


LATENT = HEAD + (
    "export program fit(q : Real[Fin 2]) : Trial -> Trial\n"
    "    marginalize z : Side <- Categorical(probs=q)\n"
    "        let m = real(z) * 2.0\n"
    "        observe y <- Normal(loc=m, scale=1.0)\n"
    "    return y\n"
)
TABLE = HEAD + (
    "export program fit(t : Real[Fin 2], q : Real[Fin 2]) : Trial -> Trial\n"
    "    marginalize z : Side <- Categorical(probs=q)\n"
    "        observe y <- Normal(loc=t[z], scale=1.0)\n"
    "    return y\n"
)
LET_TABLE = HEAD + (
    "export program fit(t : Real[Fin 2], q : Real[Fin 2]) : Trial -> Trial\n"
    "    marginalize z : Side <- Categorical(probs=q)\n"
    "        let m = t[z]\n"
    "        observe y <- Normal(loc=m, scale=1.0)\n"
    "    return y\n"
)


@pytest.mark.parametrize(
    ("source", "before", "after"),
    [
        (LATENT, "real(z)", "real(z_position)"),
        (TABLE, "t[z]", "t[z_position]"),
        (LET_TABLE, "t[z]", "t[z_position]"),
    ],
    ids=["number", "draw-argument", "let-selection"],
)
def test_a_latents_released_position_is_bound_in_its_block(
    tmp_path: Path, source: str, before: str, after: str
) -> None:
    migrated = _migrated(tmp_path, source)
    head = "Categorical(probs=q)\n"
    assert migrated == source.replace(before, after).replace(
        head, head + "        let z_position = int(z)\n"
    )
    data: dict[str, float | tuple[float, ...]] = {"q": (0.3, 0.7), "y": 0.4}
    if source != LATENT:
        data["t"] = (0.0, 2.0)
    run = loads(current.migrate(migrated.encode()).decode()).run(
        "fit", data=data, seed=0
    )
    expected = math.log(
        sum(
            weight * math.exp(-0.5 * (0.4 - mean) ** 2) / math.sqrt(2 * math.pi)
            for weight, mean in ((0.3, 0.0), (0.7, 2.0))
        )
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-12)


PARAMETER = HEAD + "export program fit(x) : Side -> Trial\n"


@pytest.mark.parametrize(
    "body",
    [
        "    let m = real(x) * 2.0\n    observe y <- Normal(loc=m, scale=1.0)\n",
        "    let m = t[x] + t[0]\n    observe y <- Normal(loc=m, scale=1.0)\n",
        "    observe y <- Normal(loc=t[x], scale=1.0)\n",
    ],
    ids=["number", "table-read-by-number", "undeclared-table"],
)
def test_a_parameters_released_position_is_bound_first(
    tmp_path: Path, body: str
) -> None:
    """A table with no declared type keeps the positional axis its data has."""
    migrated = _migrated(tmp_path, PARAMETER + body + "    return y\n")
    assert migrated == (
        PARAMETER
        + "    let x_position = int(x)\n"
        + body.replace("(x)", "(x_position)").replace("[x]", "[x_position]")
        + "    return y\n"
    )
    loads(current.migrate(migrated.encode()).decode())


def test_a_named_input_does_not_size_a_positional_table(tmp_path: Path) -> None:
    source = PARAMETER + (
        "    let m = t[x] + t[0]\n"
        "    observe y <- Normal(loc=m, scale=1.0)\n"
        "    return y\n"
    )
    model = loads(current.migrate(_migrated(tmp_path, source).encode()).decode())
    data = {"x": 1, "t": [1.0, 2.0, 3.0], "y": 3.0}
    run = model.run("fit", data=data, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(-0.5 * math.log(2 * math.pi))


def test_a_rebound_name_is_read_in_its_own_scope(tmp_path: Path) -> None:
    """The block's latent is converted inside it, and the parameter before it."""
    body = (
        "    let m = real(x)\n"
        "    marginalize x : Side <- Categorical(probs=q)\n"
        "        let c = real(x) + m\n"
        "        observe y <- Normal(loc=c, scale=1.0)\n"
        "    return y\n"
    )
    migrated = _migrated(tmp_path, PARAMETER + body)
    assert migrated == PARAMETER + (
        "    let x_position = int(x)\n"
        "    let m = real(x_position)\n"
        "    marginalize x : Side <- Categorical(probs=q)\n"
        "        let x_position_2 = int(x)\n"
        "        let c = real(x_position_2) + m\n"
        "        observe y <- Normal(loc=c, scale=1.0)\n"
        "    return y\n"
    )


def test_a_latent_over_positions_also_gets_its_integer_position(tmp_path: Path) -> None:
    source = LATENT.replace("{low, high}", "FinSet 2")
    migrated = _migrated(tmp_path, source)
    assert migrated == source.replace(
        "        let m = real(z)",
        "        let z_position = int(z)\n        let m = real(z_position)",
    )
    loads(current.migrate(migrated.encode()).decode())
