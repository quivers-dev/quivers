"""Uses of the built-in order statistics keep their ``Int`` positions."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import SchemaView, parse_validated_source
from quivers.cli.migrations._features import migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.dsl import loads
from quivers.qiec import sample_program
from tests.cli._chain_support import at_head
from tests.cli._release_0_98_support import feature

FEATURE = feature("order_statistic_positions")


def _migrate(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    unit = MigrationUnit.of(((str(path), path.read_bytes()),))
    result = migrate_unit_with(
        (FEATURE,), unit, source_revision="v0.97.0", target_revision="HEAD"
    )
    return result.files[0].source.decode("utf-8")


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("return argmax(x)", "return int(argmax(x))"),
        ("return argmin(x, axis=0) + 1", "return int(argmin(x, axis=0)) + 1"),
        (
            "let o = argsort(argsort(x))\n    return o[0]",
            "let o = int(argsort(int(argsort(x))))\n    return o[0]",
        ),
        (
            "let o = topk(x, k=2).indices\n    return o[0]",
            "let o = int(topk(x, k=2).indices)\n    return o[0]",
        ),
        ("return int(argmax(x))", "return int(argmax(x))"),
        (
            "let v = topk(x, k=2).values\n    return v[0]",
            "let v = topk(x, k=2).values\n    return v[0]",
        ),
        (
            "let q = topk(x, k=2)\n    let o = q.indices\n    return o[0]",
            "let q = {indices = int(topk(x, k=2).indices), "
            "values = topk(x, k=2).values}\n    let o = q.indices\n    return o[0]",
        ),
    ],
    ids=[
        "argmax",
        "argmin",
        "nested-argsort",
        "topk-indices",
        "converted",
        "values",
        "topk-record",
    ],
)
def test_each_use_is_wrapped_in_int_once(
    tmp_path: Path, body: str, expected: str
) -> None:
    header = "define pick(x : Real[Fin 3]) : Int !{} =\n    "
    assert _migrate(tmp_path / "pick.qvr", header + body + "\n") == (
        header + expected + "\n"
    )


def test_a_declaration_of_the_program_named_argmax_is_not_the_builtin(
    tmp_path: Path,
) -> None:
    text = (
        "define argmax(x : Real[Fin 3]) : Real !{} =\n"
        "    return x[0]\n\n"
        "define pick(x : Real[Fin 3]) : Real !{} =\n"
        "    return argmax(x)\n"
    )
    assert _migrate(tmp_path / "own.qvr", text) == text


def test_migrating_twice_wraps_once(tmp_path: Path) -> None:
    text = "define pick(x : Real[Fin 3]) : Int !{} =\n    return argmax(x)\n"
    once = _migrate(tmp_path / "pick.qvr", text)
    assert _migrate(tmp_path / "pick.qvr", once) == once


X = torch.tensor([0.3, 0.9, 0.1], dtype=torch.float64)
"""Its largest entry is at 1, then 0, then 2."""

PAIR = "{indices : Int[Fin 2], values : Real[Fin 2]}"
VALUES: dict[str, tuple[str, float]] = {
    "argmax": ("return argmax(x)", 1),
    "arithmetic": ("let k = argmax(x)\n    return k * 2 + 1", 3),
    "argmin": ("return argmin(x) + 1", 3),
    "converted": ("return int(argmax(x))", 1),
    "permutation": (
        "let o = argsort(x)\n    return o[0] * 100 + o[1] * 10 + o[2]",
        201,
    ),
    "ranks": (
        "let o = argsort(argsort(x))\n    return o[0] * 100 + o[1] * 10 + o[2]",
        120,
    ),
    "gathered": ("return int(x[argmax(x)] * 10.0)", 9),
    "local-function": ("let h = y -> argmax(y)\n    return h(x)", 1),
    "passed": ("let r <- shifted(argmax(x))\n    return r", 11),
    "shadowed": ("let argmax = y -> 9\n    return argmax(x)", 9),
    "selected": ("let i = topk(x, k=2).indices\n    return i[0] * 10 + i[1]", 10),
    "record": (
        "let q = topk(x, k=2)\n    let i = q.indices\n    return i[0] * 10 + i[1]",
        10,
    ),
    "record-smallest": (
        "let q = topk(x, k=2, largest=false)\n    let i = q.indices\n"
        "    return i[0] * 10 + i[1]",
        20,
    ),
    "record-renamed": (
        "let q = topk(x, k=2)\n    let r = q\n    let i = r.indices\n    return i[0]",
        1,
    ),
    "record-passed": ("let r <- first(topk(x, k=2))\n    return r", 1),
    "record-to-a-local-function": (
        "let h = r -> r.indices[0] * 10 + r.indices[1]\n    let k = h(topk(x, k=2))\n"
        "    return k",
        10,
    ),
    "record-of-a-record": (
        "let q = topk(topk(x, k=3).values, k=2)\n    let i = q.indices\n"
        "    return i[0] * 10 + i[1]",
        1,
    ),
    "record-of-positions": (
        "let q = topk(real(topk(x, k=3).indices), k=2)\n    let i = q.indices\n"
        "    return i[0] * 10 + i[1]",
        20,
    ),
    "index-sort": ("let y = for s : Side. 1.0\n    let k = argmax(y)\n    return k", 0),
}
"""Each position a released order statistic is read in, with its value.

The values follow from the order of the entries of ``X``. The release gives
each of them.
"""


@pytest.mark.parametrize(("body", "value"), VALUES.values(), ids=VALUES)
def test_every_reading_keeps_its_released_value(body: str, value: float) -> None:
    source = (
        "index Side = Left | Right\n\n"
        "define shifted(i : Int) : Int !{} =\n    return i + 10\n\n"
        f"define first(q : {PAIR}) : Int !{{}} =\n"
        "    let i = q.indices\n    return i[0]\n\n"
        f"define pick(x : Real[Fin 3]) : Int !{{}} =\n    {body}\n"
    )
    migrated = hop.migrate(source.encode())
    assert hop.migrate(migrated) == migrated
    assert loads(at_head(migrated)).run("pick", X).value == value


DRAWN = """object Row : FinSet 3
object Pair : FinSet 2
object Out : Real 1

program fit : Row -> Out
    let e : Pair <- sample Normal(loc=0.0, scale=1.0)
    {step}
    return y

export fit
"""


@pytest.mark.parametrize(
    ("step", "mean"),
    [
        ("let y <- sample Normal(loc=real(argmax(e)), scale=1.0)", 1.0),
        (
            "let k = argmax(e)\n    let y <- sample Normal(loc=e[k], scale=1.0)",
            2.0,
        ),
    ],
    ids=["in-the-argument", "at-an-index-of-one"],
)
def test_a_draw_s_argument_reads_the_released_position(step: str, mean: float) -> None:
    """The larger of the two draws, ``2.0``, is at position 1."""
    migrated = at_head(hop.migrate(DRAWN.format(step=step).encode()))
    run = sample_program(
        loads(migrated).qiec,
        "fit",
        data={},
        sites={
            "e": torch.tensor([0.5, 2.0], dtype=torch.float64),
            "y": torch.tensor(0.4, dtype=torch.float64),
        },
    )
    squares = 0.5**2 + 2.0**2 + (0.4 - mean) ** 2
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(
        -0.5 * squares - 1.5 * math.log(2 * math.pi), abs=1e-12
    )


def test_the_site_bound_counts_the_copies_a_record_makes() -> None:
    """A record is written as two calls, so what is inside one is counted twice."""
    source = (
        b"define pick(x : Real[Fin 3]) : Real !{} =\n"
        b"    let q = topk(topk(x, k=3).values, k=2)\n"
        b"    let r = topk(real(argsort(x)), k=2)\n"
        b"    return q.values[0]\n"
    )
    view = SchemaView(parse_validated_source("HEAD", source), source)
    assert FEATURE.site_bound is not None
    assert FEATURE.site_bound(view) == 4
