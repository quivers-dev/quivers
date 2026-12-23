"""Uses of the built-in order statistics keep their ``Int`` positions."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations._features import migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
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
    ],
    ids=["argmax", "argmin", "nested-argsort", "topk-indices", "converted", "values"],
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
