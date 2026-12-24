"""Uses of the built-in order statistics keep their ``Int`` positions."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import Edit, migrate_unit_with
from quivers.cli.migrations._unit import CheckedFile, FileContext, MigrationUnit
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


_INDEX_SORT = """index Side = Left | Right

define f(x : Real[Side]) : Int !{{}} =
    return {call} + g(x)
"""


def _refusal_of(path: Path, text: str, code: str, column: int) -> list[Edit]:
    """Run the row's refusal over a file the compiler refuses at line 4."""
    path.write_text(text, encoding="utf-8")
    source = text.encode("utf-8")
    unit = MigrationUnit.of(((str(path), source),))
    unit.reads[str(path)] = CheckedFile(
        observations=(),
        failure=f"{path.name}:4:{column}: [{code}] no type has the terms of an "
        "index sort as its elements",
        failure_code=code,
        failure_file=str(path),
        failure_line=4,
        failure_column=column,
    )
    view = SchemaView(parse_validated_source("HEAD", source), source)
    (_, refuse) = FEATURE.unit_collectors
    return list(refuse(view, FileContext(unit=unit, path=str(path), notes=[])))


@pytest.mark.parametrize(
    ("kernel", "call"),
    [
        ("argmax", "int(argmax(x))"),
        ("argmin", "int(argmin(x))"),
        ("argsort", "int(argsort(x))"),
        ("topk", "int(topk(x, k=1).indices)"),
    ],
)
def test_an_order_statistic_over_an_index_sort_is_refused_at_the_call(
    tmp_path: Path, kernel: str, call: str
) -> None:
    text = _INDEX_SORT.format(call=call)
    column = text.split("\n")[3].index(f"{kernel}(")
    with pytest.raises(MigrationError) as caught:
        _refusal_of(tmp_path / "side.qvr", text, f"kernel:{kernel}:positions", column)
    message = str(caught.value)
    assert message.startswith(
        f"line 4, column {column + 1}: an order statistic along an axis over an "
        "index sort is refused"
    )
    assert message.endswith("compute the positions over a positional axis")


def test_a_refusal_where_no_call_starts_is_not_the_rows(tmp_path: Path) -> None:
    text = _INDEX_SORT.format(call="int(argmax(x))")
    column = text.split("\n")[3].index("return")
    assert (
        _refusal_of(tmp_path / "side.qvr", text, "kernel:argmax:positions", column)
        == []
    )
