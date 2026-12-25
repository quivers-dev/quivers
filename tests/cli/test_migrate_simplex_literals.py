"""A literal mass vector off the simplex is written as v0.97.0 normalized it."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import (
    IdentityProbe,
    apply_edits,
    migrate_unit_with,
)
from quivers.cli.migrations._unit import CheckedFile, FileContext, MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.simplex_literals import (
    FEATURE,
    normalized_literals,
)
from quivers.testing import run_module

LET = """define mass() : Real !{{}} =
    return exp(weight_value(log_prob(Categorical(probs=[{entries}]), 0)))

test "the mass at 0" [numbers=float64] =
    expect mass() == 0.5 within 1e-12
"""
DRAW = """object Trial : FinSet 1

program p : Trial -> Trial
    let c <- sample Categorical(probs=[{entries}])
    let z = 1
    return z
"""


def _refusing(text: str, path: Path, code: str = "qiec-simplex") -> CheckedFile:
    """The check refusing the file at its ``probs=`` argument."""
    offset = text.index("probs=")
    line = text.count("\n", 0, offset) + 1
    column = offset - (text.rfind("\n", 0, offset) + 1)
    return CheckedFile(
        observations=(),
        failure=f"{path.name}:{line}:{column}: [{code}] the masses sum to 2",
        failure_code=code,
        failure_file=str(path),
        failure_line=line,
        failure_column=column,
    )


def _normalized(path: Path, text: str, checked: CheckedFile | None = None) -> str:
    """Run the row once over a file whose check is given."""
    path.write_text(text, encoding="utf-8")
    source = text.encode("utf-8")
    unit = MigrationUnit.of(((str(path), source),))
    unit.reads[str(path)] = checked or _refusing(text, path)
    view = SchemaView(parse_validated_source("HEAD", source), source)
    edits = normalized_literals(view, FileContext(unit=unit, path=str(path), notes=[]))
    return apply_edits(source, edits).decode("utf-8")


def test_a_let_vector_becomes_the_vector_v0_97_0_normalized_it_to(
    tmp_path: Path,
) -> None:
    """v0.97.0 scored ``[1/4, 1/8, 1/8]`` at 0 as 1/2 (exact and float64)."""
    path = tmp_path / "mass.qvr"
    text = LET.format(entries="1.0 / 4.0, 1.0 / 8.0, 1.0 / 8.0")
    migrated = _normalized(path, text)
    assert migrated == LET.format(entries="0.5, 0.25, 0.25")
    path.write_text(migrated, encoding="utf-8")
    report = run_module(path, roots=(tmp_path,))
    assert report.error == ""
    assert [item.status for item in report.results] == ["passed"]


def test_a_share_without_a_decimal_is_written_as_a_quotient(tmp_path: Path) -> None:
    migrated = _normalized(tmp_path / "mass.qvr", LET.format(entries="1.0, 2.0"))
    assert migrated == LET.format(entries="1.0 / 3.0, 2.0 / 3.0")


def test_literal_arithmetic_is_read_exactly(tmp_path: Path) -> None:
    migrated = _normalized(
        tmp_path / "mass.qvr", LET.format(entries="(1.0 + 1.0) * 0.5, -(1.0) + 4.0")
    )
    assert migrated == LET.format(entries="0.25, 0.75")


def test_a_draw_vector_becomes_decimals(tmp_path: Path) -> None:
    migrated = _normalized(tmp_path / "draw.qvr", DRAW.format(entries="1, 3"))
    assert migrated == DRAW.format(entries="0.25, 0.75")


def test_a_draw_share_without_a_decimal_uses_the_new_expression_syntax(
    tmp_path: Path,
) -> None:
    assert _normalized(
        tmp_path / "draw.qvr", DRAW.format(entries="1, 1, 1")
    ) == DRAW.format(entries="1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0")


def test_an_entry_that_is_not_literal_is_refused(tmp_path: Path) -> None:
    text = LET.format(entries="1.0, half()")
    with pytest.raises(MigrationError) as caught:
        _normalized(tmp_path / "mass.qvr", text)
    message = str(caught.value)
    assert message.startswith("line 2, column ")
    assert "entry 2 is not" in message


@pytest.mark.parametrize("entries", ["1.0, -0.5", "0.0, 0.0"])
def test_a_vector_that_normalizes_to_no_distribution_is_refused(
    tmp_path: Path, entries: str
) -> None:
    with pytest.raises(MigrationError, match="no distribution"):
        _normalized(tmp_path / "mass.qvr", LET.format(entries=entries))


@pytest.mark.parametrize(
    "text,expected",
    [
        (LET.format(entries="1.0, 1.0"), LET.format(entries="0.5, 0.5")),
        (
            LET.format(entries="1.0 / 2.0, 1.0 / 2.0"),
            LET.format(entries="1.0 / 2.0, 1.0 / 2.0"),
        ),
        (LET.format(entries="1.0 / 4.0, 1.0 / 4.0"), LET.format(entries="0.5, 0.5")),
        (
            DRAW.format(entries="1, 3"),
            DRAW.format(entries="0.25, 0.75"),
        ),
    ],
)
def test_the_hop_normalizes_without_a_synthetic_refusal(
    text: str, expected: str
) -> None:
    actual = hop.migrate(text.encode())
    assert actual == expected.encode()
    assert hop.migrate(actual) == actual


def test_each_row_of_a_mass_matrix_is_normalized_independently(tmp_path: Path) -> None:
    text = LET.format(entries="[1.0, 3.0], [0.5, 0.5]")
    assert _normalized(tmp_path / "matrix.qvr", text) == LET.format(
        entries="[0.25, 0.75], [0.5, 0.5]"
    )


@pytest.mark.parametrize("argument", ["logits=[1.0, 1.0]", "probs=[1.0, half()]"])
def test_no_rewrite_for_logits_or_open_expressions(
    tmp_path: Path, argument: str
) -> None:
    path = tmp_path / "mass.qvr"
    text = LET.format(entries="1.0, 1.0").replace("probs=[1.0, 1.0]", argument)
    assert _normalized(path, text, CheckedFile(observations=())) == text


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_vector_on_the_simplex_migrates_unchanged(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    path = tmp_path / "mass.qvr"
    path.write_bytes(probe.source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    assert result.files[0].source == probe.source


def test_the_row_declares_its_meaning_change() -> None:
    assert FEATURE.semantic
    assert not FEATURE.keywords
