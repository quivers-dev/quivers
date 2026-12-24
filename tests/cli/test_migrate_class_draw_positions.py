"""A class draw read as an integer is written ``int(x)``."""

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
from quivers.cli.migrations._unit import (
    CheckedFile,
    FileContext,
    LocatedClassDraw,
    LocatedObservation,
    MigrationUnit,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0.class_draw_positions import (
    FEATURE,
    element_positions,
    site_bound,
)
from quivers.dsl._axis_elaboration import SelectedIndex, SelectionObservation
from quivers.qiec.types import NAT, IndexLiteral

HEAD = """object In : Real 2
object Out : FinSet 4

morphism kernel : In -> Out ~ Categorical

program prog(v : Real[Fin Out], k0 : Int) : In -> Out
    let x <- sample kernel
"""

DRAW = LocatedClassDraw(line=7, column=4, binder="x", extent=4)
"""The compiler's report of the draw in ``HEAD``."""


def _text(body: str) -> str:
    return HEAD + body + "    return x\n"


def _place(text: str, needle: str) -> tuple[int, int]:
    """The 1-based line and 0-based column of a needle's first occurrence."""
    offset = text.index(needle)
    line = text.count("\n", 0, offset) + 1
    return line, offset - (text.rfind("\n", 0, offset) + 1)


def _checked(
    text: str,
    at: str | None = None,
    code: str = "qiec-primitive",
    path: str = "",
    observations: tuple[LocatedObservation, ...] = (),
    draws: tuple[LocatedClassDraw, ...] = (DRAW,),
) -> CheckedFile:
    """A check reporting the draw, refused at a needle when one is given."""
    if at is None:
        return CheckedFile(observations=observations, class_draws=draws)
    line, column = _place(text, at)
    return CheckedFile(
        observations=observations,
        class_draws=draws,
        failure="refused",
        failure_code=code,
        failure_file=path,
        failure_line=line,
        failure_column=column,
    )


def _run(tmp_path: Path, text: str, checked: CheckedFile) -> str:
    """Run the row once over a file whose check is given."""
    path = tmp_path / "draws.qvr"
    path.write_text(text, encoding="utf-8")
    source = text.encode("utf-8")
    unit = MigrationUnit.of(((str(path), source),))
    if checked.failure is not None:
        checked = checked.with_(failure_file=str(path))
    unit.reads[str(path)] = checked
    view = SchemaView(parse_validated_source("HEAD", source), source)
    edits = element_positions(view, FileContext(unit=unit, path=str(path), notes=[]))
    return apply_edits(source, edits).decode("utf-8")


@pytest.mark.parametrize(
    ("body", "at", "expected"),
    [
        ("    let k = x + 1\n", "x + 1", "    let k = int(x) + 1\n"),
        ("    let k = 1 + x\n", "1 + x", "    let k = 1 + int(x)\n"),
        ("    let k = x + 1 + 2\n", "x + 1 + 2", "    let k = int(x) + 1 + 2\n"),
        ("    let s = x == k0\n", "x == k0", "    let s = int(x) == k0\n"),
        ("    let r = real(x)\n", "real(x)", "    let r = real(int(x))\n"),
    ],
    ids=["left-operand", "right-operand", "innermost", "int-comparison", "builtin"],
)
def test_a_refused_integer_read_is_written_int(
    tmp_path: Path, body: str, at: str, expected: str
) -> None:
    text = _text(body)
    assert _run(tmp_path, text, _checked(text, at)) == _text(expected)


def test_one_refusal_rewrites_only_the_read_it_names(tmp_path: Path) -> None:
    text = _text("    let k = x + 1\n    let r = real(x)\n")
    assert _run(tmp_path, text, _checked(text, "real(x)")) == _text(
        "    let k = x + 1\n    let r = real(int(x))\n"
    )


def test_accepted_reads_keep_their_spelling(tmp_path: Path) -> None:
    text = _text("    let s = x == 2\n    let k = int(x) + 1\n")
    assert _run(tmp_path, text, _checked(text)) == text


def test_a_converted_read_is_not_converted_again(tmp_path: Path) -> None:
    text = _text("    let k = int(x) + 1\n")
    assert _run(tmp_path, text, _checked(text, "int(x) + 1")) == text


def test_a_rebinding_ends_the_draws_reads(tmp_path: Path) -> None:
    text = _text("    let x = 3\n    let k = x + 1\n")
    assert _run(tmp_path, text, _checked(text, "x + 1")) == text


def test_a_lambda_parameter_shadows_the_draw(tmp_path: Path) -> None:
    text = _text("    let m = map(x -> x + 1, v)\n")
    assert _run(tmp_path, text, _checked(text, "x + 1")) == text


def _selection(text: str, position: int) -> LocatedObservation:
    """A selection ``v[x]`` of a ``Real[Fin 3, Fin 4]`` matched to one axis."""
    line, column = _place(text, "v[x]")
    observation = SelectionObservation(
        line=line,
        col=column,
        dimensions=(IndexLiteral(value=3, sort=NAT), IndexLiteral(value=4, sort=NAT)),
        indices=(SelectedIndex(position=position),),
    )
    return LocatedObservation(line=line, column=column, observation=observation)


def test_an_index_read_at_another_axis_is_written_int(tmp_path: Path) -> None:
    text = _text("    let r = v[x]\n")
    checked = _checked(text, observations=(_selection(text, 1),))
    assert _run(tmp_path, text, checked) == _text("    let r = v[int(x)]\n")


def test_an_index_read_at_the_released_axis_keeps_its_spelling(tmp_path: Path) -> None:
    text = _text("    let r = v[x]\n")
    checked = _checked(text, observations=(_selection(text, 0),))
    assert _run(tmp_path, text, checked) == text


def test_an_index_no_program_elaborates_is_written_int(tmp_path: Path) -> None:
    text = _text("    let r = v[x]\n")
    assert _run(tmp_path, text, _checked(text)) == _text("    let r = v[int(x)]\n")


def test_an_index_the_check_did_not_reach_waits_for_a_later_round(
    tmp_path: Path,
) -> None:
    text = _text("    let k = x + 1\n    let r = v[x]\n")
    assert _run(tmp_path, text, _checked(text, "x + 1")) == _text(
        "    let k = int(x) + 1\n    let r = v[x]\n"
    )


def test_a_file_without_class_draws_is_left_alone(tmp_path: Path) -> None:
    text = _text("    let r = v[x]\n    let k = x + 1\n")
    assert _run(tmp_path, text, _checked(text, "x + 1", draws=())) == text


def test_a_refused_draw_argument_is_refused_at_its_step(tmp_path: Path) -> None:
    text = _text("    let z <- sample Normal(loc=x, scale=1.0)\n")
    with pytest.raises(MigrationError) as caught:
        _run(tmp_path, text, _checked(text, "let z", code="qiec-distribution"))
    line, column = _place(text, "let z")
    assert str(caught.value).startswith(f"line {line}, column {column + 1}: ")
    assert "a draw's arguments hold no call, so bind `let p = int(x)`" in str(
        caught.value
    )


def test_a_refused_subscript_argument_is_refused_at_its_step(tmp_path: Path) -> None:
    text = _text("    observe y : Out <- Normal(loc=v[x], scale=1.0)\n")
    with pytest.raises(MigrationError, match="hold no call"):
        _run(tmp_path, text, _checked(text, "observe y", code="qiec-program"))


def test_a_subscript_argument_at_another_axis_is_refused(tmp_path: Path) -> None:
    text = _text("    observe y : Out <- Normal(loc=v[x], scale=1.0)\n")
    checked = _checked(text, observations=(_selection(text, 1),))
    with pytest.raises(MigrationError) as caught:
        _run(tmp_path, text, checked)
    line, column = _place(text, "v[x]")
    assert str(caught.value).startswith(
        f"line {line}, column {column + 1}: this draw argument selects the axis"
    )


def test_a_subscript_argument_at_the_released_axis_is_kept(tmp_path: Path) -> None:
    text = _text("    observe y : Out <- Normal(loc=v[x], scale=1.0)\n")
    checked = _checked(text, observations=(_selection(text, 0),))
    assert _run(tmp_path, text, checked) == text


def test_another_refusal_of_a_read_is_refused(tmp_path: Path) -> None:
    text = _text("    let k = x + 1\n")
    with pytest.raises(MigrationError) as caught:
        _run(tmp_path, text, _checked(text, "x + 1", code="qiec-kind"))
    assert "write the read as the element or as its position `int(x)`" in str(
        caught.value
    )


def test_a_refusal_elsewhere_rewrites_nothing(tmp_path: Path) -> None:
    text = _text("    let k = k0 + 1\n")
    assert _run(tmp_path, text, _checked(text, "k0 + 1", code="qiec-kind")) == text


def test_a_report_that_does_not_match_the_source_is_refused(tmp_path: Path) -> None:
    text = _text("")
    with pytest.raises(MigrationError, match="no drawing step binding it"):
        _run(tmp_path, text, _checked(text, draws=(DRAW.with_(binder="z"),)))


def test_the_site_bound_counts_let_reads() -> None:
    text = _text("    let k = x + 1\n    let r = real(x) + v[x]\n")
    source = text.encode()
    view = SchemaView(parse_validated_source("HEAD", source), source)
    assert site_bound(view) == 5


def test_the_row_declares_its_meaning_change_and_emits_int() -> None:
    assert FEATURE.semantic
    assert FEATURE.emits == ("int",)
    assert not FEATURE.keywords


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_returned_class_draw_migrates_unchanged(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    """Each probe checks under v0.97.0's ``qvr check`` and at HEAD."""
    path = tmp_path / "draw.qvr"
    path.write_bytes(probe.source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    assert result.files[0].source == probe.source


RELEASED_USES = b"""object In : Real 2
object Out : FinSet 4

morphism kernel : In -> Out ~ Categorical

program prog(v : Real[Fin Out]) : In -> Out
    let x <- sample kernel
    let k = x + 1
    let r = v[x] + real(k) + real(x)
    let same = x == 2
    score bonus = r
    return x
"""


def test_the_refused_reads_of_a_released_program_are_converted(tmp_path: Path) -> None:
    """The target's own check drives the rewrite, one refusal per round."""
    path = tmp_path / "uses.qvr"
    path.write_bytes(RELEASED_USES)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), RELEASED_USES),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    assert result.files[0].source == RELEASED_USES.replace(
        b"let k = x + 1", b"let k = int(x) + 1"
    ).replace(b"real(k) + real(x)", b"real(k) + real(int(x))")
