"""A drawn or called program's input labels are bound at the draw or the call."""

from __future__ import annotations

from pathlib import Path

from quivers.cli._markdown_migration import migrate_markdown
from quivers.cli.migrations import v0_72_0_to_v0_73_0 as release
from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations.v0_72_0_to_v0_73_0.call_bindings import FEATURE as CALLS
from quivers.incremental.identity import check_source
from quivers.qiec.content_hash import module_hashes
from tests.cli._migration_support import (
    assert_migrates,
    assert_refused,
    migrate_feature,
    parse_at,
)


def _no_package(files: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    """A page here has no ``compile: file`` blocks to migrate together."""
    raise AssertionError(f"unexpected package files {files!r}")


FEATURE = "call_bindings"

CAPTURING = """\
object Row : FinSet 4
object Group : FinSet 2
object Val : Real 1

program part(tau : Real) : Row -> Val
    let effect : Group <- sample Normal(loc=0.0, scale=tau)
    let row_effect = effect[group_idx] * scale
    return row_effect

program caller : Row -> Val
    let scale <- sample Normal(loc=1.0, scale=0.1)
    let a <- program part(0.7)
    observe y : Row <- Normal(loc=a, scale=1.0)
    return y
export caller
"""

MIGRATED = CAPTURING.replace(
    "program part(0.7)\n", "program part(0.7) [group_idx, scale]\n"
)


def checked(source: str | bytes):
    text = source.encode() if isinstance(source, str) else source
    return check_source(text, module_name="m", file_path="m.qvr")


def test_captured_and_free_names_become_puns() -> None:
    assert_migrates(CAPTURING, MIGRATED, feature=FEATURE)


def test_the_migrated_program_reads_the_names_it_bound() -> None:
    """The puns bind each label to the caller's name of its spelling.

    Binding a label to a differently spelled name of the caller gives the
    same hashes: the drawn program reads the binding, not a name it shares.
    """
    migrated = migrate_feature(FEATURE, CAPTURING).decode()
    renamed = migrated.replace("let scale <-", "let spread <-").replace(
        "[group_idx, scale]", "[group_idx, scale = spread]"
    )
    assert module_hashes(checked(renamed)).module == (
        module_hashes(checked(migrated)).module
    )


def test_crlf_and_comments_are_kept() -> None:
    source = CAPTURING.replace(
        "program part(0.7)\n", "program part(0.7) # the effects\n"
    ).replace("\n", "\r\n")
    expected = source.replace(
        "program part(0.7) # the", "program part(0.7) [group_idx, scale] # the"
    )
    assert_migrates(source.encode(), expected.encode(), feature=FEATURE)


def test_a_program_that_reads_no_label_is_untouched() -> None:
    source = CAPTURING.replace(
        "    let row_effect = effect[group_idx] * scale\n", ""
    ).replace("return row_effect", "return effect")
    assert migrate_feature(FEATURE, source) == source.encode()


def test_labels_of_a_nested_draw_are_the_drawing_programs_labels() -> None:
    source = CAPTURING.replace(
        "program caller : Row -> Val\n",
        "program middle(tau : Real) : Row -> Val\n"
        "    let b <- program part(tau)\n"
        "    return b\n\n"
        "program caller : Row -> Val\n",
    ).replace("program part(0.7)\n", "program middle(0.7)\n")
    migrated = migrate_feature(FEATURE, source).decode()
    assert "    let b <- program part(tau) [group_idx, scale]\n" in migrated
    assert "    let a <- program middle(0.7) [group_idx, scale]\n" in migrated


def test_a_label_the_middle_program_binds_is_not_passed_up() -> None:
    source = CAPTURING.replace(
        "program caller : Row -> Val\n",
        "program middle(tau : Real) : Row -> Val\n"
        "    let scale = 2.0\n"
        "    let b <- program part(tau)\n"
        "    return b\n\n"
        "program caller : Row -> Val\n",
    ).replace("program part(0.7)\n", "program middle(0.7)\n")
    migrated = migrate_feature(FEATURE, source).decode()
    assert "    let b <- program part(tau) [group_idx, scale]\n" in migrated
    assert "    let a <- program middle(0.7) [group_idx]\n" in migrated


def test_static_arguments_come_before_the_bindings() -> None:
    source = CAPTURING.replace(
        "program part(tau : Real) : Row -> Val",
        "program part[G : FinSet](tau : Real) : Row -> Val",
    ).replace("program part(0.7)\n", "program part[Group](0.7)\n")
    migrated = migrate_feature(FEATURE, source).decode()
    assert "program part[Group](0.7) [group_idx, scale]\n" in migrated


def test_a_bracket_block_on_a_program_draw_is_refused_at_the_block() -> None:
    source = CAPTURING.replace("program part(0.7)\n", "program part(0.7) [over=Row]\n")
    assert_refused(
        source,
        line=12,
        column=32,
        contains="`program part(...) [label = name, ...]`",
        feature=FEATURE,
    )


def test_a_draw_from_a_program_of_another_file_is_refused() -> None:
    source = CAPTURING.replace("program part(0.7)\n", "program elsewhere(0.7)\n")
    assert_refused(
        source,
        line=12,
        column=5,
        contains="after `program elsewhere(...)`",
        feature=FEATURE,
    )


def test_the_feature_adds_no_keywords_and_keeps_hashes() -> None:
    assert CALLS.keywords == ()
    assert CALLS.semantic == ""


def test_a_cumulative_markdown_page_migrates_prefix_stably(tmp_path: Path) -> None:
    first, second = CAPTURING.split("program caller")
    text = (
        "The drawn program.\n\n<!-- compile: cumulative -->\n```qvr\n"
        + first.rstrip("\n")
        + "\n```\n\nThe caller.\n\n<!-- compile: cumulative -->\n```qvr\n"
        + "program caller"
        + second
        + "```\n"
    )
    result = migrate_markdown(
        text,
        lambda source: migrate_feature(FEATURE, source),
        path=tmp_path / "page.md",
        literate=False,
        migrate_package=_no_package,
    )
    assert "    let a <- program part(0.7) [group_idx, scale]\n" in result.text
    assert first.rstrip("\n") in result.text


def _call_edits(source: str) -> list[tuple[int, str]]:
    """The edits the feature makes to released source, before any target parse.

    Parameters
    ----------
    source : str
        A complete file in the released surface.

    Returns
    -------
    list[tuple[int, str]]
        Each insertion's line and text.
    """
    released = source.encode()
    view = SchemaView(parse_at(release.SOURCE_REVISION, released), released)
    return [
        (released[: edit.start].count(b"\n") + 1, edit.replacement)
        for edit in CALLS.file_collectors[0](view)
        if edit.start == edit.end
    ]


CALLING = """\
object In : Real 2
object Out : Real 1

program inner(x) : In -> Out
    let y <- sample Normal(loc=W, scale=1.0)
    return y

program outer : In -> Out
    let W <- sample Normal(loc=0.0, scale=1.0)
    let y <- inner(in)
    return y
"""


def test_a_call_of_a_program_binds_its_labels() -> None:
    assert _call_edits(CALLING) == [(10, " [W]")]


def test_a_call_binds_the_parameters_its_arguments_leave_unsupplied() -> None:
    source = CALLING.replace("program inner(x) :", "program inner(x, shift) :").replace(
        "    let y <- sample Normal(loc=W, scale=1.0)\n",
        "    let m = W + shift\n    let y <- sample Normal(loc=m, scale=1.0)\n",
    )
    assert _call_edits(source) == [(11, " [shift, W]")]


def test_a_call_of_a_computation_is_untouched() -> None:
    source = (
        "define double(v : Real) : Real !{} =\n    return v + v\n\n" + CALLING
    ).replace("let y <- inner(in)", "let y <- double(W)")
    assert _call_edits(source) == []
