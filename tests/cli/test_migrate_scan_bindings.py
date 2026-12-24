"""An apply step of a scanning definition binds the scan's input labels."""

from __future__ import annotations

from pathlib import Path

from quivers.cli._markdown_migration import migrate_markdown
from quivers.incremental.identity import check_source
from quivers.qiec.content_hash import module_hashes
from tests.cli._migration_support import (
    assert_migrates,
    assert_refused,
    migrate_feature,
)


def _no_package(files: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    """A page here has no ``compile: file`` blocks to migrate together."""
    raise AssertionError(f"unexpected package files {files!r}")


FEATURE = "scan_bindings"

CAPTURING = """\
object In : Real 1
object State : Real 1

program cell(x_t, h_prev) : In * State -> State
    let m = b * h_prev + x_t
    let s <- sample Normal(loc=m, scale=q)
    observe o <- Normal(loc=s, scale=0.3)
    return s

define run_all = scan(cell, init=h0)

program prog : In -> State
    let b <- sample Normal(loc=0.0, scale=0.5)
    let h0 <- sample Normal(loc=0.0, scale=1.0)
    let h <- apply run_all
    return h
export prog
"""

MIGRATED = CAPTURING.replace(
    "let h <- apply run_all\n", "let h <- apply run_all [b, q, h0]\n"
)


def checked(source: str | bytes):
    text = source.encode() if isinstance(source, str) else source
    return check_source(text, module_name="m", file_path="m.qvr")


def test_captured_names_and_the_initial_state_become_puns() -> None:
    assert_migrates(CAPTURING, MIGRATED, feature=FEATURE)


def test_the_migrated_program_reads_the_names_it_bound() -> None:
    """The puns bind each label to the program's name of its spelling.

    The migrated program checks, and binding the labels to other names of
    the same program, spelled differently, gives the same hashes: the
    cell reads the bindings the puns name, not names it happens to share.
    """
    migrated = migrate_feature(FEATURE, CAPTURING).decode()
    renamed = (
        migrated.replace("let b <-", "let w <-")
        .replace("let h0 <-", "let start <-")
        .replace("[b, q, h0]", "[b = w, q, h0 = start]")
    )
    assert module_hashes(checked(renamed)).module == (
        module_hashes(checked(migrated)).module
    )


def test_crlf_and_comments_are_kept() -> None:
    source = CAPTURING.replace(
        "let h <- apply run_all\n", "let h <- apply run_all # the last state\n"
    ).replace("\n", "\r\n")
    expected = source.replace("apply run_all # the", "apply run_all [b, q, h0] # the")
    assert_migrates(source.encode(), expected.encode(), feature=FEATURE)


def test_arguments_come_before_the_bindings() -> None:
    source = CAPTURING.replace(
        "define run_all = scan(cell, init=h0)",
        (
            "define states = scan(cell, init=h0, outputs=all)\n"
            "define run_all = states >> scan(cell, init=zeros)"
        ),
    ).replace("let h <- apply run_all\n", "let h <- apply run_all(h0)\n")
    migrated = migrate_feature(FEATURE, source).decode()
    assert "let h <- apply run_all(h0) [b, q, h0]\n" in migrated


def test_a_definition_followed_through_names_and_fans_collects_every_cell() -> None:
    source = CAPTURING.replace(
        "define run_all = scan(cell, init=h0)",
        "program back(x_t, h_prev) : In * State -> State\n"
        "    let s <- sample Normal(loc=h_prev, scale=r)\n"
        "    return s\n\n"
        "define both = fan(scan(cell, init=h0), scan(back, reverse=true))\n"
        "define run_all = both",
    )
    migrated = migrate_feature(FEATURE, source).decode()
    assert "let h <- apply run_all [b, q, h0, r]\n" in migrated


def test_a_definition_that_runs_no_scan_is_untouched() -> None:
    source = (
        "object Obs : Real 1\n"
        "morphism prior : Obs -> Obs [role=kernel] ~ Normal\n"
        "morphism likelihood : Obs -> Obs [role=kernel] ~ Normal\n"
        "define chain = prior >> likelihood\n"
        "program prog : Obs -> Obs\n    let x <- apply chain\n    return x\n"
    )
    assert migrate_feature(FEATURE, source) == source.encode()


def test_a_bracket_block_on_a_scanning_apply_is_refused_at_the_block() -> None:
    source = CAPTURING.replace(
        "let h <- apply run_all\n", "let h <- apply run_all [q=0.5]\n"
    )
    assert_refused(
        source,
        line=15,
        column=28,
        contains="bind the labels with `apply run_all [label = name, ...]`",
        feature=FEATURE,
    )


def test_a_cumulative_markdown_page_migrates_prefix_stably(tmp_path: Path) -> None:
    first, second = CAPTURING.split("program prog")
    text = (
        "The cell.\n\n<!-- compile: cumulative -->\n```qvr\n"
        + first.rstrip("\n")
        + "\n```\n\nThe program.\n\n<!-- compile: cumulative -->\n```qvr\n"
        + "program prog"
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
    assert "    let h <- apply run_all [b, q, h0]\n    return h\n" in result.text
    assert first.rstrip("\n") in result.text


def test_the_weights_of_an_observation_are_a_label() -> None:
    source = CAPTURING.replace(
        "observe o <- Normal(loc=s, scale=0.3)\n",
        "observe o <- Normal(loc=s, scale=0.3) [weights=importance]\n",
    )
    migrated = migrate_feature(FEATURE, source).decode()
    assert "let h <- apply run_all [b, q, importance, h0]\n" in migrated
