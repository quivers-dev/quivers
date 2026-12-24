"""``qvr migrate`` rewrites the fenced QVR blocks of Markdown files."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pytest

from quivers.cli import migrate as migrate_cli
from quivers.cli._markdown_migration import migrate_markdown, scan_blocks
from quivers.cli.migrations import MigrationError, compose_migration
from tests.test_doc_blocks import _collect_qvr_blocks, _iter_md_files

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASED = (
    "define density(x : Real) : LogWeight !{} =\n"
    "    return log_prob(Normal(0.0, 1.0), x)\n"
)
MIGRATED = (
    "define density(x : Real) : LogWeight !{} =\n"
    "    return log_prob(Normal(loc=0.0, scale=1.0), x)\n"
)


def _rename_declared(source: bytes) -> bytes:
    """Rename ``Axis`` everywhere, but only in a file that declares it."""
    if b"object Axis" not in source:
        if b"Axis" in source:
            raise MigrationError("line 1, column 1: Axis is undeclared")
        return source
    return source.replace(b"Axis", b"Index")


def _migrate(text: str, *, literate: bool = False, path: Path = REPO_ROOT / "x.md"):
    return migrate_markdown(text, _rename_declared, path=path, literate=literate)


def test_standalone_blocks_are_rewritten_in_place() -> None:
    text = "# Title\n\n```qvr\nobject Axis : FinSet 2\n```\n\nprose\n"
    result = _migrate(text)
    assert result.text == "# Title\n\n```qvr\nobject Index : FinSet 2\n```\n\nprose\n"
    assert [(o.line, o.status) for o in result.outcomes] == [(3, "migrated")]


def test_indented_blocks_keep_their_indentation_and_blank_lines() -> None:
    text = (
        '=== "Tab"\n\n'
        "    ```qvr\n"
        "    object Axis : FinSet 2\n"
        "\n"
        "    object B : FinSet 3\n"
        "    ```\n"
    )
    assert _migrate(text).text == text.replace("Axis", "Index")


def test_untouched_blocks_and_other_fences_keep_their_bytes() -> None:
    text = "```python\nAxis = 1\n```\n\n```qvr\nobject B : FinSet 3\n```\n"
    result = _migrate(text)
    assert result.text == text
    assert [o.status for o in result.outcomes] == ["unchanged"]


def test_a_standalone_block_that_does_not_migrate_stops_with_its_line() -> None:
    text = "intro\n\n```qvr\nobject B : Axis\n```\n"
    with pytest.raises(MigrationError, match="block at line 3: line 1, column 1"):
        _migrate(text)


def test_fragments_are_listed_for_review_whether_or_not_they_migrate() -> None:
    text = (
        "<!-- compile: false -->\n```qvr\nlet x = Axis\n```\n\n"
        "<!-- compile: false -->\n```qvr\nobject Axis : FinSet 2\n```\n"
    )
    result = _migrate(text)
    assert result.text == text.replace("object Axis", "object Index")
    assert [(o.line, o.status) for o in result.outcomes] == [
        (2, "review"),
        (7, "review"),
    ]
    assert result.outcomes[0].detail.startswith("fragment not migrated: line 1")
    assert result.outcomes[1].detail == "fragment migrated"


def test_cumulative_blocks_migrate_in_the_context_of_earlier_blocks() -> None:
    text = (
        "<!-- compile: cumulative -->\n```qvr\nobject Axis : FinSet 2\n```\n\n"
        "<!-- compile: cumulative -->\n```qvr\nobject B : Axis\n```\n"
    )
    result = _migrate(text)
    assert result.text == text.replace("Axis", "Index")
    assert [o.status for o in result.outcomes] == ["migrated", "migrated"]


def test_cumulative_blocks_that_cannot_be_separated_are_refused() -> None:
    def rewrite_earlier(source: bytes) -> bytes:
        return b"# header\n" + source if b"object B" in source else source

    text = (
        "<!-- compile: cumulative -->\n```qvr\nobject A : FinSet 2\n```\n\n"
        "<!-- compile: cumulative -->\n```qvr\nobject B : FinSet 3\n```\n"
    )
    with pytest.raises(MigrationError, match="changes an earlier block"):
        migrate_markdown(text, rewrite_earlier, path=REPO_ROOT / "x.md", literate=False)


def test_literate_modules_tangle_unmarked_blocks() -> None:
    text = (
        "```qvr\nobject Axis : FinSet 2\n```\n\nprose\n\n```qvr\nobject B : Axis\n```\n"
    )
    with pytest.raises(MigrationError):
        _migrate(text, literate=False)
    result = _migrate(text, literate=True)
    assert result.text == text.replace("Axis", "Index")
    assert [o.mode for o in result.outcomes] == ["cumulative", "cumulative"]


def test_include_blocks_are_left_to_the_included_file() -> None:
    include = "docs/examples/qiec/language-difficulty.qvr"
    body = f'--8<-- "{include}"\n'
    text = f"```qvr\n{body}```\n"
    blocks = scan_blocks(text, literate=False)
    assert blocks[0].include == include

    def refuse(source: bytes) -> bytes:
        raise MigrationError(f"the included file is not migrated here: {source[:9]!r}")

    result = migrate_markdown(
        text, refuse, path=REPO_ROOT / "docs" / "x.md", literate=False
    )
    assert result.text == text
    assert [o.status for o in result.outcomes] == ["included"]


def test_the_scanner_agrees_with_the_documentation_tests() -> None:
    tested = Counter((path, mode) for path, _i, mode, _s in _collect_qvr_blocks())
    scanned: Counter[tuple[str, str]] = Counter()
    for md in _iter_md_files():
        for block in scan_blocks(md.read_text(), literate=False):
            if block.mode not in ("false", "example"):
                scanned[(str(md.relative_to(REPO_ROOT)), block.mode)] += 1
    assert scanned == tested
    assert sum(tested.values()) > 50


def test_a_real_hop_migrates_markdown_blocks() -> None:
    text = f"Density:\n\n```qvr\n{RELEASED}```\n"
    result = migrate_markdown(
        text,
        compose_migration("v0.71.0", "HEAD"),
        path=REPO_ROOT / "x.md",
        literate=False,
    )
    assert result.text == f"Density:\n\n```qvr\n{MIGRATED}```\n"


def _args(*paths: Path, dry_run: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        check=False,
        roots=None,
        from_ref="v0.71.0",
        to_ref=["HEAD"],
        output=None,
        dry_run=dry_run,
        paths=[str(path) for path in paths],
    )


def test_cli_migrates_markdown_and_reports_fragments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    guide = tmp_path / "docs" / "guide.md"
    guide.parent.mkdir()
    text = (
        f"```qvr\n{RELEASED}```\n\n<!-- compile: false -->\n```qvr\n    return x\n```\n"
    )
    guide.write_text(text)
    literate = tmp_path / "model.qvr.md"
    literate.write_text(f"```qvr\n{RELEASED}```\n")
    (tmp_path / "notes.txt").write_text("not migrated")

    assert migrate_cli.main(_args(tmp_path, dry_run=True)) == 0
    out = capsys.readouterr().out
    assert f"would migrate {guide}" in out
    assert f"would migrate {literate}" in out
    assert f"review {guide}:7: fragment not migrated" in out
    assert guide.read_text() == text

    assert migrate_cli.main(_args(tmp_path)) == 0
    assert guide.read_text() == text.replace(RELEASED, MIGRATED)
    assert literate.read_text() == f"```qvr\n{MIGRATED}```\n"


def test_migration_preserves_the_bytes_of_a_pinned_result_request() -> None:
    directive = (
        "\n📚\n```{qvr-result} result\n"
        '{"experiment":"value","point":[],"run":"'
        + "a"
        * 64
        + '","select":"result.value"}\n'
        "4\n```\n"
    )
    code = "```qvr\nobject Axis : FinSet 2\n```\n"
    assert (
        _migrate(code + directive, literate=True).text
        == code.replace("Axis", "Index") + directive
    )
