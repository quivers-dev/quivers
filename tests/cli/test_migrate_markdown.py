"""``qvr migrate`` rewrites the fenced QVR blocks of Markdown files."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from quivers.cli import migrate as migrate_cli
from quivers.cli._markdown_migration import migrate_markdown, scan_blocks
from quivers.cli.migrations import MigrationError, compose_migration
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop_97_98
from quivers.cli.migrations._unit import MigrationUnit
from tests.test_doc_blocks import _collect_qvr_blocks, _iter_md_files


def _no_package(files: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    """A page here has no ``compile: file`` blocks to migrate together."""
    raise AssertionError(f"unexpected package files {files!r}")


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
    return migrate_markdown(
        text,
        _rename_declared,
        path=path,
        literate=literate,
        migrate_package=_no_package,
    )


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


def test_cumulative_blocks_migrate_once_as_the_module_they_tangle_into() -> None:
    seen: list[bytes] = []

    def header_for_b(source: bytes) -> bytes:
        seen.append(source)
        return b"# header\n" + source if b"object B" in source else source

    text = (
        "<!-- compile: cumulative -->\n```qvr\nobject A : FinSet 2\n```\n\n"
        "<!-- compile: cumulative -->\n```qvr\nobject B : FinSet 3\n```\n\n"
        "<!-- compile: cumulative -->\n```qvr\n```\n\n"
        "<!-- compile: cumulative -->\n```qvr\nobject C : FinSet 4\n```\n"
    )
    result = migrate_markdown(
        text,
        header_for_b,
        path=REPO_ROOT / "x.md",
        literate=False,
        migrate_package=_no_package,
    )
    boundary = "# qvr migrate: the boundary of a cumulative block\n"
    assert seen == [
        (
            "object A : FinSet 2\n"
            + boundary
            + "object B : FinSet 3\n"
            + boundary
            + boundary
            + "object C : FinSet 4\n"
        ).encode()
    ]
    assert result.text == text.replace("```qvr\nobject A", "```qvr\n# header\nobject A")
    assert [o.status for o in result.outcomes] == [
        "migrated",
        "unchanged",
        "unchanged",
        "unchanged",
    ]


def test_a_boundary_the_blocks_spell_is_numbered_past_them() -> None:
    seen: list[bytes] = []

    def identity(source: bytes) -> bytes:
        seen.append(source)
        return source

    spelled = "# qvr migrate: the boundary of a cumulative block 2\n"
    text = (
        "<!-- compile: cumulative -->\n```qvr\n"
        + spelled
        + "object A : FinSet 2\n```\n\n"
        "<!-- compile: cumulative -->\n```qvr\nobject B : FinSet 3\n```\n"
    )
    result = migrate_markdown(
        text,
        identity,
        path=REPO_ROOT / "x.md",
        literate=False,
        migrate_package=_no_package,
    )
    assert seen == [
        (
            spelled + "object A : FinSet 2\n"
            "# qvr migrate: the boundary of a cumulative block 3\nobject B : FinSet 3\n"
        ).encode()
    ]
    assert result.text == text


@pytest.mark.parametrize(
    "rewrite",
    (
        lambda source: source.replace(b"block\nobject B", b"block object B"),
        lambda source: source.replace(b"# qvr migrate", b"# qvr migrated"),
        lambda source: source + b"# qvr migrate: the boundary of a cumulative block\n",
        lambda source: source.replace(
            b"FinSet 3", b"FinSet 3 # qvr migrate: the boundary of a cumulative block"
        ),
    ),
    ids=("joined", "respelled", "added", "glued"),
)
def test_cumulative_blocks_that_cannot_be_separated_are_refused(
    rewrite: Callable[[bytes], bytes],
) -> None:
    text = (
        "<!-- compile: cumulative -->\n```qvr\nobject A : FinSet 2\n```\n\n"
        "<!-- compile: cumulative -->\n```qvr\nobject B : FinSet 3\n```\n"
    )
    with pytest.raises(MigrationError) as raised:
        migrate_markdown(
            text,
            rewrite,
            path=REPO_ROOT / "x.md",
            literate=False,
            migrate_package=_no_package,
        )
    assert str(raised.value) == (
        "cumulative blocks at lines 2, 7: migrating the module they tangle into "
        "rewrites a boundary between two of them, so the blocks cannot be "
        "separated; merge them or mark them standalone"
    )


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
        text,
        refuse,
        path=REPO_ROOT / "docs" / "x.md",
        literate=False,
        migrate_package=_no_package,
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
        migrate_package=_no_package,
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


_PACKAGE_PAGE = """\
<!-- compile: file sigs.qvr -->
```qvr
export object Item : {a, b, c}
```

<!-- compile: file models/main.qvr -->
```qvr
import sigs as S

define total(m : Real[Fin 2, S.Item]) : Real !{} =
    return 0.0
```
"""


def test_file_blocks_migrate_together_at_their_package_paths(tmp_path: Path) -> None:
    """The model block reads the item axis the signature block declares."""
    seen: list[tuple[tuple[str, str], ...]] = []

    def package(files: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
        seen.append(files)
        unit = MigrationUnit.of(
            (
                (str(tmp_path / "page.md#files" / name), body.encode("utf-8"))
                for name, body in files
            ),
            roots=(str(tmp_path / "page.md#files"),),
        )
        result = hop_97_98.migrate_unit(unit)
        return tuple(item.source.decode("utf-8") for item in result.files)

    result = migrate_markdown(
        _PACKAGE_PAGE,
        _refuse_standalone,
        path=tmp_path / "page.md",
        literate=False,
        migrate_package=package,
    )
    assert [names for names, _ in seen[0]] == ["sigs.qvr", "models/main.qvr"]
    assert len(seen) == 1
    assert "define total(m : Real[S.Item, Fin 2]) : Real !{} =" in result.text
    assert [(item.line, item.status) for item in result.outcomes] == [
        (2, "unchanged"),
        (7, "migrated"),
    ]


def test_two_file_blocks_at_one_path_are_refused(tmp_path: Path) -> None:
    text = _PACKAGE_PAGE.replace("file models/main.qvr", "file sigs.qvr")
    with pytest.raises(MigrationError, match="name one package path twice: sigs.qvr"):
        migrate_markdown(
            text,
            _refuse_standalone,
            path=tmp_path / "page.md",
            literate=False,
            migrate_package=lambda files: tuple(body for _, body in files),
        )


def _refuse_standalone(source: bytes) -> bytes:
    """A page of file blocks has no standalone block to migrate."""
    raise AssertionError(f"unexpected standalone block {source!r}")
