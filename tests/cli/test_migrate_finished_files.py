"""``qvr migrate`` reports success only for files the target reads.

Each case writes real source, runs the command, and reads its exit status,
its report and the files it leaves.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from quivers.cli import migrate as migrate_cli
from quivers.cli.migrations._finished import checking_results
from quivers.cli.migrations._readings import reads_as_compiler
from quivers.cli.migrations._unit import (
    CheckedFile,
    FileMigrationError,
    MigrationUnit,
    UnitMigration,
)
from quivers.dsl import load
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.literate.documents import compile_unit, document_units

_LIBRARY = """object Row : FinSet 3

program place : Row -> Row
    let k <- sample Poisson(rate=2.0)
    return k

export place
"""
"""Released source: its codomain is not a space of the integer it returns."""

_CLIENT = """import counts as C

object One : FinSet 1

program scored : One -> Real 1
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x

export scored
"""

_INVALID = """object One : FinSet 1

program scored : One -> Real 1
    let x <- sample Normal(loc=0.0, scale=1.0) [learnable=true]
    return x

export scored
"""
"""Source no release checks: a sample step has no such option."""


def _command(*paths: Path, dry_run: bool = False) -> argparse.Namespace:
    """The arguments of a migration from the release before the current one."""
    return argparse.Namespace(
        paths=[str(path) for path in paths],
        from_ref="v0.98.0",
        to_ref=["HEAD"],
        roots=None,
        output=None,
        dry_run=dry_run,
        check=False,
    )


def _pair(folder: Path) -> tuple[Path, Path]:
    """A library and a file that imports it, written in one folder."""
    library, client = folder / "counts.qvr", folder / "client.qvr"
    library.write_text(_LIBRARY, encoding="utf-8")
    client.write_text(_CLIENT, encoding="utf-8")
    return library, client


def test_an_import_outside_the_run_is_named_with_its_remedy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library, client = _pair(tmp_path)
    with pytest.raises(QiecDiagnosticError) as refusal:
        load(str(client))
    assert migrate_cli.main(_command(client)) == 1
    report = capsys.readouterr().err
    assert f"{library}:{refusal.value.line}:{refusal.value.column + 1}: error: " in (
        report
    )
    assert "was not part of this run" in report
    assert f"migrate `{library}` and `{client}` together, in one run" in report
    assert "refuses 1 of 1 file(s)" in report
    assert library.read_text(encoding="utf-8") == _LIBRARY


def test_the_remedy_works(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    library, client = _pair(tmp_path)
    assert migrate_cli.main(_command(library, client)) == 0
    assert "refuses" not in capsys.readouterr().err
    assert library.read_text(encoding="utf-8") == _LIBRARY.replace(
        "Row -> Row", "Row -> Int"
    )
    assert client.read_text(encoding="utf-8") == _CLIENT
    load(str(library))
    load(str(client))


def test_a_file_no_release_checks_is_reported_at_its_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, sound = tmp_path / "scored.qvr", tmp_path / "sound.qvr"
    source.write_text(_INVALID, encoding="utf-8")
    sound.write_text(_LIBRARY, encoding="utf-8")
    assert migrate_cli.main(_command(source, sound)) == 1
    report = capsys.readouterr().err
    assert f"{source}:4:" in report
    assert "unknown option 'learnable'" in report
    assert "refuses 1 of 2 file(s)" in report
    assert "Row -> Int" in sound.read_text(encoding="utf-8")


def test_a_dry_run_reports_the_refusal_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _library, client = _pair(tmp_path)
    assert migrate_cli.main(_command(client, dry_run=True)) == 1
    assert "refuses 1 of 1 file(s)" in capsys.readouterr().err
    assert client.read_text(encoding="utf-8") == _CLIENT


def test_an_import_the_run_migrated_has_no_remedy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library, client = tmp_path / "counts.qvr", tmp_path / "client.qvr"
    library.write_text(_INVALID, encoding="utf-8")
    client.write_text(_CLIENT, encoding="utf-8")
    assert migrate_cli.main(_command(library, client)) == 1
    report = capsys.readouterr().err
    assert f"`{client}` imports this file, and the target refuses it: " in report
    assert "together" not in report
    assert "refuses 2 of 2 file(s)" in report


def test_a_document_s_unchecked_block_is_not_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    page = tmp_path / "page.md"
    page.write_text(
        f"A fragment.\n\n<!-- compile: false -->\n```qvr\n{_INVALID}```\n",
        encoding="utf-8",
    )
    assert migrate_cli.main(_command(page)) == 0
    assert "refuses" not in capsys.readouterr().err


def test_a_document_s_checked_block_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    page = tmp_path / "page.md"
    page.write_text(f"A module.\n\n```qvr\n{_INVALID}```\n", encoding="utf-8")
    assert migrate_cli.main(_command(page)) == 1
    assert "unknown option 'learnable'" in capsys.readouterr().err


def test_the_last_check_of_a_file_is_not_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No text is checked twice under the compiler's own reading."""
    source = tmp_path / "counts.qvr"
    source.write_text(_LIBRARY, encoding="utf-8")
    seen: list[tuple[str | None, bytes]] = []
    check = MigrationUnit._check

    def counted(self: MigrationUnit, path: str) -> CheckedFile:
        (text,) = (item.source for item in self.files if item.path == path)
        seen.append((self.revision, text))
        return check(self, path)

    monkeypatch.setattr(MigrationUnit, "_check", counted)
    assert migrate_cli.main(_command(source)) == 0
    read = [text for revision, text in seen if reads_as_compiler(revision)]
    assert source.read_bytes() in read
    assert len(read) == len(set(read))


_NORMALIZED = b"""define one() : Real !{} =
    return normalize(1)
"""
"""Source the compiler refuses, at a place, with the code ``qiec-primitive``."""


def _unchanged(unit: MigrationUnit) -> UnitMigration:
    """A migration with nothing to rewrite."""
    return UnitMigration(files=unit.files)


def test_a_refusal_a_row_handles_stops_the_migration() -> None:
    """The code of the refusal decides between a stop and a report."""
    unit = MigrationUnit.of((("one.qvr", _NORMALIZED),))
    (note,) = checking_results(_unchanged, frozenset({"qiec-axis"}))(unit).notes
    assert (note.path, note.line, note.refuses) == ("one.qvr", 2, "one.qvr")
    with pytest.raises(FileMigrationError, match="has no rewrite for") as refusal:
        checking_results(_unchanged, frozenset({"qiec-primitive"}))(unit)
    assert refusal.value.path == "one.qvr"
    assert f"line {note.line}, column {note.column}: " in str(refusal.value)


def test_every_refused_file_of_a_unit_is_named() -> None:
    unit = MigrationUnit.of((("a.qvr", _NORMALIZED), ("b.qvr", _NORMALIZED)))
    with pytest.raises(FileMigrationError) as refusal:
        checking_results(_unchanged, frozenset({"qiec-primitive"}))(unit)
    assert [item.path for item in refusal.value.each()] == ["a.qvr", "b.qvr"]


def test_a_library_migrated_alone_leaves_its_client_to_the_client_s_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library, client = _pair(tmp_path)
    assert migrate_cli.main(_command(library)) == 0
    assert "Row -> Int" in library.read_text(encoding="utf-8")
    assert migrate_cli.main(_command(client)) == 0
    assert "refuses" not in capsys.readouterr().err
    load(str(client))


_FAMILY = """object Tick : {step}
object Mark : {odd, even}
relation chain[k : Nat] [algebra=markov]
    input Tick
    output Mark
    state at[i : 0..k]
    initial at[0] [weight=1.0]
    final at[k - 1] [weight=1.0]
    for i : 0..k when i + 1 < k
        arc at[i] -> at[i + 1] [labels=(step, odd), weight=1.0]
relation three = chain[3]

"""
"""A relation with parameters, which only the current surface writes."""


def test_a_file_that_mixes_the_surfaces_is_reported_as_not_rewritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A new construct beside an old codomain: no hop reads the file."""
    source = tmp_path / "mixed.qvr"
    source.write_text(_FAMILY + _LIBRARY, encoding="utf-8")
    with pytest.raises(QiecDiagnosticError) as refusal:
        load(str(source))
    assert migrate_cli.main(_command(source)) == 1
    report = capsys.readouterr().err
    place = f"{source}:{refusal.value.line}:{refusal.value.column + 1}: error: "
    assert f"{place}the target refuses the file: " in report
    assert "parses only at the target, so it was not rewritten" in report
    assert "refuses 1 of 1 file(s)" in report
    assert source.read_text(encoding="utf-8") == _FAMILY + _LIBRARY


def test_a_file_already_written_for_the_target_is_a_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "current.qvr"
    text = _FAMILY + _LIBRARY.replace("Row -> Row", "Row -> Int")
    source.write_text(text, encoding="utf-8")
    assert migrate_cli.main(_command(source)) == 0
    assert "refuses" not in capsys.readouterr().err
    assert source.read_text(encoding="utf-8") == text


_TABLE_PAGE = """A relation that reads its entries from a table beside the page.

```qvr
object Sigma : {{a, b}}
relation pieces [algebra=markov] from "data/{table}"
    output Sigma
    entries [words=(piece), weight=count, normalize=true]
```
"""


def _page_with_a_table(folder: Path, table: str) -> Path:
    """Write a page that reads ``data/TABLE``, and the table ``pieces.tsv``."""
    (folder / "data").mkdir()
    (folder / "data/pieces.tsv").write_text(
        "piece\tcount\na b\t3\nb\t1\n", encoding="utf-8"
    )
    page = folder / "page.qvr.md"
    page.write_text(_TABLE_PAGE.format(table=table), encoding="utf-8")
    return page


def test_a_document_s_block_reads_a_path_relative_to_the_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    page = _page_with_a_table(tmp_path, "pieces.tsv")
    for unit in document_units(page):
        compile_unit(unit)
    assert migrate_cli.main(_command(page)) == 0
    assert "refuses" not in capsys.readouterr().err


def test_a_document_s_block_that_reads_a_missing_table_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    page = _page_with_a_table(tmp_path, "gone.tsv")
    assert migrate_cli.main(_command(page)) == 1
    report = capsys.readouterr().err
    assert "cannot read 'data/gone.tsv'" in report
    assert "refuses 1 of 1 file(s)" in report
