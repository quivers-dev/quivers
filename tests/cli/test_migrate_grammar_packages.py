"""Opt-in rewrites for users who have added the standalone grammar packages."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.cli.migrations import MigrationError
from quivers.cli.migrations._grammar_packages import migrate_grammar_imports


def test_migration_rewrites_paths_without_rewriting_prose_or_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "chapter.qvr.md"
    source = (
        "Use std.grammar.ccg.\n\n```qvr\n"
        "import std.grammar.ccg (Application, Category)\n"
        "import std.grammar.ccg.semantics as M\n"
        "import std.grammar.lambek\n"
        "open std.grammar.lambek\n"
        "# std.grammar.ccg\n"
        'define label() : String !{} =\n    return "std.grammar.ccg"\n'
        "deduction signature Local\n    extends std.grammar.lambek.Lambek\n```\n"
    )
    path.write_text(source)
    args = ["qvr", "migrate", "--grammar-packages", str(path)]
    monkeypatch.setattr(sys, "argv", [*args, "--dry-run"])
    assert main() == 0
    assert path.read_text() == source
    monkeypatch.setattr(sys, "argv", args)
    assert main() == 0
    expected = source.replace("import std.grammar.ccg (", "import categorial (")
    expected = expected.replace(
        "import std.grammar.ccg.semantics", "import ccg.semantics"
    )
    expected = expected.replace("std.grammar.lambek", "tlg")
    assert path.read_text() == expected


def test_migration_rejects_a_conflicting_import_binding() -> None:
    with pytest.raises(MigrationError, match="already bound"):
        migrate_grammar_imports(b"import models as ccg\nimport std.grammar.ccg\n")


def test_migrating_a_directory_leaves_cached_releases_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached = tmp_path / ".qvr/packages/src/library/lib.qvr.md"
    cached.parent.mkdir(parents=True)
    local = tmp_path / "chapter.qvr.md"
    original = "```qvr\nimport std.grammar.lambek as L\n```\n"
    for path in (cached, local):
        path.write_text(original)
    monkeypatch.setattr(
        sys, "argv", ["qvr", "migrate", "--grammar-packages", str(tmp_path)]
    )
    assert main() == 0
    assert local.read_text() == original.replace("std.grammar.lambek", "tlg")
    assert cached.read_text() == original
