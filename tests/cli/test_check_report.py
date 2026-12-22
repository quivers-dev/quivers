"""``qvr check`` reports each target by its own result."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import main as check_main

BROKEN = """family Tree : Type
    constructor Leaf : Tree

deriving (Missing) for Tree

export define one() : Int !{} =
    return 1
"""

IMPORTER = """import lib.broken as B

export define two() : Int !{} =
    B.one()
"""

CLEAN = """export define three() : Int !{} =
    return 3
"""


def _write(root: Path) -> None:
    (root / "lib").mkdir()
    (root / "lib" / "broken.qvr").write_text(BROKEN)
    (root / "lib" / "importer.qvr").write_text(IMPORTER)
    (root / "lib" / "clean.qvr").write_text(CLEAN)


def test_a_target_whose_import_fails_is_not_reported_ok(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path)
    status = check_main(["lib.clean", "lib.importer"], roots=(tmp_path,))
    out, err = capsys.readouterr()
    assert status == 1
    assert out.splitlines() == ["OK lib.clean"]
    assert "broken.qvr:4:10: error[qiec-meta]" in err
    assert "no meta computation is named 'Missing'" in err
    assert "1 error(s) across 2 file(s)" in err


def test_a_clean_target_is_reported_ok(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path)
    assert check_main(["lib.clean"], roots=(tmp_path,)) == 0
    out, err = capsys.readouterr()
    assert out.splitlines() == ["OK lib.clean"]
    assert err == ""
