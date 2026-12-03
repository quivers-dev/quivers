"""Corpus gates every grammar change must keep green.

Every ``.qvr`` file in the repository must parse with the current grammar,
without tree-sitter recovery vertices, and no ``.qvr`` file may end a line in
whitespace: the layout scanner rejects it and reports the error on the
following line.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from quivers.cli.migrations._common import parse_validated_source


REPO_ROOT = Path(__file__).resolve().parents[2]
_TRAILING = re.compile(rb"[ \t]+(?=\r?\n|\Z)")


def _qvr_files() -> list[Path]:
    listed = subprocess.run(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "*.qvr",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [
        REPO_ROOT / name
        for name in sorted(listed)
        if not name.startswith("grammars/qvr/vcs/") and (REPO_ROOT / name).is_file()
    ]


QVR_FILES = _qvr_files()


def test_the_corpus_is_found() -> None:
    roots = {path.relative_to(REPO_ROOT).parts[0] for path in QVR_FILES}
    assert {"docs", "tests", "regression.qvr"} <= roots
    assert len(QVR_FILES) >= 300


@pytest.mark.parametrize(
    "path",
    QVR_FILES,
    ids=[str(path.relative_to(REPO_ROOT)) for path in QVR_FILES],
)
def test_qvr_file_parses_with_the_current_grammar(path: Path) -> None:
    parse_validated_source("HEAD", path.read_bytes(), role=str(path))


def test_no_qvr_file_ends_a_line_in_whitespace() -> None:
    offenders: list[str] = []
    for path in QVR_FILES:
        source = path.read_bytes()
        for match in _TRAILING.finditer(source):
            line = source.count(b"\n", 0, match.start()) + 1
            offenders.append(f"{path.relative_to(REPO_ROOT)}:{line}")
    assert not offenders, "trailing whitespace at " + ", ".join(offenders)
