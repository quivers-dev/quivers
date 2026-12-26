"""The ``qvr ci`` command line: modes, exit statuses, and argument rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests._fresh_python import fresh_python

from quivers.cli import main

from tests.packages.test_ci import GRAMMARS, _workspace


@pytest.fixture
def grammars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _workspace(tmp_path / "grammars", GRAMMARS)
    monkeypatch.setattr(
        "quivers.packages.ci._published_previous", lambda config: lambda: None
    )
    return root


def test_layout_prints_the_source_checks(
    grammars: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ci", "layout", "--root", str(grammars)]) == 0
    assert json.loads(capsys.readouterr().out) == ["grammar", "categorial", "ccg"]


def test_root_is_found_from_a_member_directory(
    grammars: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(grammars / "packages" / "ccg")
    assert main(["ci", "layout"]) == 0
    assert json.loads(capsys.readouterr().out)[0] == "grammar"


def test_refusal_exits_one(grammars: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = grammars / "packages" / "ccg" / "qvr.toml"
    manifest.write_text(manifest.read_text().replace('name = "ccg"', 'name = "cg"'))
    assert main(["ci", "layout", "--root", str(grammars)]) == 1
    assert "qvr ci: member packages/ccg names its package cg" in capsys.readouterr().err


def test_unknown_member_exits_one(
    grammars: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ci", "source", "--root", str(grammars), "--member", "mg"]) == 1
    assert "not a source check" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments",
    [
        ["ci", "layout", "--member", "ccg"],
        ["ci", "plan"],
        ["ci", "publish"],
        ["ci", "verify", "--plan", "plan.json"],
    ],
)
def test_misused_options_exit_two(grammars: Path, arguments: list[str]) -> None:
    assert main([*arguments, "--root", str(grammars)]) == 2


def test_missing_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ci", "layout", "--root", str(tmp_path)]) == 1
    assert "qvr-ci.toml does not exist" in capsys.readouterr().err


def test_runs_as_python_module(tmp_path: Path) -> None:
    """``python -m quivers.cli`` is how the source checks run ``qvr``."""
    completed = fresh_python(
        "quivers.cli",
        "ci",
        "layout",
        "--root",
        str(tmp_path),
        module=True,
        inputs=(tmp_path,),
    )
    assert completed.returncode == 1
    assert "qvr-ci.toml does not exist" in completed.stderr
