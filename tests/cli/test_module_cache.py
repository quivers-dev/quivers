"""`qvr run` keeps the checked module in the project cache.

A second run of an unchanged module reads the checked module instead of
checking the graph again. The entry is keyed by the root file's path and
bytes, the ``--root`` directories, and the engine identity, and it lists
every other file the check read with its digest: an edit to the root, to
an imported module, or to a relation's table, and another engine, each
check again; a corrupt entry is discarded.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import quivers.cli.run as run_command
from quivers.cli import main
from quivers.cli._module_cache import NAMESPACE
from quivers.incremental import ArtifactStore

ROOT = """import std.strings as S
import lib.words as W

export define score(text : String) : Real !{} =
    let lim <- S.limits()
    let w <- W.tokens.weight(W.tokens.tape0(text), {}, lim)
    let b <- W.bonus()
    return w + b
"""

WORDS = """object Phones : {p, a, t}

export relation tokens [algebra=markov] from "vocab.tsv"
    output Phones
    entries [words=(piece), weight=p]

export define bonus() : Real !{} =
    return 0.5
"""


def _project(tmp_path: Path) -> Path:
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "words.qvr").write_text(WORDS, encoding="utf-8")
    (tmp_path / "lib" / "vocab.tsv").write_text("piece\tp\np a\t0.25\n")
    module = tmp_path / "model.qvr"
    module.write_text(ROOT, encoding="utf-8")
    return module


@pytest.fixture
def checks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Count the runs that check the module graph."""
    counted: list[str] = []
    interpret = run_command.interpret_target

    def counting(*args: object, **kwargs: object) -> object:
        counted.append("check")
        return interpret(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(run_command, "interpret_target", counting)
    return counted


def _score(module: Path, capsys: pytest.CaptureFixture[str]) -> str:
    capsys.readouterr()
    assert (
        main(["run", str(module), "score", '"pa"', "--root", str(module.parent)]) == 0
    )
    return capsys.readouterr().out


def test_an_unchanged_module_is_run_from_the_cache(tmp_path, capsys, checks):
    module = _project(tmp_path)
    assert "score = 0.75" in _score(module, capsys)
    assert checks == ["check"]
    assert "score = 0.75" in _score(module, capsys)
    assert checks == ["check"]
    store = ArtifactStore(tmp_path / ".qvr" / "cache")
    assert len(store.entries(NAMESPACE)) == 1


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        ("root", "score = 1.75"),
        ("import", "score = 1.25"),
        ("table", "score = 1.0"),
    ],
)
def test_an_edit_to_any_file_the_check_read_checks_again(
    tmp_path, capsys, checks, edit, expected
):
    module = _project(tmp_path)
    _score(module, capsys)
    if edit == "root":
        module.write_text(ROOT.replace("return w + b", "return w + b + 1.0"))
    elif edit == "import":
        (tmp_path / "lib" / "words.qvr").write_text(WORDS.replace("0.5", "1.0"))
    else:
        (tmp_path / "lib" / "vocab.tsv").write_text("piece\tp\np a\t0.5\n")
    assert expected in _score(module, capsys)
    assert checks == ["check", "check"]
    # and the new entry serves the next run
    assert expected in _score(module, capsys)
    assert checks == ["check", "check"]


def test_another_engine_checks_again(tmp_path, capsys, checks, monkeypatch):
    module = _project(tmp_path)
    _score(module, capsys)
    import quivers.cli._project_cache as project

    monkeypatch.setattr(project, "engine_identity", lambda: "0" * 64)
    assert "score = 0.75" in _score(module, capsys)
    assert checks == ["check", "check"]


def test_a_corrupt_entry_is_discarded(tmp_path, capsys, checks):
    module = _project(tmp_path)
    _score(module, capsys)
    store = ArtifactStore(tmp_path / ".qvr" / "cache")
    (entry,) = store.entries(NAMESPACE)
    payload = store.payload_path(NAMESPACE, entry.key)
    assert payload is not None
    payload.write_bytes(b"not a checked module")
    assert "score = 0.75" in _score(module, capsys)
    assert checks == ["check", "check"]
    assert "score = 0.75" in _score(module, capsys)
    assert checks == ["check", "check"]
