"""`qvr run` keeps the checked module in the project cache.

A second run of an unchanged module reads the checked module instead of
checking the graph again. The entry is keyed by the root file's path and
bytes, the ``--root`` directories, and the engine identity, and it lists
every other file the check read with its digest: an edit to the root, to
an imported module, or to a relation's table, and another engine, each
check again; a corrupt entry is discarded. Entries are signed with a key
in the user's configuration directory: an unsigned entry, or one signed
with another user's key, is never unpickled and is rebuilt.
"""

from __future__ import annotations

import pickle
import stat
from collections.abc import Callable
from pathlib import Path

import pytest

import quivers.cli.run as run_command
from quivers.cli import main
from quivers.cli._module_cache import MODEL_NAMESPACE, NAMESPACE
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


class _Planted:
    """A pickle that touches a file when it is unpickled."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[Callable[..., None], tuple[Path]]:
        return Path.touch, (self.marker,)


def _signed(store: ArtifactStore, namespace: str) -> list[bool]:
    signed = []
    for entry in store.entries(namespace):
        payload = store.get(namespace, entry.key)
        assert payload is not None
        signed.append(payload.startswith(b"qvr-signed-1\n"))
    return signed


def test_an_unsigned_entry_is_never_unpickled_and_is_rebuilt(tmp_path, capsys, checks):
    module = _project(tmp_path)
    _score(module, capsys)
    store = ArtifactStore(tmp_path / ".qvr" / "cache")
    (entry,) = store.entries(NAMESPACE)
    marker = tmp_path / "unpickled"
    store.put(NAMESPACE, entry.key, pickle.dumps(_Planted(marker)), label="planted")
    assert "score = 0.75" in _score(module, capsys)
    assert checks == ["check", "check"]
    assert not marker.exists()
    assert _signed(store, NAMESPACE) == [True]
    assert "score = 0.75" in _score(module, capsys)
    assert checks == ["check", "check"]


def test_an_entry_signed_with_another_key_is_rebuilt(
    tmp_path, capsys, checks, monkeypatch
):
    module = _project(tmp_path)
    mine = tmp_path / "mine"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(mine))
    _score(module, capsys)
    key = mine / "quivers" / "cache-key"
    assert len(key.read_bytes()) == 32
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    # another user's cache, as in a project copied from elsewhere
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "theirs"))
    assert "score = 0.75" in _score(module, capsys)
    assert checks == ["check", "check"]
    monkeypatch.setenv("XDG_CONFIG_HOME", str(mine))
    assert "score = 0.75" in _score(module, capsys)
    assert checks == ["check", "check", "check"]
    assert "score = 0.75" in _score(module, capsys)
    assert checks == ["check", "check", "check"]


def test_a_malformed_signing_key_is_reported(tmp_path, capsys, monkeypatch):
    module = _project(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    key = tmp_path / "config" / "quivers" / "cache-key"
    key.parent.mkdir(parents=True)
    key.write_bytes(b"short")
    capsys.readouterr()
    assert main(["run", str(module), "score", '"pa"']) != 0
    assert "holds 5 bytes, not 32" in capsys.readouterr().err


FIT = """import std.strings as S

object Phones : {p, a, t}
object Item : FinSet 1
object Out : Real 1

relation tokens [algebra=markov] from "vocab.tsv"
    output Phones
    entries [words=(piece), weight=p]

define score(text : String) : Real !{} =
    let lim <- S.limits()
    tokens.weight(tokens.tape0(text), {}, lim)

export program draw(text : String, y : Real) : Item -> Out
    let w <- score(text)
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b * w
    observe y <- Normal(loc=mu, scale=1.0)
    return b

experiment fitted
    program draw
    fix text = "pa"
    fix y = 0.5
    infer svi(steps = 3)
    seed 1
"""


def _summary(output: str) -> list[str]:
    return [line for line in output.splitlines() if "mean" in line]


def test_a_rerun_of_a_fit_with_a_fixed_observation_reads_its_stored_fit(
    tmp_path, capsys
):
    # the second run finds the fit in the store and reloads it, which replays
    # the fixed observation `y` through the run's own conditioning
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "vocab.tsv").write_text("piece\tp\np a\t0.25\n")
    module = tmp_path / "fit.qvr"
    module.write_text(FIT, encoding="utf-8")
    outputs = []
    for _ in range(3):
        capsys.readouterr()
        assert main(["experiment", "run", f"{module}:fitted", "--rerun"]) == 0
        outputs.append(capsys.readouterr().out)
    assert _summary(outputs[0])
    assert _summary(outputs[0]) == _summary(outputs[1]) == _summary(outputs[2])


def test_a_fit_reads_its_checked_modules_from_the_cache(tmp_path, capsys, monkeypatch):
    import quivers.experiments.plan as plan
    import quivers.modeling.model as model

    lowered: list[str] = []
    lower = model._lower_qvr_with_companions

    def counting(*args: object, **kwargs: object) -> object:
        lowered.append("model")
        return lower(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(model, "_lower_qvr_with_companions", counting)
    compiled: list[str] = []
    compiler = plan.Compiler

    class Counting(compiler):  # type: ignore[misc, valid-type]
        def __init__(self, *args: object, **kwargs: object) -> None:
            compiled.append("plan")
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(plan, "Compiler", Counting)
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "vocab.tsv").write_text("piece\tp\np a\t0.25\n")
    module = tmp_path / "fit.qvr"
    module.write_text(FIT, encoding="utf-8")
    outputs = []
    for _ in range(2):
        capsys.readouterr()
        assert main(["experiment", "run", f"{module}:fitted"]) == 0
        outputs.append(capsys.readouterr().out)
    # the second fit checks neither the planned module nor the fit's
    assert (lowered, compiled) == (["model"], ["plan"])
    store = ArtifactStore(tmp_path / ".qvr" / "cache")
    assert _signed(store, NAMESPACE) == [True]
    assert _signed(store, MODEL_NAMESPACE) == [True]
    assert _summary(outputs[0]) == _summary(outputs[1])
    # a changed table checks both again
    (tmp_path / "vocab.tsv").write_text("piece\tp\np a\t0.5\n")
    assert main(["experiment", "run", f"{module}:fitted"]) == 0
    assert (lowered, compiled) == (["model", "model"], ["plan", "plan"])
