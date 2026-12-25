"""``qvr hash`` and ``qvr cache`` end to end."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from quivers.cli import main
from quivers.incremental.store import ArtifactStore
from quivers.qiec.content_hash import content_digest

PROGRAM = """\
object Resp : FinSet 6

define shift(v : Real) : Real !{} =
    return v + 1.0

object Values : Real 1

program model : Resp -> Values
    let level <- sample Normal(loc=0.0, scale=5.0)
    let moved <- shift(level)
    observe y : Resp <- Normal(loc=moved, scale=1.0)
    return y

export model
"""


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["qvr", *arguments])
    return main()


def test_qvr_hash_prints_every_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "model.qvr"
    source.write_text(PROGRAM)
    assert run(monkeypatch, "hash", "--json", str(source)) == 0
    (record,) = json.loads(capsys.readouterr().out)
    kinds = {(item["kind"], item["name"]) for item in record["declarations"]}
    assert {
        ("computation", "shift"),
        ("computation", "model"),
        ("entry", "model"),
    } <= kinds
    assert record["source"]["digest"] == content_digest(PROGRAM.encode())
    assert {item["kind"] for item in record["statements"]} >= {
        "object_decl",
        "program_decl",
    }
    renamed = tmp_path / "renamed.qvr"
    renamed.write_text(PROGRAM.replace("shift", "bump").replace("level", "lvl"))
    assert run(monkeypatch, "hash", "--json", str(renamed)) == 0
    (other,) = json.loads(capsys.readouterr().out)
    assert other["module"] == record["module"]
    assert other["program"] == record["program"]
    assert other["source"]["digest"] != record["source"]["digest"]


def test_qvr_hash_renders_text_and_normal_forms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "model.qvr"
    source.write_text(PROGRAM)
    assert run(monkeypatch, "hash", str(source)) == 0
    text = capsys.readouterr().out
    assert "computation" in text and "shift" in text and "statement" in text
    assert (
        run(monkeypatch, "hash", "--normal-form", "computation:shift", str(source)) == 0
    )
    form = json.loads(capsys.readouterr().out)
    assert '"shift"' not in json.dumps(form)


def test_qvr_hash_reports_a_file_that_does_not_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "broken.qvr"
    source.write_text("program nope : Missing -> Missing\n    return x\n")
    assert run(monkeypatch, "hash", str(source)) == 1
    assert "qvr hash:" in capsys.readouterr().err
    assert run(monkeypatch, "hash", "--normal-form", "nope", str(source)) == 1


def test_qvr_hash_checks_a_file_with_its_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    library, rest = PROGRAM.split("program model", 1)
    (tmp_path / "lib.qvr").write_text(
        library.replace("define shift", "export define shift")
    )
    source = tmp_path / "model.qvr"
    source.write_text(
        "import lib\n\nobject Resp : FinSet 6\n\nprogram model"
        + rest.replace("shift(level)", "lib.shift(level)")
    )
    assert run(monkeypatch, "hash", "--json", str(source)) == 0
    (record,) = json.loads(capsys.readouterr().out)
    names = {item["name"] for item in record["declarations"]}
    assert "model" in names
    assert any(name.endswith("shift") and name != "shift" for name in names)
    (tmp_path / "lib.qvr").write_text(library)
    assert run(monkeypatch, "hash", str(source)) == 1
    assert "shift" in capsys.readouterr().err


def test_qvr_cache_manages_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "cache"
    store = ArtifactStore(directory)
    for name in ("a", "b", "c"):
        store.put("fit", content_digest(name.encode()), b"z" * 100, label=f"fit {name}")
    store.put("run", content_digest(b"r"), b"z" * 10, label="run r")
    assert run(monkeypatch, "cache", "--dir", str(directory), "--json", "info") == 0
    usage = json.loads(capsys.readouterr().out)
    assert usage["entries"] == 4 and usage["size"] == 310
    assert (
        run(monkeypatch, "cache", "--dir", str(directory), "list", "--namespace", "run")
        == 0
    )
    assert "run r" in capsys.readouterr().out
    assert run(monkeypatch, "cache", "--dir", str(directory), "limit", "250") == 0
    assert "evicted 1 entries" in capsys.readouterr().out
    assert ArtifactStore(directory).max_bytes == 250
    assert (
        run(monkeypatch, "cache", "--dir", str(directory), "prune", "--max-size", "120")
        == 0
    )
    capsys.readouterr()
    assert ArtifactStore(directory).usage().size <= 120
    assert run(monkeypatch, "cache", "--dir", str(directory), "clear") == 0
    assert ArtifactStore(directory).entries() == ()
    assert run(monkeypatch, "cache", "--dir", str(directory), "limit", "nonsense") == 1
    assert "not a size" in capsys.readouterr().err


def test_qvr_run_reuses_a_cached_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("QVR_CACHE_DIR", raising=False)
    (tmp_path / ".qvr").mkdir()
    source = tmp_path / "model.qvr"
    source.write_text(PROGRAM)
    arguments = ("run", "--cache", "--seed", "0", "--json", str(source), "shift", "1.5")
    assert run(monkeypatch, *arguments) == 0
    first = json.loads(capsys.readouterr().out)
    assert run(monkeypatch, *arguments) == 0
    second = json.loads(capsys.readouterr().out)
    assert first == second and first["value"] == 2.5
    entries = ArtifactStore(tmp_path / ".qvr" / "cache").entries("run")
    assert len(entries) == 1
    assert (
        run(monkeypatch, "run", "--cache", "--json", str(source), "shift", "1.5") == 1
    )
    assert "without a seed" in capsys.readouterr().out
