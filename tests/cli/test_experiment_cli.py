"""``qvr experiment`` runs, hashes, checks, and exports experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from quivers.cli import experiment as experiment_cli
from quivers.experiments import plan_experiment

from tests.experiments._support import pin_of, write_program


def _args(action: str, target: str, **extra: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "experiment_cmd": action,
        "target": target,
        "root": None,
        "json": False,
        "rerun": False,
        "export": None,
        "write_reference": None,
        "to": None,
    }
    values.update(extra)
    return argparse.Namespace(**values)


def test_hash_prints_the_experiment_and_point_hashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = write_program(tmp_path)
    plan = plan_experiment(module, "forward")
    assert experiment_cli.main(_args("hash", f"{module}:forward", json=True)) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["hash"] == plan.hash
    assert [point["hash"] for point in printed["points"]] == [
        point.hash for point in plan.points
    ]


def test_run_computes_then_reads_stored_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = write_program(tmp_path)
    assert experiment_cli.main(_args("run", f"{module}:tripled")) == 0
    first = capsys.readouterr().out
    assert ": computed" in first and "value = 12" in first
    assert experiment_cli.main(_args("run", f"{module}:tripled")) == 0
    assert ": stored" in capsys.readouterr().out


def test_run_refuses_a_changed_data_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = write_program(tmp_path)
    (tmp_path / "y.json").write_text("[0.0, 0.0, 0.0, 0.0]\n")
    assert experiment_cli.main(_args("run", f"{module}:forward")) == 1
    error = capsys.readouterr().err
    assert "error[experiment-data-pin]" in error
    assert f"{module}:13:4" in error


def test_lock_workflow_uses_current_content_and_preserves_existing_pins(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = write_program(tmp_path)
    data = tmp_path / "y.json"
    inline = pin_of(data)
    plan = plan_experiment(module, "forward")
    module.write_text(module.read_text().replace(f" {inline}", ""))
    target = f"{module}:forward"

    assert plan_experiment(module, "forward").hash == plan.hash
    assert experiment_cli.main(_args("hash", target, locked=True)) == 1
    assert "run qvr experiment lock" in capsys.readouterr().err
    assert experiment_cli.main(_args("lock", target, update=False)) == 0
    lock = tmp_path / "qvr.experiments.lock"
    original = lock.read_bytes()
    assert json.loads(original)["inputs"][0]["reader"] == ".json"
    assert experiment_cli.main(_args("lock", target, update=False)) == 0
    assert lock.read_bytes() == original

    assert experiment_cli.main(_args("run", target, locked=True)) == 0
    capsys.readouterr()
    assert experiment_cli.main(_args("run", target, locked=True)) == 0
    assert ": stored" in capsys.readouterr().out
    data.write_text("[0, 0, 0, 0]")
    assert experiment_cli.main(_args("run", target, locked=True)) == 1
    assert "not the pinned" in capsys.readouterr().err
    assert experiment_cli.main(_args("lock", target, update=False)) == 1
    assert lock.read_bytes() == original
    assert experiment_cli.main(_args("lock", target, update=True)) == 0
    assert plan_experiment(module, "forward", locked=True).hash != plan.hash
    assert experiment_cli.main(_args("run", target, locked=True)) == 0


def test_check_writes_a_reference_then_compares_with_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = write_program(tmp_path)
    module.write_text(
        module.read_text().replace(
            "    seed 1\n",
            '    seed 1\n    reference "ref.json"\n    tolerance value = 0\n',
        )
    )
    reference = tmp_path / "ref.json"
    target = f"{module}:tripled"
    assert (
        experiment_cli.main(_args("check", target, write_reference=str(reference))) == 0
    )
    clause = capsys.readouterr().out.strip()
    assert clause == f'reference "{reference}" {pin_of(reference)}'
    assert experiment_cli.main(_args("check", target, locked=True)) == 0
    assert capsys.readouterr().out.startswith("ok")
    reference.write_text(reference.read_text().replace('"value": 12', '"value": 13'))
    assert experiment_cli.main(_args("check", target)) == 1
    assert "not the pinned" in capsys.readouterr().err
    assert experiment_cli.main(_args("lock", target, update=True)) == 0
    capsys.readouterr()
    assert experiment_cli.main(_args("check", target)) == 1
    assert "FAIL" in capsys.readouterr().out


def test_export_writes_a_crate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = write_program(tmp_path)
    crate = tmp_path / "crate"
    assert experiment_cli.main(_args("export", f"{module}:forward", to=str(crate))) == 0
    assert capsys.readouterr().out.strip() == str(crate / "ro-crate-metadata.json")
    assert len(list((crate / "runs").iterdir())) == 3


def test_an_unknown_experiment_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = write_program(tmp_path)
    assert experiment_cli.main(_args("run", f"{module}:nothing")) == 1
    assert "declares forward, tripled" in capsys.readouterr().err
