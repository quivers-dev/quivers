"""Experiment data read from the ``[data]`` table of the experiment's package.

``data NAME <- dependency "DATUM"`` binds the content ``qvr.lock`` pins for an
entry of the nearest ``qvr.toml``. The binding hashes as a file binding of the
same content does, ``qvr.experiments.lock`` records the dependency and its
pin, and every way the dependency can be missing, unpinned, or moved under its
pin is refused at the clause.
"""

from __future__ import annotations

import json
from pathlib import Path

import didactic.api as dx
import pytest

from quivers.dsl.ast_nodes.experiments import (
    ContentPin,
    ExperimentDataDependency,
    ExperimentDataFile,
)
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import parse
from quivers.experiments import (
    ExperimentError,
    lock_experiment,
    plan_experiment,
    run_experiment,
    write_crate,
)
from quivers.experiments._lockfile import LockedInput
from quivers.packages.workspace import Workspace

from tests.experiments._support import DATA, at, store_of
from tests.packages._support import LIBRARY, package_manifest, write_package

MODEL = """object Obs : FinSet 4

export program regression(scale : Real) : Obs -> Real 1
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

experiment forward
    program regression
    data y <- {source}
    infer sample
    seed 3
    fix scale = 1.0
"""
"""A module beside package ``study`` whose experiment reads ``y``."""

DEPENDENCY = 'dependency "responses"'


def _study(root: Path, *, data: str = DATA, lock: bool = True) -> Path:
    """Write package ``study`` with data ``responses`` and a module beside it.

    Parameters
    ----------
    root : Path
        The package directory.
    data : str
        The content of ``data/y.json``.
    lock : bool
        Whether to write ``qvr.lock``.

    Returns
    -------
    Path
        The module declaring experiment ``forward``.
    """
    write_package(
        root,
        package_manifest(
            "study",
            "0.1.0",
            extra='[data]\nresponses = { path = "data/y.json" }\n',
        ),
        {"study.lib": LIBRARY.format(value=0.0)},
    )
    (root / ".qvr").mkdir(exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "y.json").write_text(data)
    if lock:
        Workspace(root).lock()
    module = root / "model.qvr"
    module.write_text(MODEL.format(source=DEPENDENCY))
    return module


def _lock_entries(root: Path) -> list[dict[str, str | dict[str, str]]]:
    return json.loads((root / "qvr.experiments.lock").read_text())["inputs"]


def test_a_dependency_hashes_and_runs_as_a_file_of_the_same_content(
    tmp_path: Path,
) -> None:
    module = _study(tmp_path)
    plan = plan_experiment(module, "forward")
    (item,) = plan.data
    pin = Workspace(tmp_path).data_pin("responses")[1]
    assert (item.dependency, item.written) == ("responses", DEPENDENCY)
    assert item.pin == ContentPin(algorithm="blake3", digest=pin.blake3)
    assert item.path == str((tmp_path / "data" / "y.json").resolve())
    assert item.reader == ".json" and not item.inline_pin

    (run,) = run_experiment(plan, store=store_of(tmp_path))
    record = run.record
    assert at(record, "inputs", "data", 0, "dependency") == "responses"
    assert at(record, "inputs", "data", 0, "path") == "data/y.json"
    assert at(record, "inputs", "portable_files") == {
        "data/y.json": at(record, "inputs", "portable_files", "data/y.json"),
        "model.qvr": at(record, "inputs", "portable_files", "model.qvr"),
    }

    module.write_text(MODEL.format(source='"data/y.json"'))
    by_file = plan_experiment(module, "forward")
    assert by_file.hash == plan.hash
    (rerun,) = run_experiment(by_file, store=store_of(tmp_path))
    assert rerun.hit
    assert at(rerun.record, "outputs") == at(record, "outputs")


def test_the_experiments_lock_records_the_dependency_and_its_pin(
    tmp_path: Path,
) -> None:
    module = _study(tmp_path)
    lock_experiment(module, "forward")
    (entry,) = _lock_entries(tmp_path)
    pin = Workspace(tmp_path).data_pin("responses")[1]
    assert entry["dependency"] == "responses"
    assert entry["path"] == ""
    assert entry["pin"] == {"algorithm": "blake3", "digest": pin.blake3}
    locked = plan_experiment(module, "forward", locked=True)
    assert locked.hash == plan_experiment(module, "forward").hash


def test_a_locked_plan_needs_the_experiments_lock_entry(tmp_path: Path) -> None:
    module = _study(tmp_path)
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module, "forward", locked=True)
    error = caught.value
    assert (error.code, error.line, error.column) == ("experiment-data-pin", 10, 4)
    assert DEPENDENCY in error.message and "qvr experiment lock" in error.message


def test_a_relocked_dependency_needs_an_experiments_lock_update(
    tmp_path: Path,
) -> None:
    module = _study(tmp_path)
    lock_experiment(module, "forward")
    (tmp_path / "data" / "y.json").write_text("[0.5, 0.6, 0.7, 0.8]\n")
    Workspace(tmp_path).lock()
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module, "forward")
    error = caught.value
    assert (error.code, error.line) == ("experiment-data-pin", 10)
    assert "qvr.lock pins" in error.message and "--update" in error.message
    with pytest.raises(ExperimentError, match="changed since it was locked"):
        lock_experiment(module, "forward")
    lock_experiment(module, "forward", update=True)
    pin = Workspace(tmp_path).data_pin("responses")[1]
    assert _lock_entries(tmp_path)[0]["pin"] == {
        "algorithm": "blake3",
        "digest": pin.blake3,
    }


def test_switching_between_a_file_and_a_dependency_needs_an_update(
    tmp_path: Path,
) -> None:
    module = _study(tmp_path)
    lock_experiment(module, "forward")
    module.write_text(MODEL.format(source='"data/y.json"'))
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module, "forward")
    assert caught.value.code == "experiment-data-pin"
    assert f"data/y.json replaces {DEPENDENCY}" in caught.value.message
    lock_experiment(module, "forward", update=True)
    (entry,) = _lock_entries(tmp_path)
    assert (entry["path"], entry["dependency"]) == ("data/y.json", "")


def test_content_that_moved_under_qvr_lock_is_refused_at_run(
    tmp_path: Path,
) -> None:
    module = _study(tmp_path)
    plan = plan_experiment(module, "forward")
    (tmp_path / "data" / "y.json").write_text("[0.5, 0.6, 0.7, 0.8]\n")
    with pytest.raises(ExperimentError) as caught:
        run_experiment(plan, store=store_of(tmp_path))
    error = caught.value
    assert (error.code, error.line, error.column) == ("experiment-data-pin", 10, 4)
    assert "qvr.lock pins data responses" in error.message


@pytest.mark.parametrize(
    ("source", "lock", "code", "message"),
    [
        (
            'dependency "norms"',
            True,
            "experiment-data-read",
            "declares no data 'norms' in its [data] table (it declares responses)",
        ),
        (DEPENDENCY, False, "experiment-data-pin", "run `qvr lock` first"),
    ],
    ids=["undeclared", "unlocked"],
)
def test_an_unresolvable_dependency_is_refused_at_its_clause(
    tmp_path: Path, source: str, lock: bool, code: str, message: str
) -> None:
    module = _study(tmp_path, lock=lock)
    module.write_text(MODEL.format(source=source))
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module, "forward")
    error = caught.value
    assert (error.code, error.file, error.line, error.column) == (
        code,
        str(module),
        10,
        4,
    )
    assert message in error.message


def test_a_dependency_outside_any_package_is_refused(tmp_path: Path) -> None:
    (tmp_path / ".qvr").mkdir()
    module = tmp_path / "model.qvr"
    module.write_text(MODEL.format(source=DEPENDENCY))
    with pytest.raises(ExperimentError) as caught:
        plan_experiment(module, "forward")
    error = caught.value
    assert (error.code, error.line) == ("experiment-data-read", 10)
    assert "no qvr.toml at or above" in error.message


def test_a_crate_carries_the_dependency_content(tmp_path: Path) -> None:
    module = _study(tmp_path)
    runs = run_experiment(plan_experiment(module, "forward"), store=store_of(tmp_path))
    metadata = write_crate(
        [run.record for run in runs], file=module, directory=tmp_path / "crate"
    )
    assert (tmp_path / "crate" / "data" / "y.json").read_text() == DATA
    graph = json.loads(metadata.read_text())["@graph"]
    (entity,) = [item for item in graph if item.get("@id") == "data/y.json"]
    assert entity["name"] == DEPENDENCY

    (tmp_path / "data" / "y.json").write_text("[0.5, 0.6, 0.7, 0.8]\n")
    Workspace(tmp_path).lock()
    with pytest.raises(ExperimentError) as caught:
        write_crate(
            [run.record for run in runs], file=module, directory=tmp_path / "other"
        )
    assert caught.value.code == "experiment-record"
    assert "not the blake3:" in caught.value.message


def test_the_clause_parses_and_emits_its_source() -> None:
    text = MODEL.format(source=DEPENDENCY)
    (experiment,) = parse(text).experiments
    (data,) = experiment.data
    assert data.source == ExperimentDataDependency(name="responses")
    assert 'data y <- dependency "responses"' in module_to_source(parse(text))
    (pinned,) = parse(MODEL.format(source='"y.json" @blake3:00ff')).experiments
    assert pinned.data[0].source == ExperimentDataFile(
        path="y.json", pin=ContentPin(algorithm="blake3", digest="00ff")
    )


@pytest.mark.parametrize(
    ("path", "dependency"), [("", ""), ("y.json", "responses")], ids=["none", "both"]
)
def test_a_locked_input_names_exactly_one_source(path: str, dependency: str) -> None:
    with pytest.raises(dx.ValidationError, match="either a path or a dependency"):
        LockedInput(
            module="model.qvr",
            experiment="forward",
            role="data",
            name="y",
            reader=".json",
            pin=ContentPin(algorithm="blake3", digest="00"),
            path=path,
            dependency=dependency,
        )
