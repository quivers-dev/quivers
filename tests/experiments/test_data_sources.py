"""Checked Layers inputs in experiment plans and the CLI."""

import json
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.experiments import (
    ExperimentError,
    LayersSnapshot,
    plan_experiment,
    prov_document,
)


FIXTURE = Path(__file__).parent / "fixtures" / "reading-times.layers-records.json"
RECORD = "at://did:web:example.org/pub.layers.judgment.judgmentSet/reader-01"
SOURCE = f'''import std.layers as L
import std.data as D

define first_time(snapshot : L.Snapshot) : Int !{{}} =
    let record <- L.record_at(snapshot, "{RECORD}")
    case record
        D.None =>
            return -1
        D.Some(value) =>
            let judgments <- L.field(value, "judgments")
            case judgments
                D.Some(items) =>
                    let item <- L.at(items, 0)
                    case item
                        D.Some(first) =>
                            let confidence <- L.field(first, "confidence")
                            case confidence
                                D.Some(L.Null) =>
                                    observed_time(first)
                                _ =>
                                    return -5
                        D.None =>
                            return -2
                D.None =>
                    return -2

define observed_time(judgment : L.Value) : Int !{{}} =
    let responses <- L.field(judgment, "regionResponses")
    case responses
        D.Some(items) =>
            let item <- L.at(items, 0)
            case item
                D.Some(first) =>
                    let time <- L.field(first, "readingTimeMs")
                    case time
                        D.Some(L.Integer(milliseconds)) =>
                            return milliseconds + 0
                        _ =>
                            return -3
                D.None =>
                    return -4
        D.None =>
            return -4

define estimate(first : Int, offset : Int) : Int !{{}} =
    return first + offset

experiment reading_times
    program estimate
    data records <- "study.layers.json"
    let snapshot = records
    let first <- first_time(snapshot)
    sweep offset in [0, 1]
    infer sample
    seed 2
'''


def _study(directory: Path) -> tuple[Path, Path, LayersSnapshot]:
    pytest.importorskip("lairs")
    (directory / ".qvr").mkdir()
    raw = json.loads(FIXTURE.read_bytes())
    judgment = raw[RECORD]["judgments"][0]
    judgment["confidence"] = None
    responses = judgment["regionResponses"]
    responses.extend({**responses[0], "regionIndex": index} for index in range(7, 310))
    snapshot = LayersSnapshot.from_records(raw)
    data = directory / "study.layers.json"
    data.write_bytes(snapshot.to_bytes())
    source = directory / "study.qvr"
    source.write_text(SOURCE)
    return source, data, snapshot


def test_locked_cli_binds_layers_and_reuses_its_projection_across_the_sweep(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, data, snapshot = _study(tmp_path)
    target = f"{source}:reading_times"
    assert main(["experiment", "lock", target]) == 0
    capsys.readouterr()
    lock = json.loads((tmp_path / "qvr.experiments.lock").read_bytes())
    assert lock["inputs"][0]["reader"] == ".layers.json"
    assert main(["experiment", "run", target, "--locked", "--json"]) == 0
    run = json.loads(capsys.readouterr().out)
    records = [point["record"] for point in run["points"]]
    assert [record["outputs"]["result"]["value"] for record in records] == [412, 413]
    assert [
        [stage["reused"] for stage in record["inputs"]["preparation"]]
        for record in records
    ] == [[False, False], [True, True]]
    inputs = records[0]["inputs"]["data"][0]
    assert inputs["digest"] == snapshot.digest
    assert inputs["reader"].startswith("layers-snapshot/v1/")
    provenance = prov_document(records[0])
    key = f"run:{records[0]['hash']}"
    assert (
        provenance["bundle"][key]["entity"][f"{key}.data0"]["qvr:reader"]
        == inputs["reader"]
    )

    data.unlink()
    assert main(["experiment", "hash", target, "--locked", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["hash"] == run["hash"]
    assert main(["experiment", "run", target, "--locked"]) == 1
    assert "cannot read data file" in capsys.readouterr().err


def test_nominal_type_mismatch_precedes_reading_a_layers_file(tmp_path: Path) -> None:
    source = tmp_path / "study.qvr"
    source.write_text("""import std.layers as L

family Snapshot : Type
    constructor Other : Snapshot

define estimate(snapshot : Snapshot) : Int !{} =
    return 0

experiment reading_times
    program estimate
    data snapshot <- "unavailable.layers.json"
    infer sample
    seed 2
""")
    with pytest.raises(ExperimentError, match="the entry expects Snapshot") as error:
        plan_experiment(source)
    assert error.value.code == "experiment-data-read"
    assert error.value.line == 11
