"""Export Layers annotations after a completed run against their pinned inputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quivers.experiments import (
    LayersSnapshot,
    LayersSnapshotError,
    file_digest,
    lock_experiment,
    outputs_digest,
    plan_experiment,
    run_experiment,
    write_derived_layers,
)
from quivers.qiec.serialization import JsonValue
from tests.experiments._support import store_of

pytest.importorskip("lairs")

from lairs.atproto._car import record_cid
from lairs.records import alignment, annotation

_ROOT = "at://did:web:example.org/pub.layers."
_EXPRESSION = _ROOT + "expression.expression/canonical"
_PARSER = _ROOT + "segmentation.segmentation/parser"
_PRESENTED = _ROOT + "segmentation.segmentation/presented"
_LAYER = _ROOT + "annotation.annotationLayer/tenure"
_ALIGNMENT = _ROOT + "alignment.alignment/derived"

_SOURCE = """import std.layers as L
import std.data as D

define project(corpus : L.Snapshot) : Int !{} =
    let found <- L.record_at(corpus, "EXPRESSION")
    case found
        D.Some(expression) =>
            return 8
        D.None =>
            return -1

experiment reading_times
    program project
    data corpus <- "corpus.layers.json"
    infer sample
    seed 1
""".replace("EXPRESSION", _EXPRESSION)


@pytest.fixture(scope="module")
def pinned_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[LayersSnapshot, JsonValue]:
    root = tmp_path_factory.mktemp("layers-export")
    fixture = Path(__file__).parent / "fixtures" / "reading-times.layers-records.json"
    snapshot = LayersSnapshot.from_records(json.loads(fixture.read_bytes()))
    (root / "corpus.layers.json").write_bytes(snapshot.to_bytes())
    source = root / "study.qvr"
    source.write_text(_SOURCE)
    lock_experiment(source, "reading_times")
    plan = plan_experiment(source, "reading_times", locked=True)
    (run,) = run_experiment(plan, store=store_of(root))
    return snapshot, run.record


def _layer(index: int = 6) -> dict[str, JsonValue]:
    return {
        "$type": "pub.layers.annotation.annotationLayer",
        "createdAt": "2026-12-04T00:00:00Z",
        "expression": _EXPRESSION,
        "kind": "token-tag",
        "tokenizationId": {"value": "parser-words"},
        "annotations": [
            {
                "uuid": {"value": "tenure-8"},
                "tokenIndex": index,
                "label": "Tenure",
                "value": "8",
            }
        ],
        "metadata": {
            "tool": "Tenure model",
            "dependencies": [
                {"recordRef": _PARSER, "objectId": {"value": "parser-words"}}
            ],
        },
    }


def test_export_preserves_record_and_run_provenance(
    tmp_path: Path, pinned_run: tuple[LayersSnapshot, JsonValue]
) -> None:
    snapshot, run = pinned_run
    assert isinstance(run, dict)
    original = json.loads(snapshot.to_bytes())["records"]
    link = original[_ROOT + "alignment.alignment/normalization"]
    link = {
        **link,
        "links": [{"sourceIndices": [6, 7], "targetIndices": [6], "confidence": 0}],
    }
    path = tmp_path / "derived.layers-export.json"
    records = {_LAYER: _layer(), _ALIGNMENT: link}
    digest = write_derived_layers(path, snapshot, run, records)
    assert digest == file_digest(path.read_bytes())
    exported = json.loads(path.read_bytes())
    assert exported["source"] == {
        "digest": snapshot.digest,
        "schema": snapshot.schema,
        "revision": snapshot.revision,
        "records": {
            uri: record_cid(original[uri]) for uri in (_EXPRESSION, _PARSER, _PRESENTED)
        },
    }
    assert exported["run"]["hash"] == run["hash"]
    assert exported["run"]["engine"] == run["engine"]
    assert exported["run"]["outputs"] == outputs_digest(run)
    assert f"run:{run['hash']}" in exported["run"]["provenance"]["bundle"]
    derived = LayersSnapshot.from_records(exported["derived"]["records"])
    layer = derived.records[_LAYER]
    assert isinstance(layer, annotation.AnnotationLayer)
    assert layer.metadata.tool == "Tenure model"
    assert [
        (ref.recordRef, ref.objectId.value if ref.objectId else None)
        for ref in layer.metadata.dependencies
    ] == [(_PARSER, "parser-words"), (_EXPRESSION, None)]
    assert layer.annotations[0].value == "8"
    inferred = derived.records[_ALIGNMENT]
    assert isinstance(inferred, alignment.Alignment)
    assert inferred.links[0].confidence == 0

    with pytest.raises(FileExistsError):
        write_derived_layers(path, snapshot, run, records)
    assert file_digest(path.read_bytes()) == digest
    assert list(tmp_path.iterdir()) == [path]


def test_export_refuses_unpinned_records_and_out_of_range_coordinates(
    tmp_path: Path, pinned_run: tuple[LayersSnapshot, JsonValue]
) -> None:
    snapshot, run = pinned_run
    path = tmp_path / "derived.layers-export.json"
    unrelated = LayersSnapshot.from_records({})
    with pytest.raises(LayersSnapshotError, match="run does not name this pinned"):
        write_derived_layers(path, unrelated, run, {_LAYER: _layer()})
    with pytest.raises(LayersSnapshotError, match="no token at index 14"):
        write_derived_layers(path, snapshot, run, {_LAYER: _layer(14)})
    with pytest.raises(LayersSnapshotError, match="absent from the snapshot"):
        write_derived_layers(
            path,
            snapshot,
            run,
            {_LAYER: _layer()},
            source_records=(_PRESENTED + "-missing",),
        )
    assert list(tmp_path.iterdir()) == []
