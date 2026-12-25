"""Use the same checked annotation projection from an experiment and Python."""

import json
from pathlib import Path
from runpy import run_path

import didactic.api as dx
import pytest
import torch

from quivers.data import MissingPolicy, compose, project_layers
from quivers.experiments import (
    LayersSnapshot,
    LayersSnapshotError,
    TokenAlignment,
    lock_experiment,
    plan_experiment,
    run_experiment,
)
from quivers.qiec.content_hash import ModuleContent
from tests.experiments._support import store_of


_FIXTURES = Path(__file__).parent / "fixtures"
_BASE = "at://did:web:example.org/pub.layers."
_LAYERS = _BASE + "annotation.annotationLayer/"
_ALIGNMENTS = _BASE + "alignment.alignment/"
_ARGUMENTS = {
    "mentions_uri": _LAYERS + "mentions",
    "primary_uri": _LAYERS + "analysis",
    "alternative_uri": _LAYERS + "analysis-alternative",
    "alignment_uri": _ALIGNMENTS + "entity-to-dependency",
}
_KEY = ("mention", "source_index", "target_index", "arc")


def _project(tmp_path):
    pytest.importorskip("lairs")
    content = json.loads(
        (_FIXTURES / "annotation-join.layers-records.json").read_bytes()
    )
    snapshot = LayersSnapshot.from_records(content)
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "annotation-join.layers.json").write_bytes(snapshot.to_bytes())
    source = tmp_path / "annotation-join.qvr"
    source.write_text(
        (_FIXTURES / source.name).read_text()
        + "\n"
        + (_FIXTURES / "annotation-model-rows.qvr").read_text()
    )
    lock_experiment(source, "annotation_rows")
    plan = plan_experiment(source, "annotation_rows", locked=True)
    return source, snapshot, plan


def _items(value):
    while value["fields"]:
        item, value = value["fields"]
        yield item


def test_python_and_experiment_share_the_checked_annotation_rows(tmp_path):
    source, snapshot, plan = _project(tmp_path)
    output = project_layers(
        snapshot, source, "project_rows", row_key=_KEY, arguments=_ARGUMENTS
    )
    (point,) = run_experiment(plan, store=store_of(tmp_path))
    (rows,) = point.record["outputs"]["result"]["value"]["fields"]
    expected = []
    for record in _items(rows):
        origin, target, rank, status, confidence = record["fields"]
        expected.append(
            (origin, target, rank, status, (confidence["fields"] or [None])[0])
        )
    assert expected == [
        (0, 0, 0, "no-analysis", None),
        (0, 1, 1, "measured", 0),
        (3, 3, 1, "unmeasured", None),
        (3, 3, 2, "measured", 850),
        (3, 4, 0, "no-analysis", None),
        (4, -1, 0, "unmapped", None),
    ]
    assert all(isinstance(row, dx.Model) for row in output.rows)
    assert [
        (row.source_index, row.target_index, row.rank, row.status, row.confidence)
        for row in output.rows
    ] == expected
    assert output.provenance.snapshot == snapshot.digest
    assert output.provenance.lexicon == snapshot.schema
    assert output.provenance.output_schema == dx.schema_uri(type(output.rows[0]))
    assert output.provenance.computation == (
        ModuleContent(plan.module)
        .hashes.declaration("computation", "project_rows")
        .hash
    )
    assert point.record["inputs"]["preparation"][0]["outputs"] == ["rows"]

    measured = output.row_provenance[1]
    assert measured.key == ("geopolitical-group", 0, 1, "rank-1-root")
    assert measured.records == (_LAYERS + "mentions", _LAYERS + "analysis")
    assert measured.alignments == (_ARGUMENTS["alignment_uri"],)
    source_coordinate, target_coordinate = (
        coordinate for _, coordinate in measured.coordinates
    )
    assert source_coordinate.space != target_coordinate.space
    assert (source_coordinate.index, target_coordinate.index) == (0, 1)
    assert (
        source_coordinate.space.snapshot
        == target_coordinate.space.snapshot
        == snapshot.digest
    )
    assert [role for role, _ in output.row_provenance[-1].coordinates] == ["source"]

    schema = output.dataset_schema(
        objects={"source_index": "SourceWord"},
        plate_indices={"source_index": "source_idx"},
        observations={"confidence": "y"},
        covariates={"rank": "rank"},
        missing_policy=MissingPolicy.MASK,
    )
    encoded = schema.observations_dict()
    assert schema.declarations() == "object SourceWord : FinSet 3\n"
    assert schema.categories("source_index") == ("0", "3", "4")
    assert encoded["source_idx"].tolist() == [0, 0, 1, 1, 1, 2]
    assert encoded["rank"].tolist() == [row[2] for row in expected]
    torch.testing.assert_close(
        encoded["y"],
        torch.tensor(
            [float("nan"), 0.0, float("nan"), 850.0, float("nan"), float("nan")]
        ),
        equal_nan=True,
    )
    model = compose(
        "object Values : Real 1\nprogram demo : SourceWord -> Values\n"
        "    let mu : SourceWord <- sample Normal(loc=0.0, scale=1.0)\n"
        "    return mu\n\nexport demo\n",
        schema,
    )
    assert model._morphism.domain.cardinality == 3


def test_projection_identity_and_required_references(tmp_path):
    _, snapshot, plan = _project(tmp_path)
    output = project_layers(
        snapshot, plan.module, "project_rows", row_key=_KEY, arguments=_ARGUMENTS
    )
    reversed_args = dict(reversed(_ARGUMENTS.items()))
    rerun = project_layers(
        snapshot, plan.module, "project_rows", row_key=_KEY, arguments=reversed_args
    )
    assert output.provenance == rerun.provenance
    assert output.row_provenance == rerun.row_provenance

    raw = json.loads((_FIXTURES / "annotation-join.layers-records.json").read_bytes())
    analysis = raw[_ARGUMENTS["primary_uri"]]
    next(
        arc for arc in analysis["annotations"] if arc["uuid"]["value"] == "rank-1-root"
    )["confidence"] = 200
    changed = project_layers(
        LayersSnapshot.from_records(raw),
        plan.module,
        "project_rows",
        row_key=_KEY,
        arguments=_ARGUMENTS,
    )
    assert output.provenance.computation == changed.provenance.computation
    assert output.provenance.identity != changed.provenance.identity
    assert changed.rows[1].confidence == 200

    missing = {**_ARGUMENTS, "alignment_uri": _ALIGNMENTS + "missing-endpoint"}
    with pytest.raises(
        LayersSnapshotError,
        match="segmentation/absent.*absent from the pinned snapshot",
    ):
        project_layers(
            snapshot, plan.module, "project_rows", row_key=_KEY, arguments=missing
        )
    with pytest.raises(LayersSnapshotError, match="duplicate projection row key"):
        project_layers(
            snapshot,
            plan.module,
            "project_rows",
            row_key=("source_index",),
            arguments=_ARGUMENTS,
        )
    with pytest.raises(LayersSnapshotError, match="pure, monomorphic"):
        project_layers(snapshot, plan.module, "effectful_rows", row_key=_KEY)
    empty = project_layers(snapshot, plan.module, "empty_rows", row_key=_KEY)
    assert empty.rows == empty.row_provenance == ()
    schema = empty.dataset_schema(observations={"confidence": "y"})
    assert schema.observations_dict()["y"].shape == (0,)

    correct = raw[_ARGUMENTS["alignment_uri"]]
    unrelated_uri = _ALIGNMENTS + "entities-to-entities"
    raw[unrelated_uri] = {
        **correct,
        "target": correct["source"],
        "links": [{"sourceIndices": [0], "targetIndices": [0]}],
    }
    unrelated_snapshot = LayersSnapshot.from_records(raw)
    unrelated = unrelated_snapshot.token_alignment(unrelated_uri)
    assert isinstance(unrelated, TokenAlignment)
    assert unrelated.source.space == unrelated.target.space
    with pytest.raises(LayersSnapshotError, match="no resolved alignment connecting"):
        project_layers(
            unrelated_snapshot,
            plan.module,
            "project_with_citation",
            row_key=_KEY,
            arguments={**_ARGUMENTS, "claimed_uri": unrelated_uri},
        )


def test_reading_time_guide_uses_the_locked_projection():
    pytest.importorskip("lairs")
    guide = Path(__file__).resolve().parents[2] / "docs" / "guides"
    check = run_path(str(guide / "source" / "layers_reading_time" / "check.py"))
    check["check_inputs"]()
