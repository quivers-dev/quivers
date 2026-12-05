"""Read the same Layers records from a pinned revision and portable bytes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quivers.experiments.data import file_digest
from quivers.experiments.layers import LayersSnapshot, LayersSnapshotError

pytest.importorskip("lairs")

from lairs.records import alignment, judgment, segmentation
from lairs.store.repository import Repository


_SOURCE = Path(__file__).parent / "fixtures" / "reading-times.layers-records.json"
_ROOT = "at://did:web:example.org/pub.layers."


def test_layers_portable_snapshot_preserves_original_and_typed_values() -> None:
    raw = json.loads(_SOURCE.read_text())
    original = LayersSnapshot.from_records(raw)
    reopened = LayersSnapshot.from_bytes(original.to_bytes(), digest=original.digest)
    assert reopened.digest == original.digest and reopened.schema == original.schema
    assert json.loads(reopened.to_bytes())["records"] == raw

    parser = reopened.records[_ROOT + "segmentation.segmentation/parser"]
    shown = reopened.records[_ROOT + "segmentation.segmentation/presented"]
    assert isinstance(parser, segmentation.Segmentation)
    assert isinstance(shown, segmentation.Segmentation)
    assert parser.tokenizations[0].tokens[6].text == "followed"
    assert shown.tokenizations[0].tokens[6].text == "folowed"
    assert parser.tokenizations[0].uuid != shown.tokenizations[0].uuid
    link = reopened.records[_ROOT + "alignment.alignment/normalization"]
    assert isinstance(link, alignment.Alignment)
    assert link.source != link.target
    times = reopened.records[_ROOT + "judgment.judgmentSet/reader-01"]
    assert isinstance(times, judgment.JudgmentSet)
    assert times.judgments[0].regionResponses[0].readingTimeMs == 412


def test_layers_repository_reads_the_requested_revision(tmp_path: Path) -> None:
    raw = json.loads(_SOURCE.read_text())
    repository = Repository.init(tmp_path)
    repository.save_many_raw(raw.items())
    revision = repository.commit("Record reading-time fixture")
    uri = _ROOT + "expression.expression/canonical"
    repository.save_many_raw(((uri, {**raw[uri], "text": "changed"}),))
    repository.commit("Change expression")

    pinned = LayersSnapshot.from_repository(tmp_path, revision=revision)
    assert pinned.revision == revision
    assert json.loads(pinned.to_bytes())["records"][uri]["text"] == raw[uri]["text"]
    with pytest.raises(LayersSnapshotError, match="full commit ID"):
        LayersSnapshot.from_repository(tmp_path, revision="HEAD")


def test_layers_portable_snapshot_refuses_pin_schema_and_record_mismatches() -> None:
    raw = json.loads(_SOURCE.read_text())
    original = LayersSnapshot.from_records(raw)
    with pytest.raises(LayersSnapshotError, match="content pin"):
        LayersSnapshot.from_bytes(original.to_bytes() + b" ", digest=original.digest)
    body = json.loads(original.to_bytes())
    body["schema"] = "0" * 64
    edits = json.dumps(body).encode()
    with pytest.raises(LayersSnapshotError, match="differs from installed tree"):
        LayersSnapshot.from_bytes(edits, digest=file_digest(edits))
    uri = _ROOT + "expression.expression/canonical"
    changed = dict(raw[uri])
    del changed["text"]
    del changed["id"]
    with pytest.raises(LayersSnapshotError, match="expression/canonical"):
        LayersSnapshot.from_records({uri: changed})
    with pytest.raises(LayersSnapshotError, match="type disagrees"):
        LayersSnapshot.from_records(
            {uri: {**raw[uri], "$type": "pub.layers.corpus.corpus"}}
        )
