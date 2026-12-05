"""Join two annotation layers across tokenizations in a locked QVR experiment."""

import json
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.experiments import LayersSnapshot


_FIXTURES = Path(__file__).parent / "fixtures"
_BASE = "at://did:web:example.org/pub.layers."
_LAYER = _BASE + "annotation.annotationLayer/"
_SEGMENTATION = _BASE + "segmentation.segmentation/"


def _items(value: dict) -> list[dict]:
    items = []
    while value["fields"]:
        item, value = value["fields"]
        items.append(item)
    return items


def test_qvr_joins_a_discontinuous_span_with_ranked_analyses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("lairs")
    raw = json.loads((_FIXTURES / "annotation-join.layers-records.json").read_bytes())
    snapshot = LayersSnapshot.from_records(raw)
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "annotation-join.layers.json").write_bytes(snapshot.to_bytes())
    source = tmp_path / "annotation-join.qvr"
    source.write_bytes((_FIXTURES / source.name).read_bytes())
    assert main(["experiment", "lock", str(source)]) == 0
    capsys.readouterr()
    assert main(["experiment", "run", str(source), "--locked", "--json"]) == 0
    points = json.loads(capsys.readouterr().out)["points"]
    first, second = [point["record"]["outputs"]["result"]["value"] for point in points]
    assert first["constructor"] != second["constructor"]
    (report,) = first["fields"]
    digest, layer, mention, source_scope, target_scope, projections = report["fields"]
    assert (digest, layer, mention) == (
        snapshot.digest,
        _LAYER + "mentions",
        "geopolitical-group",
    )
    expression = _BASE + "expression.expression/sentence"
    assert source_scope["fields"] == [
        _SEGMENTATION + "entity-words",
        "entities",
        expression,
    ]
    assert target_scope["fields"] == [
        _SEGMENTATION + "dependency-words",
        "dependencies",
        expression,
    ]
    first_span, second_span, unmatched = _items(projections)
    assert [
        row["fields"][0]["fields"][0] for row in (first_span, second_span, unmatched)
    ] == [0, 3, 4]
    assert first_span["constructor"] == second_span["constructor"]
    assert unmatched["constructor"] != first_span["constructor"]
    assert len(unmatched["fields"]) == 1

    missing_analysis, measured_zero = _items(first_span["fields"][1])
    assert missing_analysis["fields"][0]["fields"] == [0]
    assert measured_zero["fields"][0]["fields"] == [1]
    assert missing_analysis["constructor"] != measured_zero["constructor"]
    assert missing_analysis["fields"][0]["result_type"] == "TargetWord"
    assert unmatched["fields"][0]["result_type"] == "SourceWord"
    (root_arc,) = _items(measured_zero["fields"][1])
    assert root_arc["fields"][:4] == [_LAYER + "analysis", "rank-1-root", 1, "root"]
    assert root_arc["fields"][4]["fields"] == []
    assert root_arc["fields"][5]["fields"] == [0]

    alternatives, missed_target = _items(second_span["fields"][1])
    assert alternatives["fields"][0]["fields"] == [3]
    assert missed_target["fields"][0]["fields"] == [4]
    assert missed_target["constructor"] == missing_analysis["constructor"]
    primary, alternative = _items(alternatives["fields"][1])
    assert primary["fields"][:4] == [
        _LAYER + "analysis",
        "rank-1-compound",
        1,
        "compound",
    ]
    assert alternative["fields"][:4] == [
        _LAYER + "analysis-alternative",
        "rank-2-flat",
        2,
        "flat",
    ]
    assert primary["fields"][4]["fields"][0]["fields"] == [4]
    unmeasured = primary["fields"][5]
    measured = alternative["fields"][5]
    assert unmeasured["constructor"] != measured["constructor"]
    assert unmeasured["fields"] == []
    assert measured["fields"] == [850]

    (diagnostic,) = second["fields"]
    assert diagnostic["result_type"] == "Problem"
    assert diagnostic["fields"] == [
        _SEGMENTATION + "absent",
        "record is absent from the pinned snapshot",
    ]
    assert points[0]["hash"] != points[1]["hash"]
    for point in points:
        inputs = point["record"]["inputs"]
        assert inputs["data"][0]["digest"] == snapshot.digest
        assert inputs["preparation"][0]["outputs"] == ["projection"]
        assert inputs["preparation"][0]["reused"] is False
