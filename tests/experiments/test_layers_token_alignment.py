"""Use checked token positions from a pinned Layers input in QVR."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quivers.experiments import (
    LayersSnapshot,
    lock_experiment,
    plan_experiment,
    run_experiment,
)
from quivers.experiments._layers_data import checked_snapshot_value
from quivers.qiec.entries import invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor
from tests.experiments._support import store_of


_RAW = Path(__file__).parent / "fixtures" / "reading-times.layers-records.json"
_ROOT = "at://did:web:example.org/pub.layers."
_ALIGNMENT = _ROOT + "alignment.alignment/normalization"
_PARSER = _ROOT + "segmentation.segmentation/parser"
_SHOWN = _ROOT + "segmentation.segmentation/presented"
_JUDGMENT = _ROOT + "judgment.judgmentSet/reader-01"


_QVR = """import std.data as D
import std.layers as L

export define query(snapshot : L.Snapshot, uri : String, role : String, index : Int) : D.Result[L.AlignmentProblem, D.List[Int]] !{} =
    let loaded <- L.token_alignment(snapshot, uri)
    case loaded
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(link) =>
            let source <- L.alignment_source(link)
            let target <- L.alignment_target(link)
            case role
                "source" =>
                    L.token_matches(link, source, index)
                "wrong_direction" =>
                    L.region_matches(link, source, index)
                "wrong_snapshot" =>
                    let shifted : L.TokenSpace = {snapshot = "other", record_id = target.record_id, tokenization = target.tokenization, expression = target.expression, size = target.size}
                    L.region_matches(link, shifted, index)
                _ =>
                    L.region_matches(link, target, index)

export define provenance(snapshot : L.Snapshot, uri : String, pin : String, parse_record : String, shown_record : String) : Bool !{} =
    let loaded <- L.token_alignment(snapshot, uri)
    case loaded
        D.Ok(link) =>
            let source <- L.alignment_source(link)
            let target <- L.alignment_target(link)
            let identity <- L.alignment_uri(link)
            return identity == uri && source.snapshot == pin && target.snapshot == pin && source.record_id == parse_record && target.record_id == shown_record && source.tokenization == "parser-words" && target.tokenization == "presentation-regions" && source.size == 14 && target.size == 14 && source.expression != target.expression
        D.Err(_) =>
            return false

export define raw_records(snapshot : L.Snapshot, uri : String, hidden : String) : Bool !{} =
    let exposed <- L.record_at(snapshot, uri)
    let private_value <- L.record_at(snapshot, hidden)
    case (exposed, private_value)
        (D.Some(raw), D.None) =>
            let links <- L.field(raw, "links")
            let has_links <- D.is_some(links)
            return has_links
        _ =>
            return false

export define manual_snapshot(uri : String) : Bool !{} =
    let snapshot = L.BoundSnapshot("pin", "schema", D.None, L.FieldEntry(uri, L.Text("authored"), L.FieldsEmpty, L.FieldsEmpty))
    case snapshot
        L.BoundSnapshot(pin, _, _, _) =>
            let found <- L.record_at(snapshot, uri)
            let checked <- L.token_alignment(snapshot, uri)
            case (found, checked)
                (D.Some(L.Text(text)), D.Err(L.UncheckedAlignment(ref))) =>
                    return pin == "pin" && text == "authored" && ref == uri
                _ =>
                    return false

experiment checked
    program query
    data snapshot <- "trials.layers.json"
    fix uri = "ALIGNMENT_URI"
    fix role = "target"
    fix index = 6
    infer sample
    seed 1
""".replace("ALIGNMENT_URI", _ALIGNMENT)


def _constructor(value: RuntimeConstructor, names: dict) -> str:
    return names[value.constructor].split(":")[-1]


def _matches(value: RuntimeConstructor, names: dict) -> list[int]:
    assert _constructor(value, names) == "Ok"
    (items,) = value.fields
    indices = []
    while _constructor(items, names) == "Cons":
        index, items = items.fields
        indices.append(int(index))
    assert _constructor(items, names) == "Nil"
    return indices


def test_checked_token_alignment_in_qvr_keeps_match_counts_and_scope(
    tmp_path: Path,
) -> None:
    pytest.importorskip("lairs")
    raw = json.loads(_RAW.read_bytes())
    original = raw[_ALIGNMENT]
    raw[_ALIGNMENT + "-none"] = {**original, "links": []}
    raw[_ALIGNMENT + "-many"] = {
        **original,
        "links": [
            {"sourceIndices": [7, 6], "targetIndices": [8, 6]},
            {"sourceIndices": [6, 5], "targetIndices": [6]},
        ],
    }
    raw[_ALIGNMENT + "-bad-index"] = {
        **original,
        "links": [{"sourceIndices": [14], "targetIndices": [6]}],
    }
    raw[_ALIGNMENT + "-absent-endpoint"] = {**original, "target": None}
    raw[_ALIGNMENT + "-unresolved"] = {
        **original,
        "target": {**original["target"], "objectId": {"value": "absent"}},
    }
    raw[_ALIGNMENT + "-local"] = {
        **original,
        "target": {"localId": {"value": "presentation-regions"}},
    }
    raw[_ALIGNMENT + "-external"] = {
        **original,
        "target": {"knowledgeRef": {"source": "wikidata", "identifier": "Q42"}},
    }
    snapshot = LayersSnapshot.from_records(raw)
    (tmp_path / ".qvr").mkdir()
    (tmp_path / "trials.layers.json").write_bytes(snapshot.to_bytes())
    source = tmp_path / "study.qvr"
    source.write_text(_QVR)
    lock_experiment(source, "checked")
    plan = plan_experiment(source, "checked", locked=True)
    (point,) = run_experiment(plan, store=store_of(tmp_path))
    (match,) = point.record["outputs"]["result"]["value"]["fields"]
    assert match["fields"][0] == 6 and match["fields"][1]["fields"] == []
    assert point.record["inputs"]["data"][0]["digest"] == snapshot.digest

    bound = checked_snapshot_value(snapshot, plan.module)
    names = {item.id: item.name for item in plan.module.constructors}

    def invoke(entry, *args):
        return invoke_entry(plan.module, entry, args).value

    def query(uri, role, index=6):
        return invoke("query", bound, uri, role, index)

    for uri, role, position, expected in [
        (_ALIGNMENT, "source", 6, [6]),
        (_ALIGNMENT + "-none", "target", 6, []),
        (_ALIGNMENT + "-many", "target", 6, [7, 6, 5]),
        (_ALIGNMENT + "-many", "source", 6, [8, 6]),
        (_ALIGNMENT + "-many", "source", 8, []),
    ]:
        assert _matches(query(uri, role, position), names) == expected

    for uri, role, position, expected in [
        (_ALIGNMENT + "-absent", "target", 6, "MissingAlignment"),
        (_JUDGMENT, "target", 6, "InvalidAlignment"),
        (_ALIGNMENT + "-absent-endpoint", "target", 6, "MissingAlignmentEndpoints"),
        (_ALIGNMENT + "-unresolved", "target", 6, "UnresolvedAlignmentEndpoint"),
        (_ALIGNMENT + "-local", "target", 6, "UnresolvedAlignmentEndpoint"),
        (_ALIGNMENT + "-external", "target", 6, "UnresolvedAlignmentEndpoint"),
        (_ALIGNMENT + "-bad-index", "target", 6, "InvalidAlignment"),
        (_ALIGNMENT, "wrong_direction", 6, "WrongTokenSpace"),
        (_ALIGNMENT, "wrong_snapshot", 6, "WrongTokenSpace"),
        (_ALIGNMENT, "target", -1, "InvalidTokenIndex"),
        (_ALIGNMENT, "source", 14, "InvalidTokenIndex"),
    ]:
        result = query(uri, role, position)
        assert _constructor(result, names) == "Err"
        (problem,) = result.fields
        assert _constructor(problem, names) == expected
        assert problem.fields[0] == uri
        if role == "wrong_direction":
            _, target, source_space = problem.fields
            assert target.field("size") == source_space.field("size")
            assert target.field("tokenization") != source_space.field("tokenization")
        if uri.endswith("-unresolved"):
            assert problem.fields[1].fields == (_SHOWN,)
            assert problem.fields[2].fields == ("absent",)
            assert problem.fields[3].fields == ()
        if uri.endswith("-local"):
            assert problem.fields[1].fields == ()
            assert problem.fields[2].fields == ("presentation-regions",)
        if uri.endswith("-external"):
            assert problem.fields[1].fields == ()
            assert problem.fields[2].fields == ()
            assert problem.fields[3].fields == (("wikidata", "Q42"),)

    assert bool(
        invoke("provenance", bound, _ALIGNMENT, snapshot.digest, _PARSER, _SHOWN)
    )
    assert bool(invoke("raw_records", bound, _ALIGNMENT, "$quivers.checked-alignments"))
    assert bool(invoke("manual_snapshot", _ALIGNMENT))
