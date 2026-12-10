"""Read the same Layers records from a pinned revision and portable bytes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quivers.experiments import plan_experiment, run_experiment
from quivers.experiments.data import file_digest
from quivers.layers import (
    LayersSnapshot,
    LayersSnapshotError,
    TokenAlignment,
    TokenizationView,
    UnresolvedLayersReference,
)
from quivers.layers.snapshot import record_model
from quivers.packages.workspace import Workspace
from quivers.qiec.axis_data import AxisDataError, ModuleDeclarations, align_value
from quivers.qiec.canonical import tensor_type
from quivers.qiec.effects import ComputationType, EMPTY_ROW
from quivers.qiec.entries import invoke_entry
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.identifiers import ComputationId, SourceOrigin
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.terms import Local, Return, Var
from quivers.qiec.types import REAL

pytest.importorskip("lairs")

from lairs.records import alignment, expression, judgment, segmentation
from lairs.store.repository import Repository
from lairs.tui.registry import RECORD_MODELS

from tests.experiments._support import at, store_of
from tests.experiments.test_data_sources import SOURCE as LAYERS_SOURCE
from tests.packages._support import (
    DATA_CORPUS as LAYERS_CORPUS,
    LIBRARY,
    package_manifest,
    write_package,
)


_SOURCE = Path(__file__).parent / "fixtures" / "reading-times.layers-records.json"
_ROOT = "at://did:web:example.org/pub.layers."


def _reading_times(
    selected: tuple[judgment.RegionResponse | UnresolvedLayersReference, ...]
    | UnresolvedLayersReference,
) -> tuple[int | None, ...]:
    """The reading times of selected responses, all of which must resolve."""
    assert isinstance(selected, tuple)
    responses = [item for item in selected if isinstance(item, judgment.RegionResponse)]
    assert len(responses) == len(selected)
    return tuple(item.readingTimeMs for item in responses)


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
    responses = times.judgments[0].regionResponses
    assert responses is not None
    assert responses[0].readingTimeMs == 412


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


def test_an_offline_multimodal_snapshot_keeps_scopes_and_optional_values() -> None:
    uri = _ROOT + "expression.expression/turn"
    source = _ROOT + "media.media/recording"
    clip = {
        "$type": "pub.layers.expression.expression",
        "createdAt": "2026-12-04T00:00:00Z",
        "id": "turn",
        "kind": "community-turn-label",
        "text": "hé",
        "anchor": {
            "textSpan": {"byteStart": 0, "byteEnd": 3},
            "temporalSpan": {"start": -3, "ending": 0, "endingNanos": 0},
            "signalSpan": {
                "startSample": -4,
                "endSample": 0,
                "scope": {"mediaRef": source, "trackIndex": 0},
            },
            "tokenRefSequence": {
                "tokenizationId": {"value": "tokens"},
                "tokenIndexes": [0, 2],
            },
        },
        "metadata": {"confidence": 0, "tool": "manual"},
    }
    snapshot = LayersSnapshot.from_records({uri: clip})
    record = snapshot.records[uri]
    assert isinstance(record, expression.Expression)
    assert record.kind == "community-turn-label"
    metadata, anchor = record.metadata, record.anchor
    assert metadata is not None and anchor is not None
    assert metadata.confidence == 0
    text, temporal = anchor.textSpan, anchor.temporalSpan
    signal, tokens = anchor.signalSpan, anchor.tokenRefSequence
    assert text is not None and temporal is not None
    assert signal is not None and tokens is not None
    assert text.byteEnd == len("hé".encode())
    assert temporal.endingNanos == 0
    assert temporal.startNanos is None
    assert signal.scope.mediaRef == source
    assert signal.endSample == 0
    assert signal.epochIndex is None
    assert tokens.tokenIndexes == (0, 2)
    assert source not in snapshot.records
    assert json.loads(snapshot.to_bytes())["records"][uri] == clip


def test_equal_size_tokenizations_keep_distinct_coordinates() -> None:

    raw = json.loads(_SOURCE.read_text())
    snapshot = LayersSnapshot.from_records(raw)
    parser = snapshot.tokenization(
        _ROOT + "segmentation.segmentation/parser", "parser-words"
    )
    shown = snapshot.tokenization(
        _ROOT + "segmentation.segmentation/presented", "presentation-regions"
    )
    link = snapshot.token_alignment(_ROOT + "alignment.alignment/normalization")
    assert isinstance(parser, TokenizationView)
    assert isinstance(shown, TokenizationView)
    assert isinstance(link, TokenAlignment)
    assert len(parser.source.tokens) == len(shown.source.tokens)
    source = parser.coordinate(6)
    target = shown.coordinate(6)
    assert source != target
    assert parser.token(source).text == "followed"
    assert shown.token(target).text == "folowed"
    assert link.forward(source) == (target,)
    assert link.backward(target) == (source,)
    with pytest.raises(LayersSnapshotError, match="different tokenization"):
        shown.token(source)
    with pytest.raises(LayersSnapshotError, match="different tokenization"):
        link.forward(target)
    for invalid in (-1, len(parser.source.tokens), True):
        with pytest.raises(LayersSnapshotError, match="no token at index"):
            parser.coordinate(invalid)


def test_alignments_preserve_absent_unresolved_and_many_matches() -> None:

    raw = json.loads(_SOURCE.read_text())
    uri = _ROOT + "alignment.alignment/normalization"
    link = raw[uri]
    raw[uri + "-none"] = {**link, "links": []}
    raw[uri + "-missing-endpoint"] = {**link, "target": None}
    raw[uri + "-unknown-id"] = {
        **link,
        "target": {**link["target"], "objectId": {"value": "other-tokenization"}},
    }
    raw[uri + "-unknown-record"] = {
        **link,
        "target": {
            **link["target"],
            "recordRef": link["target"]["recordRef"] + "-missing",
        },
    }
    raw[uri + "-many"] = {
        **link,
        "links": [
            {"sourceIndices": [6, 7], "targetIndices": [6], "confidence": 0},
            {"sourceIndices": [6], "targetIndices": [6, 8], "label": "alternative"},
            {"sourceIndices": [8], "targetIndices": []},
        ],
    }
    raw[uri + "-out-of-range"] = {
        **link,
        "links": [{"sourceIndices": [14], "targetIndices": [6]}],
    }
    snapshot = LayersSnapshot.from_records(raw)
    absent = snapshot.token_alignment(uri + "-missing-endpoint")
    unresolved = snapshot.token_alignment(uri + "-unknown-id")
    missing = snapshot.token_alignment(uri + "-unknown-record")
    assert absent is None
    assert unresolved == UnresolvedLayersReference(
        link["target"]["recordRef"], "other-tokenization"
    )
    assert missing == UnresolvedLayersReference(
        link["target"]["recordRef"] + "-missing", "presentation-regions"
    )

    none = snapshot.token_alignment(uri + "-none")
    assert isinstance(none, TokenAlignment)
    assert none.forward(none.source.coordinate(6)) == ()

    many = snapshot.token_alignment(uri + "-many")
    assert isinstance(many, TokenAlignment)
    assert many.forward(many.source.coordinate(6)) == (
        many.target.coordinate(6),
        many.target.coordinate(8),
    )
    assert many.backward(many.target.coordinate(6)) == (
        many.source.coordinate(6),
        many.source.coordinate(7),
    )
    assert many.forward(many.source.coordinate(8)) == ()
    assert many.record.links[0].confidence == 0
    assert many.record.links[1].label == "alternative"
    with pytest.raises(LayersSnapshotError, match="no token at index 14"):
        snapshot.token_alignment(uri + "-out-of-range")


def test_region_measurements_select_the_presentation_space_and_keep_zero() -> None:

    raw = json.loads(_SOURCE.read_text())
    judge = _ROOT + "judgment.judgmentSet/reader-01"
    item = raw[judge]["judgments"][0]
    response = item["regionResponses"][0]
    raw[judge]["judgments"].extend(
        [
            {**item, "regionResponses": [{**response, "readingTimeMs": 0}]},
            {**item, "regionResponses": [{**response, "readingTimeMs": None}]},
            {
                **item,
                "regionResponses": [
                    {
                        **response,
                        "region": {
                            "recordRef": response["region"]["recordRef"] + "-unknown"
                        },
                    }
                ],
            },
        ]
    )
    snapshot = LayersSnapshot.from_records(raw)
    link = snapshot.token_alignment(_ROOT + "alignment.alignment/normalization")
    assert isinstance(link, TokenAlignment)
    presented = link.target.coordinate(6)
    with pytest.raises(LayersSnapshotError, match="outside the presentation"):
        snapshot.region_responses(judge, 0, link.source.coordinate(6))
    assert _reading_times(snapshot.region_responses(judge, 0, presented)) == (412,)
    for i, expected in [(1, 0), (2, None)]:
        selected = snapshot.region_responses(judge, i, presented)
        assert _reading_times(selected) == (expected,)
    assert snapshot.region_responses(judge, 0, link.target.coordinate(0)) == ()
    assert snapshot.region_responses(judge, 3, presented) == (
        UnresolvedLayersReference(response["region"]["recordRef"] + "-unknown"),
    )


def test_tokenization_families_and_tensor_axes_are_nominal_in_qiec() -> None:

    snapshot = LayersSnapshot.from_records(json.loads(_SOURCE.read_text()))
    link = snapshot.token_alignment(_ROOT + "alignment.alignment/normalization")
    assert isinstance(link, TokenAlignment)
    source, target = link.source.qiec_axis(), link.target.qiec_axis()
    coordinate = Local(name="coordinate", type=source.coordinate_type)
    entry = NamedComputation(
        name="accept_source",
        id=ComputationId.derive("layers-fixture", "accept_source"),
        telescope=(),
        parameters=(coordinate,),
        body=Return(value=Var(local=coordinate)),
        type=ComputationType(effects=EMPTY_ROW, result=source.coordinate_type),
        origin=SourceOrigin(
            module="layers-fixture",
            structural_path=("accept_source",),
            role="computation",
            source_protocol="layers-fixture",
        ),
    )
    module = QiecModule(
        module="layers-fixture",
        source_protocol="layers-fixture",
        families=(source.family, target.family),
        constructors=source.constructors + target.constructors,
        computations=(entry,),
    )
    validate_module(module)
    assert source.extent.value == target.extent.value
    source_type = tensor_type(REAL, (source.extent,))
    target_type = tensor_type(REAL, (target.extent,))
    assert source_type != target_type
    data = source.labeled_data(list(range(len(source.constructors))))
    declarations = ModuleDeclarations(module)
    assert align_value(data, source_type, declarations, name="scores") == tuple(
        range(len(source.constructors))
    )
    with pytest.raises(AxisDataError, match="dimensions"):
        align_value(data, target_type, declarations, name="scores")

    source_value = source.coordinate_value(link.source.coordinate(6))
    target_value = target.coordinate_value(link.target.coordinate(6))
    assert invoke_entry(module, entry.name, (source_value,)).value == source_value
    with pytest.raises(ExecutionFailure):
        invoke_entry(module, entry.name, (target_value,))
    assert source_value.result_type == source.coordinate_type
    with pytest.raises(LayersSnapshotError, match="different tokenization"):
        source.coordinate_value(link.target.coordinate(6))


def test_alignment_resolves_local_tokenizations_in_an_explicit_segmentation() -> None:

    raw = json.loads(_SOURCE.read_text())
    uri = _ROOT + "alignment.alignment/normalization"
    link = raw[uri]
    segmentation_uri = link["source"]["recordRef"]
    original = raw[segmentation_uri]["tokenizations"][0]
    raw[segmentation_uri]["tokenizations"].append(
        {**original, "uuid": {"value": "another-tokenization"}}
    )
    raw[uri] = {
        **link,
        "source": {"localId": original["uuid"]},
        "target": {"localId": {"value": "another-tokenization"}},
    }
    snapshot = LayersSnapshot.from_records(raw)
    assert snapshot.token_alignment(uri) == UnresolvedLayersReference(
        None, "parser-words"
    )
    resolved = snapshot.token_alignment(uri, segmentation_context=segmentation_uri)
    assert isinstance(resolved, TokenAlignment)
    assert resolved.source.expression == resolved.target.expression
    source = resolved.source.coordinate(6)
    target = resolved.target.coordinate(6)
    assert source != target
    assert resolved.forward(source) == (target,)


def test_empty_tokenization_has_a_closed_empty_qiec_axis() -> None:

    raw = json.loads(_SOURCE.read_text())
    uri = _ROOT + "segmentation.segmentation/parser"
    raw[uri]["tokenizations"][0]["tokens"] = []
    view = LayersSnapshot.from_records(raw).tokenization(uri, "parser-words")
    assert isinstance(view, TokenizationView)
    axis = view.qiec_axis()
    module = QiecModule(
        module="empty-tokenization",
        source_protocol="layers-fixture",
        families=(axis.family,),
        constructors=axis.constructors,
    )
    validate_module(module)
    assert axis.family.closed
    assert axis.extent.value == 0
    assert (
        align_value(
            axis.labeled_data([]),
            tensor_type(REAL, (axis.extent,)),
            ModuleDeclarations(module),
            name="scores",
        )
        == ()
    )


def test_record_models_agree_with_the_lairs_registry() -> None:
    for collection, model in RECORD_MODELS.items():
        assert record_model(collection) is model
    for collection in (
        "pub.layers.defs.objectRef",
        "pub.layers.segmentation.nothing",
        "app.bsky.feed.post",
        "pub.layers.segmentation",
    ):
        assert record_model(collection) is None


def test_a_layers_dependency_binds_the_snapshot_a_file_binding_gives(
    tmp_path: Path,
) -> None:
    repository = Repository.init(tmp_path / "data" / "corpus")
    repository.save_many_raw(json.loads(_SOURCE.read_text()).items())
    revision = repository.commit("Record reading-time fixture")
    write_package(
        tmp_path,
        package_manifest(
            "study",
            "0.1.0",
            extra=(
                f'[data]\ncorpus = {{ layers = "{LAYERS_CORPUS}", '
                f'path = "data/corpus", revision = "{revision}" }}\n'
            ),
        ),
        {"study.lib": LIBRARY.format(value=0.0)},
    )
    (tmp_path / ".qvr").mkdir()
    Workspace(tmp_path).lock()
    module = tmp_path / "study.qvr"
    module.write_text(
        LAYERS_SOURCE.replace('"study.layers.json"', 'dependency "corpus"')
    )
    plan = plan_experiment(module, "reading_times")
    (item,) = plan.data
    assert item.reader == ".layers.json"
    assert item.reader_identity is not None
    assert item.reader_identity.startswith("layers-snapshot/v2/")
    runs = run_experiment(plan, store=store_of(tmp_path))

    (tmp_path / "corpus.layers.json").write_bytes(Workspace(tmp_path).data("corpus"))
    module.write_text(
        LAYERS_SOURCE.replace('"study.layers.json"', '"corpus.layers.json"')
    )
    by_file = plan_experiment(module, "reading_times")
    assert by_file.hash == plan.hash
    assert by_file.data[0].reader_identity == item.reader_identity
    reruns = run_experiment(by_file, store=store_of(tmp_path))
    assert [run.hit for run in reruns] == [True, True]
    assert [at(run.record, "outputs") for run in reruns] == [
        at(run.record, "outputs") for run in runs
    ]
    portable = at(runs[0].record, "inputs", "portable_files")
    assert isinstance(portable, dict)
    assert any(name.startswith("data/corpus/") for name in portable)
