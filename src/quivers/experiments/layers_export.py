"""Write derived Layers records and their provenance after an experiment run."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile

from quivers._atomic import publish_once
from quivers.experiments.data import PIN_ALGORITHM, checked_data_reader, file_digest
from quivers.layers import (
    SNAPSHOT_SUFFIX,
    LayersSnapshot,
    LayersSnapshotError,
    TokenAlignment,
    TokenizationView,
)
from quivers.layers.snapshot import decode_record
from quivers.experiments.provenance import outputs_digest, prov_document
from quivers.experiments.runner import RECORD_FORMAT
from quivers.qiec.serialization import JsonValue

__all__ = ["write_derived_layers"]


def _source_pin(snapshot: LayersSnapshot, record: JsonValue) -> dict[str, JsonValue]:
    if (
        not isinstance(record, dict)
        or record.get("format") != RECORD_FORMAT
        or not all(
            isinstance(record.get(field), str) and record[field]
            for field in ("hash", "engine")
        )
    ):
        raise LayersSnapshotError("expected a completed QVR experiment run record")
    inputs = record.get("inputs")
    data = inputs.get("data") if isinstance(inputs, dict) else None
    reader = checked_data_reader(Path(f"source{SNAPSHOT_SUFFIX}"))
    assert reader is not None
    identity = reader.identity()
    if not isinstance(data, list) or not any(
        isinstance(item, dict)
        and item.get("algorithm") == PIN_ALGORITHM
        and item.get("digest") == snapshot.digest
        and item.get("reader") == identity
        for item in data
    ):
        raise LayersSnapshotError("the run does not name this pinned Layers snapshot")
    return record


def _derived_record(
    snapshot: LayersSnapshot,
    uri: str,
    raw: JsonValue,
    sources: set[str],
) -> tuple[dict[str, JsonValue], set[str]]:
    from lairs.records import alignment, annotation, expression, segmentation

    if uri in snapshot.records:
        raise LayersSnapshotError(
            f"{uri}: derived record already exists in the snapshot"
        )
    if not isinstance(raw, dict):
        raise LayersSnapshotError(f"{uri}: expected a Layers record object")
    body = dict(raw)
    given_metadata = body.get("metadata")
    if given_metadata is not None and not isinstance(given_metadata, dict):
        raise LayersSnapshotError(f"{uri}: expected a Layers metadata object")
    metadata = dict(given_metadata or {})
    metadata.setdefault("tool", "Quivers")
    body["metadata"] = metadata
    model = decode_record(uri, body)

    if not isinstance(model, (annotation.AnnotationLayer, alignment.Alignment)):
        raise LayersSnapshotError(f"{uri}: expected an annotation layer or alignment")
    originals = () if model.metadata is None else (model.metadata.dependencies or ())
    mentioned = {ref.recordRef for ref in originals if ref.recordRef is not None}
    required = sources | mentioned
    if model.expression is not None:
        required.add(model.expression)
    if isinstance(model, alignment.Alignment):
        for endpoint in (model.source, model.target):
            if endpoint is None or endpoint.recordRef is None:
                raise LayersSnapshotError(
                    f"{uri}: each alignment endpoint needs a source record AT-URI"
                )
            required.add(endpoint.recordRef)
    missing = required - snapshot.records.keys()
    if missing:
        raise LayersSnapshotError(
            f"{uri}: source records are absent from the snapshot: {', '.join(sorted(missing))}"
        )
    if model.expression is not None and not isinstance(
        snapshot.records[model.expression], expression.Expression
    ):
        raise LayersSnapshotError(f"{uri}: expected an expression record")

    if isinstance(model, annotation.AnnotationLayer):
        positions = tuple(
            point
            for item in model.annotations
            for point in (item.tokenIndex, item.headIndex, item.targetIndex)
            if point is not None and point != -1
        )
        if model.tokenizationId is None:
            if positions:
                raise LayersSnapshotError(
                    f"{uri}: token positions require a tokenization UUID"
                )
        else:
            views = [
                view
                for source in sorted(required)
                if isinstance(snapshot.records[source], segmentation.Segmentation)
                if isinstance(
                    view := snapshot.tokenization(source, model.tokenizationId.value),
                    TokenizationView,
                )
                and view.expression == model.expression
            ]
            if len(views) != 1:
                raise LayersSnapshotError(
                    f"{uri}: identify one source segmentation for the layer's tokenization"
                )
            for position in positions:
                views[0].coordinate(position)
    elif model.kind == "tokenization-to-tokenization":
        assert model.source is not None and model.target is not None
        left = snapshot._alignment_endpoint(uri, model.source, None)
        right = snapshot._alignment_endpoint(uri, model.target, None)
        if not isinstance(left, TokenizationView) or not isinstance(
            right, TokenizationView
        ):
            raise LayersSnapshotError(
                f"{uri}: an alignment endpoint's tokenization is absent"
            )
        TokenAlignment(left, right, model)

    raw_dependencies = metadata.get("dependencies")
    if raw_dependencies is not None and not isinstance(raw_dependencies, list):
        raise LayersSnapshotError(f"{uri}: expected an array of source dependencies")
    dependencies = [] if raw_dependencies is None else list(raw_dependencies)
    dependencies.extend(
        {"recordRef": source} for source in sorted(required - mentioned)
    )
    metadata["dependencies"] = dependencies
    return body, required


def write_derived_layers(
    path: Path,
    snapshot: LayersSnapshot,
    run_record: JsonValue,
    records: Mapping[str, JsonValue],
    *,
    source_records: Sequence[str] = (),
) -> str:
    """Write validated Layers annotation layers or alignments to a new JSON file.

    Parameters
    ----------
    path
        A new local file path in an existing directory.
    snapshot
        The pinned Layers input referenced by the completed run.
    run_record
        A point record produced by an experiment run.
    records
        New AT-URIs mapped to their Layers JSON record values.
    source_records
        Extra source record AT-URIs. Include the relevant segmentation for
        an annotation layer that names a tokenization UUID.

    Returns
    -------
    str
        The BLAKE3 digest of the exported bytes.

    Raises
    ------
    LayersSnapshotError
        If a record, its references, or the run's source pin fails validation.
    ExperimentError
        If the run record lacks required provenance.
    OSError
        If the file already exists or cannot be written.
    """
    record = _source_pin(snapshot, run_record)
    if not records:
        raise LayersSnapshotError("expected at least one derived Layers record")

    from lairs.atproto._car import record_cid

    sources = set(source_records)
    used: set[str] = set()
    derived = {}
    for uri, value in records.items():
        derived[uri], required = _derived_record(snapshot, uri, value, sources)
        used.update(required)
    checked = LayersSnapshot.from_records(derived)
    upstream = json.loads(snapshot.to_bytes())["records"]
    payload = json.dumps(
        {
            "format": "quivers-layers-export/v1",
            "source": {
                "digest": snapshot.digest,
                "schema": snapshot.schema,
                "revision": snapshot.revision,
                "records": {uri: record_cid(upstream[uri]) for uri in used},
            },
            "run": {
                "hash": record["hash"],
                "engine": record["engine"],
                "outputs": outputs_digest(record),
                "provenance": prov_document(record),
            },
            "derived": json.loads(checked.to_bytes()),
        },
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    staged = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        publish_once(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return file_digest(payload)
