"""Immutable experiment records alongside the reusable point cache."""

from __future__ import annotations

from quivers._document_evidence import RunRef, canonical, decode
from quivers.experiments.errors import ExperimentError
from quivers.experiments.provenance import outputs_digest
from quivers.incremental.store import ArtifactStore
from quivers.qiec.serialization import JsonValue

__all__ = ["read_run"]

RUN_NAMESPACE = "experiment-run"


def retain_run(store: ArtifactStore, record: JsonValue) -> RunRef:
    """Publish the record before installing or updating a reusable cache entry."""
    ref = RunRef.of(record)
    if store.get(RUN_NAMESPACE, ref.record, immutable=True) is None:
        store.put(
            RUN_NAMESPACE,
            ref.record,
            canonical({"record": record, "outputs_digest": outputs_digest(record)}),
            label=f"immutable run {ref.point}",
            immutable=True,
        )
    return ref


def read_run(store: ArtifactStore, identity: str) -> tuple[JsonValue, RunRef]:
    """Load and verify the exact nominated record."""
    payload = store.get(RUN_NAMESPACE, identity, immutable=True)
    if payload is None:
        raise ExperimentError(
            "evidence-missing", f"immutable run {identity} is missing"
        )
    try:
        envelope = decode(payload)
        record = envelope["record"]
        ref = RunRef.of(record)
        if ref.record != identity or envelope["outputs_digest"] != outputs_digest(
            record
        ):
            raise ValueError("run or outputs checksum differs")
    except (ValueError, TypeError, AttributeError, KeyError) as error:
        raise ExperimentError(
            "evidence-corrupt", f"invalid run {identity}: {error}"
        ) from error
    return record, ref
