"""Bind a nominal row replay, its declaration set and its measured bytes."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from quivers.qiec.effect_law_schema import _module_digest
from quivers.qiec.effect_plan import _native_digest
from quivers.qiec.effect_stage_schema import EffectRowParallelTensorEvidence
from quivers.qiec.finite_bernoulli_batch import BernoulliRowReplay
from quivers.qiec.identifiers import ComputationId, EffectInstanceId, OperationId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import QiecModule
from quivers.qiec.row_parallel_tensor_replay import (
    RowParallelOperation,
    check_row_parallel_tensor_replay,
)
from quivers.qiec.scored_bernoulli_tensor_evidence import (
    _measured_replay_payload,
    _snapshot_coordinates,
    _tape_payload,
    _tensor_payload,
)

type _OperationSet = tuple[tuple[EffectInstanceId, OperationId, ComputationId], ...]


@dataclass(frozen=True, slots=True, eq=False)
class RowParallelTensorEvidenceRequest:
    """Select the exact independent compilation and fixed-tape observation.

    Parameters
    ----------
    computation : ComputationId
        The nominal original entry.
    declarations : tuple of RowParallelOperation
        The exact ordered nominal interpretations, one per operation key.
    axis : str
        The original label carried by every row tape.
    shared, rows : torch.Tensor
        The float64 input prefix and independent row table.
    tapes : tuple of BernoulliRowReplay
        Complete original choices. Deterministic rows have empty tapes.
    shared_direction, row_directions : torch.Tensor
        The corresponding float64 directions.
    max_rows, fuel, max_reference_steps : int
        The independent row, physical and aggregate scalar work bounds.
    """

    computation: ComputationId
    declarations: tuple[RowParallelOperation, ...]
    axis: str
    shared: torch.Tensor
    rows: torch.Tensor
    tapes: tuple[BernoulliRowReplay, ...]
    shared_direction: torch.Tensor
    row_directions: torch.Tensor
    max_rows: int = 256
    fuel: int = 50_000
    max_reference_steps: int = 1_000_000


def _operations(declarations: tuple[RowParallelOperation, ...]) -> _OperationSet:
    """Encode the complete original list of nominal declaration keys.

    Parameters
    ----------
    declarations : tuple of RowParallelOperation
        The independently chosen bindings.

    Returns
    -------
    tuple
        Instance, operation and implementation identities in request order.

    Raises
    ------
    TypeError
        If a declaration list is empty or contains an unsupported type.
    """
    if (
        type(declarations) is not tuple
        or not declarations
        or any(not isinstance(item, RowParallelOperation) for item in declarations)
    ):
        raise TypeError("row-parallel evidence needs a nonempty tuple of declarations")
    return tuple(
        (item.instance, item.operation, item.implementation) for item in declarations
    )


def _bound_request(
    request: RowParallelTensorEvidenceRequest,
) -> tuple[RowParallelTensorEvidenceRequest, _OperationSet, str]:
    """Freeze the independently supplied tensors and bind the complete request.

    Parameters
    ----------
    request : RowParallelTensorEvidenceRequest
        The nominal selection, numeric arrays and original replay.

    Returns
    -------
    tuple
        The snapshotted request, ordered operation set and request digest.

    Raises
    ------
    TypeError
        If the input request uses an unsupported host type.
    ValueError
        If a bound or coordinate is invalid.
    """
    if not isinstance(request, RowParallelTensorEvidenceRequest):
        raise TypeError("row-parallel evidence needs an independent replay request")
    bounds = (
        ("max_rows", request.max_rows),
        ("fuel", request.fuel),
        ("max_reference_steps", request.max_reference_steps),
    )
    for name, value in bounds:
        _validate_limit(name, value)
    operations = _operations(request.declarations)
    shared, rows, ds, drows = _snapshot_coordinates(
        request.shared, request.rows, request.shared_direction, request.row_directions
    )
    frozen = replace(
        request, shared=shared, rows=rows, shared_direction=ds, row_directions=drows
    )
    digest = _native_digest(
        (
            "row-parallel-tensor-request-v1",
            frozen.computation,
            operations,
            frozen.axis,
            _tensor_payload(shared),
            _tensor_payload(rows),
            _tape_payload(frozen.tapes),
            _tensor_payload(ds),
            _tensor_payload(drows),
            tuple((name, format(value, "x")) for name, value in bounds),
        )
    )
    return frozen, operations, digest


def _measure(
    source: QiecModule, request: RowParallelTensorEvidenceRequest, digest: str
) -> EffectRowParallelTensorEvidence:
    """Run the exact checked comparison and record the actual measured bytes.

    Parameters
    ----------
    source, request, digest
        The checked source, bound immutable coordinates and request digest.

    Returns
    -------
    EffectRowParallelTensorEvidence
        The inert measurement receipt and visible nominal operation set.
    """
    result = check_row_parallel_tensor_replay(
        source,
        request.computation,
        request.declarations,
        request.axis,
        request.shared,
        request.rows,
        request.tapes,
        shared_direction=request.shared_direction,
        row_directions=request.row_directions,
        max_rows=request.max_rows,
        fuel=request.fuel,
        max_reference_steps=request.max_reference_steps,
    )
    observed = _native_digest(
        (
            "row-parallel-tensor-observation-v1",
            result.stage,
            *_measured_replay_payload(
                result.replay,
                result.request_order,
                result.factor_scores,
                (result.value_jvp, result.draw_jvp, result.factor_jvp),
                result.reference_steps,
            ),
            _tensor_payload(result.operation_values),
            _tensor_payload(result.operation_jvp),
        )
    )
    return EffectRowParallelTensorEvidence(
        source_digest=result.source_digest,
        computation=result.computation,
        axis=request.axis,
        operations=_operations(result.declarations),
        request_digest=digest,
        stage=result.stage,
        staged_digest=result.staged_digest,
        observation_digest=observed,
    )


def row_parallel_tensor_evidence(
    source: QiecModule, request: RowParallelTensorEvidenceRequest
) -> EffectRowParallelTensorEvidence:
    """Record the completed source check and native measured bytes.

    Parameters
    ----------
    source : QiecModule
        The original checked source.
    request : RowParallelTensorEvidenceRequest
        The independent typed declaration set, tensors and original tapes.

    Returns
    -------
    EffectRowParallelTensorEvidence
        The detached stage receipt.

    Raises
    ------
    TypeError
        If a request or tensor uses an unsupported host type.
    ValueError
        If a requested coordinate or observed result is invalid.
    JvpUnsupported
        If the declaration or graph leaves the checked row fragment.
    JvpLimit
        If the physical or reference replay reaches its work limit.
    """
    frozen, _, digest = _bound_request(request)
    return _measure(source, frozen, digest)


def verify_row_parallel_tensor_evidence(
    source: QiecModule,
    evidence: EffectRowParallelTensorEvidence,
    *,
    request: RowParallelTensorEvidenceRequest,
) -> EffectRowParallelTensorEvidence:
    """Repeat the independently selected check and compare exact measured bytes.

    Device labels are part of the exact request. Repeating the same
    request in another execution environment can produce different bytes.

    Parameters
    ----------
    source : QiecModule
        The independently expected checked source.
    evidence : EffectRowParallelTensorEvidence
        The inert receipt to match.
    request : RowParallelTensorEvidenceRequest
        The verifier's own declaration, input and replay selection.

    Returns
    -------
    EffectRowParallelTensorEvidence
        The freshly measured matching receipt.

    Raises
    ------
    TypeError
        If a receipt or request uses an unsupported host type.
    ValueError
        If the source, request, declaration, graph or measurement differs.
    JvpUnsupported
        If the requested scope leaves the checked row fragment.
    JvpLimit
        If the independent replay reaches its work limit.
    """
    if not isinstance(evidence, EffectRowParallelTensorEvidence):
        raise TypeError("row-parallel verification needs a detached row receipt")
    frozen, operations, digest = _bound_request(request)
    if (
        evidence.source_digest != _module_digest(source)
        or evidence.computation != frozen.computation
    ):
        raise ValueError(
            "row-parallel evidence names a different checked source or entry"
        )
    if (
        evidence.operations != operations
        or evidence.axis != frozen.axis
        or evidence.request_digest != digest
    ):
        raise ValueError(
            "row-parallel evidence names a different independent request or operation set"
        )
    checked = _measure(source, frozen, digest)
    if checked.staged_digest != evidence.staged_digest:
        raise ValueError("row-parallel evidence names a different selected graph")
    if checked != evidence:
        raise ValueError("row-parallel evidence measured bytes differ after replay")
    return checked


__all__ = [
    "RowParallelTensorEvidenceRequest",
    "row_parallel_tensor_evidence",
    "verify_row_parallel_tensor_evidence",
]
