"""Bind an independently requested scored row observation to measured bytes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from struct import pack

import torch

from quivers.qiec.bernoulli_tensor_axis import BernoulliTensorResult
from quivers.qiec.effect_law_schema import _module_digest
from quivers.qiec.effect_plan import _native_digest
from quivers.qiec.effect_stage_schema import EffectScoredBernoulliTensorEvidence
from quivers.qiec.finite_bernoulli_batch import BernoulliRowReplay
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import QiecModule
from quivers.qiec.scored_bernoulli_tensor_replay import (
    ScoredBernoulliTensorReplay,
    check_scored_bernoulli_tensor_replay,
)


@dataclass(frozen=True, slots=True, eq=False)
class ScoredBernoulliTensorEvidenceRequest:
    """Select the original entry and complete float64 replay observation.

    Parameters
    ----------
    computation : ComputationId
        The independently expected nominal source entry.
    axis : str
        The original row-axis label.
    shared, rows : torch.Tensor
        The exact float64 shared prefix and local input table.
    tapes : tuple of BernoulliRowReplay
        The complete ordered address and choice tape for each row.
    shared_direction, row_directions : torch.Tensor
        The exact requested directions in the corresponding float64 domains.
    max_rows, fuel, max_reference_steps : int
        The independent row and physical and aggregate scalar work bounds.
    """

    computation: ComputationId
    axis: str
    shared: torch.Tensor
    rows: torch.Tensor
    tapes: tuple[BernoulliRowReplay, ...]
    shared_direction: torch.Tensor
    row_directions: torch.Tensor
    max_rows: int = 256
    fuel: int = 50_000
    max_reference_steps: int = 1_000_000


def _snapshot(
    request: ScoredBernoulliTensorEvidenceRequest,
) -> ScoredBernoulliTensorEvidenceRequest:
    """Freeze tensor coordinates for both measurement and request hashing.

    Parameters
    ----------
    request : ScoredBernoulliTensorEvidenceRequest
        The independently provided request.

    Returns
    -------
    ScoredBernoulliTensorEvidenceRequest
        A request holding its own tensors for the duration of checking.

    Raises
    ------
    TypeError
        If the request or inputs lack their required host types.
    """
    if not isinstance(request, ScoredBernoulliTensorEvidenceRequest):
        raise TypeError("scored tensor evidence needs an independent replay request")
    shared, rows, shared_direction, row_directions = _snapshot_coordinates(
        request.shared,
        request.rows,
        request.shared_direction,
        request.row_directions,
    )
    return replace(
        request,
        shared=shared,
        rows=rows,
        shared_direction=shared_direction,
        row_directions=row_directions,
    )


def _snapshot_coordinates(
    shared: torch.Tensor,
    rows: torch.Tensor,
    shared_direction: torch.Tensor,
    row_directions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Take the input snapshots used for request binding and remeasurement.

    Parameters
    ----------
    shared, rows, shared_direction, row_directions : torch.Tensor
        The requested inputs and directions.

    Returns
    -------
    tuple of torch.Tensor
        The corresponding detached copies.

    Raises
    ------
    TypeError
        If an input or direction is outside its tensor host type.
    """
    for tensor in (shared, rows, shared_direction, row_directions):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("scored tensor evidence needs tensor inputs and directions")
    return (
        shared.detach().clone(),
        rows.detach().clone(),
        shared_direction.detach().clone(),
        row_directions.detach().clone(),
    )


def _tensor_payload(value: torch.Tensor) -> tuple[str, tuple[int, ...], str, bytes]:
    """Encode finite float64 coordinates in canonical binary order.

    Parameters
    ----------
    value : torch.Tensor
        The exact observed or requested tensor.

    Returns
    -------
    tuple
        Dtype, shape, device label, and row-major big-endian binary64 values.

    Raises
    ------
    ValueError
        If the tensor is outside the finite dense float64 domain.
    """
    if value.dtype != torch.float64 or value.layout != torch.strided:
        raise ValueError("scored tensor evidence needs dense float64 arrays")
    coordinates: list[float] = value.detach().cpu().reshape(-1).tolist()
    if not all(map(isfinite, coordinates)):
        raise ValueError("scored tensor evidence needs finite float64 coordinates")
    return (
        "float64",
        tuple(value.shape),
        str(value.device),
        pack(f">{len(coordinates)}d", *coordinates),
    )


def _tape_payload(tapes: tuple[BernoulliRowReplay, ...]) -> tuple:
    """Encode original axis identities and chronological tape choices.

    Parameters
    ----------
    tapes : tuple of BernoulliRowReplay
        The complete row tapes.

    Returns
    -------
    tuple
        The nominal axis, row ordinal and complete addressed choices.

    Raises
    ------
    TypeError
        If the request contains an unsupported tape wrapper.
    """
    if type(tapes) is not tuple or any(
        type(tape) is not BernoulliRowReplay for tape in tapes
    ):
        raise TypeError("scored tensor evidence needs a tuple of Bernoulli row tapes")
    return tuple((tape.axis, tape.ordinal, tape.choices) for tape in tapes)


def _request_digest(request: ScoredBernoulliTensorEvidenceRequest) -> str:
    """Bind the verifier's exact replay request before measurement.

    Parameters
    ----------
    request : ScoredBernoulliTensorEvidenceRequest
        The checked independent selection and work limits.

    Returns
    -------
    str
        The canonical request digest.

    Raises
    ------
    TypeError
        If the row tapes are outside their host type.
    ValueError
        If a bound or tensor coordinate is invalid.
    """
    bounds = (
        ("max_rows", request.max_rows),
        ("fuel", request.fuel),
        ("max_reference_steps", request.max_reference_steps),
    )
    for name, bound in bounds:
        _validate_limit(name, bound)
    return _native_digest(
        (
            "scored-bernoulli-tensor-request-v1",
            request.computation,
            request.axis,
            _tensor_payload(request.shared),
            _tensor_payload(request.rows),
            _tape_payload(request.tapes),
            _tensor_payload(request.shared_direction),
            _tensor_payload(request.row_directions),
            tuple((name, format(bound, "x")) for name, bound in bounds),
        )
    )


def _measured_digest(result: ScoredBernoulliTensorReplay) -> str:
    """Bind the observed channels and complete executed order.

    Parameters
    ----------
    result : ScoredBernoulliTensorReplay
        The checked physical result and source comparison work.

    Returns
    -------
    str
        The canonical digest of the actual scoped observations.
    """
    return _native_digest(
        (
            "scored-bernoulli-tensor-observation-v1",
            result.stage,
            *_measured_replay_payload(
                result.replay,
                result.request_order,
                result.factor_scores,
                (result.value_jvp, result.log_score_jvp, result.factor_score_jvp),
                result.reference_steps,
            ),
        )
    )


def _measured_replay_payload(
    replay: BernoulliTensorResult,
    request_order: tuple,
    factor_scores: torch.Tensor,
    actions: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    reference_steps: int,
) -> tuple[object, ...]:
    """Encode the common physical replay channels in their original order.

    Parameters
    ----------
    replay, request_order, factor_scores, actions, reference_steps
        The actual replay, merged addresses, factors, value/draw/factor
        directional arrays, and charged scalar comparison work.

    Returns
    -------
    tuple
        The canonical physical replay measurement fields.
    """
    return (
        _tape_payload(replay.tapes),
        request_order,
        _tensor_payload(replay.values),
        _tensor_payload(replay.log_scores),
        _tensor_payload(factor_scores),
        *map(_tensor_payload, actions),
        (
            replay.source_passes,
            replay.source_steps,
            replay.lane_steps,
            reference_steps,
        ),
    )


def _measure(
    source: QiecModule, request: ScoredBernoulliTensorEvidenceRequest, digest: str
) -> EffectScoredBernoulliTensorEvidence:
    """Run the existing checked route and record the resulting measurement.

    Parameters
    ----------
    source, request, digest
        The original module, snapshotted replay request and request digest.

    Returns
    -------
    EffectScoredBernoulliTensorEvidence
        The detached receipt of the completed physical and source comparison.
    """
    observed = check_scored_bernoulli_tensor_replay(
        source,
        request.computation,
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
    return EffectScoredBernoulliTensorEvidence(
        source_digest=observed.source_digest,
        computation=observed.computation,
        request_digest=digest,
        stage=observed.stage,
        staged_digest=observed.staged_digest,
        observation_digest=_measured_digest(observed),
    )


def scored_bernoulli_tensor_evidence(
    source: QiecModule, request: ScoredBernoulliTensorEvidenceRequest
) -> EffectScoredBernoulliTensorEvidence:
    """Record a checked scored row comparison and its exact measured bytes.

    Parameters
    ----------
    source : QiecModule
        The original checked program containing the entry.
    request : ScoredBernoulliTensorEvidenceRequest
        The exact tensors, original tapes and checked resource limits.

    Returns
    -------
    EffectScoredBernoulliTensorEvidence
        The source-bound receipt of the completed comparison.

    Raises
    ------
    ValueError
        If a requested coordinate or checked observation fails.
    TypeError
        If the request, tensor or tape uses an unsupported host type.
    JvpUnsupported
        If the source leaves the scored row fragment.
    JvpLimit
        If the selected replay reaches a work limit.
    """
    frozen = _snapshot(request)
    return _measure(source, frozen, _request_digest(frozen))


def verify_scored_bernoulli_tensor_evidence(
    source: QiecModule,
    evidence: EffectScoredBernoulliTensorEvidence,
    *,
    request: ScoredBernoulliTensorEvidenceRequest,
) -> EffectScoredBernoulliTensorEvidence:
    """Repeat the scored row comparison and require exact measured bytes.

    This verification uses the independently supplied request and fails if
    the working execution domain produces different measured bytes.

    Parameters
    ----------
    source : QiecModule
        The independently expected original checked program.
    evidence : EffectScoredBernoulliTensorEvidence
        The inert receipt to verify.
    request : ScoredBernoulliTensorEvidenceRequest
        The verifier's own exact entry and replay.

    Returns
    -------
    EffectScoredBernoulliTensorEvidence
        The freshly measured matching receipt.

    Raises
    ------
    ValueError
        If the source, request, graph or measured bytes disagree.
    TypeError
        If the receipt or request is outside its supported host scope.
    JvpUnsupported
        If the source leaves the scored row fragment.
    JvpLimit
        If the independently selected replay reaches a work limit.
    """
    if not isinstance(evidence, EffectScoredBernoulliTensorEvidence):
        raise TypeError("scored tensor verification needs a detached scored receipt")
    frozen = _snapshot(request)
    if (
        evidence.computation != frozen.computation
        or evidence.source_digest != _module_digest(source)
    ):
        raise ValueError(
            "scored tensor evidence names a different checked source or entry"
        )
    digest = _request_digest(frozen)
    if evidence.request_digest != digest:
        raise ValueError("scored tensor evidence names a different independent request")
    observed = _measure(source, frozen, digest)
    if observed.staged_digest != evidence.staged_digest:
        raise ValueError("scored tensor evidence names a different selected graph")
    if observed != evidence:
        raise ValueError("scored tensor evidence measured bytes differ after replay")
    return observed


__all__ = [
    "ScoredBernoulliTensorEvidenceRequest",
    "scored_bernoulli_tensor_evidence",
    "verify_scored_bernoulli_tensor_evidence",
]
