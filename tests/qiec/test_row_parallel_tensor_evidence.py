"""Bind nominal row observations to the independent full replay request."""

import json
from dataclasses import replace
from importlib import import_module

import pytest
import torch

from quivers.qiec import (
    BernoulliRowReplay,
    EffectRowParallelTensorEvidence,
    RowParallelTensorEvidenceRequest,
    SerializationError,
    dumps,
    loads,
    row_parallel_tensor_evidence,
    verify_row_parallel_tensor_evidence,
)
from tests.qiec import test_declared_row_parallel_operation as declared
from tests.qiec import test_effect_bernoulli_tensor_replay as physical


def _request():
    plan, declarations, site, _ = declared._mixed()
    shared, rows, tapes, ds, drows = physical._request(site, torch.float64)
    return plan.bundle.module, RowParallelTensorEvidenceRequest(
        plan.computation, declarations, "Rows", shared, rows, tapes, ds, drows
    )


def _roundtrip(evidence):
    wire = dumps(evidence)
    restored = loads(wire)
    assert isinstance(restored, EffectRowParallelTensorEvidence)
    assert dumps(restored) == wire
    return restored


def test_roundtrip_preserves_visible_ordered_nominal_set_and_row_label():
    source, request = _request()
    evidence = _roundtrip(row_parallel_tensor_evidence(source, request))
    assert evidence.stage == "row-parallel-tensor-replay"
    assert evidence.axis == "Rows"
    assert evidence.operations == tuple(
        (entry.instance, entry.operation, entry.implementation)
        for entry in request.declarations
    )
    independent, expected = _request()
    assert (
        verify_row_parallel_tensor_evidence(independent, evidence, request=expected)
        == evidence
    )


def test_an_unchanged_numeric_observation_still_binds_the_exact_request():
    source, request = _request()
    evidence = _roundtrip(row_parallel_tensor_evidence(source, request))
    reversed_request = replace(
        request, declarations=tuple(reversed(request.declarations))
    )
    reordered = row_parallel_tensor_evidence(source, reversed_request)
    assert evidence.observation_digest == reordered.observation_digest
    assert evidence.request_digest != reordered.request_digest
    first, second = request.tapes
    first_rule, second_rule, peer = request.declarations
    for changed in (
        reversed_request,
        replace(
            request,
            declarations=(
                first_rule,
                second_rule,
                replace(peer, implementation=first_rule.implementation),
            ),
        ),
        replace(request, axis="another"),
        replace(request, tapes=(second, first)),
        replace(request, rows=request.rows.flatten()),
        replace(request, shared_direction=-request.shared_direction),
        replace(request, max_reference_steps=request.max_reference_steps + 1),
    ):
        with pytest.raises(
            ValueError, match="different independent request or operation set"
        ):
            verify_row_parallel_tensor_evidence(source, evidence, request=changed)
    forged = _roundtrip(evidence.with_(operations=tuple(reversed(evidence.operations))))
    with pytest.raises(
        ValueError, match="different independent request or operation set"
    ):
        verify_row_parallel_tensor_evidence(source, forged, request=request)
    changed_plan, _, _, _ = declared._fixture(
        declared._MIXED + "\ndefine unused(x : Real) : Real !{} =\n    return x\n"
    )
    changed_source = changed_plan.bundle.module
    changed = row_parallel_tensor_evidence(changed_source, request)
    assert changed.computation == evidence.computation
    assert changed.observation_digest == evidence.observation_digest
    with pytest.raises(ValueError, match="different checked source or entry"):
        verify_row_parallel_tensor_evidence(changed_source, evidence, request=request)


@pytest.mark.parametrize("change", ("identity", "operation_value", "operation_jvp"))
def test_measured_addresses_and_operation_channels_require_exact_bytes(
    change, monkeypatch
):
    implementation = import_module("quivers.qiec.row_parallel_tensor_evidence")
    normal = implementation.check_row_parallel_tensor_replay
    source, request = _request()
    reference = row_parallel_tensor_evidence(source, request)

    def mutate(*args, **kwargs):
        result = normal(*args, **kwargs)
        if change == "identity":
            first, second, third, *tail = result.request_order
            altered = (third[0], first[1], first[2])
            assert altered != first
            return replace(result, request_order=(altered, second, third, *tail))
        field = "operation_values" if change == "operation_value" else "operation_jvp"
        old = getattr(result, field)
        new = old.clone()
        new[0, 0] = torch.nextafter(old[0, 0], old.new_tensor(float("inf")))
        assert torch.allclose(old, new) and not torch.equal(old, new)
        return replace(result, **{field: new})

    with monkeypatch.context() as instrumented:
        instrumented.setattr(implementation, "check_row_parallel_tensor_replay", mutate)
        mutant = _roundtrip(row_parallel_tensor_evidence(source, request))
    assert mutant.operations == reference.operations
    assert mutant.staged_digest == reference.staged_digest
    assert mutant.observation_digest != reference.observation_digest
    with pytest.raises(ValueError, match="measured bytes differ after replay"):
        verify_row_parallel_tensor_evidence(source, mutant, request=request)


def test_wire_refuses_an_unknown_stage_and_nonunique_operation_key():
    source, request = _request()
    evidence = row_parallel_tensor_evidence(source, request)
    data = json.loads(dumps(evidence))
    stage = next(field for field in data["root"]["fields"] if field["name"] == "stage")
    stage["value"] = "scored-bernoulli-tensor-replay"
    with pytest.raises(
        SerializationError, match="EffectRowParallelTensorEvidence.stage"
    ):
        loads(json.dumps(data))
    stage["value"] = evidence.stage
    encoded = next(
        field for field in data["root"]["fields"] if field["name"] == "operations"
    )
    first = encoded["value"]["$tuple"][0]
    encoded["value"]["$tuple"] = [first, first]
    with pytest.raises(SerializationError, match="distinct nominal operation keys"):
        loads(json.dumps(data))


def test_deterministic_scored_evidence_can_roundtrip_zero_draw_columns():
    text = (
        declared._SOURCE.replace("Real !{random, score, lane}", "Real !{score, lane}")
        .replace("        let b <- flip(q)\n", "")
        .replace("return x + s * real(b)", "return x + s * q")
    )
    plan, operation, site, _ = declared._fixture(text)
    shared, rows, _, ds, drows = physical._request(site, torch.float64)
    tapes = tuple(BernoulliRowReplay("Rows", ordinal, ()) for ordinal in range(2))
    request = RowParallelTensorEvidenceRequest(
        plan.computation, (operation,), "Rows", shared, rows, tapes, ds, drows
    )
    source = plan.bundle.module
    evidence = _roundtrip(row_parallel_tensor_evidence(source, request))
    assert (
        verify_row_parallel_tensor_evidence(source, evidence, request=request)
        == evidence
    )
