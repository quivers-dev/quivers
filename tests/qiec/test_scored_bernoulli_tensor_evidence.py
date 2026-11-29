"""Verify detached scored observations under an independent request."""

import json
from dataclasses import replace
from importlib import import_module

import pytest
import torch

from quivers.qiec import (
    EffectScoredBernoulliTensorEvidence,
    ScoredBernoulliTensorEvidenceRequest,
    SerializationError,
    dumps,
    loads,
    scored_bernoulli_tensor_evidence,
    verify_scored_bernoulli_tensor_evidence,
)
from tests.qiec import test_effect_bernoulli_tensor_replay as physical
from tests.qiec import test_scored_bernoulli_tensor_replay as scored


def _fixture(source=scored._SOURCE):
    plan, site = physical._plan("subject", source)
    shared, rows, tapes, ds, drows = physical._request(site, torch.float64)
    request = ScoredBernoulliTensorEvidenceRequest(
        plan.computation, "Rows", shared, rows, tapes, ds, drows
    )
    return plan, request


def _roundtrip(evidence):
    wire = dumps(evidence)
    decoded = loads(wire)
    assert isinstance(decoded, EffectScoredBernoulliTensorEvidence)
    assert dumps(decoded) == wire
    return decoded


def test_scored_receipt_remeasures_against_an_independent_module_and_request():
    plan, request = _fixture()
    restored = _roundtrip(scored_bernoulli_tensor_evidence(plan.bundle.module, request))
    independent, expected = _fixture()
    actual = scored._run(
        independent,
        (
            expected.shared,
            expected.rows,
            expected.tapes,
            expected.shared_direction,
            expected.row_directions,
        ),
    )
    assert restored.stage == actual.stage
    assert restored.source_digest == actual.source_digest
    assert restored.staged_digest == actual.staged_digest
    assert restored.computation == independent.computation
    assert (
        verify_scored_bernoulli_tensor_evidence(
            independent.bundle.module, restored, request=expected
        )
        == restored
    )


def test_scored_receipt_rejects_a_stale_nominal_source_even_at_the_same_outcome():
    plan, request = _fixture()
    receipt = _roundtrip(scored_bernoulli_tensor_evidence(plan.bundle.module, request))
    changed, same_request = _fixture(
        scored._SOURCE + "\ndefine unused(x : Real) : Real !{} =\n    return 2.0 * x\n"
    )
    changed_receipt = scored_bernoulli_tensor_evidence(
        changed.bundle.module, same_request
    )
    assert changed_receipt.computation == receipt.computation
    assert changed_receipt.request_digest == receipt.request_digest
    assert changed_receipt.observation_digest == receipt.observation_digest
    with pytest.raises(ValueError, match="different checked source or entry"):
        verify_scored_bernoulli_tensor_evidence(
            changed.bundle.module, receipt, request=same_request
        )


def test_scored_receipt_binds_tape_axis_order_and_all_independent_coordinates():
    plan, request = _fixture()
    source = plan.bundle.module
    receipt = _roundtrip(scored_bernoulli_tensor_evidence(source, request))
    first, second = request.tapes
    address, answer = first.choices[0]
    for changed in (
        replace(request, axis="Other"),
        replace(request, tapes=(second, first)),
        replace(
            request,
            tapes=(replace(first, choices=tuple(reversed(first.choices))), second),
        ),
        replace(
            request,
            tapes=(
                replace(first, choices=((address, not answer), *first.choices[1:])),
                second,
            ),
        ),
        replace(request, shared=request.shared + 1),
        replace(request, rows=request.rows.flatten()),
        replace(request, rows=request.rows + 1),
        replace(request, shared_direction=-request.shared_direction),
        replace(request, row_directions=-request.row_directions),
        replace(request, max_rows=request.max_rows + 1),
        replace(request, fuel=request.fuel + 1),
        replace(request, max_reference_steps=request.max_reference_steps + 1),
    ):
        with pytest.raises(ValueError, match="different independent request"):
            verify_scored_bernoulli_tensor_evidence(source, receipt, request=changed)
    forged_graph = _roundtrip(receipt.with_(staged_digest="a" * 64))
    with pytest.raises(ValueError, match="different selected graph"):
        verify_scored_bernoulli_tensor_evidence(source, forged_graph, request=request)


@pytest.mark.parametrize(
    "changed", ("schedule", "factor-log", "draw-jvp", "factor-jvp")
)
def test_scored_receipt_detects_measured_schedule_and_single_ulp_changes(
    monkeypatch, changed
):
    implementation = import_module("quivers.qiec.scored_bernoulli_tensor_evidence")
    original = implementation.check_scored_bernoulli_tensor_replay
    plan, request = _fixture()
    source = plan.bundle.module
    checked = _roundtrip(scored_bernoulli_tensor_evidence(source, request))

    def alter(*args, **kwargs):
        result = original(*args, **kwargs)
        if changed == "schedule":
            first, second, *rest = result.request_order
            assert first[0] == "factor" and second[0] == "draw"
            return replace(result, request_order=(second, first, *rest))
        field = {
            "factor-log": "factor_scores",
            "draw-jvp": "log_score_jvp",
            "factor-jvp": "factor_score_jvp",
        }[changed]
        old = getattr(result, field)
        new = old.clone()
        new[0, 0] = torch.nextafter(old[0, 0], old.new_tensor(float("inf")))
        assert torch.allclose(old, new) and not torch.equal(old, new)
        return replace(result, **{field: new})

    with monkeypatch.context() as instrumented:
        instrumented.setattr(
            implementation, "check_scored_bernoulli_tensor_replay", alter
        )
        stale = _roundtrip(scored_bernoulli_tensor_evidence(source, request))
    assert stale.request_digest == checked.request_digest
    assert stale.staged_digest == checked.staged_digest
    assert stale.observation_digest != checked.observation_digest
    with pytest.raises(ValueError, match="measured bytes differ after replay"):
        verify_scored_bernoulli_tensor_evidence(source, stale, request=request)


def test_scored_receipt_refuses_an_old_stage_name_on_the_wire():
    plan, request = _fixture()
    data = json.loads(
        dumps(scored_bernoulli_tensor_evidence(plan.bundle.module, request))
    )
    stage = next(field for field in data["root"]["fields"] if field["name"] == "stage")
    stage["value"] = "finite-bernoulli-batch"
    with pytest.raises(
        SerializationError, match="EffectScoredBernoulliTensorEvidence.stage"
    ):
        loads(json.dumps(data))
