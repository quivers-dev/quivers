"""Verify detached weighted graph selection against independently checked source."""

from dataclasses import replace
from hashlib import sha256
import json

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EffectWeightedValueEvidence,
    FiniteLawUnsupported,
    QiecModule,
    SerializationError,
    dumps,
    loads,
    validate_module,
)
from quivers.qiec import weighted_value_projection
from tests.qiec.test_weighted_value_projection import _plan, _source


def _digest(executable):
    return sha256(dumps(executable).encode("utf-8")).hexdigest()


def _roundtrip(evidence):
    wire = dumps(evidence)
    restored = loads(wire)
    assert isinstance(restored, EffectWeightedValueEvidence)
    assert dumps(restored) == wire
    return restored


def test_receipt_binds_actual_selected_graph_and_independent_request(monkeypatch):
    plan, request, _ = _plan(2, 2)
    selected = plan.select_weighted_value(request)
    graph = loads(dumps(selected.executable))
    assert isinstance(graph, QiecModule)
    ordinary = dumps(plan.target_evidence("pyro"))
    independent, own_request, _ = _plan(2, 2)

    def unexpected_execution(*args, **kwargs):
        pytest.fail("a structural receipt should not execute the graph")

    monkeypatch.setattr(
        weighted_value_projection, "_evaluate_finite", unexpected_execution
    )
    observed = _roundtrip(plan.weighted_value_evidence(request))
    assert observed.stage == "weighted-shared-value"
    assert observed.observation == "returned-value"
    assert observed.computation == plan.computation
    assert observed.source_digest == _digest(plan.bundle.module)
    assert observed.staged_digest == _digest(graph) != observed.source_digest
    assert observed.request_sites == selected.request_sites
    assert observed.resume_sites == selected.resume_sites
    assert (
        observed.syntax_nodes,
        observed.operand_slots,
        observed.outer_operands,
        observed.requests,
        observed.occurrences,
        observed.leaves,
    ) == (
        selected.cost.syntax_nodes,
        selected.cost.operand_slots,
        selected.cost.outer_operands,
        selected.cost.requests,
        selected.cost.occurrences,
        selected.cost.leaves,
    )
    assert (
        independent.verify_weighted_value_evidence(
            observed, request=own_request, executable=graph
        )
        == observed
    )
    assert dumps(plan.target_evidence("pyro")) == ordinary


def test_same_graph_under_another_allowed_bound_has_a_distinct_request():
    plan, request, names = _plan(2, 1)
    receipt = _roundtrip(plan.weighted_value_evidence(request))
    for limits in (
        {"max_syntax_nodes": request.max_syntax_nodes + 1},
        {"max_occurrences": request.max_occurrences + 1},
    ):
        changed = replace(request, **limits)
        observed = plan.weighted_value_evidence(changed)
        assert observed.staged_digest == receipt.staged_digest
        assert observed.request_digest != receipt.request_digest
        with pytest.raises(ValueError, match="different request"):
            plan.verify_weighted_value_evidence(receipt, request=changed)
    for changed in (
        replace(request, addition=names["coefficient"]),
        replace(request, action=names["add"]),
        replace(request, computation=names["untouched"]),
        replace(request, observation="addressed-trace"),
    ):
        with pytest.raises(ValueError, match="different request"):
            plan.verify_weighted_value_evidence(receipt, request=changed)
    with pytest.raises(FiniteLawUnsupported, match="only the returned value"):
        plan.weighted_value_evidence(replace(request, observation="addressed-trace"))


def test_stale_source_is_rejected_even_when_the_selected_graph_is_identical():
    plan, request, _ = _plan(2, 1)
    receipt = _roundtrip(plan.weighted_value_evidence(request))
    source = _source(2, 1).replace(
        "define untouched(x : Bool) : Bool !{} =\n    return x",
        "define untouched(x : Bool) : Bool !{} =\n    return false",
    )
    stale = Compiler(parse(source), module_name="weighted-value-proof").effect_plan(
        "chain"
    )
    assert stale.computation == plan.computation
    assert stale.weighted_value_evidence(request).staged_digest == receipt.staged_digest
    with pytest.raises(ValueError, match="different source or entry"):
        stale.verify_weighted_value_evidence(receipt, request=request)


def test_altered_selection_and_same_value_graph_fail_independent_rebuild():
    plan, request, names = _plan(2, 1)
    selected = plan.select_weighted_value(request)
    receipt = _roundtrip(plan.weighted_value_evidence(request))
    untouched = next(
        item
        for item in plan.bundle.module.computations
        if item.id == names["untouched"]
    )
    altered = selected.executable.with_(
        computations=(*selected.executable.computations, untouched)
    )
    validate_module(altered)
    for point in ((False,), (True,)):
        assert replace(selected, executable=altered).run(point) == selected.run(point)
    with pytest.raises(ValueError, match="executable differs"):
        plan.verify_weighted_value_evidence(
            receipt, request=request, executable=altered
        )

    for update in (
        {"request_sites": tuple(reversed(receipt.request_sites))},
        {"resume_sites": tuple(reversed(receipt.resume_sites))},
        {"syntax_nodes": receipt.syntax_nodes + 1},
        {"occurrences": receipt.occurrences + 1},
        {"staged_digest": _digest(altered)},
    ):
        impostor = _roundtrip(receipt.with_(**update))
        assert impostor != receipt
        with pytest.raises(ValueError, match="disagrees with checked selection"):
            plan.verify_weighted_value_evidence(
                impostor, request=request, executable=altered
            )


@pytest.mark.parametrize(
    ("field", "value"),
    (("stage", "ordinary"), ("observation", "addressed-trace")),
)
def test_wire_rejects_unknown_stage_or_observation(field, value):
    plan, request, _ = _plan(2, 1)
    data = json.loads(dumps(plan.weighted_value_evidence(request)))
    encoded = next(entry for entry in data["root"]["fields"] if entry["name"] == field)
    encoded["value"] = value
    with pytest.raises(
        SerializationError, match=f"EffectWeightedValueEvidence.{field}"
    ):
        loads(json.dumps(data))
