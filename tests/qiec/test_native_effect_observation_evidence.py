"""Round-trip actual native observations under independently expected requests."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import json

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EffectBernoulliAxisObservation,
    EffectNativeObservationEvidence,
    EffectPlan,
    EffectScalarObservationRequest,
    ExactJvp,
    SerializationError,
    dumps,
    loads,
)
from tests.qiec.test_effect_output_jvp import (
    _DIRECTION,
    _POINT,
    _effect,
    _growth_source,
)
from tests.qiec.test_native_effect_observation import _INLINE, _selected, _use_staged


_SQUARE = """define square(x : Real) : Real !{} =
    return x * x
"""


def _owner(source=_SQUARE):
    return Compiler(parse(source), module_name="portable-native").effect_plan("square")


def _roundtrip(evidence):
    wire = dumps(evidence)
    restored = loads(wire)
    assert isinstance(restored, EffectNativeObservationEvidence)
    assert dumps(restored) == wire
    return restored


def test_ordinary_receipt_binds_nominal_body_and_independent_exact_request():
    owner = _owner()
    before = dumps(owner.target_evidence("pyro"))
    request = EffectScalarObservationRequest((2,), (3,))
    restored = _roundtrip(owner.native_observation_evidence(request))
    assert restored.stage == "ordinary"
    assert restored.source_digest == restored.staged_digest
    assert (
        restored.source_digest
        == sha256(dumps(owner.bundle.module).encode()).hexdigest()
    )
    independent = _owner()
    exactly_equal = EffectScalarObservationRequest((Fraction(2, 1),), (Fraction(3, 1),))
    assert (
        independent.verify_native_observation_evidence(restored, request=exactly_equal)
        == restored
    )

    comparison = owner.check_native_observation(request).comparison
    symmetric = EffectScalarObservationRequest((-2,), (-3,))
    assert (
        comparison.source == owner.check_native_observation(symmetric).comparison.source
    )
    same_output = owner.native_observation_evidence(symmetric)
    assert same_output.observation_digest == restored.observation_digest
    assert same_output.request_digest != restored.request_digest
    for changed in (
        symmetric,
        replace(request, allow_shared_fork=True),
        replace(request, fuel=request.fuel + 1),
        replace(request, max_terms=request.max_terms + 1),
        replace(request, max_shots=request.max_shots + 1),
    ):
        with pytest.raises(ValueError, match="different request"):
            independent.verify_native_observation_evidence(restored, request=changed)
    changed_owner = _owner(_SQUARE.replace("x * x", "x * x + (x - 2.0) * (x - 2.0)"))
    assert changed_owner.computation == independent.computation
    assert (
        changed_owner.check_native_observation(request).comparison.source
        == comparison.source
    )
    with pytest.raises(ValueError, match="different checked source or entry"):
        changed_owner.verify_native_observation_evidence(restored, request=request)
    assert dumps(owner.target_evidence("pyro")) == before


def test_shared_fork_receipt_observes_the_selected_graph_and_refuses_unchecked_fallback():
    plan = _effect(_growth_source())
    direct = EffectScalarObservationRequest(_POINT, _DIRECTION)
    shared = replace(direct, allow_shared_fork=True, max_terms=71, max_shots=2_046)
    ordinary = plan.native_observation_evidence(direct)
    receipt = _roundtrip(plan.native_observation_evidence(shared))
    assert receipt.stage == "shared-fork" and ordinary.stage == "ordinary"
    observed = plan.check_native_observation(shared)
    assert observed.shared_fork is not None
    assert (
        receipt.staged_digest
        == sha256(dumps(observed.shared_fork.module).encode()).hexdigest()
    )
    assert receipt.source_digest == ordinary.source_digest
    assert receipt.staged_digest != ordinary.staged_digest
    assert (
        _effect(_growth_source()).verify_native_observation_evidence(
            receipt, request=shared
        )
        == receipt
    )
    for limit in (replace(shared, max_terms=70), replace(shared, max_shots=2_045)):
        with pytest.raises(ValueError, match="unresolved: qiec:shared-fork:limit"):
            plan.native_observation_evidence(limit)


def test_axis_receipt_binds_full_observed_actions_including_work_and_axis(monkeypatch):
    plan, request = _selected()
    receipt = _roundtrip(plan.native_observation_evidence(request))
    assert receipt.stage == "finite-bernoulli-batch"
    assert (
        receipt.staged_digest
        == sha256(dumps(plan.discharge.module).encode()).hexdigest()
    )
    independent, equivalent = _selected()
    assert (
        independent.verify_native_observation_evidence(receipt, request=equivalent)
        == receipt
    )
    for changed in (
        replace(request, axis="Another"),
        replace(request, rows=tuple(reversed(request.rows))),
        replace(request, max_rows=request.max_rows + 1),
        replace(request, max_paths=request.max_paths + 1),
        replace(request, max_work=request.max_work + 1),
        replace(request, max_comparison_work=request.max_comparison_work + 1),
        replace(request, fuel=request.fuel + 1),
        replace(request, policies=(request.policies[0].with_(estimator="score"),)),
    ):
        with pytest.raises(ValueError, match="different request"):
            independent.verify_native_observation_evidence(receipt, request=changed)
    for changed in (
        receipt.with_(observation_digest="0" * 64),
        receipt.with_(staged_digest=receipt.source_digest),
        receipt.with_(stage="ordinary"),
    ):
        with pytest.raises(ValueError, match="disagrees with checked execution"):
            independent.verify_native_observation_evidence(
                _roundtrip(changed), request=equivalent
            )

    observed = plan.check_native_observation(request)
    assert isinstance(observed, EffectBernoulliAxisObservation)
    with monkeypatch.context() as instrumented:
        instrumented.setattr(
            EffectPlan,
            "check_native_observation",
            lambda owner, req: replace(
                observed, source_steps=observed.source_steps + 1
            ),
        )
        with pytest.raises(ValueError, match="disagrees with checked execution"):
            independent.verify_native_observation_evidence(receipt, request=request)
    first, *others = observed.source[0]
    changed_mass = ExactJvp(first.mass.value, first.mass.tangent + Fraction(1, 8))
    changed_atom = replace(first, mass=changed_mass)
    monkeypatch.setattr(
        EffectPlan,
        "check_native_observation",
        lambda owner, req: replace(
            observed, source=((changed_atom, *others), *observed.source[1:])
        ),
    )
    with pytest.raises(ValueError, match="disagrees with checked execution"):
        independent.verify_native_observation_evidence(receipt, request=request)


def test_refuted_axis_and_unresolved_scalar_never_produce_a_receipt(monkeypatch):
    source = _INLINE.replace("return p + w", "return p")
    plan, request = _selected(source)
    verified = plan.native_observation_evidence(request)
    mutant, _ = _selected(source.replace("Bernoulli(chance)", "Bernoulli(0.25)"))
    changed = _use_staged(monkeypatch, plan, mutant.discharge)
    with pytest.raises(ValueError, match="refuted: qiec:native-axis:mass-jvp:0"):
        changed.native_observation_evidence(request)
    with pytest.raises(ValueError, match="refuted: qiec:native-axis:mass-jvp:0"):
        changed.verify_native_observation_evidence(verified, request=request)

    monkeypatch.undo()
    hinge = _owner("""
define square(x : Real) : Real !{} =
    if x > 0.0 then
        return x
    else
        return -x
""")
    with pytest.raises(ValueError, match="native scalar observation is unresolved"):
        hinge.native_observation_evidence(EffectScalarObservationRequest((0,), (1,)))


def test_wire_stage_digest_and_exact_request_carriers_are_closed():
    plan = _owner()
    request = EffectScalarObservationRequest((2,), (3,))
    receipt = plan.native_observation_evidence(request)
    for name, bad in (
        ("stage", "unknown-stage"),
        ("request_digest", "f" * 63),
        ("observation_digest", "A" * 64),
    ):
        wire = json.loads(dumps(receipt))
        field = next(field for field in wire["root"]["fields"] if field["name"] == name)
        field["value"] = bad
        with pytest.raises(SerializationError):
            loads(json.dumps(wire))
    for bad in ([2], (2.0,), (True,)):
        with pytest.raises(
            ValueError, match="canonical tuples of integers or Fractions"
        ):
            plan.native_observation_evidence(replace(request, arguments=bad))
    with pytest.raises(ValueError, match="max_terms must be a positive integer"):
        plan.native_observation_evidence(replace(request, max_terms=True))
    axis_owner, axis = _selected()
    for invalid in (list(axis.rows), ([2], (5,))):
        with pytest.raises(ValueError, match="canonical"):
            axis_owner.native_observation_evidence(replace(axis, rows=invalid))


def test_portable_exact_coordinates_cover_the_native_coefficient_capacity():
    identity = _owner(_SQUARE.replace("return x * x", "return x"))
    large = 1 << 15_000
    request = EffectScalarObservationRequest((Fraction(large, 3),), (1,))
    observation = identity.check_native_observation(request)
    assert observation.comparison.source == ExactJvp(Fraction(large, 3), Fraction(1))
    receipt = _roundtrip(identity.native_observation_evidence(request))
    assert (
        identity.verify_native_observation_evidence(receipt, request=request) == receipt
    )
