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
    EffectOutputJvpCheck,
    EffectPlan,
    EffectScalarObservationRequest,
    ExactJvp,
    SerializationError,
    dumps,
    loads,
)
from quivers.qiec import effect_plan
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


def test_retained_omega_cannot_certify_ordinary_but_shared_fork_can(monkeypatch):
    plan = _effect(_growth_source())
    direct = EffectScalarObservationRequest(_POINT, _DIRECTION)
    shared = replace(direct, allow_shared_fork=True, max_terms=71, max_shots=2_046)
    legacy = plan.check_jvp(_POINT, _DIRECTION)
    assert legacy.status == "checked" and legacy.source == legacy.staged
    assert plan.discharge.module is plan.bundle.module
    refused = "qiec:native-observation:retained-reference:growth:subject"
    calls = []
    exact_jvp = effect_plan.exact_jvp

    def count(module, *args, **kwargs):
        calls.append(module)
        return exact_jvp(module, *args, **kwargs)

    # A cached inventory cannot turn the actual retained graph into a direct one.
    with monkeypatch.context() as instrumented:
        instrumented.setattr(effect_plan, "exact_jvp", count)
        checked = replace(plan, stages=()).check_native_observation(direct)
    assert calls == [plan.bundle.module]
    assert checked.stage is None and checked.shared_fork is None
    assert checked.comparison.source == legacy.source
    assert checked.comparison.staged is None
    assert checked.comparison.status == "unresolved"
    assert checked.comparison.staged_obstacle == refused
    with pytest.raises(ValueError, match=refused):
        plan.native_observation_evidence(direct)
    with pytest.raises(ValueError, match=refused):
        plan.native_observation_evidence(replace(direct, fuel=1))

    # Rebuild the former byte binding for a same-graph successful comparison.
    digest = sha256(dumps(plan.bundle.module).encode()).hexdigest()
    old_observation = EffectOutputJvpCheck(legacy, "ordinary", None, None)
    forged = _roundtrip(
        EffectNativeObservationEvidence(
            source_digest=digest,
            computation=plan.computation,
            request_digest=effect_plan._native_observation_request_digest(direct),
            stage="ordinary",
            staged_digest=digest,
            observation_digest=effect_plan._native_digest(
                (
                    "native-observation-v1",
                    "ordinary",
                    effect_plan._native_scalar_observation(old_observation),
                )
            ),
        )
    )
    with pytest.raises(ValueError, match=refused):
        plan.verify_native_observation_evidence(forged, request=direct)

    receipt = _roundtrip(plan.native_observation_evidence(shared))
    assert receipt.stage == "shared-fork"
    observed = plan.check_native_observation(shared)
    assert observed.shared_fork is not None
    assert observed.comparison.source == observed.comparison.staged == legacy.source
    assert (
        receipt.staged_digest
        == sha256(dumps(observed.shared_fork.module).encode()).hexdigest()
    )
    assert receipt.source_digest == digest
    assert receipt.staged_digest != digest
    assert (
        _effect(_growth_source()).verify_native_observation_evidence(
            receipt, request=shared
        )
        == receipt
    )
    for limit in (replace(shared, max_terms=70), replace(shared, max_shots=2_045)):
        with pytest.raises(ValueError, match="unresolved: qiec:shared-fork:limit"):
            plan.native_observation_evidence(limit)


def test_reached_callee_reference_refuses_while_unreached_reference_allows_direct():
    source = (
        _growth_source()
        + _SQUARE
        + """
define outer(x : Real, base : Real) : Real !{} =
    subject(x, base)
"""
    )
    compiler = Compiler(parse(source), module_name="native-observation-reachability")
    outer = compiler.effect_plan("outer")
    direct = compiler.effect_plan("square")
    assert outer.discharge.obstacle("subject").kind == "growth"
    assert outer.discharge.obstacle("outer") is None
    legacy = outer.check_output_jvp(_POINT, _DIRECTION)
    assert legacy.stage == "ordinary" and legacy.comparison.status == "checked"
    for allowed in (False, True):
        request = EffectScalarObservationRequest(
            _POINT, _DIRECTION, allow_shared_fork=allowed
        )
        check = outer.check_native_observation(request)
        assert (
            check.stage is None and check.comparison.source == legacy.comparison.source
        )
        assert (
            check.comparison.staged_obstacle
            == "qiec:native-observation:retained-reference:growth:subject"
        )
    direct_request = EffectScalarObservationRequest((2,), (3,))
    direct_receipt = _roundtrip(direct.native_observation_evidence(direct_request))
    assert direct_receipt.stage == "ordinary"
    assert direct_receipt.source_digest == direct_receipt.staged_digest
    assert (
        direct.verify_native_observation_evidence(
            direct_receipt, request=direct_request
        )
        == direct_receipt
    )


def test_ordinary_receipt_accepts_a_genuinely_discharged_scalar_graph():
    source = """
effect OnceValue
    get : Real -> Real

instance once_value : OnceValue

handler once_reader for OnceValue : Real -> Real [coverage=total, forwards=none, implementation=authored]
    get(x : Real) resumes 1 =>
        resume(x)

define squared_through_handler(p : Real) : Real !{} =
    handle once_value with once_reader in
        let x <- perform once_value.get(p)
        return x * x
"""
    plan = Compiler(parse(source)).effect_plan("squared_through_handler")
    assert any(
        step.computation == plan.computation and step.stage == "handler-discharge"
        for step in plan.stages
    )
    request = EffectScalarObservationRequest((2,), (3,), allow_shared_fork=True)
    check = plan.check_native_observation(request)
    assert check.stage == "ordinary" and check.shared_fork is None
    assert (
        check.comparison.source
        == check.comparison.staged
        == ExactJvp(Fraction(4), Fraction(12))
    )
    receipt = _roundtrip(plan.native_observation_evidence(request))
    assert (
        receipt.stage == "ordinary" and receipt.source_digest != receipt.staged_digest
    )
    assert (
        Compiler(parse(source))
        .effect_plan("squared_through_handler")
        .verify_native_observation_evidence(receipt, request=request)
        == receipt
    )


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
    mutant, _ = _selected(
        source.replace("Bernoulli(probs=chance)", "Bernoulli(probs=0.25)")
    )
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
