"""Continuous Normal payoff certificates against independent Gaussian integration."""

from dataclasses import replace
from fractions import Fraction
from math import exp, pi, sqrt

import numpy as np
import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EMPTY_ROW,
    RANDOM_SAMPLE,
    Bind,
    EffectLawBundle,
    ExactJvp,
    Handle,
    If,
    JvpBoundaryError,
    JvpLimit,
    JvpUnsupported,
    LiteralValue,
    NormalTailMoment,
    Perform,
    Return,
    RuntimeConfiguration,
    RuntimeSelection,
    SerializationError,
    SiteEstimator,
    checked_effect_plan,
    dumps,
    host_value,
    loads,
    plan_mixed_site_gradient,
    plan_normal_pathwise,
    plan_normal_piecewise_pathwise,
    run_named,
)
from quivers.qiec.types import REAL

_SOURCE = """instance random : Random

handler replayed for Random : Real -> Real [coverage=total, implementation=foreign]
    sample resumes 1

define relu(location : Real, scale : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=location, scale=scale))
    if x > 0.0 then
        return x
    else
        return 0.0

define shifted(location : Real, scale : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=location, scale=scale))
    if x > 2.0 then
        return 1.0 + 3.0 * (x - 2.0)
    else
        return 1.0 + 0.5 * (x - 2.0)

define step(location : Real, scale : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=location, scale=scale))
    if x > 0.0 then
        return 1.0
    else
        return 0.0
"""
_POINT = (1, 2)
_DIRECTION = (3, -2)


def _module(source=_SOURCE):
    checked = Compiler(parse(source), module_name="normal-piecewise").qiec_module
    assert checked is not None
    return checked


@pytest.fixture(scope="module")
def module():
    return _module()


def _owner(module, name):
    return next(owner for owner in module.computations if owner.name == name)


def _request(owner):
    assert isinstance(owner.body, Bind) and isinstance(owner.body.first, Perform)
    return owner.body.first.request


def _policies(owner):
    return (
        SiteEstimator(site=_request(owner).origin.static_site, estimator="reparam"),
    )


def _plan(module, name, point=_POINT, direction=_DIRECTION, **options):
    owner = _owner(module, name)
    return plan_normal_piecewise_pathwise(
        module, owner.id, point, direction, _policies(owner), **options
    )


def _integral(location, scale, threshold, payoff):
    # Integrate the original payoff and its Gaussian density scores
    # independently of the candidate's branch derivatives or CDF.
    cuts = (-11.0, (threshold - location) / scale, 11.0)
    nodes, weights = np.polynomial.legendre.leggauss(64)
    answer = [0.0, 0.0, 0.0]
    for low, high in zip(cuts[:-1], cuts[1:], strict=True):
        half = (high - low) / 2
        middle = (high + low) / 2
        for ordinal, weight in zip(nodes, weights, strict=True):
            z = middle + half * float(ordinal)
            value = half * float(weight) * payoff(location + scale * z)
            mass = value * exp(-z * z / 2) / sqrt(2 * pi)
            answer[0] += mass
            answer[1] += mass * z / scale
            answer[2] += mass * (z * z - 1) / scale
    return answer


@pytest.mark.parametrize(
    ("name", "threshold", "payoff", "value", "tangent"),
    (
        (
            "relu",
            0,
            lambda x: max(x, 0),
            NormalTailMoment(Fraction(1, 2), 0, 1, 2),
            NormalTailMoment(Fraction(1, 2), 0, 3, -2),
        ),
        (
            "shifted",
            2,
            lambda x: 1 + (3 if x > 2 else Fraction(1, 2)) * (x - 2),
            NormalTailMoment(Fraction(-1, 2), Fraction(1, 2), Fraction(-5, 2), 5),
            NormalTailMoment(Fraction(-1, 2), Fraction(3, 2), Fraction(15, 2), -5),
        ),
    ),
)
def test_continuous_payoff_matches_symbolic_terms_and_density_score(
    module, name, threshold, payoff, value, tangent
):
    plan = _plan(module, name)
    assert plan.threshold == threshold
    assert plan.expected_value == value
    assert plan.expected_tangent == tangent
    assert plan.visit.scale == 2 and plan.visit.scale_tangent == -2
    mean, dlocation, dscale = _integral(*_POINT, threshold, payoff)
    assert plan.expected_value.evaluate() == pytest.approx(mean, abs=1e-13)
    assert plan.expected_tangent.evaluate() == pytest.approx(
        3 * dlocation - 2 * dscale, abs=1e-13
    )
    assert _plan(module, name, direction=(1, 0)).expected_tangent.evaluate() == (
        pytest.approx(dlocation, abs=1e-13)
    )
    assert _plan(module, name, direction=(0, 1)).expected_tangent.evaluate() == (
        pytest.approx(dscale, abs=1e-13)
    )


def _reference(module, owner, noise):
    (handler,) = module.handlers
    scoped = module.with_(
        computations=(
            owner.with_(
                type=owner.type.with_(effects=EMPTY_ROW),
                body=Handle(
                    instance=_request(owner).instance,
                    handler=handler.id,
                    computation=owner.body,
                ),
            ),
        )
    )
    location, scale = _POINT
    configuration = RuntimeConfiguration(
        selections=(
            RuntimeSelection(
                provider="core",
                options={
                    "handlers": {
                        "replayed": {
                            "kind": "replay",
                            "policy": "clamp-no-score",
                            "values": {"x": float(location + scale * noise)},
                        }
                    }
                },
            ),
        ),
    )
    result = run_named(scoped, owner.name, _POINT, runtime=configuration)
    address = tuple(
        event.detail["address"]
        for event in result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(RANDOM_SAMPLE)
    )
    return host_value(result.value), address


@pytest.mark.parametrize(
    ("name", "noise", "directional"),
    (
        ("relu", -2, 0),
        ("relu", 2, -1),
        ("shifted", 0, Fraction(3, 2)),
        ("shifted", 1, 3),
    ),
)
def test_exact_fixed_noise_uses_the_actual_canonical_address(
    module, name, noise, directional
):
    owner = _owner(module, name)
    plan = _plan(module, name)
    expected, address = _reference(module, owner, noise)
    assert plan.at_noise((noise,)) == ExactJvp(
        Fraction(expected), Fraction(directional)
    )
    assert (
        address
        == (plan.visit.address,)
        == ((str(_request(owner).origin.static_site), (), ()),)
    )


@pytest.mark.parametrize(
    ("name", "noise", "boundary"),
    (
        ("relu", Fraction(-1, 2), 0),
        ("shifted", Fraction(1, 2), 1),
    ),
)
def test_fixed_noise_boundary_has_primal_and_named_derivative_refusal(
    module, name, noise, boundary
):
    plan = _plan(module, name)
    reference, _ = _reference(module, _owner(module, name), noise)
    assert reference == plan.boundary_value == boundary
    with pytest.raises(JvpBoundaryError, match="reaches the payoff boundary"):
        plan.at_noise((noise,))
    with pytest.raises(ValueError, match="one noise coordinate"):
        plan.at_noise((0, 1))


def test_step_refusal_separates_pathwise_zero_from_the_derivative_of_expectation(
    module,
):
    with pytest.raises(JvpUnsupported, match="boundary: 0 != 1"):
        _plan(module, "step")
    _, dlocation, dscale = _integral(*_POINT, 0, lambda x: float(x > 0))
    assert dlocation == pytest.approx(0.17603266338214974, abs=1e-13)
    assert dscale == pytest.approx(-0.08801633169107487, abs=1e-13)
    # The almost-sure fixed-noise derivative of either constant arm is zero.
    assert 3 * dlocation - 2 * dscale > 0
    for name in ("relu", "shifted", "step"):
        owner = _owner(module, name)
        with pytest.raises(JvpUnsupported, match="noise-dependent comparison"):
            plan_normal_pathwise(module, owner.id, _POINT, _DIRECTION, _policies(owner))


def test_proof_is_recomputed_for_changed_terms_under_the_same_owner(module):
    owner = _owner(module, "relu")
    old = _plan(module, "relu")
    body = owner.body
    assert isinstance(body, Bind) and isinstance(body.then, If)
    mutant = owner.with_(
        body=body.with_(
            then=body.then.with_(
                otherwise=Return(value=LiteralValue(value=1.0, type=REAL)),
            )
        )
    )
    assert mutant.id == old.computation
    assert _request(mutant).origin.static_site == old.visit.site
    changed = module.with_(
        computations=tuple(
            mutant if item.id == owner.id else item for item in module.computations
        )
    )
    with pytest.raises(JvpUnsupported, match="boundary: 1 != 0"):
        _plan(changed, "relu")
    changed_report = checked_effect_plan(
        EffectLawBundle(module=changed, obligations=()), owner.id
    )
    assert _policies(mutant) == _policies(owner)
    with pytest.raises(JvpUnsupported, match="boundary: 1 != 0"):
        changed_report.check_normal_piecewise_pathwise(
            _POINT, _DIRECTION, _policies(owner)
        )

    original_report = checked_effect_plan(
        EffectLawBundle(module=module, obligations=()), owner.id
    )
    stale_stage = replace(
        original_report, discharge=original_report.discharge.with_(module=changed)
    )
    assert (
        stale_stage.check_normal_piecewise_pathwise(
            _POINT, _DIRECTION, _policies(owner)
        )
        == old
    )
    with pytest.raises(ValueError, match="discharge differs"):
        stale_stage.target_evidence("pyro")
    other = _owner(module, "shifted")
    with pytest.raises(JvpUnsupported, match="actual draw site"):
        plan_normal_piecewise_pathwise(
            module, other.id, _POINT, _DIRECTION, _policies(owner)
        )


@pytest.mark.parametrize(
    ("wrong_source", "reason"),
    (
        (
            _SOURCE.replace(
                "Normal(loc=location, scale=scale)", "Normal(loc=scale, scale=location)"
            ),
            "location and scale inputs",
        ),
        (_SOURCE.replace("if x > 0.0", "if location > 0.0"), "compare its draw"),
        (_SOURCE.replace("return x\n", "return x * x\n"), "affine in the draw"),
        (_SOURCE.replace("return x\n", "return x + location\n"), "of the draw"),
    ),
)
def test_plan_refuses_unproved_operands_and_arms(wrong_source, reason):
    with pytest.raises(JvpUnsupported, match=reason):
        _plan(_module(wrong_source), "relu")


def test_plan_rejects_nonpositive_scale_and_proof_or_numeric_range_limits(module):
    owner = _owner(module, "relu")
    with pytest.raises(JvpUnsupported, match="positive scale"):
        _plan(module, "relu", point=(1, 0))
    with pytest.raises(JvpUnsupported, match="actual draw site"):
        plan_normal_piecewise_pathwise(module, owner.id, _POINT, _DIRECTION, ())
    with pytest.raises(JvpUnsupported, match="actual draw site"):
        plan_normal_piecewise_pathwise(
            module,
            owner.id,
            _POINT,
            _DIRECTION,
            (_policies(owner)[0].with_(estimator="score"),),
        )
    with pytest.raises(JvpLimit, match="payoff proof"):
        _plan(module, "relu", max_work=1)
    with pytest.raises(JvpLimit, match="binary64"):
        NormalTailMoment(
            Fraction(2**2000), Fraction(), Fraction(1), Fraction()
        ).evaluate()


def test_effect_plan_rechecks_the_normal_source_without_changing_target_receipts():
    compiler = Compiler(parse(_SOURCE), module_name="normal-piecewise")
    report = compiler.effect_plan("relu")
    source = report.bundle.module
    owner = _owner(source, "relu")
    policy = _policies(owner)
    source_wire = dumps(source)
    targets = ("pyro", "stan")
    receipts = {target: dumps(report.target_evidence(target)) for target in targets}
    generic_jvp = report.check_jvp(_POINT, _DIRECTION)
    assert generic_jvp.status == "unresolved"
    assert generic_jvp.source is generic_jvp.staged is None
    assert "closed scalar real computation" in generic_jvp.source_obstacle

    owned = report.check_normal_piecewise_pathwise(_POINT, _DIRECTION, policy)
    assert owned == report.check_normal_piecewise_pathwise(_POINT, _DIRECTION, policy)
    assert owned == _plan(source, "relu")
    assert owned.computation == report.computation
    assert report.check_normal_piecewise_pathwise((0, 1), (0, 1), policy) == (
        _plan(source, "relu", point=(0, 1), direction=(0, 1))
    )
    with pytest.raises(JvpLimit, match="payoff proof"):
        report.check_normal_piecewise_pathwise(_POINT, _DIRECTION, policy, max_work=1)
    with pytest.raises(SerializationError, match="unregistered value"):
        dumps(owned)
    assert dumps(report.bundle.module) == source_wire
    assert report.check_jvp(_POINT, _DIRECTION) == generic_jvp
    assert {
        target: dumps(report.target_evidence(target)) for target in targets
    } == receipts
    pyro = report.verify_target_evidence(loads(receipts["pyro"]))
    assert pyro.projection == "source"
    assert pyro.external_derivative.missing == ("external derivative unverified",)
    stan = report.verify_target_evidence(loads(receipts["stan"]))
    assert stan.projection is None and stan.refusals
    assert stan.external_derivative.missing == ("target export refused",)


def test_effect_plan_normal_check_requires_its_owner_and_only_the_reparam_policy():
    compiler = Compiler(parse(_SOURCE), module_name="normal-piecewise")
    report = compiler.effect_plan("relu")
    source = report.bundle.module
    policy = _policies(_owner(source, "relu"))
    shifted = compiler.effect_plan("shifted")
    assert policy != _policies(_owner(source, "shifted"))
    with pytest.raises(JvpUnsupported, match="actual draw site"):
        shifted.check_normal_piecewise_pathwise(_POINT, _DIRECTION, policy)
    with pytest.raises(JvpUnsupported, match="reparam at the actual draw site"):
        report.check_normal_piecewise_pathwise(
            _POINT, _DIRECTION, (policy[0].with_(estimator="score"),)
        )
    step = compiler.effect_plan("step")
    with pytest.raises(JvpUnsupported, match="boundary: 0 != 1"):
        step.check_normal_piecewise_pathwise(
            _POINT, _DIRECTION, _policies(_owner(source, "step"))
        )
    with pytest.raises(JvpUnsupported, match="noise-dependent comparison"):
        plan_mixed_site_gradient(source, report.computation, _POINT, _DIRECTION, policy)
