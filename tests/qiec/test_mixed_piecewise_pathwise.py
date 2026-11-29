"""Check continuous affine Normal payoffs under one addressed Bernoulli."""

from fractions import Fraction
from math import erf, exp, pi, sqrt
from random import Random

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EMPTY_ROW,
    RANDOM_SAMPLE,
    ExactJvp,
    Handle,
    JvpBoundaryError,
    JvpLimit,
    JvpUnsupported,
    NormalTailMoment,
    RuntimeConfiguration,
    RuntimeSelection,
    discharge_module,
    dumps,
    host_value,
    loads,
    plan_mixed_piecewise_pathwise,
    plan_mixed_site_gradient,
    run_named,
)
from quivers.transpile import transpile

_SOURCE = """
instance random : Random

define kink(location : Real, scale : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("noise"), Normal(loc=location, scale=scale))
    if x > 1.0 then
        return 1.0 + 3.0 * (x - 1.0)
    else
        return 1.0 + 0.5 * (x - 1.0)

define subject(p : Real, m : Real, s : Real, c : Real) : Real !{random} =
    let keep <- perform random.sample[Bool](site("coin"), Bernoulli(probs=p))
    if keep then
        kink(m + c, s)
    else
        return m - c

effect_law coin [computation=subject, site="coin", estimator=score]
effect_law noise [computation=kink, site="noise", estimator=reparam]
"""
_POINT = (Fraction(1, 4), 1, 2, 0)
_DIRECTION = (1, -1, -2, 3)


def _compile(source=_SOURCE):
    compiler = Compiler(parse(source))
    module = compiler.qiec_module
    assert module is not None
    owners = {item.name: item for item in module.computations}
    subject = owners["subject"]
    kink = owners["kink"]
    policies = (
        *compiler.authored_site_estimators(subject.name),
        *compiler.authored_site_estimators(kink.name),
    )
    return module, subject, kink, policies


_REFERENCE = """
handler replayed for Random : Real -> Real [coverage=total, implementation=foreign]
    sample resumes 1
"""
_EXPORT = """
object UnitInput : FinSet 1
object Answer : FinSet 1

program measured(p : Real, m : Real, s : Real, c : Real) : UnitInput -> Answer
    let result <- subject(p, m, s, c)
    return result

export measured
"""


def _plan(module, owner, policies, point=_POINT, direction=_DIRECTION, **limits):
    return plan_mixed_piecewise_pathwise(
        module, owner.id, point, direction, policies, **limits
    )


def _direct_expectation(point):
    p, m, s, c = point
    offset = m + c - 1
    argument = offset / s
    upper_prob = (1 + erf(argument / sqrt(2))) / 2
    upper_offset = offset * upper_prob + s * exp(-(argument**2) / 2) / sqrt(2 * pi)
    payoff = 1 + 3 * upper_offset + (offset - upper_offset) / 2
    return (1 - p) * (m - c) + p * payoff


@pytest.mark.parametrize("method", ("enumerate", "score", "measure"))
def test_symbolic_integral_and_finite_tapes_keep_the_actual_callee_and_policy(method):
    module, owner, callee, policies = _compile(
        _SOURCE.replace("estimator=score", f"estimator={method}")
    )
    with pytest.raises(JvpUnsupported, match="noise-dependent comparison"):
        plan_mixed_site_gradient(module, owner.id, _POINT, _DIRECTION, policies)
    plan = _plan(module, owner, policies)
    assert plan.computation == owner.id and plan.normal.computation == callee.id
    assert plan.choice.estimator == method and plan.active_when is True
    assert plan.normal.visit.site == policies[1].site and plan.normal.visit.address[1]
    assert plan.normal.location_tangent == 2 and plan.normal.visit.scale_tangent == -2
    assert plan.expected_value == NormalTailMoment(0, 1, 0, Fraction(5, 4))
    assert plan.expected_tangent == NormalTailMoment(
        0,
        Fraction(-11, 4),
        Fraction(5, 4),
        Fraction(15, 4),
    )
    for artifact in (loads(dumps(module)), discharge_module(module).module):
        assert _plan(artifact, owner, policies) == plan

    assert plan.at_noise((-1,)).exact == ExactJvp(Fraction(3, 4), Fraction(-7, 2))
    fixed = plan.at_noise((1,))
    assert fixed.exact == ExactJvp(Fraction(5, 2), Fraction(3))
    assert fixed.policies == policies[:1] and fixed.visits == (plan.choice,)
    assert (fixed.paths, fixed.replays) == (2, 3)
    with pytest.raises(JvpBoundaryError, match="reaches the payoff boundary"):
        plan.at_noise((0,))
    if method == "score":
        estimate = Fraction()
        for bit, expected in ((False, Fraction(-16, 3)), (True, 28)):
            seed = next(
                seed for seed in range(100) if (Random(seed).randrange(4) == 0) is bit
            )
            result = fixed.sample(seed=seed)
            (draw,) = result.draws
            assert (draw.choice, draw.visit.address) == (bit, plan.choice.address)
            assert result.tangent == expected
            estimate += (Fraction(1, 4) if bit else Fraction(3, 4)) * result.tangent
        assert estimate == fixed.exact.tangent


@pytest.mark.parametrize("location", (1, 2, -2))
def test_integrated_derivative_matches_independent_nearby_differences(location):
    module, owner, _, policies = _compile()
    point = (_POINT[0], location, *_POINT[2:])
    plan = _plan(module, owner, policies, point=point)
    step = Fraction(1, 20_000)

    def at(t):
        return _direct_expectation(
            tuple(x + t * dx for x, dx in zip(point, _DIRECTION, strict=True))
        )

    expected = (-at(2 * step) + 8 * at(step) - 8 * at(-step) + at(-2 * step)) / (
        12 * step
    )
    assert plan.expected_value.evaluate() == pytest.approx(at(0), abs=1e-13)
    assert plan.expected_tangent.evaluate() == pytest.approx(expected, abs=2e-11)


def test_active_false_choice_uses_the_complement_and_its_signed_derivative():
    reversed_source = _SOURCE.replace(
        "        kink(m + c, s)\n    else\n        return m - c",
        "        return m - c\n    else\n        kink(m + c, s)",
    )
    module, owner, _, policies = _compile(reversed_source)
    plan = _plan(module, owner, policies)
    assert plan.active_when is False
    assert plan.expected_value == NormalTailMoment(0, 1, 0, Fraction(15, 4))
    assert plan.expected_tangent == NormalTailMoment(
        0,
        Fraction(-1, 4),
        Fraction(15, 4),
        Fraction(-35, 4),
    )
    assert plan.at_noise((1,)).exact == ExactJvp(Fraction(11, 2), Fraction(-7))


def test_changed_continuity_and_shape_refuse_with_the_same_source_owners():
    module, owner, _, policies = _compile()
    changed, alias, _, changed_policies = _compile(
        _SOURCE.replace("return 1.0 + 3.0", "return 2.0 + 3.0")
    )
    assert alias.id == owner.id and policies == changed_policies
    # A value jump invalidates the pathwise proof even with a zero input direction.
    with pytest.raises(JvpUnsupported, match="agree at the boundary: 1 != 2"):
        _plan(changed, alias, changed_policies, direction=(0, 0, 0, 0))
    invalid, wrong, _, wrong_policies = _compile(
        _SOURCE.replace("return m - c", "kink(m - c, s)")
    )
    with pytest.raises(
        JvpUnsupported, match="one terminal Normal call and one scalar return"
    ):
        _plan(invalid, wrong, wrong_policies)
    with pytest.raises(JvpUnsupported, match="strictly between"):
        _plan(module, owner, policies, point=(0, *_POINT[1:]))
    with pytest.raises(JvpUnsupported, match="strictly positive"):
        _plan(module, owner, policies, point=(*_POINT[:2], 0, _POINT[3]))
    with pytest.raises(JvpLimit, match="Normal payoff proof"):
        _plan(module, owner, policies, max_payoff_work=1)
    with pytest.raises(JvpLimit, match="mixed"):
        _plan(module, owner, policies, max_work=1)


def test_native_replay_recovers_the_actual_normal_call_address_and_boundary_value():
    module, owner, _, policies = _compile(_SOURCE + _REFERENCE)
    plan = _plan(module, owner, policies)
    instance = owner.type.effects.entries[0].instance
    handler = next(item for item in module.handlers if item.name == "replayed")
    rewritten = owner.with_(
        type=owner.type.with_(effects=EMPTY_ROW),
        body=Handle(instance=instance, handler=handler.id, computation=owner.body),
    )
    reference = module.with_(
        computations=tuple(
            rewritten if item.id == owner.id else item for item in module.computations
        )
    )
    for bit, noise, expected in (
        (False, 0, 1),
        (True, -1, 0),
        (True, 0, 1),
        (True, 1, 7),
    ):
        values = {"coin@0": bit}
        if bit:
            values["noise@0"] = float(1 + 2 * noise)
        runtime = RuntimeConfiguration(
            selections=(
                RuntimeSelection(
                    provider="core",
                    options={
                        "handlers": {
                            "replayed": {
                                "kind": "replay",
                                "policy": "clamp-no-score",
                                "values": values,
                            },
                        }
                    },
                ),
            )
        )
        actual = run_named(
            reference, "subject", tuple(map(float, _POINT)), runtime=runtime
        )
        assert host_value(actual.value) == expected
        seen = tuple(
            event.detail["address"]
            for event in actual.trace
            if event.event == "operation.requested"
            and event.detail["operation"] == str(RANDOM_SAMPLE)
        )
        assert seen == (
            (plan.choice.address, plan.normal.visit.address)
            if bit
            else (plan.choice.address,)
        )


@pytest.mark.parametrize(
    ("bit", "noise", "mutant", "value", "tangent"),
    (
        (False, 0, False, 1, -4),
        (True, -1, False, 0, 2),
        (True, 1, False, 7, 0),
        (True, 1, True, 7, -18),
    ),
)
def test_public_pyro_fixed_noise_runs_the_original_continuous_arms(
    bit, noise, mutant, value, tangent
):
    pytest.importorskip("pyro")
    source = _SOURCE.replace("kink(m + c, s)", "kink(m - c, s)") if mutant else _SOURCE
    module, owner, _, policies = _compile(source)
    plan = _plan(module, owner, policies)
    if mutant:
        original = _plan(*_compile()[:2], policies)
        assert original.expected_value == plan.expected_value
        assert original.expected_tangent != plan.expected_tangent
    namespace = {}
    exec(transpile(parse(source + _EXPORT), target="pyro"), namespace)
    seen = []

    def fixed_sample(request):
        label, distribution = request["arguments"]
        seen.append((label, request["address"]))
        if label == "coin":
            return bit
        assert label == "noise" and bit
        return distribution.loc + distribution.scale * noise

    point = tuple(
        torch.tensor(float(x), dtype=torch.float64, requires_grad=True) for x in _POINT
    )
    instance = owner.type.effects.entries[0].instance
    actual = namespace["qiec_subject"](
        *point,
        qiec_operations={
            (str(instance), str(RANDOM_SAMPLE)): fixed_sample,
        },
    )
    gradients = torch.autograd.grad(actual, point, allow_unused=True)
    directional = sum(
        d * v.item()
        for d, v in zip(_DIRECTION, gradients, strict=True)
        if v is not None
    )
    expected = plan.normal.at_noise((noise,)) if bit else plan.inactive
    assert (
        (actual.item(), directional)
        == (expected.value, expected.tangent)
        == (value, tangent)
    )
    assert tuple(seen) == (
        (("coin", plan.choice.address), ("noise", plan.normal.visit.address))
        if bit
        else (("coin", plan.choice.address),)
    )
