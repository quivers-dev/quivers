"""Mixed signed estimators across native authored scalar control."""

from fractions import Fraction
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
    JvpUnsupported,
    RuntimeConfiguration,
    RuntimeSelection,
    discharge_module,
    dumps,
    host_value,
    loads,
    plan_mixed_site_gradient,
    run_named,
)
from quivers.transpile import transpile

_SOURCE = """
effect Adjust
    shift : Real -> Real

instance adjust : Adjust
instance random : Random

handler change_location for Adjust : Real -> Real with (bias : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shift(v : Real) resumes 1 =>
        resume(v + bias)

define subject(p : Real, m : Real, s : Real, c : Real) : Real !{random} =
    let keep <- perform random.sample[Bool](site("coin"), Bernoulli(probs=p))
    if keep then
        handle adjust with change_location(c) in
            let location <- perform adjust.shift(m)
            let y <- perform random.sample[Real](site("noise"), Normal(loc=location, scale=s))
            return y * y
    else
        return m

effect_law finite_choice [computation=subject, site="coin", estimator=score]
effect_law location_noise [computation=subject, site="noise", estimator=reparam]
"""
_POINT = (Fraction(1, 4), 2, 1, 0)
_DIRECTION = (1, -1, 2, 3)


def _checked(source=_SOURCE):
    compiler = Compiler(parse(source))
    module = compiler.qiec_module
    assert module is not None
    owner = next(item for item in module.computations if item.name == "subject")
    return module, owner, compiler.authored_site_estimators("subject")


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


def _analytic(*, noise=None, bias=1):
    p, m, s, c = _POINT
    dp, dm, ds, dc = _DIRECTION
    location, dlocation = m + bias * c, dm + bias * dc
    if noise is None:
        true, dt = location**2 + s**2, 2 * (location * dlocation + s * ds)
    else:
        y, dy = location + s * noise, dlocation + ds * noise
        true, dt = y**2, 2 * y * dy
    return (
        ExactJvp((1 - p) * m + p * true, (1 - p) * dm + p * dt + dp * (true - m)),
        (ExactJvp(m, dm), ExactJvp(true, dt)),
    )


def _plan(module, owner, policies, direction=_DIRECTION):
    return plan_mixed_site_gradient(module, owner.id, _POINT, direction, policies)


@pytest.mark.parametrize("method", ("enumerate", "score", "measure"))
def test_native_and_discharged_authored_control_match_integrated_and_fixed_noise(
    method,
):
    module, owner, policies = _checked(
        _SOURCE.replace("estimator=score", f"estimator={method}")
    )
    discharged = discharge_module(module)
    assert not discharged.obstacles and discharged.module != module
    expected, conditional = _analytic()
    assert expected == ExactJvp(Fraction(11, 4), Fraction(21, 4))
    fixed, fixed_conditional = _analytic(noise=1)
    assert fixed == ExactJvp(Fraction(15, 4), Fraction(49, 4))
    source = _plan(module, owner, policies)
    for artifact in (module, discharged.module, loads(dumps(module))):
        plan = _plan(artifact, owner, policies)
        assert plan.exact == expected and plan.at_noise((1,)).exact == fixed
        assert (plan.finite.paths, plan.finite.replays) == (2, 3)
        assert [path.prefix for path in plan.normal_paths] == [(False,), (True,)]
        assert [path.coordinates for path in plan.normal_paths] == [(), (0,)]
        assert [path.normal.exact for path in plan.normal_paths] == list(conditional)
        assert [
            path.normal.at_noise(tape)
            for path, tape in zip(plan.normal_paths, ((), (1,)), strict=True)
        ] == list(fixed_conditional)
        assert plan.finite.visits == source.finite.visits
        assert plan.normal_visits == source.normal_visits

    if method != "enumerate":
        probability = Fraction(1, 4)
        weighted_value = weighted_tangent = Fraction()
        for keep in (False, True):
            seed = next(
                seed for seed in range(100) if (Random(seed).randrange(4) == 0) is keep
            )
            result = source.at_noise((1,)).sample(seed=seed)
            prior = probability if keep else 1 - probability
            expected_direct = fixed_conditional[int(keep)]
            if method == "score":
                (draw,) = result.draws
                assert draw.choice is keep
                weight_score = (1 if keep else -1) / prior
                assert (
                    result.tangent
                    == expected_direct.tangent + expected_direct.value * weight_score
                )
            else:
                (selector,) = result.selectors
                assert selector.choice is keep
            assert result.value == expected_direct.value
            weighted_value += prior * result.value
            weighted_tangent += prior * result.tangent
        assert ExactJvp(weighted_value, weighted_tangent) == fixed


def _native_replay(module, owner, keep, noise):
    handler = next(item for item in module.handlers if item.name == "replayed")
    instance = owner.type.effects.entries[0].instance
    replayed = owner.with_(
        type=owner.type.with_(effects=EMPTY_ROW),
        body=Handle(instance=instance, handler=handler.id, computation=owner.body),
    )
    reference = module.with_(computations=(replayed,))
    values = {"coin@0": keep}
    if keep:
        _, m, s, c = _POINT
        values["noise@0"] = float(m + c + s * noise)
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
                        }
                    },
                },
            ),
        ),
    )
    result = run_named(reference, "subject", tuple(map(float, _POINT)), runtime=runtime)
    addresses = tuple(
        event.detail["address"]
        for event in result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(RANDOM_SAMPLE)
    )
    return host_value(result.value), addresses


def _fixed_target(source, owner, keep, noise):
    namespace = {}
    exec(transpile(parse(source + _EXPORT), target="pyro"), namespace)
    seen = []

    def tape(request):
        label, distribution = request["arguments"]
        seen.append((label, request["address"]))
        if label == "coin":
            return keep
        assert label == "noise" and keep
        return distribution.loc + distribution.scale * noise

    arguments = tuple(
        torch.tensor(float(x), dtype=torch.float64, requires_grad=True) for x in _POINT
    )
    instance = owner.type.effects.entries[0].instance
    value = namespace["qiec_subject"](
        *arguments,
        qiec_operations={(str(instance), str(RANDOM_SAMPLE)): tape},
    )
    gradients = torch.autograd.grad(value, arguments, allow_unused=True)
    tangent = sum(
        dx * derivative.item()
        for dx, derivative in zip(_DIRECTION, gradients, strict=True)
        if derivative is not None
    )
    return ExactJvp(Fraction(value.item()), Fraction(tangent)), tuple(seen)


def test_native_replay_keeps_only_the_reached_sites_and_their_addresses():
    module, owner, policies = _checked(_SOURCE + _REFERENCE)
    plan = _plan(module, owner, policies)
    (finite,) = plan.finite.visits
    (normal,) = plan.normal_visits
    for keep, expected in zip((False, True), _analytic(noise=1)[1], strict=True):
        native, addresses = _native_replay(module, owner, keep, 1)
        assert native == expected.value
        assert addresses == (
            (finite.address, normal.visit.address) if keep else (finite.address,)
        )


@pytest.mark.parametrize(("keep", "bias"), ((False, 1), (True, 1), (True, -1)))
def test_public_pyro_executes_fixed_noise_and_the_live_handler_tangent(keep, bias):
    pytest.importorskip("pyro")
    source = (
        _SOURCE
        if bias == 1
        else _SOURCE.replace("resume(v + bias)", "resume(v - bias)")
    )
    module, owner, policies = _checked(source)
    plan = _plan(module, owner, policies)
    (coin,) = plan.finite.visits
    (noise,) = plan.normal_visits
    expected_addresses = (("coin", coin.address),)
    if keep:
        expected_addresses += (("noise", noise.visit.address),)
    actual, emitted = _fixed_target(source, owner, keep, 1)
    assert actual == _analytic(noise=1, bias=bias)[1][int(keep)]
    assert emitted == expected_addresses


def test_same_primal_control_mutant_changes_only_the_live_derivative():
    original, owner, policies = _checked()
    changed, revised, other_policies = _checked(
        _SOURCE.replace("resume(v + bias)", "resume(v - bias)")
    )
    assert owner.id == revised.id and policies == other_policies
    correct = _plan(original, owner, policies)
    mutant = _plan(changed, revised, other_policies)
    expected, conditional = _analytic(bias=-1)
    assert correct.exact.value == mutant.exact.value == expected.value
    assert mutant.exact == expected == ExactJvp(Fraction(11, 4), Fraction(-3, 4))
    assert mutant.exact.tangent != correct.exact.tangent
    assert mutant.normal_paths[1].normal.exact == conditional[1]


def test_locally_unstable_reached_handler_refuses_even_with_zero_direction():
    boundary, owner, policies = _checked(
        _SOURCE.replace(
            "        resume(v + bias)",
            """
        if bias > 0.0 then
            resume(v + bias)
        else
            resume(v - bias)""".lstrip("\n"),
        )
    )
    with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
        _plan(boundary, owner, policies, (0, 0, 0, 0))


def test_unrestricted_control_is_outside_the_admitted_mixed_fragment():
    module, owner, policies = _checked(
        _SOURCE.replace("shift(v : Real) resumes 1", "shift(v : Real) resumes omega")
    )
    with pytest.raises(
        JvpUnsupported, match="requires at most one resumption per authored clause"
    ):
        _plan(module, owner, policies)


def test_local_handler_cannot_hide_a_noise_dependent_comparison():
    conditional = _SOURCE.replace(
        "        resume(v + bias)",
        "        if v > 0.0 then\n"
        "            resume(v + bias)\n"
        "        else\n"
        "            resume(v - bias)",
    ).replace(
        "        handle adjust with change_location(c) in\n"
        "            let location <- perform adjust.shift(m)\n"
        '            let y <- perform random.sample[Real](site("noise"), Normal(loc=location, scale=s))\n'
        "            return y * y",
        '        let y <- perform random.sample[Real](site("noise"), Normal(loc=m, scale=s))\n'
        "        handle adjust with change_location(c) in\n"
        "            let location <- perform adjust.shift(y)\n"
        "            return location * location",
    )
    module, owner, policies = _checked(conditional)
    with pytest.raises(JvpUnsupported, match="noise-dependent comparison"):
        _plan(module, owner, policies)
