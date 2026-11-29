"""Affine branch exits in checked mixed-site differentiation."""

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
from quivers.qiec.finite_marginalization import _prior_histories
from quivers.transpile import transpile

_SOURCE = """
effect Route
    take : Bool -> Real

instance route : Route
instance random : Random

handler select_path for Route : Real -> Real with (offset : Real) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    take(keep : Bool) resumes aff =>
        if keep then
            resume(2.0 + offset)
        else
            return 2.0 - offset

define subject(p : Real, q : Real, c : Real, s : Real) : Real !{random} =
    let go <- perform random.sample[Bool](site("outer"), Bernoulli(probs=p))
    handle route with select_path(c) in
        let loc <- perform route.take(go)
        let square <- perform random.sample[Bool](site("inner"), Bernoulli(probs=q))
        if square then
            let x <- perform random.sample[Real](site("normal"), Normal(loc=loc, scale=s))
            return x * x
        else
            return loc + 1.0

effect_law first [computation=subject, site="outer", estimator=score]
effect_law second [computation=subject, site="inner", estimator=enumerate]
effect_law noise [computation=subject, site="normal", estimator=reparam]
"""
_POINT = (Fraction(1, 4), Fraction(1, 2), 0, 1)
_DIRECTION = (1, -1, 2, 3)


def _compile(source=_SOURCE):
    compiler = Compiler(parse(source))
    module = compiler.qiec_module
    assert module is not None
    (owner,) = module.computations
    return module, owner, compiler.authored_site_estimators(owner.name)


def _plan(module, owner, policies, point=_POINT, direction=_DIRECTION):
    return plan_mixed_site_gradient(module, owner.id, point, direction, policies)


_HISTORY = ((False,), (True, False), (True, True))
_MASSES = (
    ExactJvp(Fraction(3, 4), Fraction(-1)),
    ExactJvp(Fraction(1, 8), Fraction(3, 4)),
    ExactJvp(Fraction(1, 8), Fraction(1, 4)),
)
_INTEGRATED = (ExactJvp(2, -2), ExactJvp(3, 2), ExactJvp(5, 14))
_FIXED = (*_INTEGRATED[:2], ExactJvp(9, 30))
_CLAUSE = """    take(keep : Bool) resumes aff =>
        if keep then
            resume(2.0 + offset)
        else
            return 2.0 - offset"""
_ZERO = _SOURCE.replace(
    _CLAUSE,
    """    take(keep : Bool) resumes 0 =>
        return 2.0 - offset""",
)
_MUTANT = _SOURCE.replace("return 2.0 - offset", "return 2.0 + offset")
_REFERENCE = """
handler replay for Random : Real -> Real [coverage=total, implementation=foreign]
    sample resumes 1
"""
_EXPORT = """
object UnitInput : FinSet 1
object Answer : FinSet 1

program measured(p : Real, q : Real, c : Real, s : Real) : UnitInput -> Answer
    let result <- subject(p, q, c, s)
    return result

export measured
"""


def _weighted(returns):
    return ExactJvp(
        sum(
            mass.value * result.value
            for mass, result in zip(_MASSES, returns, strict=True)
        ),
        sum(
            mass.value * result.tangent + mass.tangent * result.value
            for mass, result in zip(_MASSES, returns, strict=True)
        ),
    )


def _expected_histories(plan):
    outer, inner = (visit.address for visit in plan.finite.visits)
    return tuple(
        tuple(zip((outer, inner)[: len(bits)], bits, strict=True)) for bits in _HISTORY
    )


@pytest.mark.parametrize(
    ("outer", "inner"),
    (("score", "enumerate"), ("measure", "score"), ("enumerate", "measure")),
)
def test_affine_raw_discharge_and_wire_keep_history_masses_and_actions(outer, inner):
    source = _SOURCE.replace("estimator=score", f"estimator={outer}").replace(
        'site="inner", estimator=enumerate', f'site="inner", estimator={inner}'
    )
    module, owner, policies = _compile(source)
    discharged = discharge_module(module)
    assert not discharged.obstacles and discharged.module != module
    observed = _plan(module, owner, policies)
    expected_histories = _expected_histories(observed)
    (normal,) = observed.normal_visits
    assert normal.prefix == (True, True)
    assert normal.visit.address == (str(policies[-1].site), (), ())
    assert _weighted(_INTEGRATED) == ExactJvp(Fraction(5, 2), Fraction(2))
    assert _weighted(_FIXED) == ExactJvp(Fraction(3), Fraction(5))
    assert sum(mass.value for mass in _MASSES) == 1
    assert sum(mass.tangent for mass in _MASSES) == 0
    for artifact in (module, discharged.module, loads(dumps(module))):
        plan = _plan(artifact, owner, policies)
        assert (plan.finite.paths, plan.finite.replays) == (3, 5)
        assert plan.finite.visits == observed.finite.visits
        assert plan.normal_visits == observed.normal_visits
        assert tuple(path.prefix for path in plan.normal_paths) == _HISTORY
        assert tuple(path.coordinates for path in plan.normal_paths) == ((), (), (0,))
        fixed = plan.at_noise((1,))
        for tree, returns in ((plan.finite, _INTEGRATED), (fixed, _FIXED)):
            assert tree.exact == _weighted(returns)
            assert tuple(_prior_histories(tree.tree)) == tuple(
                zip(expected_histories, _MASSES, returns, strict=True)
            )


def test_abort_score_consumes_only_the_earlier_random_request():
    module, owner, policies = _compile()
    observed = _plan(module, owner, policies).at_noise((1,))
    early, _ = observed.visits
    weighted = Fraction()
    for keep, mass, value, tangent in (
        (False, Fraction(3, 4), 2, Fraction(-14, 3)),
        (True, Fraction(1, 4), 6, Fraction(34)),
    ):
        seed = next(
            seed for seed in range(100) if (Random(seed).randrange(4) == 0) is keep
        )
        sampled = observed.sample(seed=seed)
        (draw,) = sampled.draws
        assert (draw.choice, draw.visit.address) == (keep, early.address)
        assert (sampled.value, sampled.tangent) == (value, tangent)
        weighted += mass * sampled.tangent
    assert weighted == observed.exact.tangent == 5


def test_early_return_mutant_keeps_primal_and_history_law_but_changes_action():
    module, owner, policies = _compile()
    changed, revised, same = _compile(_MUTANT)
    assert owner.id == revised.id and policies == same
    original = _plan(module, owner, policies)
    mutant = _plan(changed, revised, same)
    assert original.normal_visits == mutant.normal_visits
    assert original.finite.visits == mutant.finite.visits
    assert original.exact.value == mutant.exact.value == Fraction(5, 2)
    assert original.exact.tangent == 2
    assert mutant.exact.tangent == 5
    assert mutant.at_noise((1,)).exact == ExactJvp(Fraction(3), Fraction(8))


def test_grade_zero_leaves_only_the_earlier_mass_and_skips_invalid_later_parameters():
    module, owner, policies = _compile(_ZERO)
    point = (_POINT[0], 0, 0, 0)
    discharged = discharge_module(module)
    assert not discharged.obstacles
    for artifact in (module, discharged.module):
        plan = _plan(artifact, owner, policies[:1], point)
        assert plan.exact == ExactJvp(2, -2)
        assert plan.normal_visits == ()
        assert len(plan.finite.visits) == 1
        assert (plan.finite.paths, plan.finite.replays) == (2, 3)
        with pytest.raises(JvpUnsupported, match="unreached sites"):
            _plan(artifact, owner, policies, point)

    with pytest.raises(JvpUnsupported, match="strictly between zero and one"):
        _plan(*_compile(), point=point)
    with pytest.raises(JvpUnsupported, match="strictly positive"):
        _plan(*_compile(), point=(_POINT[0], _POINT[1], 0, 0))


def test_native_replay_distinguishes_affine_drop_from_resume_at_original_addresses():
    module, owner, policies = _compile(_SOURCE + _REFERENCE)
    instance = owner.type.effects.entries[0].instance
    handler = next(handler for handler in module.handlers if handler.name == "replay")
    route = next(
        item.entry.instance for item in module.instances if item.name == "route"
    )
    wrapped = module.with_(
        computations=(
            owner.with_(
                type=owner.type.with_(effects=EMPTY_ROW),
                body=Handle(
                    instance=instance, handler=handler.id, computation=owner.body
                ),
            ),
        )
    )
    plan = _plan(module, owner, policies)
    outer, inner = (visit.address for visit in plan.finite.visits)
    (normal,) = plan.normal_visits
    addresses = (outer, inner, normal.visit.address)
    for history, expected in zip(_HISTORY, _FIXED, strict=True):
        values = {name + "@0": bit for name, bit in zip(("outer", "inner"), history)}
        if history == (True, True):
            values["normal@0"] = 3.0
        runtime = RuntimeConfiguration(
            selections=(
                RuntimeSelection(
                    provider="core",
                    options={
                        "handlers": {
                            "replay": {
                                "kind": "replay",
                                "policy": "clamp-no-score",
                                "values": values,
                            },
                        }
                    },
                ),
            )
        )
        result = run_named(
            wrapped, "subject", tuple(map(float, _POINT)), runtime=runtime
        )
        assert host_value(result.value) == expected.value
        assert (
            tuple(
                event.detail["address"]
                for event in result.trace
                if event.event == "operation.requested"
                and event.detail["operation"] == str(RANDOM_SAMPLE)
            )
            == addresses[: len(history) + (history == (True, True))]
        )
        actual_resumes = tuple(
            event.detail["grade"]
            for event in result.trace
            if event.event == "resumption.invoked"
            and event.detail["instance"] == str(route)
        )
        assert actual_resumes == (("aff",) if history[0] else ())


@pytest.mark.parametrize(
    ("history", "abort_mutant", "bad_scale", "answer"),
    tuple(zip(_HISTORY, (False,) * 3, (True, False, False), _FIXED, strict=True))
    + (((False,), True, True, ExactJvp(2, 2)),),
)
def test_public_pyro_fixed_noise_observes_abort_without_evaluating_the_suffix(
    history,
    abort_mutant,
    bad_scale,
    answer,
):
    pytest.importorskip("pyro")
    source = _MUTANT if abort_mutant else _SOURCE
    module, owner, policies = _compile(source)
    plan = _plan(module, owner, policies)
    outer, inner = (visit.address for visit in plan.finite.visits)
    (normal,) = plan.normal_visits
    expected = (("outer", outer), ("inner", inner), ("normal", normal.visit.address))
    count = len(history) + (history == (True, True))
    pending = iter(history)
    seen = []

    def fixed_sample(request):
        label, distribution = request["arguments"]
        seen.append((label, request["address"]))
        if label == "normal":
            assert history == (True, True)
            return distribution.loc + distribution.scale
        return next(pending)

    namespace = {}
    exec(transpile(parse(source + _EXPORT), target="pyro"), namespace)
    point = (*_POINT[:3], 0 if bad_scale else _POINT[3])
    arguments = tuple(
        torch.tensor(float(x), dtype=torch.float64, requires_grad=True) for x in point
    )
    instance = owner.type.effects.entries[0].instance
    result = namespace["qiec_subject"](
        *arguments,
        qiec_operations={(str(instance), str(RANDOM_SAMPLE)): fixed_sample},
    )
    gradient = torch.autograd.grad(result, arguments, allow_unused=True)
    jvp = sum(
        d * dx.item()
        for d, dx in zip(_DIRECTION, gradient, strict=True)
        if dx is not None
    )
    assert ExactJvp(Fraction(result.item()), Fraction(jvp)) == answer
    assert tuple(seen) == expected[:count]
    assert next(pending, None) is None
