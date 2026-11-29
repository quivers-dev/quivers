"""Exact oracles for omitting a checked additive cost from one score."""

from dataclasses import replace
from fractions import Fraction

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    ExactJvp,
    JvpUnsupported,
    Perform,
    SiteEstimator,
    audit_bernoulli_gradient_moments,
)
from quivers.qiec import bernoulli_estimators, finite_estimator_moments

_SOURCE = """\
instance random : Random

define cost(x : Real) : Real !{} =
    return x * x - OFFSET.0

define signal(b : Bool, p : Real, x : Real) : Real !{} =
    if b then
        return p + x
    else
        return p

define objective(p : Real, x : Real) : Real !{random} =
    let c <- cost(x)
    let b <- perform random.sample[Bool](site("pick"), Bernoulli(probs=p))
    let s <- signal(b, p, x)
    return c + s
"""

_POINT = (Fraction(1, 4), Fraction(2))
_DIRECTION = (1, 1)


def _source(text):
    module = Compiler(parse(text), module_name="independent-score-cost").qiec_module
    owner = next(item for item in module.computations if item.name == "objective")
    body = owner.body
    while isinstance(body, Bind) and not isinstance(body.first, Perform):
        body = body.then
    assert isinstance(body, Bind) and isinstance(body.first, Perform)
    return module, owner.id, body.first.request.origin


def _audit(source, *, omit=False, method="score"):
    module, owner, origin = source
    return audit_bernoulli_gradient_moments(
        module,
        owner,
        _POINT,
        _DIRECTION,
        (SiteEstimator(site=origin.static_site, estimator=method),),
        omit_independent_cost=omit,
    )


@pytest.mark.parametrize(
    ("offset", "unadjusted_variance"),
    [(0, Fraction(9025, 48)), (5, Fraction(75, 16))],
)
def test_same_sampler_mean_and_exact_variance(offset, unadjusted_variance, monkeypatch):
    source = _source(_SOURCE.replace("OFFSET", str(offset)))
    raw, opt_in = _audit(source), _audit(source, omit=True)
    origin = source[2]
    assert raw.estimator_replays == opt_in.estimator_replays == 3
    assert raw.source.replays == opt_in.source.replays == 3
    assert raw.source.source_steps == opt_in.source.source_steps
    assert raw.source.visits[0].omitted_score_cost is None

    p, x = _POINT
    cost = x * x - offset
    expected = {}
    integers = iter(range(4))
    rng_calls = []

    def next_integer(_self, stop):
        rng_calls.append(stop)
        return next(integers)

    monkeypatch.setattr(bernoulli_estimators.Random, "randrange", next_integer)
    observed = {"raw": {}, "opt_in": {}}
    for audit, group in ((raw, "raw"), (opt_in, "opt_in")):
        integers = iter(range(4))
        for _ in range(4):
            sample = audit.source.sample(seed=5)
            (decision,) = sample.draws
            assert decision.visit.site == origin.static_site
            assert decision.visit.address == (str(origin.static_site), (), ())
            count, _ = observed[group].get(decision.choice, (0, None))
            observed[group][decision.choice] = (
                count + 1,
                ExactJvp(sample.value, sample.tangent),
            )
        assert next(integers, None) is None
    assert rng_calls == [4] * 8

    for choice, mass, score in ((False, 1 - p, -1 / (1 - p)), (True, p, 1 / p)):
        signal = p + choice * x
        direct = 2 * x + 1 + choice
        value = cost + signal
        expected[choice] = (
            mass,
            ExactJvp(value, direct + value * score),
            ExactJvp(value, direct + signal * score),
        )
    assert (
        sum(
            item[0] * weight
            for item, weight in (
                (expected[False], -1 / (1 - p)),
                (expected[True], 1 / p),
            )
        )
        == 0
    )

    def objective(p_value, x_value):
        return x_value * x_value - offset + p_value * (1 + x_value)

    h = Fraction(1, 10**12)
    expected_tangent = (objective(p + h, x + h) - objective(p - h, x - h)) / (2 * h)
    assert expected_tangent == Fraction(29, 4)
    assert (
        raw.mean
        == opt_in.mean
        == opt_in.source.exact
        == ExactJvp(objective(p, x), expected_tangent)
    )
    assert raw.value_variance == opt_in.value_variance == Fraction(3, 4)
    for col, (audit, group) in enumerate(((raw, "raw"), (opt_in, "opt_in")), 1):
        for outcome in audit.outcomes:
            (decision,) = outcome.decisions
            assert decision.visit.prefix == ()
            assert decision.visit.site == origin.static_site
            assert decision.visit.omitted_score_cost == (
                ExactJvp(cost, 2 * x) if group == "opt_in" else None
            )
            mass, target = expected[decision.choice][0], expected[decision.choice][col]
            assert (outcome.probability, outcome.estimate) == (mass, target)
            assert observed[group][decision.choice] == (mass * 4, target)
        assert audit.tangent_variance == sum(
            row[0] * (row[col].tangent - expected_tangent) ** 2
            for row in expected.values()
        )
    assert raw.tangent_variance == unadjusted_variance
    assert opt_in.tangent_variance == Fraction(961, 48)
    assert (opt_in.tangent_variance < raw.tangent_variance) == (offset == 0)


def test_prefix_cost_can_also_determine_the_conditional_probability():
    source = _source(
        _SOURCE.replace("OFFSET", "0").replace(
            "Bernoulli(probs=p)", "Bernoulli(probs=p * (c / 4.0))"
        )
    )
    audit = _audit(source, omit=True)
    (visit,) = audit.source.visits
    assert (visit.probability, visit.tangent) == (Fraction(1, 4), Fraction(5, 4))
    # The chance is p*x^2/4 and the mean return is x^2+p+(p*x^2/4)*x.
    p, x = _POINT
    chance = p * x * x / 4
    dchance = (x * x + 2 * p * x) / 4
    assert audit.mean == ExactJvp(
        x * x + p + chance * x, 2 * x + 1 + dchance * x + chance
    )


@pytest.mark.parametrize("mutation", ["lost-direct", "current-choice-baseline"])
def test_actual_sampler_mutations_violate_the_checked_exact_mean(monkeypatch, mutation):
    source = _source(_SOURCE.replace("OFFSET", "0"))
    correct = _audit(source, omit=True)
    interpret = finite_estimator_moments._interpret
    mass_and_tangents = []

    def mutated(tree, choose):
        sample = interpret(tree, choose)
        (decision,) = sample.draws
        visit, choice = decision.visit, decision.choice
        mass = visit.probability if choice else 1 - visit.probability
        signed = visit.tangent if choice else -visit.tangent
        if mutation == "lost-direct":
            correction = visit.omitted_score_cost.tangent
        else:
            # Including the realized signal in the omitted cost names a
            # function of the very draw whose log derivative is weighted.
            p, x = _POINT
            correction = (p + choice * x) * signed / mass
        tangent = sample.tangent - correction
        mass_and_tangents.append((mass, tangent))
        return replace(sample, tangent=tangent)

    monkeypatch.setattr(finite_estimator_moments, "_interpret", mutated)
    with pytest.raises(RuntimeError, match="mean disagrees with the checked source"):
        _audit(source, omit=True)
    assert len(mass_and_tangents) == 2
    changed = sum(mass * tangent for mass, tangent in mass_and_tangents)
    assert changed == correct.mean.tangent - (4 if mutation == "lost-direct" else 2)


def test_opt_in_requires_an_actual_pre_draw_binding_and_additive_return():
    text = _SOURCE.replace("OFFSET", "0")
    redraw_cost = text.replace(
        "    let c <- cost(x)\n"
        '    let b <- perform random.sample[Bool](site("pick"), Bernoulli(probs=p))',
        '    let b <- perform random.sample[Bool](site("pick"), Bernoulli(probs=p))\n'
        "    let c <- signal(b, p, x)",
    )
    for source, diagnostic in (
        (_source(redraw_cost), "pure Real cost bound before"),
        (
            _source(text.replace("return c + s", "return s + s")),
            "sum of the two source",
        ),
        (
            _source(text.replace("return c + s", "return c - s")),
            "sum of the two source",
        ),
    ):
        _audit(source)
        with pytest.raises(JvpUnsupported, match=diagnostic):
            _audit(source, omit=True)
    with pytest.raises(JvpUnsupported, match="original Bernoulli score site"):
        _audit(_source(text), omit=True, method="enumerate")
