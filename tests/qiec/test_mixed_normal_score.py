"""Exercise all four authored policies with independent mixed-estimator oracles."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
from math import prod
from random import Random

import pytest
import torch
from didactic.api import ValidationError

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExactJvp,
    JvpUnsupported,
    MixedNormalScoreAction,
    dumps,
    loads,
    plan_mixed_site_gradient,
)

_SOURCE = """\
instance random : Random

define enabled(bit : Bool, weight : Real) : Real !{} =
    if bit then
        return weight
    else
        return 0.0

define mixed(p : Real, q : Real, r : Real, m : Real, s : Real, t : Real, k : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=m, scale=s))
    let e <- perform random.sample[Bool](site("e"), Bernoulli(probs=p))
    let b <- perform random.sample[Bool](site("b"), Bernoulli(probs=q))
    let c <- perform random.sample[Bool](site("c"), Bernoulli(probs=r))
    let a <- enabled(e, 1.0)
    let f <- enabled(b, 2.0)
    let g <- enabled(c, 4.0)
    let y <- perform random.sample[Real](site("y"), Normal(loc=k * x, scale=t))
    return (a + f + g) * (x * y + k * y * y) + t * x

effect_law continuous_score [computation=mixed, site="x", estimator=score]
effect_law exact_choice [computation=mixed, site="e", estimator=enumerate]
effect_law sampled_choice [computation=mixed, site="b", estimator=score]
effect_law weak_choice [computation=mixed, site="c", estimator=measure]
effect_law pathwise_noise [computation=mixed, site="y", estimator=reparam]
"""
_POINT = (
    Fraction(1, 3),
    Fraction(1, 4),
    Fraction(2, 3),
    Fraction(3, 2),
    Fraction(5, 4),
    Fraction(2, 3),
    Fraction(-1, 2),
)
_DIRECTION = (
    Fraction(1, 2),
    Fraction(-2, 3),
    Fraction(3, 4),
    Fraction(-1, 2),
    Fraction(2, 3),
    Fraction(3, 4),
    Fraction(1, 3),
)
_BITS = (False, True)


def _compiled(source=_SOURCE, point=_POINT):
    compiler = Compiler(parse(source), module_name="all-four-normal-score")
    module = compiler.qiec_module
    assert module is not None
    owner = next(item for item in module.computations if item.name == "mixed")
    policies = compiler.authored_site_estimators("mixed")
    plan = plan_mixed_site_gradient(module, owner.id, point, _DIRECTION, policies)
    return plan, compiler


def _mean(step, *, independent_y=False):
    p, q, r, m, s, t, k = (
        value + step * slope for value, slope in zip(_POINT, _DIRECTION, strict=True)
    )
    mean_square = m * m + s * s
    xy, y_square = (
        (m * k, k * k + t * t)
        if independent_y
        else (k * mean_square, k * k * mean_square + t * t)
    )
    return (p + 2 * q + 4 * r) * (xy + k * y_square) + t * m


def _slope(mean):
    # The analytic expected return has degree at most six on this line.
    h = Fraction(1, 30)
    return (
        672 * (mean(h) - mean(-h))
        - 168 * (mean(2 * h) - mean(-2 * h))
        + 32 * (mean(3 * h) - mean(-3 * h))
        - 3 * (mean(4 * h) - mean(-4 * h))
    ) / (840 * h)


def _leaf(e, b, c, z, w):
    _, _, _, m, s, t, k = _POINT
    _, _, _, dm, ds, dt, dk = _DIRECTION
    weight = int(e) + 2 * int(b) + 4 * int(c)
    x = m + s * z
    y = k * x + t * w
    dy_at_x = dk * x + dt * w
    value = weight * (x * y + k * y * y) + t * x
    direct = weight * (x * dy_at_x + dk * y * y + 2 * k * y * dy_at_x) + dt * x
    likelihood = dm * (x - m) / s**2 + ds * ((x - m) ** 2 / s**3 - 1 / s)
    return value, direct + value * likelihood


def _finite_script(bits, z, w_by_history):
    p, q, _ = _POINT[:3]
    dp, dq, dr = _DIRECTION[:3]
    continuations = []
    for e, (b, c) in zip(_BITS, bits, strict=True):
        lo, hi = (_leaf(e, b, arm, z, w_by_history[e, b, arm]) for arm in _BITS)
        value, tangent = hi if c else lo
        tangent += dr * (hi[0] - lo[0])
        tangent += value * dq / (q if b else q - 1)
        continuations.append((value, tangent))
    (v0, d0), (v1, d1) = continuations
    return ExactJvp((1 - p) * v0 + p * v1, (1 - p) * d0 + p * d1 + dp * (v1 - v0))


def test_all_four_authored_policies_agree_with_analytic_mean_and_sample_actions():
    plan, compiler = _compiled()
    assert plan.exact == ExactJvp(_mean(0), _slope(_mean))
    assert plan.normal_score_domination is not None
    assert plan.normal_score_domination.name == "mixed-normal-polynomial-domination"
    x, e, b, c, y = compiler.authored_site_estimators("mixed")
    assert {(visit.site, visit.estimator) for visit in plan.finite.visits} == {
        (e.site, "enumerate"),
        (b.site, "score"),
        (c.site, "measure"),
    }
    assert {(row.visit.site, row.estimator) for row in plan.normal_visits} == {
        (x.site, "score"),
        (y.site, "reparam"),
    }
    assert all(
        isinstance(path.normal, MixedNormalScoreAction) for path in plan.normal_paths
    )
    assert len(plan.normal_visits) == 9 and plan.finite.paths == 8
    z = Fraction(3, 2)
    w = {
        bits: Fraction(index - 4, 3)
        for index, bits in enumerate(product(_BITS, repeat=3))
    }
    tape = tuple(
        z if item.visit.site == x.site else w[item.prefix]
        for item in plan.normal_visits
    )
    fixed = plan.at_noise(tape)
    _, q, r = _POINT[:3]
    seeds = {}
    for seed in range(2000):
        rng = Random(seed)
        script = tuple(
            tuple(rng.randrange(prob.denominator) < prob.numerator for prob in (q, r))
            for _ in _BITS
        )
        seeds.setdefault(script, seed)
    assert len(seeds) == 16
    value, tangent = Fraction(), Fraction()
    for script, seed in seeds.items():
        exact = _finite_script(script, z, w)
        actual = fixed.sample(seed=seed)
        assert ExactJvp(actual.value, actual.tangent) == exact
        assert tuple(item.choice for item in actual.draws) == tuple(
            row[0] for row in script
        )
        assert tuple(item.choice for item in actual.selectors) == tuple(
            row[1] for row in script
        )
        mass = prod(
            prob if bit else 1 - prob
            for row in script
            for prob, bit in zip((q, r), row, strict=True)
        )
        value += mass * exact.value
        tangent += mass * exact.tangent
    assert fixed.exact == ExactJvp(value, tangent)


def test_combined_derivative_semantics_deduplicates_sites_and_rejects_conflicts():
    plan, compiler = _compiled()
    expected = compiler.authored_site_estimators("mixed")
    semantics = plan.derivative_semantics
    assert len(plan.normal_visits) == 9
    assert len(semantics.estimators) == len(expected) == 5
    assert set(semantics.estimators) == set(expected)
    assert semantics.kind == "estimator" and semantics.bias.tag == "unbiased"
    assert loads(dumps(semantics)) == semantics
    assert semantics.implicit_conditions == ()
    assert plan.normal_score_domination is not None

    # A repeated occurrence of the same site cannot assert a different rule.
    pathwise = next(item for item in plan.normal_visits if item.estimator == "reparam")
    conflicting = replace(
        plan, normal_visits=(*plan.normal_visits, replace(pathwise, estimator="score"))
    )
    with pytest.raises(ValidationError, match="a random site has one estimator"):
        _ = conflicting.derivative_semantics

    alternate, alternate_compiler = _compiled(
        _SOURCE.replace('site="x", estimator=score', 'site="x", estimator=reparam')
    )
    assert alternate.exact == plan.exact
    assert set(alternate.derivative_semantics.estimators) == set(
        alternate_compiler.authored_site_estimators("mixed")
    )
    assert alternate.normal_score_domination is None


def test_two_scored_normals_add_both_density_actions():
    source = _SOURCE.replace(
        "Normal(loc=k * x, scale=t)", "Normal(loc=k, scale=t)"
    ).replace("estimator=reparam", "estimator=score")
    plan, _ = _compiled(source)
    assert plan.exact == ExactJvp(
        _mean(0, independent_y=True), _slope(lambda h: _mean(h, independent_y=True))
    )
    assert {row.estimator for row in plan.normal_visits} == {"score"}


def test_mixed_action_matches_autograd_of_independent_finite_quadrature():
    plan, _ = _compiled()
    point = torch.tensor(_POINT, dtype=torch.float64, requires_grad=True)
    direction = torch.tensor(_DIRECTION, dtype=torch.float64)
    p, q, r, m, s, t, k = point.unbind()
    integrated = torch.zeros((), dtype=torch.float64)
    for e, b, c in product(_BITS, repeat=3):
        mass = (p if e else 1 - p) * (q if b else 1 - q) * (r if c else 1 - r)
        for z, w in product((-1, 1), repeat=2):
            # This quadrature integrates each quadratic Gaussian payoff exactly.
            x = m + s * z
            y = k * x + t * w
            weight = int(e) + 2 * int(b) + 4 * int(c)
            payoff = weight * (x * y + k * y.square()) + t * x
            integrated = integrated + mass * payoff / 4
    (gradient,) = torch.autograd.grad(integrated, point)
    assert float(plan.exact.value) == pytest.approx(integrated.item())
    assert float(plan.exact.tangent) == pytest.approx(gradient.dot(direction).item())


@pytest.mark.parametrize(
    ("source", "message"),
    (
        (
            _SOURCE.replace(
                "Normal(loc=k * x, scale=t)", "Normal(loc=k * x, scale=t + x * x)"
            ),
            "positive and noise-independent",
        ),
        (
            _SOURCE.replace("estimator=reparam", "estimator=score"),
            "scored Normal location must be noise-independent",
        ),
        (
            _SOURCE.replace(
                "return (a + f + g) * (x * y + k * y * y) + t * x",
                "if x > 0.0 then\n        return 1.0\n    else\n        return 0.0",
            ),
            "noise-dependent comparison",
        ),
        (
            _SOURCE.replace(
                "return (a + f + g) * (x * y + k * y * y) + t * x", "return 1.0 / y"
            ),
            "noise-independent divisor",
        ),
    ),
)
def test_mixed_score_refuses_unproved_continuous_hypotheses(source, message):
    with pytest.raises(JvpUnsupported, match=message):
        _compiled(source)


def test_mixed_score_does_not_claim_external_derivative_support():
    plan, compiler = _compiled()
    report = compiler.effect_plan("mixed").check_target("stan")
    assert report.computation == plan.finite.computation
    assert report.projection is None and report.refusals
    assert report.external_derivative.missing == ("target export refused",)
