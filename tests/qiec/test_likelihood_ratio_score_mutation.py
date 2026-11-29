"""Reject doubled likelihood-ratio actions when their mean stays correct."""

from fractions import Fraction
from itertools import product
from random import Random

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExactJvp,
    audit_mixed_site_gradient_moments,
    mixed_site_gradients,
)

_SOURCE = """\
instance random : Random

define objective(theta : Real, p : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("noise"), Normal(loc=theta, scale=1.0))
    let bit <- perform random.sample[Bool](site("coin"), Bernoulli(probs=p))
    if bit then
        return 3.0 + theta
    else
        return 1.0 + theta

effect_law continuous_score [computation=objective, site="noise", estimator=score]
effect_law discrete_score [computation=objective, site="coin", estimator=score]
"""
_POINT = (0, Fraction(1, 2))
_DIRECTION = (1, Fraction(1, 2))
_TWO_POINT_GRID = tuple(product((False, True), (-1, 1)))


@pytest.fixture(scope="module")
def source():
    compiler = Compiler(parse(_SOURCE), module_name="likelihood-ratio-score-mutation")
    module = compiler.qiec_module
    assert module is not None
    (owner,) = module.computations
    policies = compiler.authored_site_estimators("objective")
    return module, owner.id, policies


def _audit(source):
    module, owner, policies = source
    return audit_mixed_site_gradient_moments(
        module, owner, _POINT, _DIRECTION, policies
    )


def _script_oracle(bit, z, multiplier):
    payoff = 3 if bit else 1
    # The payoff slope is one. The Bernoulli score is ±1 and the fixed-draw
    # Normal location score is z. Only the Normal term changes in the mutant.
    return ExactJvp(
        Fraction(payoff), Fraction(1 + payoff * ((1 if bit else -1) + multiplier * z))
    )


def _moment_oracle(multiplier):
    # Equal mass at z = ±1 matches E[Z] and E[Z²] for these affine actions.
    rows = tuple(_script_oracle(bit, z, multiplier) for bit, z in _TWO_POINT_GRID)
    mean_value = sum(row.value for row in rows) / 4
    mean_tangent = sum(row.tangent for row in rows) / 4
    variance_value = sum((row.value - mean_value) ** 2 for row in rows) / 4
    variance_tangent = sum((row.tangent - mean_tangent) ** 2 for row in rows) / 4
    covariance = (
        sum((row.value - mean_value) * (row.tangent - mean_tangent) for row in rows) / 4
    )
    return (
        ExactJvp(mean_value, mean_tangent),
        variance_value,
        variance_tangent,
        covariance,
    )


def _check_scripts(report, multiplier):
    normal, coin = report.policies
    (visit,) = report.source.normal_visits
    assert (visit.prefix, visit.visit.site, visit.estimator) == (
        (),
        normal.site,
        "score",
    )
    finite_law = {}
    for row in report.outcomes:
        (decision,) = row.decisions
        assert decision.visit.site == coin.site
        finite_law[decision.choice] = row.probability, row.estimate
    assert finite_law == {
        bit: (Fraction(1, 2), _script_oracle(bit, 0, multiplier))
        for bit in (False, True)
    }
    for bit, z in _TWO_POINT_GRID:
        seed = next(i for i in range(16) if (Random(i).randrange(2) == 0) is bit)
        at_noise = report.source.at_noise((z,)).sample(seed=seed)
        (draw,) = at_noise.draws
        assert draw.choice is bit and draw.visit.site == coin.site
        actual = ExactJvp(at_noise.value, at_noise.tangent)
        assert actual == _script_oracle(bit, z, multiplier), "fixed-script score action"


def _check_moments(report, multiplier):
    mean, primal_variance, tangent_variance, covariance = _moment_oracle(multiplier)
    assert report.mean == mean
    assert report.value_variance == primal_variance
    assert report.covariance == covariance
    assert report.tangent_variance == tangent_variance, "score action variance"


def test_normal_score_fixed_scripts_and_moments_agree_with_independent_oracle(source):
    report = _audit(source)
    assert report.mean == ExactJvp(Fraction(2), Fraction(2))
    assert report.tangent_variance == 9
    _check_scripts(report, 1)
    _check_moments(report, 1)


def test_doubling_the_actual_score_fails_actions_and_variance_but_preserves_mean(
    source, monkeypatch
):
    normal_score = mixed_site_gradients._score_log_density

    def double_score(ring, location_tangent, scale, scale_tangent, noise):
        score = normal_score(ring, location_tangent, scale, scale_tangent, noise)
        return ring.scale(score, Fraction(2))

    monkeypatch.setattr(mixed_site_gradients, "_score_log_density", double_score)
    mutant = _audit(source)
    assert mutant.mean == ExactJvp(Fraction(2), Fraction(2))
    assert mutant.tangent_variance == 24
    _check_scripts(mutant, 2)
    _check_moments(mutant, 2)
    with pytest.raises(AssertionError, match="fixed-script score action"):
        _check_scripts(mutant, 1)
    with pytest.raises(AssertionError, match="score action variance"):
        _check_moments(mutant, 1)
