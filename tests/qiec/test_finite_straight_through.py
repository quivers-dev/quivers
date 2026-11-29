"""Audit a straight-through tangent against the original hard draw law."""

from collections import Counter
from fractions import Fraction

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BiasBound,
    Bind,
    ExactJvp,
    JvpUnsupported,
    Perform,
    Rational,
    SiteEstimator,
    SiteId,
    Unbiased,
    audit_straight_through_bernoulli_gradient,
)
from quivers.qiec import bernoulli_estimators, finite_straight_through

_SOURCE = """
instance random : Random

define payoff(x : Real, p : Real, t : Real) : Real !{} =
    return x * x * x + t * x

define subject(p : Real, t : Real) : Real !{random} =
    let chosen <- perform random.sample[Bool](site("coin"), Bernoulli(probs=p))
    payoff(real(chosen), p, t)

define wrong_fixed_value(x : Real, p : Real, t : Real) : Real !{} =
    let v <- payoff(x, p, t)
    return v + 1.0

define wrong_fixed_tangent(x : Real, p : Real, t : Real) : Real !{} =
    let v <- payoff(x, p, t)
    return v + p - 0.25
"""
_POINT = (Fraction(1, 4), Fraction(1, 2))
_DIRECTION = (1, 2)


@pytest.fixture(scope="module")
def source():
    module = Compiler(
        parse(_SOURCE), module_name="straight-through-bernoulli"
    ).qiec_module
    assert module is not None
    owner = next(item for item in module.computations if item.name == "subject")
    assert isinstance(owner.body, Bind) and isinstance(owner.body.first, Perform)
    site = owner.body.first.request.origin.static_site
    assert site is not None
    return module, owner.id, SiteEstimator(site=site, estimator="straight-through")


def _audit(source):
    module, owner, policy = source
    return audit_straight_through_bernoulli_gradient(
        module, owner, _POINT, _DIRECTION, policy, extension="payoff"
    )


def _verify_sample_law(audit, monkeypatch):
    p, t = _POINT
    dp, dt = _DIRECTION
    expected = {
        bool(x): ExactJvp(x**3 + t * x, (3 * x**2 + t) * dp + x * dt) for x in (0, 1)
    }
    seen = Counter()
    tangent = Fraction(0)
    for integer in range(p.denominator):

        class Script:
            def randrange(self, stop):
                assert stop == p.denominator
                return integer

        monkeypatch.setattr(bernoulli_estimators, "Random", lambda seed: Script())
        row = audit.sample(seed=17)
        (draw,) = row.decisions
        assert draw.choice is (integer < p.numerator)
        assert draw.visit.address == (str(audit.policy.site), (), ())
        assert row.probability == (p if draw.choice else 1 - p)
        assert row.estimate == expected[draw.choice], (
            "hard-outcome surrogate tangent differs"
        )
        seen[draw.choice] += 1
        tangent += row.estimate.tangent / p.denominator
        assert row in audit.outcomes
    assert seen == {False: 3, True: 1}
    assert tangent == audit.mean.tangent


def test_straight_through_records_nonzero_bias_for_the_actual_addressed_sampler(
    source, monkeypatch
):
    audit = _audit(source)
    p, t = _POINT
    dp, dt = _DIRECTION
    assert audit.module is source[0] and audit.source.computation == source[1]
    assert audit.policy == source[2] and audit.extension == "payoff"
    assert audit.point == _POINT and audit.direction == _DIRECTION
    # E[B^3+tB]=p(1+t). The surrogate derivative is evaluated at B.
    assert audit.source.exact == ExactJvp(p * (1 + t), dp * (1 + t) + p * dt)
    assert audit.source.exact.tangent == 2
    assert audit.mean == ExactJvp(Fraction(3, 8), Fraction(7, 4))
    assert audit.signed_bias == -Fraction(1, 4)
    assert audit.semantics.estimators == (audit.policy,)
    assert audit.semantics.bias == BiasBound(bound=Rational.of(Fraction(1, 4)))
    _verify_sample_law(audit, monkeypatch)


def test_oracle_rejects_soft_input_tangents_with_unchanged_hard_returns(
    source, monkeypatch
):
    run = finite_straight_through.exact_jvp

    def soft(module, computation, point, direction, *, fuel):
        fixed = run(module, computation, point, (0, *direction[1:]), fuel=fuel)
        if direction[0] == 0:
            return fixed
        tangent = run(
            module,
            computation,
            (_POINT[0], *point[1:]),
            (direction[0], 0, 0),
            fuel=fuel,
        )
        return ExactJvp(fixed.value, fixed.tangent + tangent.tangent)

    monkeypatch.setattr(finite_straight_through, "exact_jvp", soft)
    mutated = _audit(source)
    assert mutated.mean == ExactJvp(Fraction(3, 8), Fraction(19, 16))
    assert mutated.signed_bias == -Fraction(13, 16)
    with pytest.raises(AssertionError, match="hard-outcome surrogate tangent differs"):
        _verify_sample_law(mutated, monkeypatch)


def test_bias_can_vanish_at_one_point_for_the_same_policy(source):
    module, owner, policy = source
    audit = audit_straight_through_bernoulli_gradient(
        module,
        owner,
        (Fraction(1, 3), _POINT[1]),
        _DIRECTION,
        policy,
        extension="payoff",
    )
    assert audit.mean == audit.source.exact == ExactJvp(Fraction(1, 2), Fraction(13, 6))
    assert audit.signed_bias == 0
    assert isinstance(audit.semantics.bias, Unbiased)


@pytest.mark.parametrize("extension", ("wrong_fixed_value", "wrong_fixed_tangent"))
def test_extension_must_preserve_both_fixed_choice_source_coordinates(
    source, extension
):
    module, owner, policy = source
    with pytest.raises(JvpUnsupported, match="changes a fixed-choice value or tangent"):
        audit_straight_through_bernoulli_gradient(
            module, owner, _POINT, _DIRECTION, policy, extension=extension
        )


def test_straight_through_policy_support_and_site_refusals(source):
    module, owner, policy = source
    with pytest.raises(ValueError, match="explicit straight-through site policy"):
        audit_straight_through_bernoulli_gradient(
            module,
            owner,
            _POINT,
            _DIRECTION,
            SiteEstimator(site=policy.site, estimator="score"),
            extension="payoff",
        )
    with pytest.raises(JvpUnsupported, match="missing estimator for reached site"):
        audit_straight_through_bernoulli_gradient(
            module,
            owner,
            _POINT,
            _DIRECTION,
            SiteEstimator(
                site=SiteId.derive("other-coin"), estimator="straight-through"
            ),
            extension="payoff",
        )
    with pytest.raises(JvpUnsupported, match="strictly between zero and one"):
        audit_straight_through_bernoulli_gradient(
            module, owner, (0, _POINT[1]), _DIRECTION, policy, extension="payoff"
        )
