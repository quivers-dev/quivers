"""Check the actual mixed Bernoulli estimator's joint finite law."""

from dataclasses import replace
from fractions import Fraction
from itertools import product

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BernoulliScoreDraw,
    BernoulliWeakSelector,
    Bind,
    ExactJvp,
    JvpLimit,
    JvpUnsupported,
    Perform,
    SiteEstimator,
    audit_bernoulli_gradient_moments,
    audit_clipped_bernoulli_gradient,
)
from quivers.qiec import bernoulli_estimators, finite_estimator_moments

_SOURCE = """\
instance random : Random

define child(q : Real, s : Real) : Real !{random} =
    let bit <- perform random.sample[Bool](site("child"), Bernoulli(probs=q))
    if bit then
        return q + 2.0 * s
    else
        return q - s

define rooted(p : Real, q : Real, s : Real) : Real !{random} =
    let bit <- perform random.sample[Bool](site("root"), Bernoulli(probs=p))
    if bit then
        child(q, 3.0 * s)
    else
        child(q, s)

define rare(p : Real) : Real !{random} =
    let bit <- perform random.sample[Bool](site("rare"), Bernoulli(probs=p))
    if bit then
        return 1.0
    else
        return 0.0
"""
_POINT = Fraction(2, 5), Fraction(1, 3), 2
_DIRECTION = 1, -2, 3
_METHODS = ("enumerate", "score", "measure")
_BOOL = (False, True)


@pytest.fixture(scope="module")
def module():
    result = Compiler(
        parse(_SOURCE), module_name="finite-estimator-moments"
    ).qiec_module
    assert result is not None
    return result


def _owner(module, name):
    return next(owner for owner in module.computations if owner.name == name)


def _policy(module, name, method):
    body = _owner(module, name).body
    assert isinstance(body, Bind) and isinstance(body.first, Perform)
    site = body.first.request.origin.static_site
    assert site is not None
    return SiteEstimator(site=site, estimator=method)


def _fixture_audit(module, outer, inner, **limits):
    return audit_bernoulli_gradient_moments(
        module,
        _owner(module, "rooted").id,
        _POINT,
        _DIRECTION,
        (_policy(module, "rooted", outer), _policy(module, "child", inner)),
        **limits,
    )


def _coin(p, answer):
    return p if answer else 1 - p


def _oracle(outer, inner):
    p, q, s = _POINT
    dp, dq, ds = _DIRECTION

    def child(scale, answer):
        if answer is None:
            return q + (3 * q - 1) * scale * s, (
                dq + 3 * dq * scale * s + (3 * q - 1) * scale * ds
            )
        sign, coefficient = (1, 2) if answer else (-1, -1)
        value = q + coefficient * scale * s
        direct = dq + coefficient * scale * ds
        if inner == "score":
            direct += value * sign * dq / _coin(q, answer)
        else:
            direct += 3 * dq * scale * s
        return value, direct

    law = {}
    root_answers = (None,) if outer == "enumerate" else _BOOL
    for root in root_answers:
        arms = (root,) if outer == "score" else _BOOL
        branch_answers = (None,) if inner == "enumerate" else _BOOL
        for coins in product(branch_answers, repeat=len(arms)):
            visits = [(root, (), p)]
            visits.extend(
                (coin, (arm,), q) for arm, coin in zip(arms, coins, strict=True)
            )
            mass = Fraction(1)
            script, histories = [], []
            for answer, prefix, probability in visits:
                if answer is not None:
                    mass *= _coin(probability, answer)
                    script.append(answer)
                    histories.append(prefix)
            realized = {
                arm: child(3 if arm else 1, coin)
                for arm, coin in zip(arms, coins, strict=True)
            }
            if outer == "score":
                v, d = realized[root]
                d += v * (dp if root else -dp) / _coin(p, root)
            else:
                (v0, d0), (v1, d1) = realized[False], realized[True]
                if outer == "enumerate":
                    v, d = (1 - p) * v0 + p * v1, (1 - p) * d0 + p * d1
                else:
                    v, d = realized[root]
                d += dp * (v1 - v0)
            law[tuple(script)] = mass, ExactJvp(v, d), tuple(histories)
    return law


def _moments(law):
    v = sum(mass * estimate.value for mass, estimate, _ in law.values())
    d = sum(mass * estimate.tangent for mass, estimate, _ in law.values())
    ev2 = sum(mass * estimate.value**2 for mass, estimate, _ in law.values())
    ed2 = sum(mass * estimate.tangent**2 for mass, estimate, _ in law.values())
    evd = sum(
        mass * estimate.value * estimate.tangent for mass, estimate, _ in law.values()
    )
    return ExactJvp(v, d), (ev2 - v * v, ed2 - d * d, evd - v * d)


@pytest.mark.parametrize(("outer", "inner"), product(_METHODS, repeat=2))
def test_moments_match_the_finite_oracle_and_every_sampler_script(
    module, monkeypatch, outer, inner
):
    law = _oracle(outer, inner)
    audit = _fixture_audit(module, outer, inner, max_paths=4, max_outcomes=len(law))
    assert (
        audit.module is module
        and audit.source.computation == _owner(module, "rooted").id
    )
    assert audit.point == _POINT and audit.direction == _DIRECTION
    assert audit.source.paths == 4 and audit.source.replays == 7
    assert audit.estimator_replays == 2 * len(law) - 1 and len(audit.outcomes) == len(
        law
    )
    assert sum(row.probability for row in audit.outcomes) == 1
    assert all(row.probability > 0 for row in audit.outcomes)
    mean, moments = _moments(law)
    assert (
        audit.mean
        == audit.source.exact
        == mean
        == ExactJvp(Fraction(1, 3), Fraction(-118, 5))
    )
    assert (audit.value_variance, audit.tangent_variance, audit.covariance) == moments
    assert audit.value_variance * audit.tangent_variance >= audit.covariance**2

    for row in audit.outcomes:
        script = tuple(draw.choice for draw in row.decisions)
        probability, exact, histories = law[script]
        assert row.probability == probability and row.estimate == exact
        assert tuple(draw.visit.prefix for draw in row.decisions) == histories
        expected_types = tuple(
            BernoulliWeakSelector
            if (outer if prefix == () else inner) == "measure"
            else BernoulliScoreDraw
            for prefix in histories
        )
        assert tuple(type(draw) for draw in row.decisions) == expected_types
        child_calls = tuple(
            draw.visit.address for draw in row.decisions if draw.visit.prefix
        )
        if len(child_calls) == 2:
            assert child_calls[0] == child_calls[1]
            assert histories[-2:] == ((False,), (True,))

        expected_denominators = tuple(
            (_POINT[0] if not prefix else _POINT[1]).denominator for prefix in histories
        )
        integers = iter(zip(script, expected_denominators, strict=True))

        class ScriptedRandom:
            def randrange(self, denominator):
                bit, wanted = next(integers)
                assert denominator == wanted
                return 0 if bit else denominator - 1

        monkeypatch.setattr(
            bernoulli_estimators, "Random", lambda _seed: ScriptedRandom()
        )
        sampled = audit.source.sample(seed=0)
        assert ExactJvp(sampled.value, sampled.tangent) == exact
        assert sampled.draws == tuple(
            draw for draw in row.decisions if isinstance(draw, BernoulliScoreDraw)
        )
        assert sampled.selectors == tuple(
            draw for draw in row.decisions if isinstance(draw, BernoulliWeakSelector)
        )
        assert next(integers, None) is None


def test_executed_virtual_branch_sharing_preserves_mean_but_changes_moments(
    module, monkeypatch
):
    correct = _fixture_audit(module, "measure", "score")
    interpret = finite_estimator_moments._interpret

    def shared(tree, choose):
        remembered = None

        def reuse(visit):
            nonlocal remembered
            if visit.prefix == (True,):
                assert remembered is not None
                return remembered
            picked = choose(visit)
            if visit.prefix == (False,):
                remembered = picked
            return picked

        return interpret(tree, reuse)

    monkeypatch.setattr(finite_estimator_moments, "_interpret", shared)
    with pytest.raises(RuntimeError, match="choices disagree with reached visits"):
        _fixture_audit(module, "measure", "score")
    assert len(correct.outcomes) == 8

    # Independent one-inner-coin oracle assigns its mass once, then
    # evaluates both signed arms with that same coin.
    coupled = {}
    independent = _oracle("measure", "score")
    p, q, _ = _POINT
    for first, child in product(_BOOL, repeat=2):
        _, estimate, prefixes = independent[(first, child, child)]
        sample = shared(
            correct.source.tree, lambda visit: child if visit.prefix else first
        )
        actual = ExactJvp(sample.value, sample.tangent)
        assert actual == estimate
        coupled[(first, child)] = _coin(p, first) * _coin(q, child), actual, prefixes
    mean, (_, variance, covariance) = _moments(coupled)
    assert mean == correct.mean
    assert variance != correct.tangent_variance
    assert covariance != correct.covariance


@pytest.mark.parametrize("multiplicity", (0, 2))
def test_omitted_and_doubled_score_contributions_violate_checked_mean(
    module, monkeypatch, multiplicity
):
    interpret = finite_estimator_moments._interpret

    def counted(tree, choose):
        sample = interpret(tree, choose)
        (draw,) = sample.draws
        signed = draw.visit.tangent if draw.choice else -draw.visit.tangent
        contribution = (
            sample.value * signed / _coin(draw.visit.probability, draw.choice)
        )
        return replace(
            sample, tangent=sample.tangent + (multiplicity - 1) * contribution
        )

    monkeypatch.setattr(finite_estimator_moments, "_interpret", counted)
    with pytest.raises(RuntimeError, match="mean disagrees with the checked source"):
        audit_bernoulli_gradient_moments(
            module,
            _owner(module, "child").id,
            (Fraction(1, 3), 2),
            (-2, 3),
            (_policy(module, "child", "score"),),
        )


def test_rare_variance_and_independent_limits(module):
    p = Fraction(1, 2**200)
    audit = audit_bernoulli_gradient_moments(
        module,
        _owner(module, "rare").id,
        (p,),
        (1,),
        (_policy(module, "rare", "score"),),
    )
    assert audit.mean == ExactJvp(p, Fraction(1))
    assert (audit.value_variance, audit.tangent_variance, audit.covariance) == (
        p * (1 - p),
        (1 - p) / p,
        1 - p,
    )
    deterministic = _fixture_audit(module, "enumerate", "enumerate", max_outcomes=1)
    assert deterministic.estimator_replays == 1
    assert (
        deterministic.value_variance,
        deterministic.tangent_variance,
        deterministic.covariance,
    ) == (0, 0, 0)
    with pytest.raises(JvpLimit, match="exceeds 7 complete estimator scripts"):
        _fixture_audit(module, "measure", "score", max_outcomes=7)
    with pytest.raises(JvpLimit, match="exceeds 3 complete paths"):
        _fixture_audit(module, "measure", "score", max_paths=3)
    with pytest.raises(ValueError, match="positive integer"):
        _fixture_audit(module, "measure", "score", max_outcomes=True)
    with pytest.raises(JvpUnsupported, match="strictly between zero and one"):
        audit_bernoulli_gradient_moments(
            module,
            _owner(module, "rare").id,
            (0,),
            (1,),
            (_policy(module, "rare", "score"),),
        )


def test_second_moment_bound_does_not_narrow_the_clipping_audit(module):
    large_direction = 2**9000
    call = (
        module,
        _owner(module, "rare").id,
        (Fraction(1, 4),),
        (large_direction,),
        (_policy(module, "rare", "score"),),
    )
    clipped = audit_clipped_bernoulli_gradient(*call, clip_limit=4)
    assert clipped.source.exact.tangent == large_direction and clipped.mean.tangent == 1
    with pytest.raises(JvpLimit, match="exact derivative coefficient limit exceeded"):
        audit_bernoulli_gradient_moments(*call)
