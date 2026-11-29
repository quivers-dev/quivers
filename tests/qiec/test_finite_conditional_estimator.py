"""Condition the actual score and weak estimator law on addressed choices."""

from fractions import Fraction as Q
from itertools import product

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BernoulliChoiceKey,
    ConditionalBernoulliEstimatorOutcome,
    ExactJvp,
    JvpLimit,
    JvpUnsupported,
    SiteEstimator,
    Unbiased,
    audit_bernoulli_gradient_moments,
    audit_conditioned_bernoulli_gradient,
    finite_estimator_moments,
)

_SOURCE = """
instance random : Random

define reward(q : Real, s : Real) : Real !{random} =
    let bit <- perform random.sample[Bool](site("child"), Bernoulli(probs=q))
    if bit then
        return q + 2.0 * s
    else
        return q - s

define game(p : Real, q : Real, s : Real) : Real !{random} =
    let arm <- perform random.sample[Bool](site("root"), Bernoulli(probs=p))
    if arm then
        reward(1.0 - q, 3.0 * s)
    else
        reward(q, s)
"""
_POINT = Q(2, 5), Q(1, 3), Q(2)
_DIRECTION = Q(1), Q(-2), Q(3)
_BOOL = False, True


@pytest.fixture(scope="module")
def module():
    module = Compiler(parse(_SOURCE)).qiec_module
    assert module is not None
    return module


def _inputs(module, outer, inner="score"):
    entries = {item.name: item for item in module.computations}
    policies = tuple(
        SiteEstimator(
            site=entries[name].body.first.request.origin.static_site, estimator=method
        )
        for name, method in (("game", outer), ("reward", inner))
    )
    return module, entries["game"].id, _POINT, _DIRECTION, policies


def _keys(audit):
    visits = audit.source.visits
    choices = {
        visit.prefix: BernoulliChoiceKey(visit.address, visit.prefix)
        for visit in visits
    }
    assert set(choices) == {(), (False,), (True,)}
    assert choices[(False,)].address == choices[(True,)].address
    return choices


def _bernoulli(probability, outcome):
    return probability if outcome else 1 - probability


def _original_law(outer):
    p, q, s = _POINT
    dp, dq, ds = _DIRECTION
    atoms = []
    for root in _BOOL:
        arms = (root,) if outer == "score" else _BOOL
        for child_outcomes in product(_BOOL, repeat=len(arms)):
            observed = {(): root}
            weight = _bernoulli(p, root)
            values, actions = {}, {}
            for arm, bit in zip(arms, child_outcomes, strict=True):
                observed[(arm,)] = bit
                prob, prob_d = (1 - q, -dq) if arm else (q, dq)
                multiplier = (3 if arm else 1) * (2 if bit else -1)
                conditional = _bernoulli(prob, bit)
                weight *= conditional
                values[arm] = prob + multiplier * s
                score = prob_d * (1 if bit else -1) / conditional
                actions[arm] = prob_d + multiplier * ds + values[arm] * score
            root_score = dp * (1 if root else -1) / _bernoulli(p, root)
            action = (
                actions[root] + values[root] * root_score
                if outer == "score"
                else actions[root] + dp * (values[True] - values[False])
            )
            atoms.append((observed, weight, values[root], action))
    return atoms


def _independent_conditional_law(atoms, retained):
    def key(atom):
        return tuple(atom[0].get(which) for which in retained)

    result = {}
    for pattern in {key(atom) for atom in atoms}:
        # Conditional expectation is the sum over just this explicit fiber.
        fiber = [atom for atom in atoms if key(atom) == pattern]
        mass = sum(atom[1] for atom in fiber)
        result[pattern] = ConditionalBernoulliEstimatorOutcome(
            pattern,
            mass,
            ExactJvp(
                sum(atom[1] * atom[2] for atom in fiber) / mass,
                sum(atom[1] * atom[3] for atom in fiber) / mass,
            ),
        )
    return result


@pytest.mark.parametrize("outer", ("score", "measure"))
@pytest.mark.parametrize("retained", (((True,),), ((False,), ())))
def test_nonuniform_strata_and_exact_covariance_against_complete_explicit_scripts(
    module, outer, retained
):
    inputs = _inputs(module, outer)
    ordinary = audit_bernoulli_gradient_moments(*inputs)
    keys = _keys(ordinary)
    selected = tuple(keys[prefix] for prefix in retained)
    report = audit_conditioned_bernoulli_gradient(*inputs, retain=selected)
    reference = _original_law(outer)
    expected = _independent_conditional_law(reference, retained)
    assert report.source == ordinary
    assert report.retained == selected
    assert {row.choices: row for row in report.outcomes} == expected
    assert sum(row.probability for row in report.outcomes) == 1
    assert report.mean == ExactJvp(Q(43, 15), Q(251, 15))
    assert report.semantics.kind == "estimator"
    assert isinstance(report.semantics.bias, Unbiased)
    assert set(report.semantics.estimators) == set(ordinary.source.policies)

    # Independently account for every discarded within-stratum residual.
    for v, d in ((1, 0), (0, 1), (3, -2), (2, 5)):
        raw = (
            v * v * ordinary.value_variance
            + 2 * v * d * ordinary.covariance
            + d * d * ordinary.tangent_variance
        )
        reduced = (
            v * v * report.value_variance
            + 2 * v * d * report.covariance
            + d * d * report.tangent_variance
        )
        residual = Q()
        for observed, mass, value, action in reference:
            conditional = expected[
                tuple(observed.get(which) for which in retained)
            ].estimate
            delta = v * (value - conditional.value) + d * (action - conditional.tangent)
            residual += mass * delta**2
        assert raw - reduced == residual
        assert 0 < residual


def test_absence_is_an_observation_distinct_from_false(module):
    inputs = _inputs(module, "score")
    ordinary = audit_bernoulli_gradient_moments(*inputs)
    retained = (_keys(ordinary)[(True,)],)
    observed = audit_conditioned_bernoulli_gradient(*inputs, retain=retained)
    rows = {row.choices[0]: row for row in observed.outcomes}
    assert {key: value.probability for key, value in rows.items()} == {
        None: Q(3, 5),
        False: Q(2, 15),
        True: Q(4, 15),
    }
    assert rows[None].estimate == ExactJvp(Q(1, 3), Q(-131, 9))
    # The conditional action retains the original score for this arm.
    # Differentiating its conditional primal with the arm fixed gives -14.
    assert rows[None].estimate.tangent != -14


def test_full_and_empty_retention_and_projection_cap(module):
    inputs = _inputs(module, "measure")
    ordinary = audit_bernoulli_gradient_moments(*inputs)
    keys = _keys(ordinary)
    retained = tuple(keys[prefix] for prefix in ((True,), (), (False,)))
    result = audit_conditioned_bernoulli_gradient(*inputs, retain=retained)
    assert len(result.outcomes) == len(ordinary.outcomes) == 8
    position = {key.prefix: i for i, key in enumerate(retained)}
    uncollapsed = {}
    for old in ordinary.outcomes:
        choices = [None] * len(retained)
        for decision in old.decisions:
            choices[position[decision.visit.prefix]] = decision.choice
        uncollapsed[tuple(choices)] = old.probability, old.estimate
    assert {
        row.choices: (row.probability, row.estimate) for row in result.outcomes
    } == uncollapsed
    assert (result.value_variance, result.tangent_variance, result.covariance) == (
        ordinary.value_variance,
        ordinary.tangent_variance,
        ordinary.covariance,
    )
    assert result.projection_work == 3 + 8 * (3 + 3 + 1) + 3 * 8
    assert (
        audit_conditioned_bernoulli_gradient(
            *inputs, retain=retained, max_projection_work=result.projection_work
        )
        == result
    )
    with pytest.raises(JvpLimit, match="projection work limit"):
        audit_conditioned_bernoulli_gradient(
            *inputs, retain=retained, max_projection_work=result.projection_work - 1
        )
    with pytest.raises(JvpLimit, match="complete estimator scripts"):
        audit_conditioned_bernoulli_gradient(*inputs, retain=(), max_outcomes=7)
    deterministic = audit_conditioned_bernoulli_gradient(*inputs, retain=())
    assert deterministic.outcomes == (
        ConditionalBernoulliEstimatorOutcome((), Q(1), ordinary.mean),
    )
    assert (
        deterministic.value_variance,
        deterministic.tangent_variance,
        deterministic.covariance,
    ) == (0, 0, 0)


def test_sample_executes_exact_marginal_probabilities(module, monkeypatch):
    inputs = _inputs(module, "score")
    keys = _keys(audit_bernoulli_gradient_moments(*inputs))
    result = audit_conditioned_bernoulli_gradient(*inputs, retain=(keys[(True,)],))
    expected = _independent_conditional_law(_original_law("score"), ((True,),))
    ordered = tuple(expected[row.choices] for row in result.outcomes)
    for index, row in enumerate(ordered):
        remaining = Q(1)
        steps = []
        for i, candidate in enumerate(ordered[:-1]):
            p = candidate.probability / remaining
            steps.append((p.denominator, 0 if i == index else p.denominator - 1))
            if i == index:
                break
            remaining -= candidate.probability
        script = iter(steps)

        class IntegerTape:
            def randrange(self, denominator):
                believed, answer = next(script)
                assert denominator == believed
                return answer

        monkeypatch.setattr(finite_estimator_moments, "Random", lambda _: IntegerTape())
        assert result.sample(seed=4) == row
        assert next(script, None) is None


def test_key_carriers_duplicate_and_unobserved_policy_refuse(module):
    inputs = _inputs(module, "measure")
    keys = _keys(audit_bernoulli_gradient_moments(*inputs))
    with pytest.raises(ValueError, match="distinct"):
        audit_conditioned_bernoulli_gradient(*inputs, retain=(keys[()], keys[()]))
    with pytest.raises(ValueError, match="Boolean outcomes"):
        BernoulliChoiceKey(keys[(True,)].address, (1,))
    with pytest.raises(ValueError, match="canonical request address"):
        BernoulliChoiceKey(("bad", (), (True,)), ())
    with pytest.raises(JvpUnsupported, match="absent from the stochastic"):
        audit_conditioned_bernoulli_gradient(
            *inputs, retain=(BernoulliChoiceKey(keys[()].address, (False,)),)
        )
    with pytest.raises(JvpUnsupported, match="absent from the stochastic"):
        audit_conditioned_bernoulli_gradient(
            *_inputs(module, "enumerate"), retain=(keys[()],)
        )


def test_three_finite_policies_share_one_checked_conditional_law():
    source = (
        _SOURCE
        + """
define combined(p : Real, q : Real, s : Real, r : Real) : Real !{random} =
    let side <- perform random.sample[Bool](site("both"), Bernoulli(probs=r))
    if side then
        game(p, q, s)
    else
        game(p, q, s)
"""
    )
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    entries = {item.name: item for item in module.computations}
    policies = tuple(
        SiteEstimator(
            site=entries[name].body.first.request.origin.static_site, estimator=method
        )
        for name, method in (
            ("combined", "enumerate"),
            ("game", "measure"),
            ("reward", "score"),
        )
    )
    r, dr = Q(1, 4), Q(-1, 2)
    inputs = (module, entries["combined"].id, (*_POINT, r), (*_DIRECTION, dr), policies)
    original = audit_bernoulli_gradient_moments(*inputs)
    assert original.source.paths == 8 and len(original.outcomes) == 64
    requested = (True, True)
    visit = next(item for item in original.source.visits if item.prefix == requested)
    result = audit_conditioned_bernoulli_gradient(
        *inputs, retain=(BernoulliChoiceKey(visit.address, requested),), max_outcomes=64
    )
    one_game = _original_law("measure")
    independent = []
    for (_, p0, v0, d0), (s1, p1, v1, d1) in product(one_game, repeat=2):
        independent.append(
            (
                {requested: s1[(True,)]},
                p0 * p1,
                (1 - r) * v0 + r * v1,
                (1 - r) * d0 + r * d1 + dr * (v1 - v0),
            )
        )
    expected = _independent_conditional_law(independent, (requested,))
    assert {row.choices: row for row in result.outcomes} == expected
    assert result.mean == ExactJvp(Q(43, 15), Q(251, 15))
