"""Addressed finite Bernoulli laws before and after checked handler discharge."""

from fractions import Fraction
from itertools import product

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    Handle,
    If,
    JvpLimit,
    JvpUnsupported,
    Perform,
    SiteEstimator,
    WithTraceAddresses,
    discharge_module,
    dumps,
    loads,
)
from quivers.qiec.bernoulli_estimators import plan_bernoulli_gradient
from quivers.qiec.differentiation import ExactJvp
from quivers.qiec.finite_marginalization import _prior_histories

_SOURCE = """
effect Fork
    split : Real -> Real

instance branch : Fork
instance random : Random

handler combine for Fork : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    split(v : Real) resumes omega =>
        let first <- resume(v)
        let second <- resume(1.0 - v)
        return first + 2.0 * second

define subject(p : Real, q : Real) : Real !{random} =
    handle branch with combine in
        let v <- perform branch.split(p)
        let coin <- perform random.sample[Bool](site("coin"), Bernoulli(v))
        if coin then
            return q + v
        else
            return q * v
"""

_POINT = (Fraction(2, 7), Fraction(3, 5))
_DIRECTION = (Fraction(-2), Fraction(3, 2))
_COMBINE_CLAUSE = """    split(v : Real) resumes omega =>
        let first <- resume(v)
        let second <- resume(1.0 - v)
        return first + 2.0 * second"""
_AFFINE_CLAUSE = """resumes aff =>
        if v > 0.0 then
            resume(v)
        else
            return 3.0 * v"""


def _checked(source=_SOURCE):
    module = Compiler(parse(source), module_name="authored_bernoulli").qiec_module
    assert module is not None
    return module


def _entry(module):
    return next(owner for owner in module.computations if owner.name == "subject")


@pytest.fixture(scope="module")
def checked():
    source = _checked()
    owner = _entry(source)
    assert isinstance(owner.body, Handle) and isinstance(owner.body.computation, Bind)
    after_split = owner.body.computation.then
    assert isinstance(after_split, Bind) and isinstance(after_split.first, Perform)
    site = after_split.first.request.origin.static_site
    policies = (SiteEstimator(site=site, estimator="enumerate"),)
    lowered = discharge_module(source)
    assert lowered.obstacle("subject") is None and lowered.module != source
    return source, lowered.module, policies


def _oracle(site):
    """Enumerate the four independently addressed draws with rational arithmetic."""
    p, q = _POINT
    dp, dq = _DIRECTION
    histories = {}
    for first, second in product((False, True), repeat=2):
        p_first, d_first = (p, dp) if first else (1 - p, -dp)
        p_second, d_second = (1 - p, -dp) if second else (p, dp)
        mass = p_first * p_second
        d_mass = d_first * p_second + p_first * d_second

        first_result = q + p if first else q * p
        d_first_result = dq + dp if first else dq * p + q * dp
        second_result = q + 1 - p if second else q * (1 - p)
        d_second_result = dq - dp if second else dq * (1 - p) - q * dp
        history = (((site, (), (0,)), first), ((site, (), (1,)), second))
        histories[history] = (
            ExactJvp(mass, d_mass),
            ExactJvp(
                first_result + 2 * second_result, d_first_result + 2 * d_second_result
            ),
        )
    return histories


def test_exact_addressed_law_across_source_discharge_and_wire(checked):
    source, discharged, policies = checked
    expected = _oracle(str(policies[0].site))
    assert sum(mass.value for mass, _ in expected.values()) == 1
    assert sum(mass.tangent for mass, _ in expected.values()) == 0
    expectation = ExactJvp(
        sum(mass.value * result.value for mass, result in expected.values()),
        sum(
            mass.tangent * result.value + mass.value * result.tangent
            for mass, result in expected.values()
        ),
    )
    for module in (source, discharged, loads(dumps(discharged))):
        owner = _entry(module)
        plan = plan_bernoulli_gradient(
            module, owner.id, _POINT, _DIRECTION, policies, max_paths=4
        )
        assert plan.exact == expectation
        assert plan.paths == 4 and plan.replays == 7
        assert {
            history: (mass, result)
            for history, mass, result in _prior_histories(plan.tree)
        } == expected


def test_a_lost_shot_label_cannot_merge_two_real_draws(checked):
    _, discharged, policies = checked
    owner = _entry(discharged)

    def relabel(term):
        if isinstance(term, Bind):
            return term.with_(first=relabel(term.first), then=relabel(term.then))
        if isinstance(term, If):
            return term.with_(
                then=relabel(term.then), otherwise=relabel(term.otherwise)
            )
        if isinstance(term, WithTraceAddresses):
            shots = (0,) if term.resumptions == (1,) else term.resumptions
            return term.with_(resumptions=shots, body=relabel(term.body))
        if isinstance(term, Perform) and term.request.origin.resumption_path == (1,):
            return term.with_(
                request=term.request.with_(
                    origin=term.request.origin.with_(resumption_path=(0,))
                )
            )
        return term

    body = relabel(owner.body)
    assert body != owner.body
    corrupted = discharged.with_(
        computations=tuple(
            item.with_(body=body) if item.id == owner.id else item
            for item in discharged.computations
        )
    )
    with pytest.raises(JvpUnsupported, match="repeated Bernoulli address"):
        plan_bernoulli_gradient(corrupted, owner.id, _POINT, _DIRECTION, policies)


def test_wrong_second_resume_changes_the_finite_law(checked):
    _, _, policies = checked
    source = _checked(_SOURCE.replace("resume(1.0 - v)", "resume(v)"))
    plan = plan_bernoulli_gradient(
        source, _entry(source).id, _POINT, _DIRECTION, policies
    )
    assert plan.paths == 4
    assert {
        history: (mass, result) for history, mass, result in _prior_histories(plan.tree)
    } != _oracle(str(policies[0].site))


@pytest.mark.parametrize(
    ("clause", "probability", "resumes"),
    [
        ("resumes 0 =>\n        return 3.0 * v", Fraction(2, 7), False),
        ("resumes 1 =>\n        resume(v)", Fraction(2, 7), True),
        (_AFFINE_CLAUSE, Fraction(2, 7), True),
        (_AFFINE_CLAUSE, Fraction(-2, 7), False),
    ],
)
def test_linear_and_affine_grades_execute_only_their_reached_shots(
    checked, clause, probability, resumes
):
    _, _, policies = checked
    source = _checked(_SOURCE.replace(_COMBINE_CLAUSE, f"    split(v : Real) {clause}"))
    lowered = discharge_module(source)
    assert lowered.obstacle("subject") is None
    p, q = probability, _POINT[1]
    dp, dq = _DIRECTION
    if resumes:
        expected = ExactJvp(
            p * (q + p) + (1 - p) * q * p,
            dp * (q + p) + p * (dq + dp) - dp * q * p + (1 - p) * (dq * p + q * dp),
        )
    else:
        expected = ExactJvp(3 * p, 3 * dp)
    for module in (source, lowered.module):
        result = plan_bernoulli_gradient(
            module, _entry(module).id, (p, q), _DIRECTION, policies if resumes else ()
        )
        assert result.exact == expected
        assert result.paths == (2 if resumes else 1)
        assert len(result.visits) == int(resumes)


def test_work_and_effect_boundaries_still_refuse(checked):
    original, discharged, policies = checked
    for module in (original, discharged):
        with pytest.raises(JvpLimit, match="exceeds 3 complete paths"):
            plan_bernoulli_gradient(
                module, _entry(module).id, _POINT, _DIRECTION, policies, max_paths=3
            )
    effectful = _checked(
        _SOURCE.replace(
            "implementation=authored]", "introduces=!{random}, implementation=authored]"
        )
    )
    with pytest.raises(JvpUnsupported, match="no effects introduced by its clauses"):
        plan_bernoulli_gradient(
            effectful, _entry(effectful).id, _POINT, _DIRECTION, policies
        )
