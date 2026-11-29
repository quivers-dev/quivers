"""Addressed finite Bernoulli laws before and after checked handler discharge."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
from math import prod

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BernoulliRowReplay,
    BernoulliTensorAxis,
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
    plan_bernoulli_batch,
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
        let coin <- perform random.sample[Bool](site("coin"), Bernoulli(probs=v))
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


def _oracle(site, point=_POINT, direction=_DIRECTION):
    """Enumerate the four independently addressed draws with rational arithmetic."""
    p, q = point
    dp, dq = direction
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


def test_discharged_fixed_shots_can_run_on_one_physical_tensor_axis():
    source = (
        _SOURCE.replace(
            "        if coin then\n            return q + v\n        else\n"
            "            return q * v",
            "        return q * v + real(coin) * (q + v - q * v)",
        )
        .replace(
            "define subject(",
            "define flip(v : Real) : Bool !{random} =\n"
            '    perform random.sample[Bool](site("coin"), Bernoulli(probs=v))\n\n'
            "define subject(",
        )
        .replace(
            '        let coin <- perform random.sample[Bool](site("coin"), Bernoulli(probs=v))',
            "        let coin <- flip(v)",
        )
    )
    module = _checked(source)
    discharged = discharge_module(module)
    assert discharged.obstacle("subject") is None
    staged = discharged.module
    owner = _entry(staged)
    axis = BernoulliTensorAxis(staged, owner.id, "Items", 0)
    with pytest.raises(JvpUnsupported, match="Handle"):
        BernoulliTensorAxis(module, owner.id, "Items", 0)
    flip = next(item for item in module.computations if item.name == "flip")
    assert isinstance(flip.body, Perform)
    site = flip.body.request.origin.static_site
    policies = (SiteEstimator(site=site, estimator="enumerate"),)
    addresses = tuple(
        (str(site), (("call", f"flip#{ordinal + 1}"),), (ordinal,))
        for ordinal in range(2)
    )
    points = (_POINT, (Fraction(3, 8), Fraction(-1, 5)))
    directions = (_DIRECTION, (3, Fraction(5, 7)))
    batch = plan_bernoulli_batch(staged, owner.id, "Items", (), points, policies)
    assert batch.shape == addresses
    oracles, moments = [], []
    for point, direction in zip(points, directions, strict=True):
        law = {
            tuple(zip(addresses, (bit for _address, bit in history), strict=True)): (
                mass,
                value,
            )
            for history, (mass, value) in _oracle(site, point, direction).items()
        }
        moment = ExactJvp(
            sum(mass.value * value.value for mass, value in law.values()),
            sum(
                mass.tangent * value.value + mass.value * value.tangent
                for mass, value in law.values()
            ),
        )
        for graph in (module, staged):
            plan = plan_bernoulli_gradient(graph, owner.id, point, direction, policies)
            assert plan.exact == moment
            assert {
                history: (mass, value)
                for history, mass, value in _prior_histories(plan.tree)
            } == law
        oracles.append(law)
        moments.append(moment)

    def tensor(values):
        return torch.tensor(tuple(map(float, values)), dtype=torch.float64)

    shared = tensor(())
    parameters = torch.stack([tensor(point) for point in points])
    seed = torch.stack([tensor(direction) for direction in directions])
    accumulated_values, accumulated_tangents = (
        torch.zeros_like(parameters[0]),
        torch.zeros_like(parameters[0]),
    )
    total_mass = Fraction(0)
    for histories in product(*oracles):
        tapes = tuple(
            BernoulliRowReplay(axis="Items", ordinal=ordinal, choices=history)
            for ordinal, history in enumerate(histories)
        )
        atoms = tuple(
            law[history] for law, history in zip(oracles, histories, strict=True)
        )
        masses, values = zip(*atoms, strict=True)
        expected_mass = prod(mass.value for mass in masses)
        exact = batch.replay(tapes)
        assert exact.probability == expected_mass
        assert exact.linearization.values == tuple(value.value for value in values)
        assert exact.linearization.jvp((), directions) == tuple(
            value.tangent for value in values
        )
        physical = axis.replay(shared, parameters, tapes)
        assert physical.tapes == exact.tapes
        assert physical.source_passes == 1

        def evaluate(rows):
            result = axis.replay(shared, rows, tapes)
            return result.values, result.log_scores.sum(dim=1)

        (returns, scores), (gradients, scores_jvp) = torch.func.jvp(
            evaluate, (parameters,), (seed,)
        )
        torch.testing.assert_close(returns, tensor(value.value for value in values))
        torch.testing.assert_close(gradients, tensor(value.tangent for value in values))
        torch.testing.assert_close(scores.exp(), tensor(mass.value for mass in masses))
        torch.testing.assert_close(
            scores_jvp, tensor(mass.tangent / mass.value for mass in masses)
        )
        physical_mass = scores.sum().exp()
        accumulated_values += physical_mass * returns
        accumulated_tangents += physical_mass * (gradients + returns * scores_jvp.sum())
        total_mass += expected_mass
    assert total_mass == 1
    torch.testing.assert_close(
        accumulated_values, tensor(moment.value for moment in moments)
    )
    torch.testing.assert_close(
        accumulated_tangents, tensor(moment.tangent for moment in moments)
    )

    generator = torch.Generator().manual_seed(17)
    sample = axis.sample(shared, parameters, generator=generator)
    reference = torch.Generator().manual_seed(17)
    first_choices = torch.bernoulli(parameters[:, 0], generator=reference).bool()
    second_choices = torch.bernoulli(1 - parameters[:, 0], generator=reference).bool()
    assert not torch.equal(first_choices, second_choices)
    assert torch.equal(generator.get_state(), reference.get_state())
    sampled_histories = tuple(
        tuple(zip(addresses, bits, strict=True))
        for bits in zip(first_choices.tolist(), second_choices.tolist(), strict=True)
    )
    assert tuple(tape.choices for tape in sample.tapes) == sampled_histories
    torch.testing.assert_close(
        sample.values,
        tensor(
            law[history][1].value
            for law, history in zip(oracles, sampled_histories, strict=True)
        ),
    )

    def sampled_replay(rows):
        result = axis.replay(shared, rows, sample.tapes)
        return result.values, result.log_scores.sum(dim=1)

    _, transpose = torch.func.vjp(sampled_replay, parameters)
    return_weights, score_weights = (2, -3), (-1, 4)
    (adjoints,) = transpose((tensor(return_weights), tensor(score_weights)))
    expected_adjoints = []
    for index, (point, history) in enumerate(
        zip(points, sampled_histories, strict=True)
    ):
        (_, first), (_, second) = history
        key = (((site, (), (0,)), first), ((site, (), (1,)), second))
        row = []
        for basis in ((1, 0), (0, 1)):
            mass, value = _oracle(site, point, basis)[key]
            row.append(
                return_weights[index] * value.tangent
                + score_weights[index] * mass.tangent / mass.value
            )
        expected_adjoints.append(tensor(row))
    torch.testing.assert_close(adjoints, torch.stack(expected_adjoints))

    changed = []
    for tape in tapes:
        first, second = tape.choices
        (static, calls, _), bit = second
        changed.append(replace(tape, choices=(first, ((static, calls, (0,)), bit))))
    with pytest.raises(ValueError, match="original addresses"):
        batch.replay(tuple(changed))
    with pytest.raises(ValueError, match="original request order"):
        axis.replay(shared, parameters, tuple(changed))
