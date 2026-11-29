"""Check a nominal pure handler in each fixed shot of a physical row axis."""

from fractions import Fraction
from itertools import product

import pytest
import torch

from quivers.qiec import (
    RANDOM,
    SCORE,
    ExactJvp,
    JvpUnsupported,
    SiteEstimator,
    plan_bernoulli_gradient,
)
from quivers.qiec.finite_marginalization import _prior_histories
from tests.qiec import test_effect_bernoulli_tensor_replay as fixture


_SOURCE = fixture._SOURCE.replace(
    "instance split : Split",
    """effect Adjust
    chance : Real -> Real

instance adjust : Adjust

handler dampen for Adjust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    chance(v : Real) resumes 1 =>
        resume(0.125 + 0.5 * v)

instance split : Split""",
).replace(
    """    handle split with combine in
        let v <- perform split.split(p)
        let b <- flip(v)
        return x + s * real(b)""",
    """    handle adjust with dampen in
        handle split with combine in
            let v <- perform split.split(p)
            let chance <- perform adjust.chance(v)
            let b <- flip(chance)
            return x + s * real(b)""",
)


def _atom(row, bits, altered):
    p, x = fixture._ROWS[row]
    dp, dx = fixture._DROWS[row]
    inputs = ((p, dp), (1 - p, -dp))
    probabilities, actions = [], []
    for bit, (v, dv) in zip(bits, inputs, strict=True):
        q = Fraction(1, 8) + v / 2
        dq = dv * (Fraction(1, 2) + (Fraction(1, 4) * (2 * v - 1) if altered else 0))
        probabilities.append(q if bit else 1 - q)
        actions.append(dq if bit else -dq)

    a, b = probabilities
    da, db = actions
    count = bits[0] + 2 * bits[1]
    return (
        ExactJvp(a * b, da * b + a * db),
        ExactJvp(3 * x + 2 * count, 3 * dx + Fraction(count, 4)),
        (a, b),
        (da / a, db / b),
    )


@pytest.mark.parametrize("altered", (False, True), ids=("linear", "same-primal-mutant"))
def test_pure_row_local_handler_preserves_axes_and_original_shot_addresses(altered):
    original = "resume(0.125 + 0.5 * v)"
    source = _SOURCE
    if altered:
        source = source.replace(
            original, "resume(0.125 + 0.5 * v + 0.25 * (v - 0.25) * (v - 0.75))"
        )
        assert source != _SOURCE

    plan, site = fixture._plan("subject", source)
    discharge = plan.discharge
    assert discharge.obstacle("subject") is None
    assert discharge.module != plan.bundle.module
    assert any(
        rewrite.computation == plan.computation for rewrite in discharge.rewrites
    )
    policy = SiteEstimator(site=site, estimator="enumerate")
    row_atoms = []
    for ordinal, (row, direction) in enumerate(
        zip(fixture._ROWS, fixture._DROWS, strict=True)
    ):
        assert row[0] in (Fraction(1, 4), Fraction(3, 4))
        dictionary = {}
        for bits in product((False, True), repeat=2):
            tape = fixture._tape(site, ordinal, bits)
            mass, payoff, probability, score = _atom(ordinal, bits, altered)
            original_mass, original_payoff, _, original_score = _atom(
                ordinal, bits, False
            )
            assert mass.value == original_mass.value
            assert payoff == original_payoff
            if altered:
                assert score != original_score
            dictionary[tape.choices] = (mass, payoff, probability, score)
        for graph in (plan.bundle.module, discharge.module):
            exact = plan_bernoulli_gradient(
                graph,
                plan.computation,
                (*fixture._S, *row),
                (*fixture._DS, *direction),
                (policy,),
            )
            assert {
                history: (mass, payoff)
                for history, mass, payoff in _prior_histories(exact.tree)
            } == {history: facts[:2] for history, facts in dictionary.items()}
        row_atoms.append(dictionary)

    dtype = torch.float64
    shared, rows, _, ds, drows = fixture._request(site, dtype)
    for histories in product(*row_atoms):
        tapes = tuple(
            fixture._tape(site, ordinal, tuple(bit for _, bit in history))
            for ordinal, history in enumerate(histories)
        )
        result = plan.check_bernoulli_tensor_replay(
            "Rows", shared, rows, tapes, shared_direction=ds, row_directions=drows
        )
        assert result.replay.source_passes == 1
        assert result.replay.tapes == tapes
        for row, tape in enumerate(tapes):
            assert tuple(
                (axis, ordinal, address[2]) for axis, ordinal, address in tape.addresses
            ) == (
                ("Rows", row, (0,)),
                ("Rows", row, (1,)),
            )
            _, payoff, probabilities, scores = row_atoms[row][tape.choices]
            assert result.replay.values[row].item() == payoff.value
            assert result.value_jvp[row].item() == payoff.tangent
            for observed, probability in zip(
                result.replay.log_scores[row], probabilities, strict=True
            ):
                fixture._assert_log(observed, probability)
            torch.testing.assert_close(
                result.log_score_jvp[row], fixture._tensor(scores, dtype)
            )


def test_surviving_nominal_score_is_outside_the_physical_axis():
    source = (
        _SOURCE.replace(
            "instance random : Random",
            "instance random : Random\ninstance score : Score",
        )
        .replace(
            "define subject(s : Real, p : Real, x : Real) : Real !{random}",
            "define subject(s : Real, p : Real, x : Real) : Real !{random, score}",
        )
        .replace(
            "            let b <- flip(chance)",
            "            perform score.add(weight(chance))\n            let b <- flip(chance)",
        )
    )
    plan, site = fixture._plan("subject", source)
    assert plan.discharge.obstacle("subject") is None
    owner = next(
        item
        for item in plan.discharge.module.computations
        if item.id == plan.computation
    )
    assert {entry.effect for entry in owner.type.effects.entries} == {RANDOM, SCORE}
    shared, rows, tapes, ds, drows = fixture._request(site, torch.float64)
    with pytest.raises(JvpUnsupported, match="one nominal Random instance"):
        plan.check_bernoulli_tensor_replay(
            "Rows", shared, rows, tapes, shared_direction=ds, row_directions=drows
        )
