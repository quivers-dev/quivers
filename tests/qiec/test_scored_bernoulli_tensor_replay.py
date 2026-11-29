"""Compare fixed scored rows and reject real changes to their observations."""

from dataclasses import replace
from itertools import product
from math import exp

import pytest
import torch

from quivers.qiec import (
    SCORE_ADD,
    Bind,
    JvpLimit,
    JvpUnsupported,
    Local,
    Perform,
    WithTraceAddresses,
    check_scored_bernoulli_tensor_replay,
    validate_module,
)
from quivers.qiec import scored_bernoulli_tensor_replay as implementation
from quivers.qiec.discharge import _subterms
from tests.qiec import test_effect_bernoulli_tensor_replay as fixture

_SOURCE = (
    fixture._SOURCE.replace(
        "instance random : Random", "instance random : Random\ninstance score : Score"
    )
    .replace(
        "define subject(s : Real, p : Real, x : Real) : Real !{random}",
        "define subject(s : Real, p : Real, x : Real) : Real !{random, score}",
    )
    .replace(
        "        let b <- flip(v)",
        "        perform score.add(weight(v))\n"
        "        let b <- flip(v)\n"
        "        perform score.add(weight(x))",
    )
)


def _run(plan, parameters, **limits):
    shared, rows, tapes, ds, drows = parameters
    return check_scored_bernoulli_tensor_replay(
        plan.bundle.module,
        plan.computation,
        "Rows",
        shared,
        rows,
        tapes,
        shared_direction=ds,
        row_directions=drows,
        **limits,
    )


def test_full_physical_scored_tapes_match_their_independent_rational_oracles():
    plan, site = fixture._plan("subject", _SOURCE)
    assert plan.discharge.obstacle("subject") is None
    source_owner = next(
        item for item in plan.bundle.module.computations if item.id == plan.computation
    )
    before, after = (
        str(term.request.origin.static_site)
        for term in _subterms(source_owner.body)
        if isinstance(term, Perform) and term.request.operation == SCORE_ADD
    )
    total_mass = 0
    for choices in product((False, True), repeat=4):
        bits = (choices[:2], choices[2:])
        shared, rows, _, ds, drows = fixture._request(site, torch.float64)
        tapes = tuple(fixture._tape(site, row, draws) for row, draws in enumerate(bits))
        check = _run(plan, (shared, rows, tapes, ds, drows))
        assert check.stage == "scored-bernoulli-tensor-replay"
        assert check.replay.source_passes == 1
        assert check.replay.tapes == tapes
        assert check.staged_digest != check.source_digest
        assert check.reference_steps == 84
        assert check.replay.source_steps == 39
        order = []
        for shot, (address, _) in enumerate(tapes[0].choices):
            order.extend(
                (
                    ("factor", (before, (), (shot,))),
                    ("draw", address),
                    ("factor", (after, (), (shot,))),
                )
            )
        assert check.request_order == tuple(order)
        assert len(set(check.request_order)) == 6
        assert check.factor_addresses == tuple(
            tuple(
                ("Rows", ordinal, address)
                for role, address in order
                if role == "factor"
            )
            for ordinal in range(2)
        )
        assert check.replay.log_scores.shape == (2, 2)
        assert check.factor_scores.shape == (2, 4)

        lane_masses = []
        for row, draws in enumerate(bits):
            value, action, probabilities, score_actions = fixture._row(row, draws)
            p, x = fixture._ROWS[row]
            dp, dx = fixture._DROWS[row]
            assert check.replay.values[row].item() == value
            assert check.value_jvp[row].item() == action
            assert check.factor_scores[row].tolist() == [p, x, 1 - p, x]
            assert check.factor_score_jvp[row].tolist() == [dp, dx, -dp, dx]
            assert check.log_score_jvp[row].tolist() == list(score_actions)
            for observed, probability in zip(
                check.replay.log_scores[row], probabilities, strict=True
            ):
                fixture._assert_log(observed, probability)
            mass = probabilities[0] * probabilities[1]
            density = (
                check.replay.log_scores[row].sum() + check.factor_scores[row].sum()
            ).exp()
            tangent = density * (
                check.log_score_jvp[row].sum() + check.factor_score_jvp[row].sum()
            )
            expected = float(mass) * exp(float(1 + 2 * x))
            assert density.item() == pytest.approx(expected, rel=2e-15)
            assert tangent.item() == pytest.approx(
                expected * float(sum(score_actions) + 2 * dx), rel=2e-15, abs=1e-15
            )
            lane_masses.append(mass)
        total_mass += lane_masses[0] * lane_masses[1]
    assert total_mass == 1


@pytest.mark.parametrize("kind", ("skip", "duplicate", "move"))
def test_mutated_discharge_cannot_change_the_addressed_factor_schedule(
    kind, monkeypatch
):
    plan, site = fixture._plan("subject", _SOURCE)
    module = plan.discharge.module
    owner = next(item for item in module.computations if item.id == plan.computation)
    before = owner.body
    assert isinstance(before, Bind) and isinstance(before.first, Perform)
    assert before.first.request.operation == SCORE_ADD
    draw = before.then
    assert isinstance(draw, Bind) and isinstance(draw.first, WithTraceAddresses)
    after = draw.then
    assert isinstance(after, Bind) and isinstance(after.first, Perform)
    assert after.first.request.operation == SCORE_ADD
    if kind == "skip":
        changed = draw
    elif kind == "duplicate":
        copy = Local(name="duplicate_factor", type=before.binder.type)
        changed = before.with_(then=Bind(binder=copy, first=before.first, then=draw))
    else:
        changed = draw.with_(then=before.with_(then=after))
    mutated = module.with_(
        computations=tuple(
            item.with_(body=changed) if item.id == owner.id else item
            for item in module.computations
        )
    )
    validate_module(mutated)
    monkeypatch.setattr(
        implementation,
        "discharge_module",
        lambda _: plan.discharge.with_(module=mutated),
    )
    message = (
        "repeats a source address" if kind == "duplicate" else "scalar request schedule"
    )
    with pytest.raises((ValueError, JvpUnsupported), match=message):
        _run(plan, fixture._request(site, torch.float64))


def test_shared_draws_fail_even_with_the_same_local_address_schedule(monkeypatch):
    plan, site = fixture._plan("subject", _SOURCE)
    original = implementation._ScoredTensorMachine.__init__

    def shared_draws(machine, module, rows, replay, fuel):
        addresses, bits = replay
        assert not torch.equal(bits[0], bits[1])
        original(machine, module, rows, (addresses, bits[:1].expand_as(bits)), fuel)

    monkeypatch.setattr(implementation._ScoredTensorMachine, "__init__", shared_draws)
    with pytest.raises(ValueError, match="scalar value at row 1"):
        _run(plan, fixture._request(site, torch.float64))


def test_independent_physical_and_scalar_bounds_and_complete_tape():
    plan, site = fixture._plan("subject", _SOURCE)
    parameters = fixture._request(site, torch.float64)
    observed = _run(plan, parameters, fuel=39, max_reference_steps=84)
    assert observed.reference_steps == 84
    with pytest.raises(JvpLimit, match="physical fuel"):
        _run(plan, parameters, fuel=38, max_reference_steps=84)
    with pytest.raises(JvpLimit, match="aggregate scalar fuel"):
        _run(plan, parameters, fuel=39, max_reference_steps=83)
    shared, rows, tapes, ds, drows = parameters
    incomplete = tuple(replace(tape, choices=tape.choices[:-1]) for tape in tapes)
    with pytest.raises(ValueError, match="original request order"):
        _run(plan, (shared, rows, incomplete, ds, drows))
