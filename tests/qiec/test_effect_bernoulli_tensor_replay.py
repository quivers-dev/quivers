"""Observe the actual fixed-tape JVP at the physical EffectPlan stage."""

from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import prod

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BernoulliRowReplay,
    BernoulliTensorAxis,
    ExactJvp,
    JvpLimit,
    JvpUnsupported,
    Perform,
    SiteEstimator,
    dumps,
)

_SOURCE = """\
effect Split
    split : Real -> Real

instance split : Split
instance random : Random

handler combine for Split : Real -> Real [coverage=total, forwards=none, implementation=authored]
    split(value : Real) resumes omega =>
        let left <- resume(value)
        let right <- resume(1.0 - value)
        return left + 2.0 * right

define flip(p : Real) : Bool !{random} =
    perform random.sample[Bool](site("same"), Bernoulli(probs=p))

define subject(s : Real, p : Real, x : Real) : Real !{random} =
    handle split with combine in
        let v <- perform split.split(p)
        let b <- flip(v)
        return x + s * real(b)

define subnormal(p : Real) : Real !{random} =
    let b <- flip(p)
    return real(b)
"""
_S = (2,)
_ROWS = ((Fraction(1, 4), Fraction(1, 2)), (Fraction(3, 4), Fraction(-1, 4)))
_DS = (Fraction(1, 4),)
_DROWS = ((Fraction(3, 8), Fraction(-1, 2)), (Fraction(-3, 8), Fraction(1, 8)))


def _plan(name, source=_SOURCE):
    plan = Compiler(parse(source), module_name="physical-axis-report").effect_plan(name)
    flip = next(item for item in plan.bundle.module.computations if item.name == "flip")
    assert isinstance(flip.body, Perform)
    return plan, flip.body.request.origin.static_site


def _tape(site, row, bits):
    return BernoulliRowReplay(
        "Rows",
        row,
        tuple(
            ((str(site), (("call", f"flip#{shot + 1}"),), (shot,)), bit)
            for shot, bit in enumerate(bits)
        ),
    )


def _row(row, bits):
    p, x = _ROWS[row]
    dp, dx = _DROWS[row]
    count = bits[0] + 2 * bits[1]
    mass = (p if bits[0] else 1 - p, 1 - p if bits[1] else p)
    dmass = (dp if bits[0] else -dp, -dp if bits[1] else dp)
    return (
        3 * x + _S[0] * count,
        3 * dx + _DS[0] * count,
        mass,
        tuple(d / m for d, m in zip(dmass, mass)),
    )


def _tensor(x, dtype):
    if isinstance(x, tuple):
        x = tuple(
            tuple(map(float, row)) if isinstance(row, tuple) else float(row)
            for row in x
        )
    return torch.tensor(x, dtype=dtype)


@lru_cache
def _log_interval(mass):
    """Bound the log with a rational atanh series and a geometric tail."""
    ratio = (mass - 1) / (mass + 1)
    order = 80
    middle = 2 * sum(ratio ** (2 * k + 1) / (2 * k + 1) for k in range(order))
    tail = 2 * abs(ratio) ** (2 * order + 1) / ((2 * order + 1) * (1 - ratio * ratio))
    return middle, tail


def _assert_log(value, mass):
    middle, tail = _log_interval(mass)
    rounded = value.new_tensor(float(middle))
    ulp = torch.nextafter(rounded, rounded.new_tensor(float("inf"))) - rounded
    assert abs(Fraction(value.item()) - middle) + tail <= 2 * Fraction(ulp.item())


def _request(site, dtype):
    return (
        _tensor(_S, dtype),
        _tensor(_ROWS, dtype),
        tuple(
            _tape(site, row, bits)
            for row, bits in enumerate(((True, False), (False, True)))
        ),
        _tensor(_DS, dtype),
        _tensor(_DROWS, dtype),
    )


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_effect_plan_observes_all_full_tapes_in_the_native_tensor_stage(
    dtype, monkeypatch
):
    plan, site = _plan("subject")
    assert plan.discharge.obstacle("subject") is None
    scalar = plan.check_bernoulli_batch(
        "Rows",
        _S,
        _ROWS,
        (SiteEstimator(site=site, estimator="enumerate"),),
        shared_direction=_DS,
        row_directions=_DROWS,
    )
    want = tuple(
        ExactJvp(3 * x + _S[0] * (2 - p), 3 * dx + _DS[0] * (2 - p) - _S[0] * dp)
        for (p, x), (dp, dx) in zip(_ROWS, _DROWS, strict=True)
    )
    assert scalar.stage == "finite-bernoulli-batch" and scalar.exact == want
    shared, rows, _, ds, drows = _request(site, dtype)

    runs = []
    actual_replay = BernoulliTensorAxis.replay

    def physical_replay(self, shared_input, row_inputs, tapes):
        observed = actual_replay(self, shared_input, row_inputs, tapes)
        runs.append(
            (observed.source_passes, observed.source_steps, observed.lane_steps)
        )
        return observed

    monkeypatch.setattr(BernoulliTensorAxis, "replay", physical_replay)
    weighted_return = [Fraction(0), Fraction(0)]
    weighted_derivative = [Fraction(0), Fraction(0)]
    mass_sum = Fraction(0)
    for bits in product((False, True), repeat=4):
        selectors = (bits[:2], bits[2:])
        tapes = tuple(_tape(site, i, draws) for i, draws in enumerate(selectors))
        count = len(runs)
        check = plan.check_bernoulli_tensor_replay(
            "Rows",
            shared,
            rows,
            tapes,
            shared_direction=ds,
            row_directions=drows,
        )
        assert len(runs) == count + 1
        result = check.replay
        counters = (result.source_passes, result.source_steps, result.lane_steps)
        assert counters == runs[-1]
        assert counters[0] == 1 and counters[1] > 0 and counters[2] == 2 * counters[1]
        assert check.stage == "bernoulli-tensor-replay"
        assert check.source_digest == scalar.source_digest
        assert (
            check.source_digest
            == sha256(dumps(plan.bundle.module).encode()).hexdigest()
        )
        assert check.discharged_digest == scalar.discharged_digest
        assert check.discharged_digest != check.source_digest
        assert check.computation == scalar.batch.computation == plan.computation
        assert result.tapes == tapes
        assert tuple(
            tuple(address[2] for address, _ in tape.choices) for tape in tapes
        ) == (
            ((0,), (1,)),
            ((0,), (1,)),
        )
        for held, actual in (
            (check.shared, shared),
            (check.rows, rows),
            (check.shared_direction, ds),
            (check.row_directions, drows),
        ):
            assert held.dtype == dtype and held.device == actual.device
            assert held.data_ptr() != actual.data_ptr()
            assert torch.equal(held, actual)
        for tensor in (
            result.values,
            result.log_scores,
            check.value_jvp,
            check.log_score_jvp,
        ):
            assert tensor.dtype == dtype and tensor.device == rows.device

        exact_replay = scalar.batch.replay(tapes)
        atoms = tuple(_row(i, lane) for i, lane in enumerate(selectors))
        mass = prod(p for atom in atoms for p in atom[2])
        assert exact_replay.probability == mass
        mass_sum += mass
        for row, (value, derivative, probabilities, score_jvp) in enumerate(atoms):
            assert Fraction(result.values[row].item()) == value
            assert Fraction(check.value_jvp[row].item()) == derivative
            assert tuple(map(Fraction, check.log_score_jvp[row].tolist())) == score_jvp
            for observed, probability in zip(
                result.log_scores[row], probabilities, strict=True
            ):
                _assert_log(observed, probability)
            weighted_return[row] += mass * Fraction(result.values[row].item())
            total_score = sum(
                Fraction(lane)
                for row_scores in check.log_score_jvp.tolist()
                for lane in row_scores
            )
            weighted_derivative[row] += mass * (
                Fraction(check.value_jvp[row].item()) + value * total_score
            )
    assert mass_sum == 1 and len(runs) == 16
    assert tuple(map(ExactJvp, weighted_return, weighted_derivative)) == want


def test_effect_plan_refuses_stale_graph_bad_tapes_inputs_and_bounds():
    plan, site = _plan("subject")
    shared, rows, tapes, ds, drows = _request(site, torch.float64)
    stage = plan.check_bernoulli_tensor_replay(
        "Rows",
        shared,
        rows,
        tapes,
        shared_direction=ds,
        row_directions=drows,
    )
    fuel = stage.replay.source_steps
    at_cap = plan.check_bernoulli_tensor_replay(
        "Rows",
        shared,
        rows,
        tapes,
        shared_direction=ds,
        row_directions=drows,
        max_rows=2,
        fuel=fuel,
    )
    assert (at_cap.max_rows, at_cap.fuel) == (2, fuel)
    for caps, diagnostic in (
        ({"fuel": fuel - 1}, "exceeded its budget"),
        ({"max_rows": 1}, "1 rows"),
    ):
        with pytest.raises(JvpLimit, match=diagnostic):
            plan.check_bernoulli_tensor_replay(
                "Rows",
                shared,
                rows,
                tapes,
                shared_direction=ds,
                row_directions=drows,
                **caps,
            )

    changed, _ = _plan(
        "subject", _SOURCE.replace("return x + s * real(b)", "return x - s * real(b)")
    )
    forged = replace(plan, discharge=changed.discharge)
    with pytest.raises(ValueError, match="requires the plan's checked discharge"):
        forged.check_bernoulli_tensor_replay(
            "Rows",
            shared,
            rows,
            tapes,
            shared_direction=ds,
            row_directions=drows,
        )
    wrong_shots = []
    for tape in tapes:
        first, (last, bit) = tape.choices
        wrong_shots.append(replace(tape, choices=(first, ((*last[:2], (0,)), bit))))
    with pytest.raises(ValueError, match="original request order"):
        plan.check_bernoulli_tensor_replay(
            "Rows",
            shared,
            rows,
            tuple(wrong_shots),
            shared_direction=ds,
            row_directions=drows,
        )
    with pytest.raises(ValueError, match="finite dense floats"):
        plan.check_bernoulli_tensor_replay(
            "Rows",
            shared,
            rows * float("nan"),
            tapes,
            shared_direction=ds,
            row_directions=drows,
        )
    for wrong in (drows.float(), drows * float("inf"), drows[:, :1]):
        with pytest.raises(ValueError, match="directions must be finite"):
            plan.check_bernoulli_tensor_replay(
                "Rows",
                shared,
                rows,
                tapes,
                shared_direction=ds,
                row_directions=wrong,
            )


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_effect_plan_refuses_only_the_nonfinite_observed_score_direction(dtype):
    plan, site = _plan("subnormal")
    tiny = torch.nextafter(
        torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype)
    )
    rows = tiny.reshape(1, 1)
    shared = rows.new_empty((0,))
    tapes = (
        BernoulliRowReplay(
            "Rows", 0, (((str(site), (("call", "flip#1"),), ()), True),)
        ),
    )
    physical = BernoulliTensorAxis(plan.discharge.module, plan.computation, "Rows", 0)
    ordinary = physical.replay(shared, rows, tapes)
    assert (
        ordinary.values.tolist() == [1.0] and torch.isfinite(ordinary.log_scores).all()
    )
    assert not torch.isfinite(tiny.reciprocal())
    with pytest.raises(JvpUnsupported, match="replay JVP is outside working precision"):
        plan.check_bernoulli_tensor_replay(
            "Rows",
            shared,
            rows,
            tapes,
            shared_direction=shared,
            row_directions=torch.ones_like(rows),
        )
    zero_direction = plan.check_bernoulli_tensor_replay(
        "Rows",
        shared,
        rows,
        tapes,
        shared_direction=shared,
        row_directions=torch.zeros_like(rows),
    )
    assert torch.equal(zero_direction.replay.log_scores, ordinary.log_scores)
    assert zero_direction.log_score_jvp.tolist() == [[0.0]]


def test_effect_plan_refuses_nonfinite_value_in_working_precision():
    source = (
        _SOURCE
        + """
define too_large(p : Real, x : Real) : Real !{random} =
    let b <- flip(p)
    return x * x + real(b)
"""
    )
    plan, site = _plan("too_large", source)
    rows = torch.tensor([[0.5, 1e30]], dtype=torch.float32)
    empty = rows.new_empty((0,))
    tapes = (
        BernoulliRowReplay(
            "Rows", 0, (((str(site), (("call", "flip#1"),), ()), True),)
        ),
    )
    with pytest.raises(ValueError, match="tensor axis outputs must be finite"):
        plan.check_bernoulli_tensor_replay(
            "Rows",
            empty,
            rows,
            tapes,
            shared_direction=empty,
            row_directions=torch.zeros_like(rows),
        )
