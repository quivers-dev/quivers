"""Check exact named Bernoulli batch execution and its source derivatives."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import product

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    EffectPlan,
    ExactJvp,
    JvpLimit,
    JvpUnsupported,
    Perform,
    SiteEstimator,
    dumps,
    plan_bernoulli_batch,
)

_SOURCE = """\
effect Gate
    tune : Real -> Real

instance gate : Gate
instance random : Random

handler adjust for Gate : Real -> Real [coverage=total, forwards=none, implementation=authored]
    tune(v : Real) resumes 1 =>
        resume(v)

define inner(p : Real, w : Real) : Real !{gate, random} =
    let chance <- perform gate.tune(p)
    let coin <- perform random.sample[Bool](site("coin"), Bernoulli(probs=chance))
    if coin then
        return p + w
    else
        return p

define row(p : Real, w : Real) : Real !{random} =
    handle gate with adjust in
        inner(p, w)
"""
_P = Fraction(1, 4)
_DP = Fraction(2, 3)
_ROWS = ((2,), (5,))
_DROWS = ((1,), (-1,))


def _plan(source: str) -> tuple[EffectPlan, SiteEstimator]:
    compiler = Compiler(parse(source), module_name="effect-batch")
    plan = compiler.effect_plan("row")
    inner = next(
        item for item in plan.bundle.module.computations if item.name == "inner"
    )
    assert isinstance(inner.body, Bind) and isinstance(inner.body.then, Bind)
    draw = inner.body.then.first
    assert isinstance(draw, Perform) and draw.request.origin.static_site is not None
    return plan, SiteEstimator(
        site=draw.request.origin.static_site, estimator="enumerate"
    )


def _history(
    bit: bool, w: int, dw: int, dp_mass: Fraction
) -> tuple[Fraction, Fraction, ExactJvp]:
    mass, tangent = (_P, dp_mass) if bit else (1 - _P, -dp_mass)
    return mass, tangent, ExactJvp(_P + bit * w, _DP + bit * dw)


def _expectations(dp_mass: Fraction) -> tuple[ExactJvp, ...]:
    exact = []
    for (w,), (dw,) in zip(_ROWS, _DROWS, strict=True):
        histories = [_history(bit, w, dw, dp_mass) for bit in (False, True)]
        exact.append(
            ExactJvp(
                sum((mass * payoff.value for mass, _, payoff in histories), Fraction()),
                sum(
                    (
                        mass * payoff.tangent + tangent * payoff.value
                        for mass, tangent, payoff in histories
                    ),
                    Fraction(),
                ),
            )
        )
    return tuple(exact)


def test_effect_plan_checks_actual_discharged_axis_and_expected_jvp():
    plan, policy = _plan(_SOURCE)
    mutant, mutant_policy = _plan(
        _SOURCE.replace("Bernoulli(probs=chance)", "Bernoulli(probs=0.25)")
    )
    assert any(
        rewrite.computation == plan.computation for rewrite in plan.discharge.rewrites
    )
    with pytest.raises(JvpUnsupported, match="Handle is outside the Bernoulli batch"):
        plan_bernoulli_batch(
            plan.bundle.module, plan.computation, "Rows", (_P,), _ROWS, (policy,)
        )
    check = plan.check_bernoulli_batch(
        "Rows", (_P,), _ROWS, (policy,), shared_direction=(_DP,), row_directions=_DROWS
    )
    wrong = mutant.check_bernoulli_batch(
        "Rows",
        (_P,),
        _ROWS,
        (mutant_policy,),
        shared_direction=(_DP,),
        row_directions=_DROWS,
    )
    assert check.stage == "finite-bernoulli-batch"
    assert check.batch.computation == plan.computation
    assert check.source_digest == sha256(dumps(plan.bundle.module).encode()).hexdigest()
    assert (
        check.discharged_digest
        == sha256(dumps(plan.discharge.module).encode()).hexdigest()
    )
    assert check.source_digest != check.discharged_digest
    assert check.discharged_digest != wrong.discharged_digest
    assert check.shared_direction == (_DP,) and check.row_directions == _DROWS
    assert check.exact == _expectations(_DP)
    assert wrong.exact == _expectations(Fraction())
    assert tuple(row.value for row in check.exact) == (Fraction(3, 4), Fraction(3, 2))
    assert tuple(row.value for row in wrong.exact) == tuple(
        row.value for row in check.exact
    )
    assert tuple(row.tangent for row in check.exact) == (
        Fraction(9, 4),
        Fraction(15, 4),
    )
    assert tuple(row.tangent for row in wrong.exact) == (
        Fraction(11, 12),
        Fraction(5, 12),
    )

    assert check.batch.shape == ((str(policy.site), (("call", "inner#1"),), ()),)
    assert wrong.batch.shape == check.batch.shape
    for bits in product((False, True), repeat=2):
        paths = tuple(
            row[bit] for row, bit in zip(check.batch.paths, bits, strict=True)
        )
        tapes = tuple(path.tape for path in paths)
        for ordinal, (tape, bit) in enumerate(zip(tapes, bits, strict=True)):
            assert tape.addresses == (("Rows", ordinal, check.batch.shape[0]),)
            assert tape.choices == ((check.batch.shape[0], bit),)
        replay = check.batch.replay(tapes)
        expected = tuple(
            _history(bit, w, dw, _DP)
            for bit, (w,), (dw,) in zip(bits, _ROWS, _DROWS, strict=True)
        )
        assert replay == wrong.batch.replay(tapes)
        assert replay.probability == expected[0][0] * expected[1][0]
        assert replay.linearization.values == tuple(
            payoff.value for _, _, payoff in expected
        )
        assert replay.linearization.jvp((_DP,), _DROWS) == tuple(
            payoff.tangent for _, _, payoff in expected
        )


def test_effect_plan_axis_enforces_ownership_exact_budget_and_effect_fragment():
    plan, policy = _plan(_SOURCE)
    other, _ = _plan(_SOURCE.replace("return p + w", "return p - w"))
    with pytest.raises(ValueError, match="requires the plan's checked discharge"):
        replace(plan, discharge=other.discharge).check_bernoulli_batch(
            "Rows",
            (_P,),
            _ROWS,
            (policy,),
            shared_direction=(_DP,),
            row_directions=_DROWS,
        )

    def check(owner: EffectPlan, selection: SiteEstimator, max_work: int = 1_000_000):
        return owner.check_bernoulli_batch(
            "Rows",
            (_P,),
            _ROWS,
            (selection,),
            shared_direction=(_DP,),
            row_directions=_DROWS,
            max_work=max_work,
        )

    measured = check(plan, policy)
    assert measured.batch.source_steps > 1
    assert check(plan, policy, measured.batch.source_steps) == measured
    with pytest.raises(JvpLimit, match="reference steps"):
        check(plan, policy, measured.batch.source_steps - 1)

    other, other_policy = _plan(
        _SOURCE.replace("sample[Bool]", "sample[Real]")
        .replace("Bernoulli(probs=chance)", "Normal(loc=chance, scale=1.0)")
        .replace("if coin then", "if coin > 0.0 then")
    )
    with pytest.raises(JvpUnsupported, match=r"requires Random.sample\[Bool\]"):
        check(other, other_policy)
