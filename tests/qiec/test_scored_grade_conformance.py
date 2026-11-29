"""Compare authored grades with the independent finite scored trace law."""

from fractions import Fraction
from itertools import product
from math import exp, log, prod

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import KernelError
from quivers.qiec import (
    RANDOM_SAMPLE,
    SCORE_ADD,
    BernoulliRowReplay,
    Perform,
    check_scored_bernoulli_tensor_replay,
)
from quivers.qiec.discharge import _subterms

_SOURCE = """\
effect Split
    split : Bool -> Real

instance split : Split
instance random : Random
instance score : Score

handler combine for Split : Real -> Real with (p : Real) [coverage=total, forwards=none, implementation=authored]
    return answer =>
        return answer + p
    split(keep : Bool) resumes {clause}

define interior(p : Real) : Real !{{random, score}} =
    handle split with combine(p) in
        let chance <- perform split.split({select})
        let bit <- perform random.sample[Bool](site("interior"), Bernoulli(probs=chance))
        perform score.add(weight(chance))
        return chance * real(bit)

define subject(p : Real) : Real !{{random, score}} =
    let exterior <- perform random.sample[Bool](site("exterior"), Bernoulli(probs=p))
    let inner <- interior(p)
    perform score.add(weight(p))
    return inner + real(exterior)
"""
_CLAUSES = (
    ("0 =>\n        return 3.0 * p", "false", ()),
    ("1 =>\n        resume(p)", "true", (1,)),
    (
        "aff =>\n        if keep then\n            resume(p)\n        else\n            return 3.0 * p",
        "false",
        (),
    ),
    (
        "aff =>\n        if keep then\n            resume(p)\n        else\n            return 3.0 * p",
        "true",
        (1,),
    ),
    (
        "omega =>\n        let first <- resume(p)\n"
        "        let second <- resume(1.0 - p)\n        return first + 2.0 * second",
        "true",
        (1, -1),
    ),
)


def _sites(owner):
    requests = [
        term.request for term in _subterms(owner.body) if isinstance(term, Perform)
    ]
    return tuple(
        tuple(
            str(request.origin.static_site)
            for request in requests
            if request.operation == operation
        )
        for operation in (RANDOM_SAMPLE, SCORE_ADD)
    )


def _law(p, bits, shots):
    exterior, *interior = bits
    probabilities = (p, *(p if shot > 0 else 1 - p for shot in shots))
    directions = (1, *shots)
    masses = tuple(
        probability if bit else 1 - probability
        for probability, bit in zip(probabilities, bits, strict=True)
    )
    scores = tuple(
        direction / mass if bit else -direction / mass
        for direction, mass, bit in zip(directions, masses, bits, strict=True)
    )
    value, tangent = Fraction(int(exterior)), Fraction(0)
    if not shots:
        value += 3 * p
        tangent += 3
    for number, (probability, direction, bit) in enumerate(
        zip(probabilities[1:], shots, interior, strict=True)
    ):
        value += (number + 1) * (probability * bit + p)
        tangent += (number + 1) * (direction * bit + 1)
    return value, tangent, masses, scores, (*probabilities[1:], p), (*shots, 1)


@pytest.mark.parametrize(
    ("clause", "select", "shots"),
    _CLAUSES,
    ids=("zero", "linear", "affine-abort", "affine-resume", "multishot"),
)
def test_grade_with_parameter_and_reached_scores_preserves_the_projected_law(
    clause, select, shots
):
    compiler = Compiler(parse(_SOURCE.format(clause=clause, select=select)))
    plan = compiler.effect_plan("subject")
    source = plan.bundle.module
    owner = next(item for item in source.computations if item.id == plan.computation)
    assert plan.discharge.obstacle("subject") is None
    assert plan.discharge.module != source
    interior = next(item for item in source.computations if item.name == "interior")
    ((outer,), (after_handle,)) = _sites(owner)
    ((inner,), (before_return,)) = _sites(interior)
    calls = (("call", "interior#1"),)
    draws = ((outer, (), ()),)
    draws += tuple(
        (inner, calls, (ordinal,) if len(shots) > 1 else ())
        for ordinal in range(len(shots))
    )
    order = (("draw", draws[0]),)
    for address in draws[1:]:
        order += (("draw", address), ("factor", (before_return, calls, address[2])))
    order += (("factor", (after_handle, (), ())),)

    points = (Fraction(1, 4), Fraction(3, 4))
    shared = torch.empty(0, dtype=torch.float64)
    rows = torch.tensor([[float(p)] for p in points], dtype=torch.float64)
    scripts = tuple(product((False, True), repeat=len(draws)))
    mass = rows.new_zeros(())
    mass_jvp = rows.new_zeros(())
    moments = rows.new_zeros(2)
    moment_jvps = rows.new_zeros(2)
    for left_bits, right_bits in product(scripts, repeat=2):
        bits = left_bits, right_bits
        tapes = tuple(
            BernoulliRowReplay("Rows", row, tuple(zip(draws, script, strict=True)))
            for row, script in enumerate(bits)
        )
        observed = check_scored_bernoulli_tensor_replay(
            source,
            plan.computation,
            "Rows",
            shared,
            rows,
            tapes,
            shared_direction=shared,
            row_directions=torch.ones_like(rows),
        )
        assert observed.request_order == order
        assert observed.replay.tapes == tapes
        assert observed.replay.source_passes == 1
        trace_mass = observed.replay.log_scores.sum().exp()
        trace_mass_jvp = trace_mass * observed.log_score_jvp.sum()
        mass += trace_mass
        mass_jvp += trace_mass_jvp
        moments += trace_mass * observed.replay.values
        moment_jvps += (
            trace_mass * observed.value_jvp + trace_mass_jvp * observed.replay.values
        )
        for row, (p, script) in enumerate(zip(points, bits, strict=True)):
            value, tangent, masses, scores, factors, dfactors = _law(p, script, shots)
            assert observed.replay.values[row].item() == value
            assert observed.value_jvp[row].item() == tangent
            assert observed.replay.log_scores[row].tolist() == pytest.approx(
                [log(mass) for mass in masses], abs=1e-15
            )
            assert observed.log_score_jvp[row].tolist() == pytest.approx(scores)
            assert observed.factor_scores[row].tolist() == list(factors)
            assert observed.factor_score_jvp[row].tolist() == list(dfactors)
            log_joint = (
                observed.replay.log_scores[row].sum()
                + observed.factor_scores[row].sum()
            )
            assert log_joint.exp().item() == pytest.approx(
                exp(sum(factors)) * prod(masses, start=Fraction(1)), rel=2e-15
            )

    if not shots:
        expected = tuple((4 * p, 4) for p in points)
    elif len(shots) == 1:
        expected = tuple((2 * p + p**2, 2 + 2 * p) for p in points)
    else:
        expected = tuple((4 * p + p**2 + 2 * (1 - p) ** 2, 6 * p) for p in points)
    assert mass.item() == pytest.approx(1, abs=2e-15)
    assert mass_jvp.item() == pytest.approx(0, abs=2e-15)
    assert moments.tolist() == pytest.approx([value for value, _ in expected])
    assert moment_jvps.tolist() == pytest.approx([action for _, action in expected])


def test_checked_finite_interval_refuses_spawning_an_addressed_draw_in_its_scope():
    clause = "[1, 2] =>\n        let first <- resume(0.25)\n        resume(0.75)"
    source = (
        _SOURCE.format(clause=clause, select="true")
        .replace(" with (p : Real)", "")
        .replace("    return answer =>\n        return answer + p\n", "")
        .replace("with combine(p)", "with combine")
    )
    with pytest.raises(
        KernelError, match="isolated named installation with one request"
    ):
        Compiler(parse(source)).effect_plan("subject")
