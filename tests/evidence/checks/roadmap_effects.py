"""Compare actual host routes for one addressed QVR handler computation."""

from collections.abc import Callable
from fractions import Fraction
from functools import partial
from itertools import product
from math import log

import torch

from quivers.qiec import (
    RANDOM_SAMPLE,
    BernoulliTensorAxis,
    ExactJvp,
    eliminate_finite_source,
    plan_bernoulli_batch,
    plan_bernoulli_gradient,
    run_named,
    sample_program,
)
from quivers.qiec.finite_marginalization import _prior_histories
from tests.evidence.checks._registry import Run
from tests.qiec import test_bernoulli_cases as bernoulli_case
from tests.qiec import test_finite_elimination as finite_case

_ROW = "checked-addressed-effects"
CHECK = f"roadmap/{_ROW}/Q28"


def _case():
    """Compile the shared constructor and linear-handler fixture."""
    _, raw, discharged, owner = bernoulli_case._compile(bernoulli_case._SOURCE)
    policies = bernoulli_case._source_policies(raw, False)
    return raw, discharged, owner, policies


def _axes(module, owner, policies):
    """Construct the two independent-row executions of the named helper."""
    return (
        plan_bernoulli_batch(
            module, owner, "Items", (), bernoulli_case._POINTS, policies
        ),
        BernoulliTensorAxis(module, owner, "Items", 0),
    )


def _addressed_effects() -> None:
    """Compare four routes with the exact addressed finite law."""
    raw, discharged, owner, policies = _case()
    address = (
        str(policies[0].site),
        (("call", "choose#2"), ("call", "sample_once#3")),
        (),
    )
    points, seeds = bernoulli_case._POINTS, bernoulli_case._DIRECTIONS
    dot, tensor = bernoulli_case._dot, bernoulli_case._tensor
    close = partial(torch.testing.assert_close, rtol=1e-13, atol=1e-13)
    oracle = tuple(
        tuple(bernoulli_case._oracle(point, bit) for bit in (False, True))
        for point in points
    )
    for atoms, point, seed in zip(oracle, points, seeds, strict=True):
        law = {
            ((address, bit),): (
                ExactJvp(mass, mass * dot(score, seed)),
                ExactJvp(value, dot(slope, seed)),
            )
            for bit, (mass, value, slope, score) in zip(
                (False, True), atoms, strict=True
            )
        }
        moment = ExactJvp(
            sum(
                (mass.value * value.value for mass, value in law.values()), Fraction(0)
            ),
            sum(
                (
                    mass.value * value.tangent + mass.tangent * value.value
                    for mass, value in law.values()
                ),
                Fraction(0),
            ),
        )
        scalar = plan_bernoulli_gradient(discharged, owner, point, seed, policies)
        assert scalar.exact == moment
        assert {
            history: (mass, value)
            for history, mass, value in _prior_histories(scalar.tree)
        } == law, "original addressed finite law differs"

        # The authored `picked` entry adds its two wrapper frames. Its call
        # ordinals come from that public entry's native source schedule.
        public_address = (
            address[0],
            (
                ("call", "picked#1"),
                ("call", "selected#2"),
                ("call", "choose#4"),
                ("call", "sample_once#5"),
            ),
            (),
        )
        for bit, (mass, value, slope, score) in zip((False, True), atoms, strict=True):
            arguments = bernoulli_case._inputs(point)
            backend = bernoulli_case._ReplayScores()
            native = sample_program(
                raw,
                "picked",
                data=dict(zip(("s", "p", "q"), arguments, strict=True)),
                sites={"shared": bit},
                distributions=backend,
            )
            assert bernoulli_case._requests(native.result.trace) == [public_address]
            assert backend.values == [bit]
            close(native.value, tensor(float(value)))
            close(native.log_joint, tensor(log(mass)))
            close(
                tensor(bernoulli_case._gradient(native.value, arguments)), tensor(slope)
            )
            close(
                tensor(bernoulli_case._gradient(native.log_joint, arguments)),
                tensor(score),
            )

    batch, axis = _axes(discharged, owner, policies)
    expected_values = (Fraction(9, 8), Fraction(3, 2))
    expected_tangents = (Fraction(1, 2), Fraction(-7))
    assert batch.shape == (address,)
    assert batch.expected.values == expected_values
    assert batch.expected.jvp((), seeds) == expected_tangents
    rows, shared = tensor(points), tensor([])
    weighted_values, weighted_tangents = rows.new_zeros(2), rows.new_zeros(2)
    total_mass = Fraction(0)
    for bits in product((False, True), repeat=2):
        atoms = tuple(lane[bit] for lane, bit in zip(oracle, bits, strict=True))
        masses, values, slopes, scores = zip(*atoms, strict=True)
        tangents = tuple(
            dot(slope, seed) for slope, seed in zip(slopes, seeds, strict=True)
        )
        score_tangents = tuple(
            dot(score, seed) for score, seed in zip(scores, seeds, strict=True)
        )
        joint_mass = masses[0] * masses[1]
        tapes = bernoulli_case._tapes_at(address, bits)
        exact = batch.replay(tapes)
        assert exact.tapes == tapes
        assert tuple(tape.addresses for tape in exact.tapes) == (
            (("Items", 0, address),),
            (("Items", 1, address),),
        )
        assert exact.probability == joint_mass
        assert exact.linearization.values == values
        assert exact.linearization.jvp((), seeds) == tangents
        actual = axis.replay(shared, rows, tapes)
        assert actual.tapes == exact.tapes

        def replay(inputs):
            result = axis.replay(shared, inputs, tapes)
            return result.values, result.log_scores[:, 0]

        (outputs, log_scores), (derivatives, d_log_scores) = torch.func.jvp(
            replay, (rows,), (tensor(seeds),)
        )
        close(actual.values, tensor(values))
        close(actual.log_scores[:, 0], tensor(tuple(map(log, masses))))
        close(derivatives, tensor(tangents))
        close(d_log_scores, tensor(score_tangents))
        weight = log_scores.sum().exp()
        close(weight, tensor(float(joint_mass)))
        weighted_values += weight * outputs
        weighted_tangents += weight * (derivatives + outputs * d_log_scores.sum())
        total_mass += joint_mass
    assert total_mass == 1
    close(weighted_values, tensor(expected_values))
    close(weighted_tangents, tensor(expected_tangents))


def _table_over_draw() -> object:
    """Ask finite elimination to tabulate a closed row containing a draw."""
    module = finite_case._compiled(
        finite_case._BOOLEAN_SOURCE + finite_case._DRAW_FACTORS, "grid-table-draw"
    )
    source = run_named(module, "closed_factor", (False,))
    assert bool(source.value)
    assert any(
        event.event == "operation.requested"
        and event.detail["operation"] == str(RANDOM_SAMPLE)
        for event in source.trace
    )
    factor = finite_case._source_factors(module, ("closed_factor", ("x",)))
    return eliminate_finite_source(
        module, finite_case._algebra(module, False, True), factor, ("x",)
    )


CASES: dict[tuple[str, str], Run] = {(_ROW, "Q28"): _addressed_effects}
REFUSALS: dict[tuple[str, str], Callable[[], object]] = {
    (_ROW, "Q28-table-draw"): _table_over_draw,
}
QUESTIONS = {
    "Q28": "addressed value, measure and derivative of the same finite effect computation",
    "Q28-table-draw": "finite elimination of a source factor reaching a handled draw",
}
