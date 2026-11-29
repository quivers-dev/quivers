"""Compare actual host routes for checked addressed QVR effects."""

from collections.abc import Callable
from fractions import Fraction
from functools import partial
from itertools import product
from math import log
from unittest.mock import patch

import torch

from quivers.qiec import (
    Evaluator,
    NumberDomain,
    SCORE_ADD,
    RANDOM_SAMPLE,
    BernoulliTensorAxis,
    ExactJvp,
    discharge_module,
    eliminate_finite_source,
    exact_jvp,
    plan_bernoulli_batch,
    plan_bernoulli_gradient,
    run_named,
    run_program,
    sample_program,
    specialize_recursive_state,
)
from quivers.qiec.finite_marginalization import _prior_histories
from tests.evidence.checks._registry import Run
from tests.qiec import test_bernoulli_cases as bernoulli_case
from tests.qiec import test_finite_elimination as finite_case
from tests.qiec import test_handled_recursive_value_stop as stop_case

_ROW = "checked-addressed-effects"
CHECK = f"roadmap/{_ROW}/Q28"

_STATE_ROW = "checked-recursive-value-stop"
STATE_STOP = f"roadmap/{_STATE_ROW}/Q29"
_STATE_STOP_SOURCE = (
    stop_case._SOURCE
    + """
object UnitInput : FinSet 1
object Output : Real 1
instance score : Score

define suffix(value : Real) : Real !{score} =
    perform score.add(weight(2.0 * value))
    return value

program measured(rate : Real, limit : Real, initial : Real) : UnitInput -> Output
    let answer <- value(rate, limit, initial)
    let scored <- suffix(answer)
    return scored

export measured
"""
)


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


def _state_stop_observation(graph, point):
    """Count the full program evaluator's fuel-metered steps and outward score."""
    inputs = tuple(
        torch.tensor(float(value), dtype=torch.float64, requires_grad=True)
        for value in point
    )
    steps: list[int] = []
    evaluate = Evaluator.evaluate_validated

    def count(machine, *args, **kwargs):
        answer = evaluate(machine, *args, **kwargs)
        steps.append(machine._steps)
        return answer

    with patch.object(Evaluator, "evaluate_validated", count):
        program = run_program(
            graph,
            "measured",
            data=dict(zip(("rate", "limit", "initial"), inputs, strict=True)),
            sites={},
            numbers=NumberDomain.of(inputs[0]),
            fuel=10_000,
        )
    (work,) = steps
    requests = tuple(
        (event.detail["operation"], event.detail["address"])
        for event in program.result.trace
        if event.event == "operation.requested"
    )

    def adjoint(output):
        derivatives = torch.autograd.grad(
            output, inputs, allow_unused=True, retain_graph=True
        )
        return tuple(
            Fraction(value.item()) if value is not None else Fraction()
            for value in derivatives
        )

    value, score = program.value, program.log_joint
    return (
        (Fraction(value.item()), Fraction(score.item())),
        (adjoint(value), adjoint(score)),
        requests,
        work,
    )


def _recursive_value_stop() -> None:
    """Check specialization when the updated handler state determines the stop."""
    raw = stop_case._compile(_STATE_STOP_SOURCE)
    assert raw is not None
    owner = next(item for item in raw.computations if item.name == "value")
    suffix = next(item for item in raw.computations if item.name == "suffix")
    meter = next(item for item in raw.effects if item.ref.name == "Meter")
    operations = {item.name: str(item.id) for item in meter.operations}
    origin = suffix.body.first.request.origin.static_site
    selected = discharge_module(raw)
    assert selected.obstacle(owner.name) is None
    assert any(
        item.computation == owner.id and item.method == "recursive-state"
        for item in selected.rewrites
    )
    staged = specialize_recursive_state(raw, owner.id)
    assert staged == selected.module

    for depth in (1, 2, 3, 5):
        rate, initial = Fraction(2), Fraction(1, 2)
        state = initial * rate**depth
        limit = Fraction(3, 4) * state
        assert initial * rate ** (depth - 1) < limit < state
        point = rate, limit, initial
        value = state**2 + 3 * state
        factor = 2 * state + 3
        gradient = (
            factor * depth * initial * rate ** (depth - 1),
            0,
            factor * rate**depth,
        )
        tangent = sum(
            derivative * direction
            for derivative, direction in zip(
                gradient, stop_case._DIRECTION, strict=True
            )
        )
        score = (
            str(SCORE_ADD),
            (
                str(origin),
                (("call", "measured#1"), ("call", f"suffix#{depth + 3}")),
                (),
            ),
        )
        for graph, work in ((raw, 22 + 12 * depth), (staged, 32 + 23 * depth)):
            values, gradients, requests, steps = _state_stop_observation(graph, point)
            assert values == (value, 2 * value), (
                "recursive state value or score differs"
            )
            assert gradients == (gradient, tuple(2 * item for item in gradient))
            assert exact_jvp(
                graph, owner.name, point, stop_case._DIRECTION
            ) == ExactJvp(value, tangent)
            assert requests[-1:] == (score,), "surviving score address differs"
            internal = (operations["advance"],) * depth + (operations["halt"],)
            assert tuple(operation for operation, _ in requests[:-1]) == (
                internal if graph is raw else ()
            )
            # Metered evaluator steps include the program wrapper and its suffix.
            assert steps == work, "recursive program evaluator work differs"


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


CASES: dict[tuple[str, str], Run] = {
    (_ROW, "Q28"): _addressed_effects,
    (_STATE_ROW, "Q29"): _recursive_value_stop,
}
REFUSALS: dict[tuple[str, str], Callable[[], object]] = {
    (_ROW, "Q28-table-draw"): _table_over_draw,
}
QUESTIONS = {
    "Q28": "addressed value, measure and derivative of the same finite effect computation",
    "Q28-table-draw": "finite elimination of a source factor reaching a handled draw",
    "Q29": "recursive value-dependent state stop with a surviving score and measured work",
}
