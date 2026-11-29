"""Check authored replay against an independent finite recurrence and cost oracle."""

from fractions import Fraction as Q

import pytest

from quivers.dsl import Compiler, ParseError, QiecDiagnosticError, parse
from quivers.dsl.ast_nodes import QiecCheckpointDerivativeDecl
from quivers.dsl.emit import module_to_source
from quivers.qiec import (
    ExactCheckpointedGradient,
    JvpBoundaryError,
    JvpLimit,
    dumps,
    exact_gradient,
)
from quivers.qiec.checkpointing import _CheckpointSweep
from quivers.transpile import transpile


_TRANSITIONS = """
define advance(state : Real, rate : Real, offset : Real) : Real !{} =
    return state * rate + offset

define equivalent(state : Real, rate : Real, offset : Real) : Real !{} =
    return state * rate + offset

define one_argument(state : Real) : Real !{} =
    return state

define guarded(state : Real, rate : Real, offset : Real) : Real !{} =
    if state > 0.0 then
        return rate
    else
        return offset
"""
_CLAIM = "effect_law count_gradient [primal=iterate, checkpoint=advance]\n"


def _source(
    steps: int = 8,
    *,
    claim: str = _CLAIM,
    tail: bool = False,
) -> str:
    state = "state"
    body = []
    for count in range(1, steps + 1):
        call = f"advance({state}, rate, offset)"
        if tail and count == steps:
            body.append(f"    {call}")
            break
        body.append(f"    let state{count} <- {call}")
        state = f"state{count}"
    else:
        body.append(f"    return {state}")
    return (
        _TRANSITIONS
        + "\ndefine iterate(state : Real, rate : Real, offset : Real) : Real !{} =\n"
        + "\n".join(body)
        + "\n"
        + claim
    )


def _compiler(source: str) -> Compiler:
    return Compiler(parse(source), module_name="checked-steps", file_path="steps.qvr")


def _affine_oracle(
    state: Q, rate: Q, offset: Q, steps: int
) -> tuple[Q, tuple[Q, Q, Q]]:
    powers = tuple(rate**i for i in range(steps + 1))
    geometric = sum(powers[:steps], Q())
    rate_partial = Q() if not steps else steps * state * powers[steps - 1]
    rate_partial += offset * sum((i * powers[i - 1] for i in range(1, steps)), Q())
    value = powers[-1] * state + offset * geometric
    return value, (powers[-1], rate_partial, geometric)


@pytest.mark.parametrize("steps", (0, 1, 2, 3, 7, 8, 9, 16, 33))
def test_exact_values_gradients_and_measured_schedule(steps, monkeypatch):
    compiler = _compiler(_source(steps))
    module = compiler.qiec_module
    assert module is not None
    identifiers = {item.name: item.id for item in module.computations}
    before = _CheckpointSweep._evaluate
    events: list[tuple[Q, bool, int]] = []

    def observe(self, state, *, record):
        events.append((state, record, len(self.checkpoints)))
        return before(self, state, record=record)

    with monkeypatch.context() as context:
        context.setattr(_CheckpointSweep, "_evaluate", observe)
        certificate = compiler.authored_checkpointed_gradient(
            "count_gradient", (0, 1, 1)
        )

    assert (certificate.primal, certificate.transition) == (
        identifiers["iterate"],
        identifiers["advance"],
    )
    assert certificate.arguments == (Q(), Q(1), Q(1))
    assert certificate.steps == steps
    assert certificate.sweep.reverse_steps == steps
    assert [state for state, differentiated, _ in events if differentiated] == list(
        range(steps - 1, -1, -1)
    )
    assert certificate.sweep.replay_steps == sum(not flag for _, flag, _ in events)
    assert certificate.sweep.replay_steps == sum(i.bit_count() for i in range(steps))
    peak = 1 + (steps - 1).bit_length() if steps else 0
    assert (
        certificate.sweep.peak_saved_states
        == max((saved for _, _, saved in events), default=0)
        == peak
    )
    point = (Q(7, 5), Q(2, 3), Q(-2, 7))
    result = compiler.authored_checkpointed_gradient("count_gradient", point).sweep
    ordinary = exact_gradient(module, "iterate", point)
    expected = _affine_oracle(*point, steps)
    assert (
        (result.value, result.gradient)
        == (ordinary.value, ordinary.gradient)
        == expected
    )


@pytest.mark.parametrize(
    ("before", "after", "diagnostic", "gradient"),
    (
        (
            "advance(state1, rate, offset)",
            "advance(state, rate, offset)",
            "step 2 must pass the current state",
            (1, 21, 7),
        ),
        (
            "advance(state3, rate, offset)",
            "advance(state3, rate, 0.0)",
            "step 4 must pass the current state",
            (1, 24, 7),
        ),
        (
            "advance(state3, rate, offset)",
            "equivalent(state3, rate, offset)",
            "step 4 must call the declared transition",
            (1, 24, 8),
        ),
        (
            "    return state8",
            "    return state7",
            "must return the final state",
            (1, 21, 7),
        ),
    ),
)
def test_equal_value_mutants_change_the_checked_dependency(
    before, after, diagnostic, gradient
):
    point = (3, 1, 0)
    original = _compiler(_source()).authored_checkpointed_gradient(
        "count_gradient", point
    )
    assert (original.sweep.value, original.sweep.gradient) == (3, (1, 24, 8))

    source = _source(claim="").replace(before, after)
    compiler = _compiler(source)
    assert compiler.qiec_module is not None
    mutant = exact_gradient(compiler.qiec_module, "iterate", point)
    assert mutant.value == original.sweep.value
    assert mutant.gradient == gradient

    claimed = source + _CLAIM
    with pytest.raises(QiecDiagnosticError, match=diagnostic) as caught:
        _compiler(claimed).authored_checkpointed_gradient("count_gradient", point)
    assert caught.value.code == "qiec-effect-checkpoint-derivative"
    assert caught.value.file == "steps.qvr"
    with pytest.raises(QiecDiagnosticError, match=diagnostic):
        transpile(parse(claimed), target="pyro")


def test_tail_call_round_trip_preserves_wire_and_public_target_bytes():
    plain = _source(3, claim="", tail=True)
    source = plain + _CLAIM
    parsed = parse(source)
    assert isinstance(parsed.statements[-1], QiecCheckpointDerivativeDecl)
    text = module_to_source(parsed)
    assert _CLAIM.strip() in text
    compiler = _compiler(source)
    assert compiler.qiec_module is not None
    assert dumps(compiler.qiec_module) == dumps(_compiler(plain).qiec_module)
    assert transpile(parsed, target="pyro") == transpile(parse(plain), target="pyro")
    receipt = compiler.authored_checkpointed_gradient("count_gradient", (3, 1, 2))
    assert receipt == _compiler(text).authored_checkpointed_gradient(
        "count_gradient", (3, 1, 2)
    )
    assert receipt.steps == 3 and receipt.sweep.value == 9


@pytest.mark.parametrize(
    ("option", "diagnostic"),
    (
        ("[checkpoint=advance]", "needs only primal and checkpoint"),
        ("[primal=iterate, checkpoint=advance, residual=guarded]", "needs only primal"),
        (
            "[primal=iterate, checkpoint=advance, steps=8]",
            "unexpected effect law option",
        ),
        ('[primal=iterate, checkpoint="advance"]', "identifier"),
        ("[primal=iterate, checkpoint=advance, checkpoint=equivalent]", "duplicate"),
    ),
)
def test_malformed_or_caller_selected_step_count_refuses(option, diagnostic):
    with pytest.raises(ParseError, match=diagnostic):
        parse(_source(claim=f"effect_law count_gradient {option}\n"))


@pytest.mark.parametrize(
    ("claim", "diagnostic"),
    (
        (_CLAIM.replace("primal=iterate", "primal=missing"), "unknown primal"),
        (
            _CLAIM.replace("checkpoint=advance", "checkpoint=missing"),
            "unknown transition",
        ),
        (
            _CLAIM.replace("checkpoint=advance", "checkpoint=one_argument"),
            "matching scalar",
        ),
        (_CLAIM * 2, "already declared"),
    ),
)
def test_unowned_and_mistyped_claims_refuse(claim, diagnostic):
    with pytest.raises(QiecDiagnosticError, match=diagnostic) as caught:
        _ = _compiler(_source(claim=claim)).qiec_module
    assert caught.value.code == "qiec-effect-checkpoint-derivative"


def test_runtime_regularity_and_work_are_checked_separately():
    compiler = _compiler(_source())
    with pytest.raises(JvpLimit, match="transition limit exhausted"):
        compiler.authored_checkpointed_gradient(
            "count_gradient", (3, 1, 2), max_work=19
        )
    completed = compiler.authored_checkpointed_gradient(
        "count_gradient", (3, 1, 2), max_work=20
    )
    assert completed.sweep == ExactCheckpointedGradient(
        Q(19), (Q(1), Q(80), Q(8)), 12, 8, 4
    )
    with pytest.raises(JvpLimit, match="budget"):
        compiler.authored_checkpointed_gradient("count_gradient", (3, 1, 2), fuel=1)
    with pytest.raises(ValueError, match="arity"):
        compiler.authored_checkpointed_gradient("count_gradient", (0, 1))
    with pytest.raises(ValueError, match="unknown authored checkpoint derivative"):
        compiler.authored_checkpointed_gradient("absent", (0, 1, 2))
    source = (
        _source(2)
        .replace("<- advance(", "<- guarded(")
        .replace("checkpoint=advance", "checkpoint=guarded")
    )
    with pytest.raises(JvpBoundaryError, match="equality"):
        _compiler(source).authored_checkpointed_gradient("count_gradient", (0, 1, 2))
