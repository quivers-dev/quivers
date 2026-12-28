"""Class-valued latents over finite types whose values have names.

A marginalized latent, a chain's hidden state and a class-valued draw range
over an enumerated object, a finite record, a product of finite objects, or
the alphabet a functor application fixes to one of these. The latent has
that type: it selects the axes the type names and compares with the type's
elements. Each chain is held to a forward algorithm written here over the
same states numbered from zero, on the reference machine and through the
program object, and to a wrong model the tolerance rejects.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_TOLERANCE = 1e-12

_CHAIN = """
program cell(entry, previous) : Entry * State -> State
    marginalize z : State <- Categorical(probs=transition[previous])
        observe entry <- Categorical(probs=emission[z])
    return z

define chain = scan(cell, init=start)

export program law(start : Real[State], transition : Real[State, State], emission : Real[State, Fin 2]) : Entry -> Tick
    let path <- apply chain [start, transition, emission]
    let total = 0.0
    return total
"""

_ENTRY = "object Entry : FinSet 2\nobject Tick : Real 1\n"
_FACTORS = "object Phase : {open, closed}\nobject Last : {success, failure}\n"

_FUNCTOR = """\
object Tick : Real 1

signature Kernel
    alphabet State
    alphabet Input

module Chain(K : Kernel)
    program cell(input, previous) : K.Input * K.State -> K.State
        marginalize z : K.State <- Categorical(probs=transition[previous])
            observe response <- Categorical(probs=emission[z])
        return z

    define chain = scan(cell, init=start)

    export program law(start : Real[K.State], transition : Real[K.State, K.State], emission : Real[K.State, Fin 2]) : K.Input -> Tick
        let path <- apply chain [start, transition, emission]
        let total = 0.0
        return total

module Four
    export object State : {a, b, c, d}
    export object Input : {go}

module Fours = Chain(Four)
"""

_SOURCES = {
    "record": _ENTRY
    + _FACTORS
    + "record State {phase : Phase, last : Last}\n"
    + _CHAIN,
    "product": _ENTRY + _FACTORS + "object State : Phase * Last\n" + _CHAIN,
    "enumerated": _ENTRY + "object State : {os, of, cs, cf}\n" + _CHAIN,
    "enumerated-entry": (
        "object Entry : {no, yes}\nobject Tick : Real 1\n"
        "object State : {os, of, cs, cf}\n"
        + _CHAIN.replace("Real[State, Fin 2]", "Real[State, Entry]")
    ),
}

START = (0.1, 0.2, 0.3, 0.4)
TRANSITION = (
    (0.7, 0.1, 0.1, 0.1),
    (0.2, 0.5, 0.2, 0.1),
    (0.1, 0.3, 0.4, 0.2),
    (0.25, 0.25, 0.3, 0.2),
)
EMISSION = ((0.9, 0.1), (0.6, 0.4), (0.3, 0.7), (0.2, 0.8))
ENTRIES = (0, 1, 1, 0, 1)
_TABLES: dict[str, float | Sequence] = {
    "start": START,
    "transition": TRANSITION,
    "emission": EMISSION,
}


def _forward(*, emit_from_previous: bool = False) -> float:
    """The log marginal likelihood of the entries, by the forward algorithm."""
    message = list(START)
    for entry in ENTRIES:
        message = [
            sum(
                message[i]
                * TRANSITION[i][j]
                * EMISSION[i if emit_from_previous else j][entry]
                for i in range(4)
            )
            for j in range(4)
        ]
    return math.log(sum(message))


_RECORDS = tuple(
    f"{{last = Last.{last}, phase = Phase.{phase}}}"
    for phase in ("open", "closed")
    for last in ("success", "failure")
)
_PAIRS = tuple(
    f"(Phase.{phase}, Last.{last})"
    for phase in ("open", "closed")
    for last in ("success", "failure")
)
_LABELS = {
    "record": _RECORDS,
    "product": _PAIRS,
    "enumerated": ("State.os", "State.of", "State.cs", "State.cf"),
    "enumerated-entry": ("State.os", "State.of", "State.cs", "State.cf"),
}


def _labeled(states: tuple[str, ...], axis: str, emitted: str) -> dict[str, dict]:
    """The chain's tables, labeled by the values their axes range over."""
    twice = [f"{axis}#1", f"{axis}#2"]
    symbols = ("Entry.no", "Entry.yes") if emitted == "Entry" else (0, 1)
    return {
        "start": {"dims": [axis], "coords": {axis: states}, "data": START},
        "transition": {
            "dims": twice,
            "coords": dict.fromkeys(twice, states),
            "data": TRANSITION,
        },
        "emission": {
            "dims": [axis, emitted],
            "coords": {axis: states, emitted: symbols},
            "data": EMISSION,
        },
    }


def _tensors() -> dict[str, torch.Tensor]:
    return {
        name: torch.tensor(value, dtype=torch.float64)
        for name, value in _TABLES.items()
    }


@pytest.mark.parametrize("name", list(_SOURCES))
def test_a_chain_over_named_states_is_the_forward_algorithm(name: str) -> None:
    module = loads(_SOURCES[name])
    entries = tuple({("no", "yes")[item]: []} for item in ENTRIES)
    run = module.run(
        "law",
        data={
            "entry": entries if name == "enumerated-entry" else ENTRIES,
            **_labeled(
                _LABELS[name],
                "State",
                "Entry" if name == "enumerated-entry" else "Fin 2",
            ),
        },
        seed=0,
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(_forward(), abs=_TOLERANCE)
    program = module.morphism
    assert isinstance(program, MonadicProgram)
    joint = program.log_joint(torch.tensor(ENTRIES)[None], _tensors())
    assert float(joint[0]) == pytest.approx(_forward(), abs=_TOLERANCE)


def test_the_tolerance_rejects_emissions_read_at_the_previous_state() -> None:
    assert abs(_forward() - _forward(emit_from_previous=True)) > 1e-3


def test_a_functor_chain_runs_at_the_type_its_application_fixes() -> None:
    module = loads(_FUNCTOR)
    run = module.run(
        "main.Chain(main.Four)#main.Fours:law",
        data={
            "main.four:input": ({"go": []},) * len(ENTRIES),
            "response": ENTRIES,
            **_labeled(
                tuple(f"main.Four:State.{name}" for name in "abcd"),
                "main.Four:State",
                "Fin 2",
            ),
        },
        seed=0,
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(_forward(), abs=_TOLERANCE)


def test_an_application_to_an_alphabet_that_is_not_finite_names_it() -> None:
    source = _FUNCTOR.replace("object State : {a, b, c, d}", "object State : Real 1")
    with pytest.raises((QiecDiagnosticError, ModuleError)) as caught:
        loads(source)
    assert "State" in str(caught.value)


_LATENT = """\
FACTORS
object Trial : FinSet 1

export program attempt(first : Outcome, p : Real[Outcome]) : Trial -> Outcome
    marginalize a : Outcome <- Categorical(probs=p)
        let seen = for o : Outcome. select(o == a, WEIGHTS)
        observe first <- Categorical(probs=seen)
    return first
"""


@pytest.mark.parametrize(
    ("outcome", "axis", "labels"),
    [
        (
            "object Outcome : {failure, success}",
            "Outcome",
            ("Outcome.failure", "Outcome.success"),
        ),
        (
            "object Flag : {down, up}\nrecord Outcome {flag : Flag}",
            "Outcome",
            ("{flag = Flag.down}", "{flag = Flag.up}"),
        ),
        (
            "object Flag : {down, up}\nobject One : {only}\nobject Outcome : Flag * One",
            "Outcome",
            ("(Flag.down, One.only)", "(Flag.up, One.only)"),
        ),
    ],
)
def test_a_latent_compares_with_the_elements_of_its_type(
    outcome: str, axis: str, labels: tuple[str, str]
) -> None:
    source = _LATENT.replace("FACTORS", outcome).replace("WEIGHTS", "0.9, 0.1")
    for first, expected in ((0, 0.3 * 0.9 + 0.7 * 0.1), (1, 0.3 * 0.1 + 0.7 * 0.9)):
        run = loads(source).run(
            "attempt",
            data={
                "first": (
                    {"flag": {("down", "up")[first]: []}}
                    if "record" in outcome
                    else ({("down", "up")[first]: []}, {"only": []})
                    if "Flag * One" in outcome
                    else {("failure", "success")[first]: []}
                ),
                "p": {"dims": [axis], "coords": {axis: labels}, "data": (0.3, 0.7)},
            },
            seed=0,
        )
        assert run.log_joint is not None
        assert math.exp(float(run.log_joint)) == pytest.approx(expected, abs=1e-14)


def test_a_table_the_program_leaves_undeclared_ranges_over_its_reader() -> None:
    source = """\
object State : {low, high}
object Trial : FinSet 1

family Measurement : Type = Real

export program fit(p : Real[State]) : Trial -> Measurement
    marginalize z : State <- Categorical(probs=p)
        observe seen <- Normal(loc=means[z], scale=1.0)
    return seen
"""
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    joint = program.log_joint(
        torch.zeros(1, dtype=torch.long),
        {
            "seen": torch.tensor([0.4], dtype=torch.float64),
            "p": torch.tensor([0.3, 0.7], dtype=torch.float64),
            "means": torch.tensor([-1.0, 2.0], dtype=torch.float64),
        },
    )
    expected = math.log(
        sum(
            weight * math.exp(-0.5 * (0.4 - mean) ** 2) / math.sqrt(2 * math.pi)
            for weight, mean in ((0.3, -1.0), (0.7, 2.0))
        )
    )
    assert float(joint) == pytest.approx(expected, abs=_TOLERANCE)


def test_a_law_and_an_observation_over_two_types_are_refused_by_name() -> None:
    source = """\
object Outcome : {failure, success}
object Side : {left, right}
object Trial : FinSet 1

export program attempt(first : Side, p : Real[Outcome]) : Trial -> Trial
    observe first <- Categorical(probs=p)
    return first
"""
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert "Side" in caught.value.message and "Outcome" in caught.value.message


def test_a_latent_over_another_type_than_its_law_is_refused_by_name() -> None:
    source = _LATENT.replace(
        "FACTORS",
        "object Outcome : {failure, success}\nobject Side : {left, right}",
    ).replace("WEIGHTS", "0.9, 0.1")
    source = source.replace("p : Real[Outcome]", "p : Real[Side]")
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert "Side" in caught.value.message and "Outcome" in caught.value.message
