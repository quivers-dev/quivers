"""An element of an object selects the axes over that object, in any program.

A program's input at a finite object, a draw through a kernel into it, and a
latent marginalized over it are elements of the object, so each reads a table
whose axes the object names by its type. A cell run by a scan reads the table
at the type the scanning program binds it at, by the same rule. A datum no
header declares has positional axes, which the position ``int(x)`` reads. The
chain is checked against its forward recursion on both runtimes.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from quivers.dsl import load, loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_F64 = torch.float64

CELL = """\
object State : {low, high}
object Input : {go}
morphism step : State -> State ~ Categorical

export program cell(input, previous) : Input * State -> State
    let z <- sample step(previous)
    score extra = bonus[READ]
    return z
"""

CHAIN = """\
object Tick : Real 1
object State : {low, high}
object Input : {go, stay, wait}

program cell(input, previous) : Input * State -> State
    marginalize z : State <- Categorical(probs=transition[input, previous])
        observe response <- Categorical(probs=emission[z])
    return z

define chain = scan(cell, init=start)

export program law(start : Real[State], transition : Real[AXES, State], emission : Real[State, Fin 3]) : Input -> Tick
    let path <- apply chain [start, transition, emission]
    let total = 0.0
    return total
"""

START = torch.tensor([0.6, 0.4], dtype=_F64)
TRANSITION = torch.tensor(
    [
        [[0.9, 0.1], [0.3, 0.7]],
        [[0.5, 0.5], [0.2, 0.8]],
        [[0.25, 0.75], [0.65, 0.35]],
    ],
    dtype=_F64,
)
EMISSION = torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]], dtype=_F64)
INPUTS = (0, 2, 1, 1)
RESPONSES = (2, 0, 1, 2)


def _forward(*, transposed: bool) -> float:
    """The forward recursion's log evidence, or its misread with rows as columns."""
    filtered = START
    evidence = 0.0
    for chosen, response in zip(INPUTS, RESPONSES, strict=True):
        moves = TRANSITION[chosen].T if transposed else TRANSITION[chosen]
        joint = (filtered @ moves) * EMISSION[:, response]
        evidence += math.log(float(joint.sum()))
        filtered = joint / joint.sum()
    return evidence


@pytest.mark.parametrize("axes", ["Input, State", "State, Input"])
def test_a_scanned_cell_reads_named_tables_at_its_entry_and_its_states(
    axes: str,
) -> None:
    expected = _forward(transposed=False)
    assert abs(expected - _forward(transposed=True)) > 1e-3
    table = TRANSITION if axes == "Input, State" else TRANSITION.transpose(0, 1)
    states, chosen = (
        ["State.low", "State.high"],
        ["Input.go", "Input.stay", "Input.wait"],
    )
    # The two axes over State are told apart by their order.
    coords = {"State#1": states, "Input": chosen, "State#2": states}
    dims = ["Input", "State#1"] if axes == "Input, State" else ["State#1", "Input"]
    source = CHAIN.replace("AXES", axes)
    data = {
        "start": {"dims": ["State"], "coords": {"State": states}, "data": START},
        "transition": {
            "dims": [*dims, "State#2"],
            "coords": coords,
            "data": table,
        },
        "emission": {
            "dims": ["State", "Fin 3"],
            "coords": {"State": states},
            "data": EMISSION,
        },
        "response": torch.tensor(RESPONSES),
    }
    inputs = torch.tensor([list(INPUTS)])
    module = loads(source)
    run = module.run("law", data={**data, "input": inputs[0]}, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-12)
    tensors = {"start": START, "transition": table, "emission": EMISSION}
    compiled = module.morphism.log_joint(
        inputs, {**tensors, "response": torch.tensor(RESPONSES)}
    )
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-12)


def test_a_cell_run_on_its_own_reads_an_undeclared_table_at_the_position(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cell.qvr"
    path.write_text(CELL.replace("READ", "int(previous)"))
    module = load(path)
    (cell,) = [item for item in module.qiec.computations if item.name == "cell"]
    assert "bonus" in {parameter.name for parameter in cell.parameters}


def test_an_element_reading_a_positional_table_is_refused_with_its_position(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cell.qvr"
    path.write_text(CELL.replace("READ", "previous"))
    with pytest.raises(QiecDiagnosticError) as refused:
        load(path)
    message = str(refused.value)
    assert "cell.qvr:7:" in message
    assert "the position of an element of a finite type is written `int(x)`" in message
