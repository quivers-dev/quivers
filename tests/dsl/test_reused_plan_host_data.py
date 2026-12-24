"""A reused plan holds each call's host data to their types.

A program's plans are kept by the layout of the values given, and a layout
does not settle whether a number is an element of ``Fin n``, whether an
index is in bounds, or which element of a finite type a position denotes.
Each call here follows calls of the same layout with elements of the type,
so a check made only when a plan is prepared would let it pass; an index
of ``-1`` would then read the last entry and give a wrong density.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from quivers.continuous.programs import GivenValue, MonadicProgram
from quivers.dsl import loads
from quivers.effects.checked_program import CheckedProgram
from quivers.qiec.execution import ExecutionFailure

HEAD = """\
family Color : Type
    constructor Red : Color
    constructor Green : Color
    constructor Blue : Color

object Row : Real 1
object Out : Real 1
"""

ROW = (
    HEAD
    + """\
program p(i : Fin 3, w : Real[Fin 3]) : Row -> Out
    let m = w[i]
    let y <- sample Normal(loc=m, scale=1.0)
    return y
export p
"""
)

W = torch.tensor([0.0, 1.0, 2.0])


def _native(source: str) -> MonadicProgram:
    """The compiled native program a module exports.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    MonadicProgram
        The program.
    """
    morphism = loads(source).morphism
    assert isinstance(morphism, MonadicProgram)
    assert not isinstance(morphism, CheckedProgram)
    return morphism


def _joint(program: MonadicProgram, runs: int, data: dict[str, GivenValue]) -> None:
    """Score a program's one site over a batch.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    runs : int
        The length of the batch.
    data : dict[str, GivenValue]
        Its host data.
    """
    values = {**data, "y": torch.full((runs,), 0.5)}
    program.log_joint(torch.zeros(runs, 1), values)  # type: ignore[arg-type]


def _draw(program: MonadicProgram, runs: int, data: dict[str, GivenValue]) -> None:
    """Draw from a program over a batch.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    runs : int
        The length of the batch.
    data : dict[str, GivenValue]
        Its host data.
    """
    program.rsample(torch.zeros(runs, 1), observations=data)


def _draw_many(program: MonadicProgram, runs: int, data: dict[str, GivenValue]) -> None:
    """Draw several times from a program over a batch.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    runs : int
        The length of the batch.
    data : dict[str, GivenValue]
        Its host data.
    """
    program.rsample(torch.zeros(runs, 1), torch.Size([4]), observations=data)


CALLS = pytest.mark.parametrize("call", [_joint, _draw, _draw_many])
RUNS = pytest.mark.parametrize("runs", [1, 2])


@CALLS
@RUNS
@pytest.mark.parametrize("index", [-1, 3])
def test_a_number_outside_fin_is_refused_after_calls_of_its_layout(
    call: Callable[[MonadicProgram, int, dict[str, GivenValue]], None],
    runs: int,
    index: int,
) -> None:
    program = _native(ROW)
    for inside in (0, 1, 2):
        call(program, runs, {"i": torch.tensor(inside), "w": W})
    with pytest.raises(ExecutionFailure) as raised:
        call(program, runs, {"i": torch.tensor(index), "w": W})
    assert raised.value.diagnostic.code == "qiec-run-argument"
    assert "parameter 'i' of program 'p'" in str(raised.value)
    assert "Fin 3, whose 3 elements are the positions 0 to 2" in str(raised.value)


@pytest.mark.parametrize("index", range(3))
def test_a_reused_plan_reads_each_call_s_own_index(index: int) -> None:
    program = _native(ROW)
    for given in (0, index):
        joint = program.log_joint(
            torch.zeros(1, 1),
            {"i": torch.tensor(given), "w": W, "y": torch.tensor([0.5])},
        )
    expected = torch.distributions.Normal(W[index], 1.0).log_prob(torch.tensor(0.5))
    assert float(joint) == pytest.approx(float(expected))


def _colored(type_: str) -> str:
    """A native program with a host datum its steps do not read.

    Parameters
    ----------
    type_ : str
        The datum's type.

    Returns
    -------
    str
        The module.
    """
    return (
        HEAD
        + f"""\
program p(c : {type_}) : Row -> Out
    let y <- sample Normal(loc=0.0, scale=1.0)
    return y
export p
"""
    )


FINITE = pytest.mark.parametrize(
    ("type_", "size"),
    [
        ("Color", 3),
        ("Color * Bool", 6),
        ("Color + Bool", 5),
        ("{a : Color, b : Bool}", 6),
    ],
)


@CALLS
@RUNS
@FINITE
def test_a_position_is_held_to_its_type_at_every_call(
    call: Callable[[MonadicProgram, int, dict[str, GivenValue]], None],
    runs: int,
    type_: str,
    size: int,
) -> None:
    program = _native(_colored(type_))
    for position in range(size):
        call(program, runs, {"c": position})
        call(program, runs, {"c": torch.tensor(position)})
    for outside in (size, -1):
        with pytest.raises(ExecutionFailure, match="is not a position of"):
            call(program, runs, {"c": torch.tensor(outside)})


@CALLS
@FINITE
def test_a_tensor_of_positions_is_the_nested_array_it_spells(
    call: Callable[[MonadicProgram, int, dict[str, GivenValue]], None],
    type_: str,
    size: int,
) -> None:
    program = _native(_colored(type_))
    last = size - 1
    call(program, 1, {"c": torch.tensor([last])})
    messages = []
    for given in (torch.tensor([last] * 3), [last] * 3):
        with pytest.raises(ExecutionFailure, match="one value per run") as raised:
            call(program, 3, {"c": given})
        assert raised.value.diagnostic.code == "qiec-run-argument"
        messages.append(str(raised.value))
    assert messages[0] == messages[1]


@FINITE
def test_a_checked_program_reads_a_tensor_of_positions_as_its_nested_array(
    type_: str, size: int
) -> None:
    source = _colored(type_).replace("loc=0.0", "loc=real(int(c))")
    program = loads(source).morphism
    assert isinstance(program, CheckedProgram)
    expected = torch.distributions.Normal(float(size - 1), 1.0).log_prob(
        torch.tensor(0.5)
    )
    joint = program.log_joint(
        torch.zeros(1, 1),
        {"c": torch.tensor([size - 1]), "y": torch.tensor([0.5])},
    )
    assert float(joint) == pytest.approx(float(expected))
    with pytest.raises(ExecutionFailure, match="one value per run"):
        _joint(program, 3, {"c": torch.tensor([size - 1] * 3)})


FIELD = (
    HEAD
    + """\
program p(c : {a : Color, i : Fin 3}) : Row -> Out
    let m = real(int(c.i))
    let y <- sample Normal(loc=m, scale=1.0)
    return y
export p
"""
)


@RUNS
@pytest.mark.parametrize("position", range(9))
def test_a_native_step_reads_the_element_at_a_position(
    position: int, runs: int
) -> None:
    program = _native(FIELD)
    # the positions of a record run over its last field first
    expected = torch.distributions.Normal(float(position % 3), 1.0).log_prob(
        torch.tensor(0.5)
    )
    for given in (position, torch.tensor(position)):
        values = {"c": given, "y": torch.full((runs,), 0.5)}
        joint = program.log_joint(torch.zeros(runs, 1), values)  # type: ignore[arg-type]
        assert joint.tolist() == pytest.approx([float(expected)] * runs)
        drawn = program.rsample(torch.zeros(runs, 1), observations={"c": given})
        assert drawn.shape[0] == runs
