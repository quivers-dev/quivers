"""A reused plan holds each call's host data to their types.

A program's plans are kept by the layout of the values given, and a layout
does not settle whether a number is an element of ``Fin n``, whether an
index is in bounds, or which element of a finite type a position denotes.
Each call here follows calls of the same layout with elements of the type,
so a check made only when a plan is prepared would let it pass; an index
of ``-1`` would then read the last entry and give a wrong density.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import pytest
import torch

from quivers.continuous.programs import GivenValue, MonadicProgram
from quivers.dsl import loads
from quivers.effects import interpreter
from quivers.effects.checked_program import CheckedProgram
from quivers.effects.host_layout import ValueRanges, untensored_value
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexVariable, TypeApplication
from tests.dsl._checked_runtime import checked_program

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


BOUNDED = (
    HEAD
    + """\
program p(i : Int[Fin 4], w : Real[Fin 3]) : Row -> Out
    let m = sum(w[i])
    let y <- sample Normal(loc=m, scale=1.0)
    return y
export p
"""
)


@CALLS
@RUNS
@pytest.mark.parametrize("place", range(4))
@pytest.mark.parametrize("outside", [-1, 3])
def test_an_index_out_of_bounds_is_refused_after_calls_of_its_layout(
    call: Callable[[MonadicProgram, int, dict[str, GivenValue]], None],
    runs: int,
    place: int,
    outside: int,
) -> None:
    program = _native(BOUNDED)
    inside = torch.tensor([0, 1, 2, 0])
    for turn in range(3):
        call(program, runs, {"i": inside.roll(turn), "w": W})
    given = inside.clone()
    given[place] = outside
    with pytest.raises(ValueError, match=r"must contain indices in \[0, 3\)"):
        call(program, runs, {"i": given, "w": W})
    call(program, runs, {"i": inside, "w": W})


@CALLS
@RUNS
@pytest.mark.parametrize("outside", [-1, 3])
@pytest.mark.parametrize("source", [ROW, BOUNDED], ids=["fin", "bound"])
def test_a_reused_plan_refuses_as_the_first_call_does(
    call: Callable[[MonadicProgram, int, dict[str, GivenValue]], None],
    runs: int,
    outside: int,
    source: str,
) -> None:
    def given(index: int) -> dict[str, GivenValue]:
        value = torch.tensor(index)
        return {"i": torch.stack([value] * 4) if source is BOUNDED else value, "w": W}

    refusals = []
    for earlier in (0, 3):
        program = _native(source)
        for _ in range(earlier):
            call(program, runs, given(1))
        with pytest.raises((ExecutionFailure, ValueError)) as raised:
            call(program, runs, given(outside))
        refusals.append((raised.type, str(raised.value)))
    assert refusals[0] == refusals[1]


@pytest.fixture
def full_checks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """The host data each full check of a call reads, by name, as they are made.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Records the calls of the check.

    Returns
    -------
    list[tuple[str, ...]]
        The names of each check's data, in the order of the checks.
    """
    made: list[tuple[str, ...]] = []
    check = interpreter._checked_host_data

    def recorded(
        program: MonadicProgram | CheckedProgram,
        data: Mapping[str, GivenValue],
        runs: int | None,
    ) -> tuple[dict[str, bool], dict[str, int]]:
        made.append(tuple(data))
        return check(program, data, runs)

    monkeypatch.setattr(interpreter, "_checked_host_data", recorded)
    return made


@CALLS
@pytest.mark.parametrize("source", [ROW, BOUNDED], ids=["fin", "bound"])
def test_a_layout_is_checked_once_while_its_values_are_in_range(
    full_checks: list[tuple[str, ...]],
    call: Callable[[MonadicProgram, int, dict[str, GivenValue]], None],
    source: str,
) -> None:
    program = _native(source)

    def given(turn: int) -> dict[str, GivenValue]:
        row = torch.tensor([0, 1, 2, 0]).roll(turn)
        return {"i": row if source is BOUNDED else row[0], "w": W}

    call(program, 1, given(0))
    checked = len(full_checks)
    assert checked
    for turn in range(1, 4):
        call(program, 1, given(turn))
    assert len(full_checks) == checked


def test_declarations_given_anew_are_read_anew() -> None:
    program = _native(ROW)
    structured = _native(_colored("Color")).host_data_types["c"]
    values: dict[str, torch.Tensor] = {"w": W}
    assert untensored_value(program, values) is None
    program.host_data_types = {**program.host_data_types, "w": structured}
    refusal = untensored_value(program, values)
    assert refusal is not None and "not as a tensor" in refusal


def test_only_integers_of_a_ranged_type_are_held_by_a_range() -> None:
    program = _native(ROW)
    fin = program.host_data_types["i"]
    inside = {"i": torch.tensor(1)}
    ranges = ValueRanges(program, inside, {"i": 3})
    assert ranges.hold(inside)
    assert not ranges.hold({"i": torch.tensor(3)})
    assert not ranges.hold({"i": torch.tensor(-1)})
    assert not ranges.hold({})
    # a real number between two positions lies in the range and is neither
    reals = {"i": torch.tensor(1.5)}
    assert not ValueRanges(program, reals, {"i": 3}).hold(reals)
    # no range describes an extent the declaration leaves open
    assert isinstance(fin, TypeApplication)
    program.host_data_types = {
        "i": fin.with_(arguments=(IndexVariable(name="n", sort=NAT),))
    }
    assert not ValueRanges(program, inside, {"i": 3}).hold(inside)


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


@pytest.mark.parametrize("compiled", ["checked", "native"])
@FINITE
def test_a_program_reads_a_tensor_of_positions_as_its_nested_array(
    type_: str, size: int, compiled: str
) -> None:
    source = _colored(type_).replace("loc=0.0", "loc=real(int(c))")
    program = checked_program(source) if compiled == "checked" else _native(source)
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
