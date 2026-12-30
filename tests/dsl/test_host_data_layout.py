"""A compiled program lays out each host datum by its shape and reads it at its type.

A datum is one value every run shares or, for a call over an input batch,
one value per run along a leading axis of the batch's length. The shape
decides the reading; where both fit the shape, a datum with no tensor form
is read at the type of each, and one that inhabits both is refused, naming
both. A plated datum that omits its plate axis is read so only when it is
not at its full type. A datum of numbers given as nested arrays is
the tensor it spells, so it is laid out as that tensor is. A datum with no
tensor form has no run axis: one value per run is the value itself in a call
of one run, and is refused with what to give instead in a call of several. Every datum reaches the run in the form its readers expect:
an element of a family given by position is the element it denotes.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects.checked_program import CheckedProgram
from quivers.effects.interpreter import (
    compiled_host_datum,
    run_layout,
    values_per_run,
)
from quivers.inference.predictive import Predictive
from quivers.inference.prior import PriorDraws
from quivers.inference.trace import trace
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.types import INT
from tests.dsl._checked_runtime import checked_program

HEAD = """\
family Coin : Type
    constructor Heads : Coin
    constructor Tails : Coin

define coin(c : Coin) : Real !{} =
    case c
        Heads =>
            return 1.0
        Tails =>
            return 2.0

object Row : Real 1
object Out : Real 1
"""
"""The declarations every probe program reads."""


def _source(type_: str, body: str, head: str = HEAD) -> str:
    """The module `_program` compiles.

    Parameters
    ----------
    type_ : str
        The datum's type.
    body : str
        The body of the function reading it, returning a ``Real``.
    head : str
        The declarations ahead of the program.

    Returns
    -------
    str
        The module.
    """
    return (
        head
        + f"define f(v : {type_}) : Real !{{}} =\n    {body}\n\n"
        + f"program p(v : {type_}) : Row -> Out\n"
        + "    let m <- f(v)\n"
        + "    let y <- sample Normal(loc=m, scale=0.0001)\n"
        + "    return y\n"
        + "export p\n"
    )


def _program(type_: str, body: str, head: str = HEAD) -> MonadicProgram:
    """A program that reads a datum ``v`` of a type through a function.

    Parameters
    ----------
    type_ : str
        The datum's type.
    body : str
        The body of the function reading it, returning a ``Real``.
    head : str
        The declarations ahead of the program.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    source = _source(type_, body, head)
    morphism = loads(source).morphism
    assert isinstance(morphism, MonadicProgram)
    return morphism


def _output(program: MonadicProgram, runs: int, datum: object) -> list[float]:
    """Each run's output, rounded, for a datum ``v``.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    runs : int
        The number of runs.
    datum : object
        The datum.

    Returns
    -------
    list[float]
        The outputs.
    """
    output = trace(program, torch.zeros(runs, 1), observations={"v": datum}).output
    assert isinstance(output, torch.Tensor)
    return [round(float(item), 2) for item in output.flatten()]


PRODUCT = ("Real * Real", "let (a, b) = v\n    return a + 10.0 * b")
RECORD = ("{a : Real, k : Int}", "return v.a + real(v.k)")
FIN_RECORD = ("{at : Fin 3, w : Real}", "return real(int(v.at)) + v.w")
COIN = ("Coin", "let r <- coin(v)\n    return r")


@pytest.mark.parametrize("runs", [1, 2])
@pytest.mark.parametrize(
    ("kind", "datum", "expected"),
    [
        (PRODUCT, [1.5, -2.0], -18.5),
        (PRODUCT, (1.5, -2.0), -18.5),
        (RECORD, {"a": 1.5, "k": 2}, 3.5),
        (FIN_RECORD, {"at": 2, "w": 0.5}, 2.5),
        (COIN, {"Tails": []}, 2.0),
        (COIN, 1, 2.0),
        (COIN, 0, 1.0),
    ],
    ids=[
        "product-list",
        "product-tuple",
        "record",
        "record-with-a-fin-field",
        "family-json",
        "family-position",
        "family-first-position",
    ],
)
def test_a_structured_datum_is_one_value_every_run_shares(
    kind: tuple[str, str], datum: object, expected: float, runs: int
) -> None:
    assert _output(_program(*kind), runs, datum) == [expected] * runs


PER_RUN = [
    (PRODUCT, [1.5, -2.0], "Product2[Real, Real]", -18.5),
    (RECORD, {"a": 1.5, "k": 2}, "{a : Real, k : Int}", 3.5),
    (FIN_RECORD, {"at": 2, "w": 0.5}, "{at : Fin 3, w : Real}", 2.5),
    (COIN, {"Tails": []}, "Coin", 2.0),
    (COIN, 1, "Coin", 2.0),
]
"""Kinds with no tensor form: a datum, its type and the program's output."""


def test_every_form_of_a_family_datum_reaches_a_run_as_one_value() -> None:
    program = _program(*COIN)
    registry = program.host_registry
    assert registry is not None
    type_ = program.host_data_types["v"]
    held = compiled_host_datum(
        type_, {"Tails": []}, "$v", registry, type_, torch.float64
    )
    assert isinstance(held, RuntimeConstructor)
    assert compiled_host_datum(type_, 1, "$v", registry, type_, torch.float64) == held


def test_a_finite_family_datum_is_held_as_its_position() -> None:
    program = _program(*COIN)
    registry = program.host_registry
    assert registry is not None
    type_ = program.host_data_types["v"]
    assert program.host_held_types == {"v": INT}
    for given in ({"Tails": []}, 1, torch.tensor(1)):
        held = compiled_host_datum(type_, given, "$v", registry, INT, torch.float64)
        assert torch.equal(torch.as_tensor(held), torch.tensor(1))


@pytest.mark.parametrize(("kind", "datum", "rendered", "expected"), PER_RUN)
def test_a_structured_datum_given_per_run_is_its_value_in_a_call_of_one_run(
    kind: tuple[str, str], datum: object, rendered: str, expected: float
) -> None:
    program = _program(*kind)
    assert _output(program, 1, [datum]) == [expected]
    laid_out, per_run = run_layout(program, {"v": [datum]}, 1)  # type: ignore[dict-item]
    assert (laid_out, per_run) == ({"v": datum}, {"v": False}), rendered


@pytest.mark.parametrize(("kind", "datum", "rendered", "expected"), PER_RUN)
def test_a_structured_datum_given_per_run_is_refused_with_what_to_give(
    kind: tuple[str, str], datum: object, rendered: str, expected: float
) -> None:
    runs = 2
    with pytest.raises(ExecutionFailure) as raised:
        _output(_program(*kind), runs, [datum] * runs)
    assert raised.value.diagnostic.code == "qiec-run-argument"
    assert str(raised.value) == (
        f"parameter 'v' of program 'p' is given as one value per run, {runs} of "
        f"{rendered}; a value of {rendered} has no tensor form and so no run "
        "axis, and every run of a call reads the one value given: give one "
        "value, or make one call per run"
    )


@pytest.mark.parametrize(
    ("type_", "body", "per_run", "expected"),
    [
        ("Real", "return v", [1.5, -0.5], [1.5, -0.5]),
        ("Int", "return real(v)", [2, 5], [2.0, 5.0]),
        ("Bool", "return real(int(v))", [True, False], [1.0, 0.0]),
        ("Fin 3", "return real(int(v))", [2, 0], [2.0, 0.0]),
        ("(Fin 3)[Fin 2]", "return real(int(v[1]))", [[0, 2], [1, 1]], [2.0, 1.0]),
    ],
    ids=["real", "int", "bool", "fin", "fin-tensor"],
)
def test_numbers_given_per_run_as_arrays_read_as_the_tensor_they_spell(
    type_: str, body: str, per_run: list[object], expected: list[float]
) -> None:
    program = _program(type_, body)
    assert _output(program, 2, per_run) == expected
    assert _output(program, 2, torch.tensor(per_run)) == expected
    assert _output(program, 1, per_run[:1]) == expected[:1]


@pytest.mark.parametrize(
    ("type_", "body", "datum", "detail"),
    [
        (
            "Fin 3",
            "return real(int(v))",
            [2, 3],
            "$v[1] does not read as Fin 3: 3 is outside Fin 3, whose "
            "3 elements are the positions 0 to 2",
        ),
        (
            "Coin",
            "let r <- coin(v)\n    return r",
            2,
            "$v does not read as Coin: 2 is not a position of Coin, whose 2 "
            "elements are at the integer positions 0 to 1",
        ),
    ],
    ids=["fin-per-run", "family-position"],
)
def test_a_value_outside_its_type_is_refused_at_entry(
    type_: str, body: str, datum: object, detail: str
) -> None:
    with pytest.raises(ExecutionFailure) as raised:
        _output(_program(type_, body), 2, datum)
    assert str(raised.value).endswith(detail)


@pytest.mark.parametrize("compiled", ["checked", "native"])
def test_a_program_lays_out_numbers_given_as_arrays_as_a_tensor(compiled: str) -> None:
    read = ("(Fin 3)[Fin 2]", "return real(int(v[1]))")
    program = (
        checked_program(_source(*read)) if compiled == "checked" else _program(*read)
    )
    assert isinstance(program, CheckedProgram) is (compiled == "checked")
    assert values_per_run(program, {"v": [[0, 2], [1, 1]]}, 2) == {"v": True}
    assert values_per_run(program, {"v": [0, 2]}, 2) == {"v": False}


PLATED = """\
object Resp : FinSet 6
program ord : Resp -> Int
    let eta <- sample Normal(loc=0.0, scale=1.0)
    observe y : Resp <- OrderedLogistic(predictor=eta, cutpoints=cuts)
    return y
export ord
"""
"""A program whose datum ``cuts`` may omit the plate axis its type leads with."""


def _plated_joint(runs: int, cuts: torch.Tensor) -> torch.Tensor:
    """The joint of the plated program's runs for a cutpoint datum.

    Parameters
    ----------
    runs : int
        The number of runs.
    cuts : torch.Tensor
        The datum.

    Returns
    -------
    torch.Tensor
        The joint of each run.
    """
    morphism = loads(PLATED).morphism
    assert isinstance(morphism, MonadicProgram)
    return morphism.log_joint(
        torch.zeros(runs, 1),
        {
            "eta": torch.zeros(runs),
            "y": torch.tensor([0, 1, 2, 3, 1, 2]).repeat(runs, 1),
            "cuts": cuts,
        },
    )


def test_a_plated_datum_at_its_full_type_is_the_one_every_run_shares() -> None:
    cuts = torch.arange(18.0).reshape(6, 3)
    joint = _plated_joint(6, cuts)
    assert torch.allclose(joint, _plated_joint(1, cuts).expand(6))


SEQUENCE = """\
family Seq[A : Type] : Type
    constructor End : Seq[A]
    constructor Link : A, Seq[A] -> Seq[A]

"""
"""A family whose elements are written as arrays."""


def test_a_datum_that_inhabits_both_readings_is_refused_naming_both() -> None:
    program = _program("Seq[Seq[Real]]", "return 1.0", SEQUENCE + HEAD)
    assert _output(program, 2, [[1.0], []]) == [1.0, 1.0]
    assert _output(program, 3, [[], []]) == [1.0, 1.0, 1.0]
    with pytest.raises(ExecutionFailure) as raised:
        _output(program, 2, [[], []])
    assert str(raised.value) == (
        "parameter 'v' of program 'p' reads both as one value every run shares, "
        "at Seq[Seq[Real]], and as one value per run, 2 of Seq[Seq[Real]]; "
        "give it to a call without an input batch, where it is the one value"
    )


@pytest.mark.parametrize("runs", [1, 2])
def test_a_datum_one_reading_fits_is_read_at_it(runs: int) -> None:
    rows = torch.tensor([[-1.0, 0.0, 1.0]]).repeat(6, 1)
    shared = _plated_joint(runs, rows)
    assert torch.allclose(_plated_joint(runs, rows[0]), shared)
    assert torch.allclose(_plated_joint(runs, rows[:1].repeat(runs, 1)), shared)


@pytest.mark.parametrize(
    ("kind", "datum", "expected"),
    [
        (("Real", "return v"), [1.5, -0.5], [1.5, -0.5]),
        (RECORD, {"a": 1.5, "k": 2}, [3.5, 3.5]),
    ],
    ids=["numbers-per-row", "record-shared"],
)
def test_a_prior_predictive_repeats_each_rows_datum(
    kind: tuple[str, str], datum: object, expected: list[float]
) -> None:
    predictive = Predictive(_program(*kind), PriorDraws(samples={}, num_samples=3))
    drawn = predictive(torch.zeros(2, 1), observations={"v": datum})["y"]
    assert [round(float(item), 2) for item in drawn.flatten()] == expected * 3


def test_observing_a_vector_let_uses_one_density_per_coordinate() -> None:
    """Read each normal's location from its own output of a scan cell."""
    source = """object In : Real 2
object Hid : FinSet 2
object State : Real 2

export program cell(x_t, h_prev) : In * State -> State
    let m = tanh(sum(factor i : Hid, j : Hid in M[i, j] * h_prev[j]) + x_t)
    observe o <- Normal(loc=m, scale=0.3)
    return m
"""
    program = loads(source)
    state = torch.tensor([0.375, 0.625], dtype=torch.float64)
    matrix = torch.tensor(
        [[0.375, 0.625, 0.25], [0.8125, 0.5, 0.375], [0.625, 0.25, 0.8125]],
        dtype=torch.float64,
    )
    observed = {"M": matrix, "o": state}
    cell = program.morphism
    assert isinstance(cell, MonadicProgram)
    native = cell.log_joint(torch.cat([state, state])[None, :], observed)
    checked = program.run(
        "cell", data={"x_t": state, "h_prev": state, **observed}, seed=0
    )
    assert checked.log_joint is not None
    mean = (matrix[:2, :2] @ state + state).tanh()
    expected = torch.distributions.Normal(mean, 0.3).log_prob(state).sum()
    assert float(checked.log_joint) == pytest.approx(float(expected), abs=1e-12)
    assert native.reshape(-1).tolist() == pytest.approx([float(expected)], abs=1e-12)
