"""The compiled steps hold an element of a finite type as its position.

A program over a declared finite type compiles to the same tensor steps as
one over ``Fin n``: a host value is checked at its declared type, then held
as its position in the type's canonical order, and a table over the type is
read at that position. The checked computation is the oracle.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import HostDatum, MonadicProgram
from quivers.dsl import loads
from quivers.effects.interpreter import compiled_host_datum
from quivers.qiec.execution import ExecutionFailure
from tests.dsl._checked_runtime import checked_program

HEAD = """\
object R : Real 1

family State : Type
    constructor Rest : State
    constructor Move : Bool -> State
    constructor Jump : State

"""


def _native(body: str) -> MonadicProgram:
    """The compiled program a source exports, which must hold native steps."""
    program = loads(HEAD + body).morphism
    assert type(program) is MonadicProgram
    return program


def _density(program: MonadicProgram, data: dict[str, HostDatum]) -> float:
    """The program's log joint at one run of its data."""
    return float(program.log_joint(torch.zeros(1, 1), data))


def _normal(y: float, loc: float) -> float:
    """The log density of a unit normal at ``loc``."""
    return float(torch.distributions.Normal(loc, 1.0).log_prob(torch.tensor(y)))


TABLE = """\
program p(w : Real[State], s : State) : R -> R
    let m = w[s]
    observe y <- Normal(loc=m, scale=1.0)
    return y

export p
"""

ELEMENTS: tuple[tuple[HostDatum, int], ...] = (
    ({"Rest": []}, 0),
    ({"Move": [False]}, 1),
    ({"Move": [True]}, 2),
    (2, 2),
    ({"Jump": []}, 3),
)


@pytest.mark.parametrize(("element", "position"), ELEMENTS)
def test_a_declared_table_is_read_at_an_element(
    element: HostDatum, position: int
) -> None:
    weights = [10.0, 20.0, 30.0, 40.0]
    data: dict[str, HostDatum] = {
        "w": torch.tensor(weights),
        "s": element,
        "y": torch.tensor([21.0]),
    }
    assert _density(_native(TABLE), data) == pytest.approx(
        _normal(21.0, weights[position]), rel=1e-6
    )


def test_the_table_receives_the_gradient_of_its_own_entry() -> None:
    weights = torch.tensor([10.0, 20.0, 30.0, 40.0], requires_grad=True)
    data: dict[str, HostDatum] = {
        "w": weights,
        "s": {"Move": [False]},
        "y": torch.tensor([21.0]),
    }
    joint = _native(TABLE).log_joint(torch.zeros(1, 1), data)
    (gradient,) = torch.autograd.grad(joint.sum(), weights)
    torch.testing.assert_close(gradient, torch.tensor([0.0, 1.0, 0.0, 0.0]))


@pytest.mark.parametrize("element", [4, -1, {"Turn": []}, {"Move": []}])
def test_a_value_outside_the_type_is_refused_at_every_call(element: HostDatum) -> None:
    program = _native(TABLE)
    data: dict[str, HostDatum] = {
        "w": torch.zeros(4),
        "s": 1,
        "y": torch.tensor([0.0]),
    }
    _density(program, data)
    with pytest.raises((ExecutionFailure, ValueError, TypeError)):
        _density(program, {**data, "s": element})
    with pytest.raises((ExecutionFailure, ValueError, TypeError)):
        _density(program, {**data, "w": torch.zeros(3)})


def test_a_tensor_of_elements_is_held_as_its_positions() -> None:
    program = _native(
        """\
program p(w : Real[State], ss : State[Fin 3]) : R -> R
    let m = w[ss[1]] + w[ss[2]]
    observe y <- Normal(loc=m, scale=1.0)
    return y

export p
"""
    )
    data: dict[str, HostDatum] = {
        "w": torch.tensor([1.0, 2.0, 4.0, 8.0]),
        "ss": [{"Rest": []}, {"Move": [True]}, {"Move": [False]}],
        "y": torch.tensor([0.0]),
    }
    assert _density(program, data) == pytest.approx(_normal(0.0, 6.0), rel=1e-6)


@pytest.mark.parametrize(
    ("steps", "location"),
    [
        ("let m = real(int(s))", 2.0),
        ("let c = State.Move(false)\n    let m = real(int(c))", 1.0),
        ("let m = select(s == State.Move(true), 3.0, 7.0)", 3.0),
        ("let m = w[State.Move(false)]", 20.0),
        ("let m <- read(w, s)", 30.0),
        ("let m <- read(w, State.Rest)", 10.0),
        ("let m <- speed(State.Move(true))", 9.0),
        ("let m <- speed(s)", 9.0),
    ],
    ids=[
        "position",
        "built",
        "compared",
        "literal-index",
        "call",
        "call-known",
        "case-known",
        "case",
    ],
)
def test_a_step_on_an_element_is_native(steps: str, location: float) -> None:
    program = _native(
        f"""\
define read(w : Real[State], s : State) : Real !{{}} =
    return w[s]

define speed(s : State) : Real !{{}} =
    case s
        Rest =>
            return 0.0
        Move(fast) =>
            return select(fast, 9.0, 4.0)
        Jump =>
            return 5.0

program p(w : Real[State], s : State) : R -> R
    {steps}
    observe y <- Normal(loc=m, scale=1.0)
    return y

export p
"""
    )
    data: dict[str, HostDatum] = {
        "w": torch.tensor([10.0, 20.0, 30.0, 40.0]),
        "s": {"Move": [True]},
        "b": True,
        "y": torch.tensor([5.0]),
    }
    assert _density(program, data) == pytest.approx(_normal(5.0, location), rel=1e-6)


@pytest.mark.parametrize(
    ("argument", "location"),
    [
        ("w[s]", 30.0),
        ("w[State.Move(false)]", 20.0),
        ("w[State.Jump]", 40.0),
        ("w[State.Move(b)]", 30.0),
    ],
)
def test_a_draw_reads_a_declared_table(argument: str, location: float) -> None:
    program = _native(
        TABLE.replace("    let m = w[s]\n", "")
        .replace("loc=m", f"loc={argument}")
        .replace("s : State)", "s : State, b : Bool)")
    )
    data: dict[str, HostDatum] = {
        "w": torch.tensor([10.0, 20.0, 30.0, 40.0]),
        "s": {"Move": [True]},
        "b": True,
        "y": torch.tensor([5.0]),
    }
    assert _density(program, data) == pytest.approx(_normal(5.0, location), rel=1e-6)


@pytest.mark.parametrize(
    ("argument", "location"),
    [
        ("real(int(q))", 7.0),
        ("real(int(rec))", 6.0),
        ("real(int(rec.b))", 2.0),
        ("real(int(qs[1]))", 5.0),
        ("t[int(q)]", 17.0),
        ("real(int(pair))", 9.0),
    ],
)
def test_a_draw_reads_the_position_of_a_product(argument: str, location: float) -> None:
    parameters = (
        "q : State * Bool, rec : {a : Bool, b : State}, pair : {a : Bool, b : State} * Bool, "
        "qs : (State * Bool)[Fin 2], t : Real[Fin 8]"
    )
    source = f"""\
program p({parameters}) : R -> R
    observe y <- Normal(loc={argument}, scale=1.0)
    return y

export p
"""
    data: dict[str, HostDatum] = {
        "q": [{"Jump": []}, True],
        "pair": [{"a": True, "b": {"Rest": []}}, True],
        "rec": {"a": True, "b": {"Move": [True]}},
        "qs": [[{"Rest": []}, False], [{"Move": [True]}, True]],
        "t": torch.arange(10.0, 18.0),
        "y": torch.tensor([5.0]),
    }
    expected = pytest.approx(_normal(5.0, location), rel=1e-6)
    assert _density(_native(source), data) == expected
    assert _density(checked_program(HEAD + source), data) == expected


@pytest.mark.parametrize(
    ("type_", "datum", "shape"),
    [
        ("State[Fin 0]", [], (0,)),
        ("State[Fin 0, Fin 2]", [], (0, 2)),
        ("State[Fin 2, Fin 0]", [[], []], (2, 0)),
    ],
)
def test_a_tensor_of_no_elements_keeps_its_axes(
    type_: str, datum: HostDatum, shape: tuple[int, ...]
) -> None:
    program = _native(f"""\
program p(ss : {type_}) : R -> R
    observe y <- Normal(loc=0.0, scale=1.0)
    return y

export p
""")
    assert program.host_registry is not None
    held = compiled_host_datum(
        program.host_data_types["ss"],
        datum,
        "$ss",
        program.host_registry,
        program.host_held_types["ss"],
        torch.float64,
    )
    assert isinstance(held, torch.Tensor)
    assert (held.shape, held.dtype) == (shape, torch.long)
