"""A run is given values by name, each in the form its name reads.

`trace`, a program's ``rsample`` and the machine's runs take one mapping of
given values: a tensor for a site or a let binding, which the run lays out
on its run axis, and a host datum in any form its checked type reads, such
as a family value as parsed JSON. A site or let value that is not a tensor
is refused by its name before the run, never as a failure of a tensor
method inside it, and a structured datum every run shares is read whole by
each run of a repeated call.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import GivenValue, MonadicProgram
from quivers.dsl import loads
from quivers.effects.checked_program import CheckedProgram
from quivers.effects.interpreter import run_program, run_repeated, values_per_run
from quivers.inference.trace import trace
from tests.dsl._checked_runtime import checked_program

FAMILY = """\
family Coin : Type
    constructor Heads : Coin
    constructor Tails : Coin

object Row : Real 1
object Out : Real 1

define bias(c : Coin) : Real !{} =
    case c
        Heads =>
            return 1.0
        Tails =>
            return -1.0

"""

NATIVE = (
    FAMILY
    + """program p(c : Coin, a : Real) : Row -> Out
    let m = a + 1.0
    let y <- sample Normal(loc=m, scale=1.0)
    return y
export p
"""
)

CHECKED = (
    FAMILY
    + """program p(c : Coin, a : Real) : Row -> Out
    let b <- bias(c)
    let m = a + b
    return m
export p
"""
)


def _program(source: str, checked: bool) -> MonadicProgram:
    """The program a module exports, on the expected machine.

    Parameters
    ----------
    source : str
        The module.
    checked : bool
        Whether the program runs its checked computation rather than
        native steps.

    Returns
    -------
    MonadicProgram
        The exported program.
    """
    program = checked_program(source) if checked else loads(source).morphism
    assert isinstance(program, MonadicProgram)
    assert isinstance(program, CheckedProgram) is checked
    return program


def test_a_family_datum_and_a_tensor_site_are_given_together() -> None:
    given: dict[str, GivenValue] = {
        "c": {"Tails": []},
        "a": torch.tensor(0.5),
        "y": torch.tensor([[0.25]]),
    }
    recorded = trace(_program(NATIVE, False), torch.zeros(1, 1), observations=given)
    assert recorded.sites["y"].is_observed
    assert recorded.log_joint is not None
    expected = torch.distributions.Normal(1.5, 1.0).log_prob(torch.tensor(0.25))
    torch.testing.assert_close(recorded.log_joint.flatten(), expected.reshape(1))


@pytest.mark.parametrize(
    ("name", "value", "role"),
    [
        ("y", 0.25, "a site"),
        ("y", [[0.25]], "a site"),
        ("m", 2.0, "a let binding"),
    ],
)
def test_a_site_or_let_value_that_is_not_a_tensor_is_refused_by_name(
    name: str, value: GivenValue, role: str
) -> None:
    program = _program(NATIVE, False)
    given: dict[str, GivenValue] = {
        "c": {"Heads": []},
        "a": torch.tensor(0.5),
        name: value,
    }
    message = (
        rf"^'{name}' is {role} of the program, whose value is a tensor laid out "
        rf"on the run axis; got {type(value).__name__}$"
    )
    with pytest.raises(TypeError, match=message):
        trace(program, torch.zeros(1, 1), observations=given)
    with pytest.raises(TypeError, match=message):
        run_program(program, torch.zeros(1, 1), given)


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize(("coin", "shift"), [("Heads", 1.0), ("Tails", -1.0)])
def test_a_shared_family_datum_is_read_whole_by_each_repeated_run(
    coin: str, shift: float, checked: bool
) -> None:
    program = _program(CHECKED, checked)
    a = torch.tensor([0.5, 2.0])
    given: dict[str, GivenValue] = {"c": {coin: []}, "a": a}
    assert values_per_run(program, given, 2) == {"c": False, "a": True}
    repeated = run_repeated(program, torch.zeros(2, 1), 3, given)
    assert isinstance(repeated, torch.Tensor)
    torch.testing.assert_close(
        repeated.reshape(3, 2), (a + shift).expand(3, 2), check_dtype=False
    )
