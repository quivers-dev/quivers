"""A program let that binds a value of a declared family, on every target.

No target has an expression for a constructor value a let binds, so each
refuses the program, naming the let and its position. Built inside the
computation that takes it apart, the same value transpiles.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

HEAD = """\
object Row : FinSet 1
object Out : Real 1

family Holder : Type
    constructor Empty : Holder
    constructor Full : Real -> Holder

define shifted(a : Real) : Real !{} =
    let h = Holder.Full(a + 1.0)
    case h
        Empty =>
            return 0.0
        Full(x) =>
            return x

"""


def _program(steps: str) -> str:
    """A module whose program draws ``y`` at ``w``.

    Parameters
    ----------
    steps : str
        The steps binding ``w``.

    Returns
    -------
    str
        The module.
    """
    return (
        HEAD
        + "program out(a : Real) : Row -> Out\n"
        + steps
        + "    let y <- sample Normal(loc=w, scale=1.0)\n    return y\n\nexport out\n"
    )


@pytest.mark.parametrize("target", available_targets())
@pytest.mark.parametrize("value", ["Holder.Full(a + 1.0)", "Holder.Empty"])
def test_a_let_of_a_family_value_is_refused_where_it_is_written(
    target: str, value: str
) -> None:
    source = _program(f"    let w = a * 2.0\n    let h = {value}\n")
    line = (
        source[: source.index("    let h = ", source.index("program out"))].count("\n")
        + 1
    )
    with pytest.raises(UnsupportedConstruct) as refused:
        transpile(parse(source), target=target)
    assert refused.value.kinds == [f"qiec:family-let:h:{line}:4:out"]
    message = str(refused.value)
    assert f"the let `h` of program `out` (line {line}, column 4)" in message
    assert "binds a value of a declared family" in message
    assert "IRQiec" not in message


@pytest.mark.parametrize("target", available_targets())
def test_a_value_built_where_it_is_taken_apart_transpiles(target: str) -> None:
    source = _program("    let w <- shifted(a)\n")
    assert transpile(parse(source), target=target)
