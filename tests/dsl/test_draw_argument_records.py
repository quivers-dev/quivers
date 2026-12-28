"""Records written as the arguments of a draw.

The argument is the record a ``let`` would bind. The checks here are on how
it is read, emitted, and typed; what a parameter admits is the family's.
"""

from __future__ import annotations

import pytest

from quivers.dsl import QiecDiagnosticError, loads, parse
from quivers.dsl.ast_nodes import (
    DrawArgNamed,
    DrawArgValue,
    LetExprRecord,
    ObserveStep,
    ProgramDecl,
)
from quivers.dsl.draw_args import argument_text
from quivers.dsl.emit import module_to_source
from quivers.dsl.program_templates import _rename_args

SOURCE = """\
distribution Flip(p : Real) : Int
    define log_density(y : Int) : Real !{{}} =
        return log(p)

object T : FinSet 1

object Integers : Int

program scored(y : Int, b : Real) : T -> Integers
    observe y <- Flip(p={argument})
    return y

export scored
"""

RECORDS = ["{bias = 0.25}", "{bias = b * 2.0, other = {x = 1}}", "{b with bias = 1.0}"]


def _argument(record: str) -> DrawArgValue:
    """The record argument of the program's observation, as parsed."""
    program = parse(SOURCE.format(argument=record)).statements[-2]
    assert isinstance(program, ProgramDecl)
    step = program.draws[0]
    assert isinstance(step, ObserveStep) and step.args is not None
    argument = step.args[0]
    assert isinstance(argument, DrawArgNamed)
    assert isinstance(argument.value, DrawArgValue)
    return argument.value


@pytest.mark.parametrize("record", RECORDS)
def test_a_record_argument_round_trips(record: str) -> None:
    """It parses to its record and is emitted as it is written."""
    assert isinstance(_argument(record).value, LetExprRecord)
    source = module_to_source(parse(SOURCE.format(argument=record)))
    assert f"Flip(p={record})" in source
    assert module_to_source(parse(source)) == source


def test_a_record_does_not_fill_a_number() -> None:
    """The checker names the record's type and what the parameter takes."""
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(SOURCE.format(argument="{bias = b}"))
    assert "parameter 'p' of 'Flip' has type {bias : Real}; it takes a Real" in str(
        caught.value
    )


def test_renaming_reaches_the_fields_of_a_record() -> None:
    """An instance of a program renames the names its records read."""
    renamed = _rename_args((_argument("{bias = b}"),), {}, {"b": "c"})
    assert renamed is not None
    assert argument_text(renamed[0]) == "{bias = c}"
