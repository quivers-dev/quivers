"""A family over a functor parameter's alphabet is checked, not crashed on.

The alphabet's extent is hidden in the functor's body, so the family's
extent equations meet a term outside Nat arithmetic. Elaboration refuses
what it cannot check with a located diagnostic at the drawing step. A
scanned cell that reads a table by its state meets the table at the type
the scanning program binds it at, whose axes are named; the state, held
as a position, selects positional axes only, so the cell is refused at
the drawing step with the cause and the form that reads by position.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import load
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_DRAW = """\
signature Kernel
    alphabet State

module Step(K : Kernel)
    export program step(probs : Real[K.State]) : K.State -> K.State
        let z : K.State <- sample Categorical(probs=probs)
        return z

module Two
    export object State : {low, high}

module Twos = Step(Two)
"""

_CHAIN = """\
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

module Two
    export object State : {low, high}
    export object Input : {go}

module Twos = Chain(Two)
"""


@pytest.mark.parametrize(
    ("source", "line", "code"),
    [(_DRAW, 6, "qiec-program"), (_CHAIN, 9, "qiec-axis")],
    ids=["draw", "marginalized-chain"],
)
def test_a_family_over_a_functor_alphabet_is_refused_where_it_is_drawn(
    tmp_path: Path, source: str, line: int, code: str
) -> None:
    path = tmp_path / "alphabet_family.qvr"
    path.write_text(source)
    with pytest.raises((QiecDiagnosticError, ModuleError)) as refused:
        load(path)
    message = str(refused.value)
    assert f"alphabet_family.qvr:{line}:8:" in message
    assert f"[{code}]" in message
    assert "Nat indices" not in message


def test_a_scanned_cell_reading_a_named_table_by_its_state_names_the_cause(
    tmp_path: Path,
) -> None:
    path = tmp_path / "alphabet_family.qvr"
    path.write_text(_CHAIN)
    with pytest.raises((QiecDiagnosticError, ModuleError)) as refused:
        load(path)
    message = str(refused.value)
    assert (
        "'previous' holds its element as a position, an Int, which selects a "
        "positional axis only, and the axes of 'transition' left for it are named: "
        "'transition' is Real[K.State, K.State], as the program that scans "
        "this one binds it."
    ) in message
    assert "run this program on its own and give it 'transition' as its data" in message
    assert "#" not in message.split("[qiec-axis]", 1)[1]
