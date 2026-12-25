"""A family over a functor parameter's alphabet is checked once in the body.

The alphabet's extent is hidden in the functor's body, where a class index
over it is an element of the alphabet. The body checks there, and each
application runs at the type it fixes.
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


@pytest.mark.parametrize("source", [_DRAW, _CHAIN], ids=["draw", "chain"])
def test_a_family_over_a_functor_alphabet_checks_in_the_body(
    tmp_path: Path, source: str
) -> None:
    path = tmp_path / "alphabet_family.qvr"
    path.write_text(source)
    load(path)


def test_a_body_that_reads_another_alphabet_is_refused_where_it_reads(
    tmp_path: Path,
) -> None:
    path = tmp_path / "alphabet_family.qvr"
    source = _CHAIN.replace(
        "transition : Real[K.State, K.State]", "transition : Real[K.Input, K.State]"
    )
    assert source != _CHAIN
    path.write_text(source)
    with pytest.raises((QiecDiagnosticError, ModuleError)) as refused:
        load(path)
    message = str(refused.value)
    assert "alphabet_family.qvr:9:8:" in message
    assert "K.State" in message and "K.Input" in message
