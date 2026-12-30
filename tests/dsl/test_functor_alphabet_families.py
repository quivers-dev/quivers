"""A family over a functor parameter's alphabet is checked once in the body.

The alphabet's extent is hidden in the functor's body, where a class index
over it is an element of the alphabet. The body checks there, and each
application runs at the type it fixes.
"""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path

import pytest
import torch

from quivers.dsl import load
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling.model import Model
from quivers.qiec import sample_program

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


def test_a_draw_over_a_functor_alphabet_is_scored_at_the_application(
    tmp_path: Path,
) -> None:
    """A draw for each of the two states, at one quarter and three quarters."""
    path = tmp_path / "alphabet_family.qvr"
    path.write_text(_DRAW)
    module = load(path).qiec
    assert module is not None
    (entry,) = module.entries
    for states, probability in (([0, 1], 0.25 * 0.75), ([1, 1], 0.75**2)):
        run = sample_program(
            module, entry.name, data={"probs": [0.25, 0.75]}, sites={"z": states}
        )
        assert float(run.log_joint) == pytest.approx(math.log(probability), abs=1e-15)


def test_a_chain_over_a_functor_alphabet_sums_its_paths(tmp_path: Path) -> None:
    """The density is the sum over the three states each path goes through."""
    path = tmp_path / "alphabet_family.qvr"
    path.write_text(_CHAIN)
    start = [0.25, 0.75]
    transition = [[0.9, 0.1], [0.4, 0.6]]
    emission = [[0.2, 0.8], [0.7, 0.3]]
    total = sum(
        start[a] * transition[a][b] * emission[b][1] * transition[b][c] * emission[c][0]
        for a, b, c in product((0, 1), repeat=3)
    )
    module = load(path).qiec
    assert module is not None
    (law,) = (item.name for item in module.entries if item.name.endswith(":law"))
    data = {
        "start": torch.tensor(start, dtype=torch.float64),
        "transition": torch.tensor(transition, dtype=torch.float64),
        "emission": torch.tensor(emission, dtype=torch.float64),
        "response": torch.tensor([1, 0]),
    }
    inputs = torch.zeros(1, 2, dtype=torch.long)
    trace = Model.from_file(path, entry=law).bind(data, input=inputs).trace()
    assert float(trace.log_joint) == pytest.approx(math.log(total), abs=1e-12)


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
