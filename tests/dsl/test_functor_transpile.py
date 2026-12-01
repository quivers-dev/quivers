"""A functor application renders on every target as the program it stands for.

Static interpretation leaves no module construct for a target to render:
the application of a functor is its body with the argument's declarations
substituted, under flat names that the targets' injective spelling turns
into identifiers. Each target renders the functor version of a program
exactly when it renders the one-file version, refusing the same kinds of
construct when it refuses.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import parse
from quivers.dsl.modules import interpret_source
from quivers.qiec.names import source_name, target_identifier
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "transpile"
    / "fixtures"
    / "steps"
    / "call_step.qvr"
)
SHIFT = "define shift(x : Real, k : Real) : Real !{} =\n    return x + k\n\n"
FUNCTOR = """\
signature Offset
    define amount() : Real !{}

module Two : Offset
    export define amount() : Real !{} =
        return 2.0

module Shifter(O : Offset)
    export define shift(x : Real) : Real !{} =
        let k <- O.amount()
        return x + k

module S = Shifter(Two)

"""
APPLIED = "main.Shifter(main.Two):shift"


def _versions() -> tuple[object, object]:
    single_source = FIXTURE.read_text(encoding="utf-8")
    assert SHIFT in single_source
    modular = single_source.replace(SHIFT, FUNCTOR).replace(
        "shift(a, 2.0)", "S.shift(a)"
    )
    return parse(single_source), interpret_source(modular).module


def _render(module, target: str) -> tuple[str, tuple[str, ...]]:
    try:
        return transpile(module, target=target).decode("utf-8"), ()
    except UnsupportedConstruct as error:
        return "", tuple(sorted(error.kinds))


@pytest.mark.parametrize("target", available_targets())
def test_an_applied_functor_renders_under_its_spelled_name(target: str) -> None:
    single, modular = _versions()
    _, single_refusal = _render(single, target)
    modular_text, modular_refusal = _render(modular, target)
    assert bool(modular_refusal) == bool(single_refusal)
    if single_refusal:
        return
    spelled = target_identifier(APPLIED)
    assert source_name(spelled) == APPLIED
    assert spelled in modular_text
    assert APPLIED not in modular_text
