"""Collection operations run along a named leading axis.

``fold``, ``map``, and ``traverse`` read their source's leading axis in its
canonical order whether the axis is positional or named by a finite type,
and ``map`` keeps the axis's name. Each target renders or refuses a program
folding along a named axis exactly as it does the same program over
``Fin n``. An ``Int`` written as an index still selects only a positional
axis.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import render_static, run_named
from quivers.qiec.module import QiecModule
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

NAMED = """index Place = Here | There | Elsewhere
record World {linguist : Bool, knows : Bool}

define first_place(p : Real) : Real !{} =
    return p * 10.0

define total(t : Real[Place]) : Real !{} =
    return fold(t, 0.0, acc -> x -> acc * 2.0 + x)

define world_total(t : Real[World]) : Real !{} =
    return fold(t, 0.0, acc -> x -> acc * 2.0 + x)

define doubled(t : Real[World]) : Real[World] !{} =
    return map(t, x -> x * 2.0)

define walked(t : Real[Place]) : Real[Place] !{} =
    let ys <- traverse(t, first_place)
    return ys
"""

PROGRAM = """index Place = Here | There | Elsewhere

define total(t : Real[Place]) : Real !{} =
    return fold(t, 0.0, acc -> x -> acc * 2.0 + x)

object In : Real 1
object Out : Real 1

program weigh : In -> Out
    let w : Place <- sample Normal(loc=0.0, scale=1.0)
    let s <- total(w)
    score fit = s
    return w

export weigh
"""
"""A program folding along a named axis."""

POSITIONAL = (
    PROGRAM.replace(
        "index Place = Here | There | Elsewhere", "object Positions : FinSet 3"
    )
    .replace("Real[Place]", "Real[Fin 3]")
    .replace("let w : Place <-", "let w : Positions <-")
)
"""The same program over three positions."""


def _module(source: str) -> QiecModule:
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    return module


def _run(module: QiecModule, name: str, argument: torch.Tensor) -> torch.Tensor:
    value = run_named(module, name, (argument,)).value
    assert isinstance(value, torch.Tensor)
    return value


def test_fold_reads_a_named_axis_in_canonical_order() -> None:
    module = _module(NAMED)
    places = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    worlds = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    assert _run(module, "total", places).item() == 11.0
    assert _run(module, "world_total", worlds).item() == 9.0


def test_map_keeps_the_axis_and_traverse_runs_along_it() -> None:
    module = _module(NAMED)
    doubled = next(item for item in module.computations if item.name == "doubled")
    assert render_static(doubled.type.result) == "Real[{knows : Bool, linguist : Bool}]"
    worlds = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    assert _run(module, "doubled", worlds).tolist() == [2.0, 4.0, 6.0, 8.0]
    places = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    assert _run(module, "walked", places).tolist() == [10.0, 20.0, 30.0]


@pytest.mark.parametrize(
    ("index", "message"),
    [
        ("0", "an Int selects a positional axis"),
        ("i", "an Int selects a positional axis"),
    ],
)
def test_an_int_still_selects_only_a_positional_axis(index: str, message: str) -> None:
    source = (
        "index Place = Here | There\n\n"
        f"define pick(t : Real[Place], i : Int) : Real !{{}} =\n    return t[{index}]\n"
    )
    with pytest.raises(QiecDiagnosticError, match=message):
        _module(source)


def _outcome(source: str, target: str) -> str:
    try:
        transpile(parse(source), target=target)
    except UnsupportedConstruct as error:
        return f"refused: {str(error).splitlines()[0]}"
    return "rendered"


@pytest.mark.parametrize("target", sorted(available_targets()))
def test_a_target_folds_a_named_axis_as_it_folds_positions(target: str) -> None:
    named = _outcome(PROGRAM, target)
    assert named == _outcome(POSITIONAL, target)
    if named == "rendered":
        assert transpile(parse(PROGRAM), target=target).decode()
