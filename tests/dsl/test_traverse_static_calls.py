"""A function value given to ``traverse`` may call with static arguments.

``traverse(xs, x -> f[n](x))`` is a call of ``f`` at the static argument
``n`` for each item, as ``let y <- f[n](x)`` is for one, at a static and
at a literal extent on every entry point.
A body that is an expression returns its value, its calls bound before
it; only a call that is the whole body may perform effects.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.dsl import load, loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing import run_module

_STATIC = """\
define scale[K : Nat](x : Real) : Real !{} =
    return sum(for i : Fin K. x)

define each[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, x -> scale[n](x))
    return ys

define fixed(xs : Real[Fin 2]) : Real[Fin 2] !{} =
    let ys <- traverse(xs, x -> scale[3](x))
    return ys

define check() : Bool !{} =
    let ys <- each[2]([1.0, 2.0])
    let zs <- fixed([1.0, 2.0])
    return ys[0] == 2.0 && ys[1] == 4.0 && zs[0] == 3.0 && zs[1] == 6.0

test "a call with a static argument inside a traverse function value" [numbers=float64] =
    expect check()
"""


def test_every_entry_point_accepts_a_static_call_in_a_traversal(
    tmp_path: Path,
) -> None:
    source = _STATIC
    path = tmp_path / "traversal.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert check_file(path) == []
    load(path)
    assert bool(loads(source).run("check").value) is True


def test_the_static_argument_reaches_the_callee() -> None:
    program = loads(_STATIC)
    value = program.run("each", (1.0, 2.0, 3.0), static_arguments=("n=3",)).value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [3.0, 6.0, 9.0]


def test_an_expression_body_binds_its_calls_and_returns_its_value() -> None:
    program = loads(
        _STATIC
        + """
define shifted[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, x -> scale[n](x) + 1.0)
    return ys
"""
    )
    value = program.run("shifted", (1.0, 2.0), static_arguments=("n=2",)).value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [3.0, 5.0]


def test_an_effectful_call_inside_an_expression_body_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError, match="qiec-function") as refused:
        loads(
            """instance random : Random

define noisy[K : Nat](x : Real) : Real !{random} =
    let u <- perform random.sample[Real](site("u"), Normal(loc=x, scale=1.0))
    return u

define each[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{random} =
    let ys <- traverse(xs, x -> noisy[n](x) + 1.0)
    return ys
"""
        )
    assert "statement of its own" in str(refused.value)
    assert "<source>:8:32:" in str(refused.value)
