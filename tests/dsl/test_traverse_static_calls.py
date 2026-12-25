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
from quivers.dsl import load, loads, lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.elimination import nodes
from quivers.qiec.terms import Call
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


_SHARED_NAME = """\
define Normal(x : Real, y : Real) : Real !{} =
    return x + y

define fixed(xs : Real[Fin 2]) : Real[Fin 2] !{} =
    let ys <- traverse(xs, x -> Normal(x, 3.0))
    return ys

define each[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, x -> Normal(x, 3.0))
    return ys

define total(xs : Real[Fin 2]) : Real !{} =
    let y <- fold(xs, 0.0, acc -> x -> Normal(acc, x))
    return y

define density(xs : Real[Fin 2]) : Real[Fin 2] !{} =
    let ys <- traverse(xs, x -> weight_value(log_prob(Normal(loc=x, scale=1.0), x)))
    return ys
"""
"""A computation that shares the name of a distribution family."""


def test_a_body_calls_the_computation_that_shares_a_familys_name() -> None:
    program = loads(_SHARED_NAME)
    fixed = program.run("fixed", (1.0, 2.0)).value
    each = program.run("each", (1.0, 2.0, 5.0), static_arguments=("n=3",)).value
    assert isinstance(fixed, torch.Tensor) and isinstance(each, torch.Tensor)
    assert fixed.tolist() == [4.0, 5.0]
    assert each.tolist() == [4.0, 5.0, 8.0]
    assert float(program.run("total", (1.0, 2.0)).value) == 3.0


def test_a_value_in_a_body_is_the_family_that_shares_a_computations_name() -> None:
    density = loads(_SHARED_NAME).run("density", (1.0, 2.0)).value
    assert isinstance(density, torch.Tensor)
    assert density.tolist() == pytest.approx([-0.9189385, -0.9189385])


@pytest.mark.parametrize("body", ["Normal(x, 3.0) + 1.0", "one(Normal(x, 3.0))"])
def test_a_value_in_a_body_reads_a_shared_name_as_the_family(body: str) -> None:
    """The name is the family within a value, whose arguments are named.

    Parameters
    ----------
    body : str
        A body holding the name in a value.
    """
    with pytest.raises(QiecDiagnosticError, match="qiec-distribution") as refused:
        loads(
            f"""{_SHARED_NAME}
define one(x : Real) : Real !{{}} =
    return x + 1.0

define r(xs : Real[Fin 2]) : Real[Fin 2] !{{}} =
    let ys <- traverse(xs, x -> {body})
    return ys
"""
        )
    assert "family 'Normal' requires one complete schema" in str(refused.value)


@pytest.mark.parametrize("extent", ["2", "n"], ids=["literal", "static"])
@pytest.mark.parametrize(
    ("function", "step", "result"),
    [
        ("x -> noisy(x)", "traverse(xs, f)", "Real[Fin {0}]"),
        ("a -> x -> noisy(x)", "fold(xs, 0.0, f)", "Real"),
        ("a -> x -> noisy(x)", "scan(xs, 0.0, f)", "Real[Fin {0}]"),
    ],
    ids=["traverse", "fold", "scan"],
)
def test_a_body_is_read_where_its_function_is_defined(
    function: str, step: str, result: str, extent: str
) -> None:
    """A function bound later to a name in the body does not replace it.

    Parameters
    ----------
    function : str
        The function, whose body calls the computation.
    step : str
        The step that applies it, after its callee's name is bound again.
    result : str
        The type of the step's result.
    extent : str
        The extent the step runs over.
    """
    binders = "[n : Nat]" if extent == "n" else ""
    module = lower_flat_to_qiec(
        interpret_source(
            f"""instance random : Random

define noisy(x : Real) : Real !{{random}} =
    let u <- perform random.sample[Real](site("u"), Normal(loc=x, scale=1.0))
    return u

define each{binders}(xs : Real[Fin {extent}]) : {result.format(extent)} !{{random}} =
    let f = {function}
    let noisy = x -> x
    let ys <- {step}
    return ys
"""
        ),
        module_name="m",
        file_path="m.qvr",
    )
    (noisy, each) = (
        next(item for item in module.computations if item.name == name)
        for name in ("noisy", "each")
    )
    callees = [node.callee for node in nodes(each.body) if isinstance(node, Call)]
    assert callees and set(callees) == {noisy.id}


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
