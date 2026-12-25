"""A template passes each kind of its static parameters on through a nested call.

A program template's body may draw from another template, writing one of
its own static parameters as the nested call's static argument, as
``program inner[q]()`` inside ``outer[q : Mor[Row, Out]]``. Applying the
outer template renames that static by the one rule every application
uses: an object or morphism parameter becomes the declared name it takes,
and a size or type binder its argument. The nested call then runs at the
outer call's actual, whichever path instantiates the outer template. A
runtime value has no static form, and writing one as a static argument is
refused where it is written.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.inference.trace import trace
from quivers.program import Program
from quivers.qiec.types import render_static

HEAD = """\
object Row : FinSet 1
object Out : Real 1
object Two : FinSet 2
object Three : FinSet 3
morphism narrow : Row -> Out [role=kernel] ~ Normal(loc=0.0, scale=2.0)
morphism wide : Row -> Out [role=kernel] ~ Normal(loc=0.0, scale=4.0)
"""

#: The scale of each declared morphism.
SCALES = {"narrow": 2.0, "wide": 4.0}

#: The size of each declared finite object.
SIZES = {"Two": 2, "Three": 3}

MORPHISMS = """\
program inner[p : Mor[Row, Out]] : Row -> Out
    let x <- apply p
    return x
program outer[q : Mor[Row, Out]] : Row -> Out
    let x <- program inner[q]()
    return x
"""

#: Each way the morphism template is applied: drawn by a program, or
#: applied in a `define`.
MORPHISM_CALLERS = {
    "drawn": "program caller : Row -> Out\n"
    "    let x <- program outer[ACTUAL]()\n"
    "    return x\n"
    "export caller\n",
    "defined": "define applied = outer[ACTUAL]()\nexport applied\n",
}


def _log_joint(program: Program, **observations: torch.Tensor) -> torch.Tensor:
    morphism = program.morphism
    assert isinstance(morphism, MonadicProgram)
    recorded = trace(morphism, torch.zeros(1, 1), observations=dict(observations))
    assert recorded.log_joint is not None
    return recorded.log_joint.sum()


def _normal(values: torch.Tensor, loc: float, scale: float) -> torch.Tensor:
    return torch.distributions.Normal(loc, scale).log_prob(values).sum()


@pytest.mark.parametrize("caller", sorted(MORPHISM_CALLERS))
@pytest.mark.parametrize("actual", sorted(SCALES))
def test_a_morphism_parameter_reaches_the_nested_call(caller: str, actual: str) -> None:
    source = HEAD + MORPHISMS + MORPHISM_CALLERS[caller].replace("ACTUAL", actual)
    value = torch.tensor(0.3)
    torch.testing.assert_close(
        _log_joint(loads(source), x=value), _normal(value, 0.0, SCALES[actual])
    )


@pytest.mark.parametrize("actual", sorted(SCALES))
def test_a_morphism_parameter_beside_a_value_reaches_the_nested_call(
    actual: str,
) -> None:
    source = (
        HEAD
        + """program inner[p : Mor[Row, Out]](c : Real) : Row -> Out
    let x <- apply p
    score bonus = c
    return x
program outer[q : Mor[Row, Out]](c : Real) : Row -> Out
    let x <- program inner[q](c)
    return x
"""
        + f"define applied = outer[{actual}](c)\nexport applied\n"
    )
    value = torch.tensor(0.3)
    torch.testing.assert_close(
        _log_joint(loads(source), x=value, c=torch.tensor(0.25)),
        _normal(value, 0.0, SCALES[actual]) + 0.25,
    )


@pytest.mark.parametrize("actual", sorted(SIZES))
def test_an_object_parameter_reaches_the_nested_call(actual: str) -> None:
    source = (
        HEAD
        + """program inner[A : Object] : A -> Out
    let z : A <- sample Normal(loc=0.0, scale=1.0)
    return z
program outer[B : Object] : B -> Out
    let z <- program inner[B]()
    return z
"""
        + f"define applied = outer[{actual}]()\nexport applied\n"
    )
    values = torch.linspace(-0.5, 0.5, SIZES[actual])
    torch.testing.assert_close(
        _log_joint(loads(source), z=values), _normal(values, 0.0, 1.0)
    )


@pytest.mark.parametrize("size", [2, 3])
def test_a_size_binder_reaches_the_nested_call(size: int) -> None:
    source = (
        HEAD
        + """program inner[n : Nat] : n -> Out
    let z : n <- sample Normal(loc=0.0, scale=1.0)
    return z
program outer[m : Nat] : m -> Out
    let z <- program inner[m]()
    return z
"""
        + f"define applied = outer[{size}]()\nexport applied\n"
    )
    values = torch.linspace(-0.5, 0.5, size)
    torch.testing.assert_close(
        _log_joint(loads(source), z=values), _normal(values, 0.0, 1.0)
    )


def test_a_type_binder_reaches_the_nested_call() -> None:
    source = (
        HEAD
        + """program inner[T : Type](x : T) : Row -> Out
    let y <- sample Normal(loc=0.0, scale=1.0)
    return y
program outer[U : Type](x : U) : Row -> Out
    let y <- program inner[U](x)
    return y
define applied = outer[Real](x)
export applied
"""
    )
    program = loads(source)
    morphism = program.morphism
    assert isinstance(morphism, MonadicProgram)
    assert render_static(morphism.host_data_types["x"]) == "Real"
    value = torch.tensor(0.3)
    torch.testing.assert_close(
        _log_joint(program, y=value, x=torch.tensor(0.5)), _normal(value, 0.0, 1.0)
    )


def test_a_runtime_value_written_as_a_static_is_refused_where_it_is_written() -> None:
    source = (
        HEAD
        + """program inner[n : Nat] : n -> Out
    let z : n <- sample Normal(loc=0.0, scale=1.0)
    return z
program outer(k : Real) : Row -> Out
    let x <- program inner[k]()
    return x
define applied = outer(k)
export applied
"""
    )
    with pytest.raises(
        QiecDiagnosticError,
        match=(
            r"^<source>:11:27: \[qiec-program\] `k` is not a size here: a static "
            r"size is a number, a finite object, a static extent of the program, or "
            r"a sum or product of them"
        ),
    ):
        loads(source)


#: The type positions a program's let expression writes, over a size ``R``:
#: the expression and the value it has at ``x = 2``, by the size.
WRITTEN_TYPES = {
    "a reduction's range": ("sum over i : Fin R. x", lambda size: 2.0 * size),
    "a tensor's axis": ("sum(for i : Fin R. x)", lambda size: 2.0 * size),
    "nested axes": (
        "sum(for i : Fin R. sum(for j : Fin 2. x))",
        lambda size: 4.0 * size,
    ),
    "a stated type": (
        "sum((for i : Fin R. x : Real[Fin R]))",
        lambda size: 2.0 * size,
    ),
}


def _returned(source: str, **data: float) -> float:
    value = loads(source).run("caller", data=data).value
    assert isinstance(value, torch.Tensor)
    return float(value)


@pytest.mark.parametrize("actual", ["2", "Three"])
@pytest.mark.parametrize("written", WRITTEN_TYPES)
def test_a_size_reaches_the_types_an_expression_writes(
    written: str, actual: str
) -> None:
    expression, value = WRITTEN_TYPES[written]
    source = (
        HEAD
        + f"program inner[R : Nat](x : Real) : Row -> Out\n    let m = {expression}\n"
        + "    return m\n"
        + "program caller(x : Real) : Row -> Out\n"
        + f"    let z <- program inner[{actual}](x)\n    return z\n"
    )
    assert _returned(source, x=2.0) == value({"2": 2, "Three": 3}[actual])


def test_a_size_reaches_a_called_computation() -> None:
    source = (
        HEAD
        + "define filled[n : Nat](x : Real) : Real[Fin n] !{} =\n"
        + "    return for i : Fin n. x\n"
        + "program inner[R : Nat](x : Real) : Row -> Out\n"
        + "    let xs <- filled[R](x)\n    let m = sum(xs)\n    return m\n"
        + "program caller(x : Real) : Row -> Out\n"
        + "    let z <- program inner[3](x)\n    return z\n"
    )
    assert _returned(source, x=2.0) == 6.0


@pytest.mark.parametrize("held", ["(Some(x) : Opt[T])", "Some[T](x)"])
def test_a_type_argument_reaches_the_types_an_expression_writes(held: str) -> None:
    source = (
        HEAD
        + "family Opt[t : Type] : Type\n    constructor No : Opt[t]\n"
        + "    constructor Some : t -> Opt[t]\n"
        + "program inner[T : Type](x : T) : Row -> Out\n"
        + f"    let held = {held}\n    let one = 1.0\n    return one\n"
        + "program caller(x : Real) : Row -> Out\n"
        + "    let z <- program inner[Real](x)\n    return z\n"
    )
    assert _returned(source, x=2.0) == 1.0


def test_nested_programs_with_one_size_name_keep_their_sizes() -> None:
    """Both programs name their size ``R``; each type reads its own."""
    source = (
        HEAD
        + "program inner[R : Nat](x : Real) : Row -> Out\n"
        + "    let m = x + sum(for i : Fin R. 1.0)\n    return m\n"
        + "program middle[R : Nat](x : Real) : Row -> Out\n"
        + "    let s = sum(for i : Fin R. x)\n"
        + "    let z <- program inner[2](s)\n    return z\n"
        + "program caller(x : Real) : Row -> Out\n"
        + "    let z <- program middle[5](x)\n    return z\n"
    )
    assert _returned(source, x=1.0) == 7.0


@pytest.mark.parametrize("binder", ["[R : Nat](x : Real)", "(x : Real, b : Bool)"])
def test_a_drawn_program_s_record_is_fit(binder: str) -> None:
    """The drawing program compiles, and its density reads the field."""
    call = "inner[2](x)" if binder.startswith("[") else "inner(x, true)"
    source = (
        HEAD
        + "record Pair {a : Real, b : Real}\n"
        + f"program inner{binder} : Row -> Out\n"
        + "    let held : Pair = {a = x, b = x + 1.0}\n    let mean = held.b\n"
        + "    let r <- sample Normal(loc=mean, scale=2.0)\n    return r\n"
        + "program caller(x : Real) : Row -> Out\n"
        + f"    let z <- program {call}\n    return z\n"
        + "export caller\n"
    )
    value = torch.tensor(0.3)
    torch.testing.assert_close(
        _log_joint(loads(source), x=torch.tensor(2.0), z=value),
        _normal(value, 3.0, 2.0),
    )
