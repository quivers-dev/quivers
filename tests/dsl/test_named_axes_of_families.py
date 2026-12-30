"""A family's parameter over a named object keeps the object as its axis.

The sizes a family relates are solved as numbers, and an axis over an object
is that object wherever the family repeats it: in the draw, and in a
parameter no header declares. A class drawn over such an axis is an element
of the object.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.types import render_static

OBJECTS = """\
object Trial : Real 1
object State : {low, high}
"""

PROGRAMS = {
    "class": (
        "program p(w : Real[State]) : Trial -> State\n"
        "    let z <- sample Categorical(probs=w)\n"
        "    return z\n",
        {"w": "Real[State]"},
        "State",
    ),
    "vector": (
        "program p(c : Real[State, State]) : Trial -> Trial\n"
        "    let z <- sample MultivariateNormal(loc=m, covariance_matrix=c)\n"
        "    let o = z[State.low]\n"
        "    return o\n",
        {"m": "Real[State]"},
        "Real",
    ),
    "shared": (
        "program p(w : Real[State]) : Trial -> Trial\n"
        "    let z <- sample MultivariateNormal(loc=m, covariance_matrix=c)\n"
        "    let y <- sample MultivariateNormal(loc=w, covariance_matrix=c)\n"
        "    let o = z[State.low]\n"
        "    return o\n",
        {"m": "Real[State]", "c": "Real[State, State]"},
        "Real",
    ),
}


@pytest.mark.parametrize("name", list(PROGRAMS))
def test_a_family_keeps_the_object_its_parameters_range_over(name: str) -> None:
    program, inputs, result = PROGRAMS[name]
    module = loads(OBJECTS + program)
    (computation,) = [item for item in module.qiec.computations if item.name == "p"]
    types = {
        parameter.name: render_static(parameter.type)
        for parameter in computation.parameters
    }
    assert {key: types[key] for key in inputs} == inputs
    assert render_static(computation.type.result) == result


COUPLED = """\
object Trial : FinSet 1
object Item : {first, second, third, fourth, fifth, sixth}

distribution Triple[n : Nat, m : Nat, k : Nat](a : Real[Fin n], b : Real[Fin (m + k)], c : Real[Fin (n * m + k)]) : Real
    define log_density(y : Real) : Real !{} =
        return y * (sum(for i : Fin n. 1.0) + 10.0 * sum(for j : Fin m. 1.0) + 100.0 * sum(for l : Fin k. 1.0))

program seen(a : Real[AXIS], b : Real[Fin 5], c : Real[Fin 15], y : Real) : Trial -> Real 1
    observe y <- Triple(a=a, b=b, c=c)
    return y

export seen
"""


@pytest.mark.parametrize("axis", ["Item", "Fin 6"])
def test_an_axis_over_an_object_enters_the_joint_solve(axis: str) -> None:
    """``m + k = 5`` and ``6 m + k = 15`` give ``m = 2`` and ``k = 3``.

    Parameters
    ----------
    axis : str
        The axis of the parameter that fixes ``n = 6``.
    """
    items = ["first", "second", "third", "fourth", "fifth", "sixth"]
    entries = torch.zeros(6, dtype=torch.float64)
    a = (
        {
            "dims": ["Item"],
            "coords": {"Item": [f"Item.{item}" for item in items]},
            "data": entries,
        }
        if axis == "Item"
        else entries
    )
    data = {
        "a": a,
        "b": torch.zeros(5, dtype=torch.float64),
        "c": torch.zeros(15, dtype=torch.float64),
        "y": torch.tensor(1.0, dtype=torch.float64),
    }
    module = loads(COUPLED.replace("AXIS", axis))
    run = module.run("seen", data=data, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(6 + 10 * 2 + 100 * 3, abs=1e-12)
    model = module.morphism
    assert isinstance(model, MonadicProgram)
    compiled = model.log_joint(
        torch.zeros(1, 1, dtype=torch.float64), {**data, "a": entries}
    )
    assert float(compiled.sum()) == pytest.approx(6 + 10 * 2 + 100 * 3, abs=1e-12)


CLASSES = """\
object Class : FinSet 2
object Out : Real 1
program p(w : Real[Fin {classes}]) : Out -> Out
    marginalize z : Class <- Categorical(probs=w)
        observe y <- Normal(loc={loc}, scale=1.0)
    return y
export p
"""


def test_a_latent_with_another_number_of_classes_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(CLASSES.format(classes=3, loc="real(int(z))"))
    assert (
        "'Categorical' draws one of 3 classes here, and 'Class', which names "
        "them, has 2 elements"
    ) in str(refused.value)
    assert ":4:4:" in str(refused.value)
    loads(CLASSES.format(classes=2, loc="real(int(z))"))


@pytest.mark.parametrize("read", ["real(z)", "sqrt(z)"])
def test_a_builtin_on_numbers_names_the_position_of_an_element(read: str) -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(CLASSES.format(classes=2, loc=read))
    assert (
        "is not defined at (Fin 2); an element of Fin 2 is not a number, and its "
        "position is written `int(...)`"
    ) in str(refused.value)


def test_an_observed_class_declared_an_integer_is_refused_with_both_ways_out() -> None:
    source = (
        "object Out : Real 1\n"
        "program p(w : Real[Fin 2], c : Int) : Out -> Out\n"
        "    observe c <- Categorical(probs=w)\n"
        "    observe y <- Normal(loc=0.0, scale=1.0)\n"
        "    return y\n"
    )
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(source)
    assert (
        "so declare 'c' at Fin 2, or convert its positions with `from_int[Fin 2](c)`"
    ) in str(refused.value)
    loads(source.replace("c : Int", "c : Fin 2"))
