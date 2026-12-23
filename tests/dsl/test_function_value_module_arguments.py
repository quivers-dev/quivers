"""A call with static arguments inside a function value passes modules on.

``f[n](S, x)`` written as a function value's body is a call of the
computation ``f`` with module parameters, as ``let y <- f[n](S, x)`` is: the
module argument is matched against the parameter's signature and the call
becomes a call of ``f``'s instance at that module. A module named anywhere
else in a value is still refused.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.modules import ModuleError

STEP = """\
signature Step
    define step(x : Real) : Real !{}

signature Other
    define other(x : Real) : Real !{}

module Inc : Step
    export define step(x : Real) : Real !{} =
        return x + 1.0

module Elsewhere : Other
    export define other(x : Real) : Real !{} =
        return x

define apply[K : Nat](module S : Step, x : Real) : Real !{} =
    let y <- S.step(x)
    return sum(for i : Fin K. y)
"""

EACH = """
define each[n : Nat](module S : Step, xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, x -> apply[n](S, x))
    return ys

define run() : Real[Fin 2] !{} =
    each[2](Inc, [1.0, 2.0])
"""


def test_a_module_parameter_reaches_the_instance_through_a_function_value() -> None:
    program = loads(STEP + EACH)
    value = program.run("run").value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [4.0, 6.0]


def test_a_module_passed_into_a_function_value_is_matched() -> None:
    source = STEP + EACH.replace(
        "define run() : Real[Fin 2] !{} =\n    each[2](Inc, [1.0, 2.0])",
        "define run() : Real[Fin 2] !{} =\n"
        "    let ys <- traverse([1.0, 2.0], x -> apply[2](Elsewhere, x))\n"
        "    return ys",
    )
    with pytest.raises(ModuleError) as caught:
        loads(source)
    assert caught.value.code == "signature-mismatch"
    assert caught.value.diagnostic.message == (
        "module main.Elsewhere does not match signature main.Step of parameter S: "
        "it exports no computation 'step'"
    )
    line = caught.value.diagnostic.location.line
    assert "x -> apply[2](Elsewhere, x)" in source.splitlines()[line - 1]


def test_a_module_used_as_a_value_in_a_function_value_is_refused() -> None:
    source = STEP + (
        "\ndefine bad(xs : Real[Fin 2]) : Real[Fin 2] !{} =\n"
        "    let ys <- traverse(xs, x -> Inc)\n"
        "    return ys\n"
    )
    with pytest.raises(ModuleError) as caught:
        loads(source)
    assert caught.value.code == "module-application"
    assert caught.value.diagnostic.message == (
        "main.Inc is a module, which only a module parameter of a computation takes"
    )


FOLDED = """
define folded[n : Nat](module S : Step, xs : Real[Fin n]) : Real !{} =
    return fold(xs, 0.0, acc -> x -> apply[n](S, acc + x))

define mapped[n : Nat](module S : Step, xs : Real[Fin n]) : Real[Fin n] !{} =
    return map(xs, x -> apply[n](S, x))

define run_fold() : Real !{} =
    folded[2](Inc, [1.0, 2.0])

define run_map() : Real[Fin 2] !{} =
    mapped[2](Inc, [1.0, 2.0])
"""


@pytest.mark.parametrize(
    ("entry", "expected"),
    [("run_fold", 14.0), ("run_map", [4.0, 6.0])],
    ids=["fold", "map"],
)
def test_fold_and_map_pass_a_module_on_through_a_function_value(
    entry: str, expected: float | list[float]
) -> None:
    # apply[2] doubles its step: fold gives 2 * ((2 * (0 + 1 + 1)) + 2 + 1).
    value = loads(STEP + FOLDED).run(entry).value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == expected
