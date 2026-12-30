"""A name missing when a program runs is reported at the binding that reads it.

A call of a computation becomes several steps, named for what the computation
binds. The reader wrote only the binding of the call, so that is the name a
refusal gives.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.compiler import CompileError

_SOURCE = """object One : FinSet 1
object Line : Real 1

define inner(x : Real, scale : Real) : Real !{} =
    let doubled = 2.0 * x
    return exp(doubled) * scale

define outer(xs : Real[Fin 3], scale : Real) : Real !{} =
    let entries <- traverse(xs, (entry -> inner(entry, scale)))
    let summed = sum(entries)
    return summed * summed

program p : One -> Line
    let shift = 0.5
    let total <- outer(values, shift)
    let z <- sample Normal(loc=total, scale=1.0)
    return z

export p
"""

_TUTORIAL = Path("docs/tutorials/qvr/source/finite-grid-bayes.qvr")


def test_a_refusal_in_a_call_names_the_binding_of_the_call() -> None:
    model = loads(_SOURCE).morphism
    with pytest.raises(CompileError) as refused:
        model.log_joint(torch.zeros(1, 1), {"z": torch.zeros(1)})
    assert str(refused.value).startswith(
        "line 15, col 4: let 'total': undefined variable 'values'"
    )


def test_a_refusal_in_nested_traversals_names_the_binding_of_the_call() -> None:
    model = loads(_TUTORIAL.read_text()).morphism
    with pytest.raises(CompileError) as refused:
        model.log_joint(torch.zeros(1, 1), {})
    assert str(refused.value).startswith(
        "line 28, col 4: let 'posterior': undefined variable 'observations'"
    )
