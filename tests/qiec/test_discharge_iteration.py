"""A handled computation that iterates stays undischarged, not unloadable.

Discharge rewrites a handled computation by running its clauses
symbolically. A ``traverse`` that resumes once per element, or a ``fold``
whose steps perform, would have to be unrolled, so discharge records an
``iteration`` obstacle and the computation keeps its handler for the
reference machine. Loading a module whose program calls a computation
inlines the call through discharge, and gives the value ``qvr test`` gives.
"""

from __future__ import annotations

import torch

from quivers.dsl import loads
from quivers.qiec import run_named
from quivers.qiec.discharge import discharge_module

_SOURCE = """\
effect Chance
    flip : Real -> Bool
    pick[n : Nat] : Real[Fin n] -> Int

instance chance : Chance

handler expectation for Chance : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    flip(p : Real) resumes omega =>
        let yes <- resume(true)
        let no <- resume(false)
        return p * yes + (1.0 - p) * no
    pick[n : Nat](weights : Real[Fin n]) resumes omega =>
        let answers <- traverse(for i : Fin n. int(i), i -> resume(i))
        return matmul(weights, answers)

define picked() : Real !{chance} =
    let i <- perform chance.pick[3]([0.2, 0.3, 0.5])
    return select(i == 2, 1.0, 0.0)

define pick_mean() : Real !{} =
    handle chance with expectation in
        picked()

define heads(count : Int, step : Int) : Int !{chance} =
    let up <- perform chance.flip(0.25)
    return count + select(up, 1, 0)

define flips() : Real !{chance} =
    let total <- fold(for q : Fin 2. int(q), 0, count -> q -> heads(count, q))
    return select(total == 2, 1.0, 0.0)

define flip_mean() : Real !{} =
    handle chance with expectation in
        flips()

object Trial : FinSet 1

define centre(shift : Real) : Real !{} =
    return shift + 1.0

object Values : Real 1

program constant(y : Real) : Trial -> Values
    let m <- centre(0.0)
    observe y <- Normal(loc=m, scale=1.0)
    return y
"""


def test_a_module_whose_handlers_iterate_loads_and_runs() -> None:
    program = loads(_SOURCE)
    module = program.qiec
    assert module is not None
    pick = run_named(module, "pick_mean", ()).value
    flip = run_named(module, "flip_mean", ()).value
    assert isinstance(pick, torch.Tensor) and isinstance(flip, torch.Tensor)
    assert abs(float(pick) - 0.5) < 1e-6
    assert abs(float(flip) - 0.25 * 0.25) < 1e-6


def test_an_iterating_clause_is_an_iteration_obstacle() -> None:
    module = loads(_SOURCE).qiec
    assert module is not None
    discharged = discharge_module(module)
    for name in ("pick_mean", "flip_mean"):
        obstacle = discharged.obstacle(name)
        assert obstacle is not None, name
        assert obstacle.kind == "iteration"
