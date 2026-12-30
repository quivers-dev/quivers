"""A program runs whatever the number of its steps.

A traversal in a program that runs on the reference machine adds the same
steps for each of its positions. The steps of one role and one interface are
served by one handler, so the handlers a run installs do not grow with them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Hashable, Iterator, Mapping

import pytest
import torch

from quivers._values import HeldValue
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects.base import Installation, handle_chain
from quivers.effects.interpreter import host_value
from quivers.effects.program_module import program_kernel
from quivers.inference.trace import trace
from quivers.qiec import scope
from quivers.qiec._models import _shape_predicate
from quivers.qiec.builtins import (
    RANDOM,
    RANDOM_SAMPLE,
    TraceRecorder,
    trace_handler,
)
from quivers.qiec.module import validate_module
from quivers.qiec.terms import Computation, Value
from quivers.transpile import _pure_calls

WEIGHED = """\
import std.weights as weights
object Fixation : FinSet 1

program fixation[Location : Nat](
    law : Sampleable[Real], logits : Real[Fin Location],
    selected : Fin Location, duration : Real, status : Int, upper : Real,
) : Fixation -> Int
    observe selected <- Categorical(logits=logits)
    observe duration <- law [cens=status, cens_upper=upper]
    let point = 0
    return point

define weighed[Location : Nat](
    law : Sampleable[Real], logits : Real[Fin Location],
    selected : Int, time : Real, code : Int, upper : Real,
) : Int * LogWeight !{} =
    handle score with weights.weigh in
        fixation[Location](law, logits, from_int[Fin Location](selected), time, code, upper)

define one(mu : Real, sigma : Real, logits : Real[Fin 3], selected : Int, time : Real) : Real !{} =
    let run <- weighed[3](LogNormal(loc=mu, scale=sigma), logits, selected, time, 0, 0.0)
    return weight_value(run[1])

"""
"""A law handed to a program whose weight a handler returns."""

DIRECT = """\
object Fixation : FinSet 1

define one(mu : Real, sigma : Real, logits : Real[Fin 3], selected : Int, time : Real) : Real !{} =
    let error = (time - mu) / sigma
    return logits[selected] - 0.5 * error * error

"""
"""A contribution written out, which is no density."""

USED = """\
define rows(mu : Real, sigma : Real, logits : Real[Fin 3], selected : Int[Fin {n}], time : Real[Fin {n}]) : Real !{{}} =
    let positions = for r : Fin {n}. int(r)
    let scores <- traverse(positions, r -> one(mu, sigma, logits, selected[r], time[r]))
    return sum(scores)

program used(mu : Real, sigma : Real, logits : Real[Fin 3], selected : Int[Fin {n}], time : Real[Fin {n}]) : Fixation -> Int
    let total <- rows(mu, sigma, logits, selected, time)
    score s = total
    let point = 0
    return point

export used
"""


GIVEN = ("logits", "mu", "selected", "sigma", "time")
"""What a run of `used` is given, sorted."""


def _program(source: str, rows: int) -> MonadicProgram:
    program = loads(source + USED.format(n=rows)).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _weighed(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    logits: torch.Tensor,
    selected: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    law = torch.distributions.LogNormal(mu, sigma)
    return torch.log_softmax(logits, 0)[selected].sum() + law.log_prob(time).sum()


def _direct(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    logits: torch.Tensor,
    selected: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    return (logits[selected] - 0.5 * ((time - mu) / sigma) ** 2).sum()


@pytest.mark.parametrize(
    ("source", "rows", "closed"),
    [(WEIGHED, 2, _weighed), (WEIGHED, 300, _weighed), (DIRECT, 300, _direct)],
)
def test_a_program_that_scores_rows_runs(
    source: str, rows: int, closed: Callable[..., torch.Tensor]
) -> None:
    """The rows differ, so a step served as another row's changes the value."""
    program = _program(source, rows)
    generator = torch.Generator().manual_seed(7)
    selected = torch.randint(0, 3, (rows,), generator=generator)
    time = torch.rand(rows, generator=generator, dtype=torch.float64) + 0.5
    parameters = {
        "mu": torch.tensor(0.2, dtype=torch.float64, requires_grad=True),
        "sigma": torch.tensor(0.5, dtype=torch.float64, requires_grad=True),
        "logits": torch.tensor(
            [0.1, 0.2, 0.3], dtype=torch.float64, requires_grad=True
        ),
    }
    x = torch.zeros(1, 1, dtype=torch.float64)
    given = {**parameters, "selected": selected, "time": time}
    joint = trace(program, x, given).log_joint
    assert joint is not None
    result = joint.sum()
    expected = closed(**parameters, selected=selected, time=time)
    torch.testing.assert_close(result, expected)
    compiled = program.log_joint(x, {**given})
    torch.testing.assert_close(compiled.sum(), expected)
    leaves = list(parameters.values())
    for actual, wanted in zip(
        torch.autograd.grad(result, leaves),
        torch.autograd.grad(expected, leaves),
        strict=True,
    ):
        torch.testing.assert_close(actual, wanted)


def test_the_handlers_of_a_run_do_not_grow_with_its_rows() -> None:
    """Eight rows add steps to four, and no instance for a handler to serve."""
    short, long = (program_kernel(_program(WEIGHED, rows), GIVEN) for rows in (4, 8))
    assert len(long.steps) > len(short.steps)
    assert len(long.module.instances) == len(short.module.instances)
    addresses = {step.address for step in long.steps}
    assert len(addresses) == len(long.steps)


def test_a_run_reads_its_scope_no_more_often_than_it_has_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame keeps the names bound before it, and no record visits them all."""
    visited = 0
    original = scope._leaves

    def counted(node: scope._Node) -> Iterator[scope._Leaf]:
        nonlocal visited
        for leaf in original(node):
            visited += 1
            yield leaf

    monkeypatch.setattr(scope, "_leaves", counted)
    totals = []
    for rows in (10, 20):
        program = _program(DIRECT, rows)
        data = {
            "mu": torch.tensor(0.2, dtype=torch.float64),
            "sigma": torch.tensor(0.5, dtype=torch.float64),
            "logits": torch.zeros(3, dtype=torch.float64),
            "selected": torch.zeros(rows, dtype=torch.long),
            "time": torch.ones(rows, dtype=torch.float64),
        }
        visited = 0
        trace(program, torch.zeros(1, 1, dtype=torch.float64), data)
        totals.append(visited)
    assert totals[1] <= 2 * totals[0] + 10


def test_a_scope_knows_the_types_of_its_keys() -> None:
    """Every way to bind a key records its type, and other scopes keep theirs."""
    empty: scope.Scope[Hashable, int] = scope.Scope()
    named = empty.bind("a", 1)
    both = named.extend([(1, 2), ("b", 3)])
    assert empty.key_types == frozenset()
    assert named.key_types == {str}
    assert both.key_types == {str, int} == scope.Scope(both).key_types
    assert {type(key) for key in both} == both.key_types


def test_a_record_refuses_a_scope_with_a_key_of_another_type() -> None:
    """The types a scope records decide what a field of a mapping admits."""
    fits = _shape_predicate(Mapping[str, HeldValue])
    assert fits(scope.Scope({"a": 1}))
    assert not fits(scope.Scope({"a": 1, 2: 1}))


def test_the_names_read_to_inline_the_rows_grow_with_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Twice the rows read twice the names, and not what the rows before bound."""
    read: list[int] = []
    original = _pure_calls._bound_names

    def counted(term: Computation | Value) -> set[str]:
        names = original(term)
        read.append(len(names))
        return names

    monkeypatch.setattr(_pure_calls, "_bound_names", counted)
    totals = []
    for rows in (10, 20):
        read.clear()
        _program(DIRECT, rows)
        totals.append(sum(read))
    assert 0 < totals[1] <= 2 * totals[0]


def test_many_handlers_around_one_computation_are_checked() -> None:
    """Handlers installed directly inside each other are checked in a loop."""
    program = loads(
        "object One : FinSet 1\n\n"
        "program drawn : One -> Real 1\n"
        "    let z : One <- sample Normal(loc=0.0, scale=1.0)\n"
        "    return z\n\n"
        "export drawn\n"
    ).morphism
    assert isinstance(program, MonadicProgram)
    kernel = program_kernel(program)
    observer = Installation(
        instance=kernel.random,
        runtime=trace_handler(
            RANDOM,
            (RANDOM_SAMPLE,),
            TraceRecorder(),
            validators={RANDOM_SAMPLE: host_value},
            answer_type=kernel.result_type,
        ),
    )
    (entry,) = kernel.module.computations
    around = 2 * sys.getrecursionlimit()
    validate_module(
        kernel.module.with_(
            handlers=(observer.runtime.definition,),
            computations=(
                entry.with_(body=handle_chain([observer] * around, entry.body)),
            ),
        )
    )
