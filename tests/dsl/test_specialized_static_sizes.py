"""A size solved at binding reaches every position a program writes it in.

A program's ``Nat`` binder or ``FinSet`` parameter is a static size. Binding a
model gives it a value, from the shapes of the data or from the caller, and
the program then stands for its instance at that size. The size may be written
as a comprehension's axis, in an annotation, in arithmetic, as a value, as the
static argument of another program, and in what the program returns.

Each expected value is computed here with ``torch``, and both runtimes are
held to it: the machine takes the size as a static argument, the compiled
runtime the specialized program.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal

from quivers.dsl.ast_nodes import ProgramDecl, QiecIndexBinder
from quivers.dsl.compiler import CompileError
from quivers.dsl.parser import parse
from quivers.dsl.program_templates import specialize_program
from quivers.modeling import Model
from quivers.qiec import NAT, IndexLiteral
from quivers.qiec.program_runtime import run_program

type _Datum = float | torch.Tensor

_TOLERANCE = 1e-12
_S = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
_X = torch.tensor([0.3, -0.2, 1.0], dtype=torch.float64)
_HEAD = "object Item : FinSet 2\n"


def _normal(value: torch.Tensor, loc: torch.Tensor) -> float:
    return Normal(loc, 1.0).log_prob(value).sum().item()


_CASES: dict[
    str,
    tuple[str, dict[str, _Datum], dict[str, int], dict[str, torch.Tensor], float],
] = {
    "tabulation": (
        """\
program p[n : Nat](s : Real) : Item -> Real n
    let m = for i : Fin n. s
    let x : n <- sample Normal(loc=m, scale=1.0)
    return x
""",
        {"s": 1.5},
        {"n": 3},
        {"x": _X},
        _normal(_X, torch.full((3,), 1.5, dtype=torch.float64)),
    ),
    "size-from-the-data": (
        """\
program p[n : Nat](s : Real[Fin n]) : Item -> Real n
    let m = for i : Fin n. 2.0 * s[i]
    let x : n <- sample Normal(loc=m, scale=1.0)
    return x
""",
        {"s": _S},
        {},
        {"x": _X},
        _normal(_X, 2.0 * _S),
    ),
    "annotation-and-value": (
        """\
program p[n : Nat](s : Real[Fin n]) : Item -> Real 1
    let total = (sum(for i : Fin n. s[i]) : Real)
    score evidence = total * real(n)
    return total
""",
        {"s": _S},
        {},
        {},
        3 * _S.sum().item(),
    ),
    "arithmetic": (
        """\
program p[n : Nat](s : Real) : Item -> Real 1
    let total = sum(for i : Fin (n + 1). s)
    score evidence = total
    return total
""",
        {"s": 1.5},
        {"n": 3},
        {},
        4 * 1.5,
    ),
    "zero": (
        """\
program p[n : Nat](s : Real) : Item -> Real 1
    let total = sum(for i : Fin n. s)
    score evidence = total + 1.0
    return total
""",
        {"s": 1.5},
        {"n": 0},
        {},
        1.0,
    ),
    "finite-set-parameter": (
        """\
program p[A : FinSet](s : Real[Fin A]) : Item -> Real 1
    let total = sum(for i : Fin A. s[i] * s[i])
    score evidence = total
    return total
""",
        {"s": _S},
        {},
        {},
        (_S * _S).sum().item(),
    ),
    "marginalized-body": (
        """\
program p[n : Nat](w : Real[Fin n], y : Real) : Item -> Real 1
    marginalize a <- Categorical(logits=w)
        let row = for i : Fin n. 3.0 * w[i]
        observe y <- Normal(loc=row[a], scale=1.0)
    return 0.0
""",
        {"w": _S, "y": 0.5},
        {},
        {},
        torch.logsumexp(
            torch.log_softmax(_S, 0)
            + Normal(3.0 * _S, 1.0).log_prob(torch.tensor(0.5, dtype=torch.float64)),
            0,
        ).item(),
    ),
    "passed-on": (
        """\
program inner[m : Nat](s : Real) : Item -> Real 1
    let t = sum(for i : Fin m. s)
    score evidence = t
    return t

program p[n : Nat](s : Real) : Item -> Real 1
    let u <- program inner[n](s)
    let v <- program inner[n + 1](s)
    return u + v
""",
        {"s": 1.5},
        {"n": 3},
        {},
        (3 + 4) * 1.5,
    ),
}


@pytest.mark.parametrize("name", _CASES)
def test_a_solved_size_reaches_every_position(name: str) -> None:
    source, data, sizes, sites, expected = _CASES[name]
    model = Model(_HEAD + source, entry="p")
    static = tuple(IndexLiteral(value=size, sort=NAT) for size in sizes.values())
    run = run_program(
        model.checked_module, "p", data=data, sites=sites, static_arguments=static
    )
    assert run.log_joint.item() == pytest.approx(expected, abs=_TOLERANCE)
    bound = model.bind(data, parameters=sizes or None)
    scored = bound.program.log_joint(bound.input, {**bound.tensor_data(), **sites})
    assert scored.sum().item() == pytest.approx(expected, abs=_TOLERANCE)


_TERMINAL = """\
family Box : Type
    constructor Hold : Real -> Box

define held(x : Real) : Box !{} =
    return Hold(x)

program p[n : Nat](s : Real) : Item -> Real 1
    let y <- sample Normal(loc=0.0, scale=1.0)
    let b <- held(y)
    case b
        Hold(v) =>
            return v + real(n) + sum(for i : Fin n. s)
"""


def test_a_final_case_reads_the_size_and_ranges_over_it() -> None:
    model = Model(_HEAD + _TERMINAL, entry="p")
    y = torch.tensor(0.3, dtype=torch.float64)
    static = (IndexLiteral(value=3, sort=NAT),)
    data: dict[str, _Datum] = {"s": torch.tensor(0.2, dtype=torch.float64)}
    run = run_program(
        model.checked_module, "p", data=data, sites={"y": y}, static_arguments=static
    )
    assert run.value.item() == pytest.approx(3.9, abs=_TOLERANCE)
    bound = model.bind(data, parameters={"n": 3})
    values = {**bound.tensor_data(), "y": y}
    assert bound.program.log_joint(bound.input, values).sum().item() == pytest.approx(
        _normal(y, torch.zeros(())), abs=_TOLERANCE
    )
    returned = bound.program.rsample(bound.input, observations=values)
    assert returned.item() == pytest.approx(3.9, abs=_TOLERANCE)


_CALLERS = {
    "a computation": """\
define run() : Real[Fin 2] !{random} =
    law[2](1.0)
""",
    "a computation over its own size": """\
define run[m : Nat]() : Real[Fin m] !{random} =
    law[m](1.0)
""",
    "a binding of a computation": """\
define run() : Real[Fin 2] !{random} =
    let drawn <- law[2](1.0)
    return drawn
""",
    "a program": """\
program run(s : Real) : Item -> Real 2
    let drawn <- law[2](s)
    return drawn
""",
}


@pytest.mark.parametrize("caller", _CALLERS)
def test_a_caller_keeps_the_size_it_passes(caller: str) -> None:
    law = """\
program law[n : Nat](s : Real) : Item -> Real n
    let m = for i : Fin n. s
    let x : n <- sample Normal(loc=m, scale=1.0)
    return x

"""
    model = Model(_HEAD + law + _CALLERS[caller], entry="law")
    bound = model.bind(
        {"s": torch.tensor(1.5, dtype=torch.float64)}, parameters={"n": 3}
    )
    scored = bound.program.log_joint(bound.input, {**bound.tensor_data(), "x": _X})
    expected = _normal(_X, torch.full((3,), 1.5, dtype=torch.float64))
    assert scored.sum().item() == pytest.approx(expected, abs=_TOLERANCE)


def test_a_called_program_may_run_a_scan_declared_before_it() -> None:
    """The caller's instance reads what the module declares ahead of the program."""
    source = """\
program step(k, before) : Item * Item -> Item
    marginalize now : Item <- Categorical(logits=moves[before])
        observe seen <- Normal(loc=means[now], scale=1.0)
    return now

define chain = scan(step, init=start)

program law[n : Nat](start : Real[Fin 2], moves : Real[Fin 2, Fin 2], means : Real[Fin 2], s : Real) : Item -> Real 1
    let path <- apply chain [moves, means, start]
    score evidence = sum(for i : Fin n. s)
    return evidence

define again(start : Real[Fin 2], moves : Real[Fin 2, Fin 2], means : Real[Fin 2], seen : Real[Fin 2]) : Real !{score} =
    let items = for k : Fin 2. k
    let mass <- law[2, 2](items, start, moves, means, 1.0, seen)
    return mass
"""
    start = torch.tensor([0.4, 0.6], dtype=torch.float64)
    moves = torch.tensor([[0.2, -0.3], [0.5, 0.1]], dtype=torch.float64)
    means = torch.tensor([-0.5, 1.0], dtype=torch.float64)
    seen = torch.tensor([0.3, 0.7], dtype=torch.float64)
    weights = start
    for value in seen:
        weights = (weights @ torch.softmax(moves, -1)) * torch.exp(
            Normal(means, 1.0).log_prob(value)
        )
    expected = weights.sum().log().item() + 3 * 0.25
    bound = Model(_HEAD + source, entry="law").bind(
        {
            "start": start,
            "moves": moves,
            "means": means,
            "seen": seen,
            "s": torch.tensor(0.25, dtype=torch.float64),
        },
        parameters={"n": 3},
        input=torch.tensor([[0, 1]]),
    )
    scored = bound.program.log_joint(bound.input, bound.tensor_data())
    assert scored.sum().item() == pytest.approx(expected, abs=_TOLERANCE)


def test_an_annotation_by_a_real_space_of_the_size_is_refused() -> None:
    """The compiled runtime takes a draw's annotation for a plate.

    The machine reads ``x : Real n`` as the type of the drawn vector and
    scores the program.
    """
    source = """\
program p[n : Nat](s : Real) : Item -> Real n
    let m = for i : Fin n. s
    let x : Real n <- sample Normal(loc=m, scale=1.0)
    return x
"""
    model = Model(_HEAD + source, entry="p")
    data: dict[str, _Datum] = {"s": 1.5}
    static = (IndexLiteral(value=3, sort=NAT),)
    run = run_program(
        model.checked_module, "p", data=data, sites={"x": _X}, static_arguments=static
    )
    expected = _normal(_X, torch.full((3,), 1.5, dtype=torch.float64))
    assert run.log_joint.item() == pytest.approx(expected, abs=_TOLERANCE)
    with pytest.raises(CompileError, match="resolves to the continuous space"):
        model.bind(data, parameters={"n": 3})


def test_specializing_one_size_keeps_the_others() -> None:
    (program,) = (
        item
        for item in parse(
            _HEAD
            + """\
program p[n : Nat, k : Nat](s : Real[Fin n, Fin k]) : Item -> Real k
    let m = for i : Fin k. sum(for j : Fin n. s[j, i])
    return m
"""
        ).statements
        if isinstance(item, ProgramDecl)
    )
    partial = specialize_program(program, {"n": 3}, {})
    assert [binder.name for binder in partial.binders] == ["k"]
    assert all(isinstance(binder, QiecIndexBinder) for binder in partial.binders)
    whole = specialize_program(partial, {"k": 2}, {})
    assert whole == specialize_program(program, {"n": 3, "k": 2}, {})
    assert whole.binders == ()
