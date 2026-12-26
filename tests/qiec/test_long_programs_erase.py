"""The erasure reads a program of any length and an expression of any depth.

A program is one bind per step, each inside the last, and an expression nests
one application per operator. A traversal that took a stack frame per level
would fail on either.
"""

from __future__ import annotations

import sys

from quivers.qiec.erasure import (
    ERASURE_ORIGIN,
    Erasure,
    FiniteLayout,
    ModuleFamilies,
    erase_axes,
)
from quivers.qiec.primitives import primitive
from quivers.qiec.terms import (
    Bind,
    Computation,
    LiteralValue,
    Local,
    Ordinal,
    PrimitiveApplication,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import INT, TypeExpr
from tests.dsl.meta._support import compile_source

COIN = """\
family Coin : Type
    constructor Heads : Coin
    constructor Tails : Coin

define flip(c : Coin) : Coin !{} =
    return c
"""


def _long(type_: TypeExpr, first: Computation) -> tuple[Computation, int]:
    """A run of binds of a type, longer than the interpreter's stack."""
    steps = 2 * sys.getrecursionlimit()
    last = Local(name="x0", type=type_)
    result: Computation = Return(value=Var(local=last))
    for _ in range(steps):
        result = Bind(binder=last, first=first, then=result)
    return result, steps


def _length(run: Computation) -> int:
    """How many binds a run has."""
    count = 0
    while isinstance(run, Bind):
        count += 1
        run = run.then
    return count


def test_a_long_program_with_nothing_to_erase_is_returned_itself() -> None:
    program, _ = _long(INT, Return(value=LiteralValue(value=1, type=INT)))
    assert erase_axes(program) is program


def test_every_step_of_a_long_program_is_erased() -> None:
    module = compile_source(COIN)
    (flip,) = [item for item in module.computations if item.name.endswith("flip")]
    coin = flip.parameters[0]
    program, steps = _long(coin.type, Return(value=Var(local=coin)))
    erased = Erasure(FiniteLayout(ModuleFamilies(module))).erase(program)
    assert _length(erased) == steps
    while isinstance(erased, Bind):
        assert erased.binder.type == INT
        erased = erased.then


def _nested(core: Value) -> tuple[Value, int]:
    """An integer expression nested past the interpreter's stack."""
    depth = 2 * sys.getrecursionlimit()
    add = primitive("add_int")
    result = core
    for _ in range(depth):
        result = PrimitiveApplication(
            primitive=add.id,
            name=add.name,
            arguments=(result, LiteralValue(value=1, type=INT)),
            result_type=INT,
            origin=ERASURE_ORIGIN,
        )
    return result, depth


def test_a_deep_expression_with_nothing_to_erase_is_returned_itself() -> None:
    expression, _ = _nested(LiteralValue(value=1, type=INT))
    assert erase_axes(expression) is expression


def test_a_deep_expression_is_erased_at_its_innermost_term() -> None:
    module = compile_source(COIN)
    (flip,) = [item for item in module.computations if item.name.endswith("flip")]
    coin = flip.parameters[0]
    expression, depth = _nested(
        Ordinal(value=Var(local=coin), axis=coin.type, result_type=INT)
    )
    erased = Erasure(FiniteLayout(ModuleFamilies(module))).erase(expression)
    for _ in range(depth):
        assert isinstance(erased, PrimitiveApplication)
        erased = erased.arguments[0]
    assert erased == Var(local=Local(name=coin.name, type=INT))
