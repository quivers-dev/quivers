"""Notations with many productions load, and print with the parentheses the
precedence relations require.

Each notation gives one infix production to each binary constructor of a
signature. The expected text is computed here from the relations the source
states, apart from the compiler's precedence table.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from functools import cache
from typing import Literal

import pytest

from quivers.dsl import parse
from quivers.dsl.notation import show
from quivers.dsl.notation.elaborate import notation_program, quote
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.structural.families import signature_families
from quivers.structural.signature import Term

type Order = Literal["unrelated", "chain", "forks"]

_ASSOCIATIONS = ("left", "right", "none")
_SAMPLED = 250


def _tighter(order: Order, inner: int, outer: int) -> bool:
    """Whether production ``inner`` binds tighter than ``outer``."""
    if order == "unrelated":
        return False
    if order == "chain":
        return inner < outer
    return inner < outer and inner % 3 == outer % 3


def _source(width: int, order: Order) -> str:
    """A signature of ``width`` binary constructors and its notation."""
    operators = "".join(f"        Op{i} : Tree, Tree -> Tree\n" for i in range(width))
    productions = "".join(
        f'    p{i} : a " o{i} " b [assoc={_ASSOCIATIONS[i % 3]}] => Op{i}(a, b)\n'
        for i in range(width)
    )
    step = {"unrelated": width, "chain": 1, "forks": 3}[order]
    relations = "".join(f"    p{i} > p{i + step}\n" for i in range(width - step))
    return (
        "syntax Trees\n    sorts\n        Tree : object\n    constructors\n"
        f"        Leaf : Tree\n{operators}\n"
        f'notation Wide for Trees\n    leaf : "leaf" => Leaf\n{productions}{relations}\n'
        "open notation Wide\n"
    )


@cache
def _module(width: int, order: Order) -> QiecModule:
    return lower_qvr_to_qiec(parse(_source(width, order)), module_name="wide")


def _expected(order: Order, term: Term) -> str:
    """The text of a term, from the relations alone."""

    def written(node: Term, bare: Callable[[int], bool]) -> str:
        if node.op == "Leaf":
            return "leaf"
        own = int(node.op.removeprefix("Op"))
        left, right = node.args
        assert isinstance(left, Term) and isinstance(right, Term)

        def beside(side: str) -> Callable[[int], bool]:
            return lambda child: (
                _tighter(order, child, own)
                or (child == own and _ASSOCIATIONS[own % 3] == side)
            )

        text = (
            f"{written(left, beside('left'))} o{own} {written(right, beside('right'))}"
        )
        return text if bare(own) else f"({text})"

    return written(term, lambda _: True)


def _pairs(width: int) -> list[Term]:
    """Every production as each operand of every production."""
    leaf = Term(op="Leaf", args=())
    found: list[Term] = []
    for outer in range(width):
        for inner in range(width):
            child = Term(op=f"Op{inner}", args=(leaf, leaf))
            found.append(Term(op=f"Op{outer}", args=(child, leaf)))
            found.append(Term(op=f"Op{outer}", args=(leaf, child)))
    return found


def _random_tree(rng: random.Random, width: int, depth: int) -> Term:
    if depth == 0:
        return Term(op="Leaf", args=())
    return Term(
        op=f"Op{rng.randrange(width)}",
        args=(
            _random_tree(rng, width, depth - 1),
            _random_tree(rng, width, rng.randrange(depth)),
        ),
    )


@pytest.mark.parametrize("order", ["unrelated", "chain", "forks"])
@pytest.mark.parametrize("width", [2, 13, 40])
def test_a_wide_notation_prints_the_parentheses_its_relations_require(
    width: int, order: Order
) -> None:
    rng = random.Random(width)
    pairs = _pairs(width)
    terms = pairs if len(pairs) <= _SAMPLED else rng.sample(pairs, _SAMPLED)
    terms = [*terms, *(_random_tree(rng, width, 4) for _ in range(10))]
    program = notation_program(parse(_source(width, order)).statements, file="w.qvr")
    families = signature_families(program.syntaxes["Trees"].signature, "wide")
    module = _module(width, order)
    for term in terms:
        argument = families.value(term, "Tree")
        shown = run_named(module, "Trees.Tree.show", (argument,)).value
        assert shown == _expected(order, term)
    assert quote(program, ("Wide",), _expected(order, terms[-1])).term() == terms[-1]


@pytest.mark.parametrize("order", ["unrelated", "chain", "forks"])
def test_the_printers_nesting_does_not_grow_with_the_productions(order: Order) -> None:
    """The deepest line of the generated source is as deep at 40 as at 4."""

    def deepest(width: int) -> tuple[int, int]:
        parsed = parse(_source(width, order))
        program = notation_program(parsed.statements, file="w.qvr")
        table = program.table(("Wide",), file="w.qvr", line=0, col=0)
        lines = show._Generator(table).source().splitlines()
        return (
            max(len(line) - len(line.lstrip()) for line in lines),
            max(line.count(" || ") + line.count(" && ") for line in lines),
        )

    assert deepest(4) == deepest(40)
