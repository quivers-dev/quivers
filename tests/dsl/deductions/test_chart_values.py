"""A deduction's chart against rounds recomputed outside the engine.

The reference (`tests.dsl.deductions._chart_cases.rounds`) recomputes every
rule over the whole chart on Python numbers. Weights in `Boolean` and
`Counting` are compared exactly. The others are sums and products of at most
a few thousand terms in ``float64``, taken in another order than the
reference takes them, so they are compared to a relative ``1e-12``, some
thousands of units in the last place.
"""

import math
import random
from collections.abc import Sequence

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import loads
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import (
    RuntimeConfiguration,
    RuntimeSelection,
    host_entries,
    run_named,
)
from quivers.qiec.kinds import NAT
from quivers.qiec.module import QiecModule, reached_handlers
from quivers.qiec.program_runtime import (
    PARAMS_HANDLER,
    _deduction_wrapper,
    foreign_handler_configuration,
    run_deduction,
)
from quivers.qiec.types import IndexLiteral
from tests.dsl.deductions._chart_cases import (
    ALGEBRAS,
    JOINING,
    SHAPES,
    Algebra,
    Number,
    Occurrence,
    Shape,
    Term,
    axioms,
    rounds,
    source,
)

CASES = [
    pytest.param(shape, algebra, id=f"{shape.name}-{algebra.name}")
    for shape in SHAPES
    for algebra in ALGEBRAS
]
SEEDS = range(4)


class Drawn:
    """One seeded input of a shape: a sentence, facts and learned weights.

    Parameters
    ----------
    shape : Shape
        The rule system.
    algebra : Algebra
        The semiring.
    seed : int
        The seed. The first four seeds cover every length up to the
        shape's longest between them.
    """

    def __init__(self, shape: Shape, algebra: Algebra, seed: int) -> None:
        draw = random.Random(f"{shape.name}-{seed}")
        length = max(1, shape.longest - seed)
        letters = sorted({word for word, _, _ in shape.lexicon})
        self.tokens = tuple(draw.choice(letters) for _ in range(length))
        self.facts: tuple[Occurrence, ...] = tuple(
            (item, algebra.draw(draw)) for item in shape.facts(draw, length)
        )
        keys = {key for _, _, key in shape.lexicon if key is not None}
        for rule in shape.rules:
            keys.update(rule.keys)
        self.parameters: dict[str, float] = (
            {key: draw.uniform(-2.0, 0.5) for key in sorted(keys)}
            if algebra.learned
            else {}
        )


def _module(shape: Shape, algebra: Algebra, facts: Sequence[Occurrence]) -> QiecModule:
    """Load a shape's deduction with its listing.

    Parameters
    ----------
    shape : Shape
        The rule system.
    algebra : Algebra
        The semiring.
    facts : Sequence of tuple of Term and int or float
        The facts the listing takes.

    Returns
    -------
    QiecModule
        The checked module.
    """
    module = loads(source(shape, algebra, facts)).qiec
    assert module is not None
    return module


def _element(algebra: Algebra, weight: Number) -> torch.Tensor:
    """A Python number as a scalar of the semiring's carrier.

    Parameters
    ----------
    algebra : Algebra
        The semiring.
    weight : int or float
        The element.

    Returns
    -------
    torch.Tensor
        The scalar.
    """
    types = {"Bool": torch.bool, "Int": torch.int64}
    return torch.tensor(weight, dtype=types.get(algebra.carrier, torch.float64))


def _number(value: HeldValue) -> Number:
    """The number a weight holds.

    Parameters
    ----------
    value : HeldValue
        The scalar.

    Returns
    -------
    int or float
        Its value.
    """
    assert isinstance(value, torch.Tensor)
    return value.item()


def _agrees(algebra: Algebra, found: Number, wanted: Number) -> bool:
    """Whether a weight is the reference's.

    Parameters
    ----------
    algebra : Algebra
        The semiring.
    found, wanted : int or float
        The weights.

    Returns
    -------
    bool
        Exact equality where arithmetic is exact, and agreement to a
        relative ``1e-12`` elsewhere.
    """
    if algebra.exact:
        return found == wanted
    return math.isclose(found, wanted, rel_tol=1e-12, abs_tol=1e-12)


def _listing(
    module: QiecModule, drawn: Drawn, algebra: Algebra
) -> list[tuple[Term, Number]]:
    """The items the closure lists, with their weights, in order.

    Parameters
    ----------
    module : QiecModule
        The module.
    drawn : Drawn
        The input.
    algebra : Algebra
        The semiring.

    Returns
    -------
    list of tuple of Term and int or float
        The rows.
    """
    names = {item.id: item.name.rpartition(".")[2] for item in module.constructors}

    def term(value: HeldValue) -> Term:
        if not isinstance(value, RuntimeConstructor):
            return int(_number(value))
        fields = tuple(term(field) for field in value.fields)
        label = names[value.constructor]
        return (label, *fields) if fields else label

    listed = next(item for item in module.computations if item.name == "listed")
    extended, wrapper = _deduction_wrapper(module, listed)
    handlers = foreign_handler_configuration(
        extended,
        reached=reached_handlers(
            extended, next(i.id for i in extended.computations if i.name == wrapper)
        ),
    )
    if wrapper != "listed":
        handlers[PARAMS_HANDLER] = {"kind": "param", "values": drawn.parameters}
    rows = run_named(
        extended,
        wrapper,
        (
            host_entries(listed, "tokens", drawn.tokens),
            *(_element(algebra, weight) for _, weight in drawn.facts),
        ),
        static_arguments=(IndexLiteral(value=len(drawn.tokens), sort=NAT),),
        runtime=RuntimeConfiguration(
            selections=(
                RuntimeSelection(provider="core", options={"handlers": handlers}),
            )
        ),
        record_trace=False,
    ).value
    found: list[tuple[Term, Number]] = []
    while isinstance(rows, RuntimeConstructor) and rows.fields:
        item, weight, rows = rows.fields
        found.append((term(item), _number(weight)))
    return found


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(("shape", "algebra"), CASES)
def test_every_item_has_the_weight_of_the_recomputed_rounds(
    shape: Shape, algebra: Algebra, seed: int
) -> None:
    drawn = Drawn(shape, algebra, seed)
    chart, entered = rounds(
        shape,
        algebra,
        (*axioms(shape, algebra, drawn.tokens, drawn.parameters), *drawn.facts),
        drawn.parameters,
    )
    listed = _listing(_module(shape, algebra, drawn.facts), drawn, algebra)
    assert {item for item, _ in listed} == set(chart)
    assert len(listed) == len(chart)
    for item, weight in listed:
        assert _agrees(algebra, weight, chart[item]), item
    order = [entered[item] for item, _ in listed]
    assert order == sorted(order)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(("shape", "algebra"), CASES)
def test_the_goal_has_the_weight_of_the_recomputed_rounds(
    shape: Shape, algebra: Algebra, seed: int
) -> None:
    drawn = Drawn(shape, algebra, seed)
    chart, _ = rounds(
        shape,
        algebra,
        axioms(shape, algebra, drawn.tokens, drawn.parameters),
        drawn.parameters,
    )
    wanted = algebra.zero
    for item, weight in chart.items():
        if shape.goal(item, len(drawn.tokens)):
            wanted = algebra.plus(wanted, weight)
    found = run_deduction(
        _module(shape, algebra, ()),
        "D",
        tokens=drawn.tokens,
        parameters=drawn.parameters,
    ).weight
    assert _agrees(algebra, _number(found), wanted)


@pytest.mark.parametrize("algebra", ALGEBRAS, ids=lambda algebra: algebra.name)
def test_a_goal_without_a_derivation_has_the_semiring_zero(algebra: Algebra) -> None:
    """A sentence no rule derives has the sum of no items, not of the unit."""
    found = run_deduction(_module(JOINING, algebra, ()), "D", tokens=()).weight
    assert _number(found) == algebra.zero


@pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: shape.name)
def test_the_gradient_is_the_finite_difference_of_the_recomputed_rounds(
    shape: Shape,
) -> None:
    """A central difference with step ``1e-6`` is off by at most about ``1e-9``."""
    algebra = ALGEBRAS[0]
    drawn = Drawn(shape, algebra, 0)

    def goal(parameters: dict[str, float]) -> float:
        lexical = axioms(shape, algebra, drawn.tokens, parameters)
        chart, _ = rounds(shape, algebra, lexical, parameters)
        total = algebra.zero
        for item, weight in chart.items():
            if shape.goal(item, len(drawn.tokens)):
                total = algebra.plus(total, weight)
        return float(total)

    held = {
        key: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for key, value in drawn.parameters.items()
    }
    weight = run_deduction(
        _module(shape, algebra, ()), "D", tokens=drawn.tokens, parameters=held
    ).weight
    assert isinstance(weight, torch.Tensor)
    found = torch.autograd.grad(weight, tuple(held.values()), allow_unused=True)
    moved = 0
    for key, slope in zip(held, found, strict=True):
        up = goal({**drawn.parameters, key: drawn.parameters[key] + 1e-6})
        down = goal({**drawn.parameters, key: drawn.parameters[key] - 1e-6})
        wanted = (up - down) / 2e-6
        assert (0.0 if slope is None else float(slope)) == pytest.approx(
            wanted, abs=1e-7
        )
        moved += wanted > 1e-3
    assert moved >= 2
