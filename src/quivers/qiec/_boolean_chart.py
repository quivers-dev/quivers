"""Discover the supported items of a checked deduction with an indexed agenda."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import cache

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._ground_values import (
    Walk,
    ground_application,
    ground_text,
    walked,
)
from quivers.qiec._models import QiecModel
from quivers.qiec._search_order import SearchOrder, take_open
from quivers.qiec.rules import Ground, Item, Rule, evaluate_index
from quivers.stochastic.indexed import IndexedChart

_SPAN = "span"


class BooleanInference(QiecModel):
    """One admitted rule instance, with the premises in source order.

    Parameters
    ----------
    rule : Rule
        The checked presentation rule that produced the item.
    binding : Mapping[str, Ground]
        The ground substitution shared by the premises and conclusion.
    premises : tuple[Item, ...]
        The admitted premise items in source order.
    """

    rule: Rule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    binding: Mapping[str, Ground] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    premises: tuple[Item, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


@cache
def chart_depth(term: Ground) -> int:
    """Measure a ground conclusion against a deduction's depth bound.

    Parameters
    ----------
    term : Ground
        The conclusion or one of its subterms.

    Returns
    -------
    int
        The constructor depth. A span over two positions measures its
        category, and a binder
        level, a string or a nullary term has depth zero.
    """
    return walked(_measuring(term))


def _measuring(term: Ground) -> Walk[int]:
    """The walk of `chart_depth`.

    Parameters
    ----------
    term : Ground
        The conclusion or one of its subterms.

    Yields
    ------
    Walk of int
        The walk of each measured subterm.

    Returns
    -------
    int
        The constructor depth.
    """
    if isinstance(term, (int, str)) or ground_text(term) is not None:
        return 0
    label, fields = ground_application(term)
    if (
        label == _SPAN
        and len(fields) > 2
        and isinstance(fields[0], int)
        and isinstance(fields[1], int)
        and not isinstance(fields[2], int)
    ):
        return (yield _measuring(fields[2]))
    if label == "bound" or not fields:
        return 0
    deepest = 0
    for field in fields:
        deepest = max(deepest, (yield _measuring(field)))
    return 1 + deepest


def boolean_discoveries[T](
    chart: IndexedChart,
    inputs: Iterable[tuple[Item, T]],
    allows: Callable[[Item], bool],
    spend_step: Callable[[], None],
    *,
    order: SearchOrder,
    spend_trigger: Callable[[], None] | None = None,
) -> Iterator[tuple[Item, T | BooleanInference]]:
    """Discover supported items once, after discovering all their premises.

    Parameters
    ----------
    chart : IndexedChart
        The initially empty chart used to match rules to admitted items.
    inputs : Iterable[tuple[Item, T]]
        Ground input items with caller-provided evidence.
    allows : Callable[[Item], bool]
        Decide whether to admit a newly inferred conclusion.
    spend_step : Callable[[], None]
        Charge a conclusion or agenda step.
    order : SearchOrder
        Which open item to take next.
    spend_trigger : Callable[[], None] or None
        Optionally charge trying a rule at one premise position.

    Yields
    ------
    tuple[Item, T or BooleanInference]
        Each item and its first input occurrence or successful rule match.
    """
    agenda: deque[Item] = deque()
    seen: set[Item] = set()
    admitted: set[Item] = set()

    def conclude(
        inference: BooleanInference,
    ) -> Iterator[tuple[Item, BooleanInference]]:
        """Admit the conclusion of a matched rule if it is new and allowed.

        Parameters
        ----------
        inference : BooleanInference
            The rule instance with all its premises previously discovered.

        Yields
        ------
        tuple[Item, BooleanInference]
            The new conclusion and the edge that proves it, if admitted.
        """
        spend_step()
        conclusion = chart.items.intern(
            inference.rule.conclusion.family,
            tuple(
                evaluate_index(term, inference.binding)
                for term in inference.rule.conclusion.arguments
            ),
        )
        if conclusion not in seen and allows(conclusion):
            seen.add(conclusion)
            agenda.append(conclusion)
            yield conclusion, inference

    for item, source in inputs:
        if item not in seen:
            seen.add(item)
            agenda.append(item)
            yield item, source
    for rule, constant in chart.constants():
        yield from conclude(BooleanInference(rule=rule, binding=constant, premises=()))
    by_premise = chart.presentation.rules_by_premise
    while agenda:
        spend_step()
        item = take_open(agenda, order)
        admitted.add(item)
        chart.add(item)
        for rule, position in by_premise.get(item.family, ()):
            if spend_trigger is not None:
                spend_trigger()
            for binding, premises in chart.instances(
                rule, position, item, admitted.__contains__
            ):
                yield from conclude(
                    BooleanInference(rule=rule, binding=binding, premises=premises)
                )
