"""The order in which a closure takes up the items it has yet to use.

A closure admits the same set of items in any order, so the order decides how
soon an item is found and not whether it can be. Taking the item that arrived
earliest visits the consequences of the inputs level by level; taking the one
that arrived latest follows one line of consequences to its end first.
"""

from __future__ import annotations

from collections import deque
from types import MappingProxyType
from typing import Literal, assert_never
from collections.abc import Mapping

type SearchOrder = Literal["earliest", "latest"]
"""Which of the open items a closure takes next: the one that arrived
earliest, or the one that arrived latest."""

SEARCH_ORDERS: Mapping[str, SearchOrder] = MappingProxyType(
    {"Earliest": "earliest", "Latest": "latest"}
)
"""Each order by the name a query writes for it, in declaration order."""


def take_open[T](agenda: deque[T], order: SearchOrder) -> T:
    """Remove the open item a closure takes next.

    Parameters
    ----------
    agenda : deque[T]
        The open items in the order they arrived; at least one.
    order : SearchOrder
        Which of them to take.

    Returns
    -------
    T
        The item, no longer on the agenda.
    """
    match order:
        case "earliest":
            return agenda.popleft()
        case "latest":
            return agenda.pop()
        case _:
            assert_never(order)


def arrival_rank(arrival: int, order: SearchOrder) -> int:
    """The rank of an arrival among items a closure otherwise ties.

    Parameters
    ----------
    arrival : int
        How many items arrived before.
    order : SearchOrder
        Which arrival to take first.

    Returns
    -------
    int
        A number that is least for the arrival to take first.
    """
    match order:
        case "earliest":
            return arrival
        case "latest":
            return -arrival
        case _:
            assert_never(order)


__all__ = ["SEARCH_ORDERS", "SearchOrder", "arrival_rank", "take_open"]
