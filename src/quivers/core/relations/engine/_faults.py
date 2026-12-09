"""Fault injection points of the engine, for the tests of its tests.

The correctness regime applies each known fault in turn and requires
that some test fails. Production code never activates a fault; an empty
set costs one membership test at each point.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

FAULTS = frozenset(
    {
        "skip_closure",
        "shift_diagonal",
        "components_out_of_order",
        "padded_readout",
        "tied_slot",
        "no_adjoint",
        "drop_filter",
        "batch_rows",
    }
)
"""The faults the harness can inject."""

ACTIVE: set[str] = set()


@contextmanager
def injected(fault: str) -> Iterator[None]:
    """Activate one fault within a block.

    Parameters
    ----------
    fault : str
        One of `FAULTS`.

    Yields
    ------
    None
        Control, with the fault active.
    """
    if fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}")
    ACTIVE.add(fault)
    try:
        yield
    finally:
        ACTIVE.discard(fault)
