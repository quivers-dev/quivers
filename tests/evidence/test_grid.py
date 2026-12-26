"""The grid of executors by problem classes is complete and true."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable

import pytest

from tests.evidence.catalogue import PINS
from tests.evidence.checks.all import CHECKS
from tests.evidence.checks import roadmap
from tests.evidence.grid import (
    COLUMNS,
    CONSUMER_COLUMNS,
    HOST_TYPE_ERROR,
    LEDGERED,
    ROWS,
    cells,
    diagnostic,
    recorded_refusals,
    refusal,
)
from tests.evidence.ledger import ENTRIES
from tests.evidence.runs import CONSUMERS

PASSING = Counter((check.executor, check.question) for check in CHECKS.values())
GRID = cells(PASSING)
REFUSED = sorted(
    f"{row}/{column}"
    for (row, column), cell in GRID.items()
    if cell.status in ("refuses", HOST_TYPE_ERROR)
)


def test_every_check_is_a_cell() -> None:
    """Require every check to name a row and a column of the grid."""
    assert set(PASSING) <= set(GRID)


def test_every_cell_has_a_value() -> None:
    """Require a value in every cell of both blocks."""
    rows = {row for row, _ in GRID}
    assert rows == set(ROWS) | set(CONSUMERS) | {row for row, _ in roadmap.CASES}
    for row in ROWS:
        assert all(GRID[(row, column)].status for column in COLUMNS)
    for row in CONSUMERS:
        assert all(GRID[(row, column)].status for column in CONSUMER_COLUMNS)


def test_roadmap_cells_use_declared_problems_and_real_refusals() -> None:
    """Require real checks on admitted cases and separate capability refusals."""
    assert not (roadmap.CASES.keys() & roadmap.REFUSALS.keys())
    for key in roadmap.CASES:
        assert GRID[key].status == "pass"
    for key in roadmap.REFUSALS:
        assert GRID[key].status == "refuses"
    assert {query for _, query in roadmap.CASES.keys() | roadmap.REFUSALS.keys()} <= (
        COLUMNS.keys() | roadmap.QUESTIONS.keys()
    )


def test_every_ledger_cell_names_entries() -> None:
    """Require ledger cells to name entries that exist."""
    for row, columns in LEDGERED.items():
        assert row in set(ROWS) | set(CONSUMERS), row
        for column, entries in columns.items():
            assert column in COLUMNS or column in CONSUMER_COLUMNS, column
            assert entries and set(entries) <= set(ENTRIES), (row, column)


def test_the_recorded_refusals_are_the_refusing_cells() -> None:
    """Require one recorded text per cell that does not answer, and no other."""
    assert sorted(recorded_refusals()) == REFUSED


def test_only_a_diagnostic_is_a_refusal() -> None:
    """Require a refusing cell to raise a message of the package's own."""
    recorded = recorded_refusals()
    for (row, column), cell in GRID.items():
        if cell.status in ("refuses", HOST_TYPE_ERROR):
            text = recorded[f"{row}/{column}"]
            assert text.startswith(f"{HOST_TYPE_ERROR}: ") == (
                cell.status == HOST_TYPE_ERROR
            ), (row, column, text)


@pytest.mark.parametrize("cell", REFUSED)
def test_a_refusing_cell_refuses_exactly(cell: str) -> None:
    """Require a refused question to raise the recorded diagnostic.

    Parameters
    ----------
    cell : str
        ``"row/column"``.
    """
    row, column = cell.rsplit("/", 1)
    assert refusal(row, column) == recorded_refusals()[cell]


def test_the_passing_cells_are_the_pinned_ones() -> None:
    """Require the pinned passing cells and no other.

    A cell that starts to pass changes the pins too, so that the change is
    reviewed: it is a repaired defect or a refusal that was lost.
    """
    pinned = set(json.loads(PINS.read_text())["passing cells"])
    now = {
        f"{row}/{column}"
        for (row, column), cell in GRID.items()
        if cell.status == "pass"
    }
    assert not pinned - now, sorted(pinned - now)
    assert not now - pinned, sorted(now - pinned)


def _refuse_here(message: str) -> None:
    raise ValueError(message)


def _refuse_there(message: str) -> None:
    raise ValueError(message)


def _pinned(refuse: Callable[[str], None], message: str) -> str:
    """The recorded text of a refusal.

    Parameters
    ----------
    refuse : Callable[[str], None]
        Raises the message.
    message : str
        The message.

    Returns
    -------
    str
        The text.
    """
    with pytest.raises(ValueError) as caught:
        refuse(message)
    return diagnostic(caught.value)


def test_a_refusal_is_recorded_by_what_it_says() -> None:
    """Pin the whole message, whichever function raises it."""
    message = f"<source>:3:4: [qiec-kind] {'x' * 200} is no type"
    here = _pinned(_refuse_here, message)
    assert here == f"ValueError: {message}"
    assert _pinned(_refuse_there, message) == here
    assert _pinned(_refuse_here, message.replace("qiec-kind", "qiec-type")) != here
    assert _pinned(_refuse_here, message.replace("3:4", "3:5")) != here
    assert _pinned(_refuse_here, message.replace("no type", "no term")) != here


def test_an_error_without_a_message_of_its_own_is_recorded_by_its_line() -> None:
    """Pin the line that called a compiled function which raised."""
    with pytest.raises(TypeError) as caught:
        len(3)  # type: ignore[arg-type]
    assert diagnostic(caught.value) == (
        "host type error: TypeError at test_grid.py:"
        "test_an_error_without_a_message_of_its_own_is_recorded_by_its_line "
        "in `len(3) # type: ignore[arg-type]`"
    )
