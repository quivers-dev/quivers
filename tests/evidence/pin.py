"""Write the pins of the harness after a reviewed change.

The pins hold the digest of every harness file and the cells of the grid
that pass. Writing refuses to drop a cell that passed before, and
`test_grid` fails when the passing cells are not the pinned ones, so a cell
moves to ``pass`` only, and only in a reviewed change of the pins. The
recorded refusals are written first, from what each refusing or host type
error cell raises now; writing them refuses to add or drop such a cell, so
it changes only the recorded text.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

from tests.evidence.catalogue import PINS, digests
from tests.evidence.checks.all import CHECKS
from tests.evidence.grid import (
    HOST_TYPE_ERROR,
    REFUSALS_FILE,
    cells,
    recorded_refusals,
    refusal,
)


def passing_cells() -> list[str]:
    """The cells of the grid that pass.

    Returns
    -------
    list of str
        ``"row/column"`` of each passing cell, sorted.
    """
    grid = cells(Counter((check.executor, check.question) for check in CHECKS.values()))
    return sorted(
        f"{row}/{column}"
        for (row, column), cell in grid.items()
        if cell.status == "pass"
    )


def refusal_record(
    refusing: Sequence[str],
    recorded: Mapping[str, str],
    diagnose: Callable[[str, str], str | None],
) -> dict[str, str]:
    """The diagnostic of each refusing cell, for the recorded cells only.

    Parameters
    ----------
    refusing : Sequence[str]
        The ``"row/column"`` of each cell that refuses now.
    recorded : Mapping[str, str]
        The recorded diagnostics by cell.
    diagnose : Callable[[str, str], str or None]
        The diagnostic a cell raises, given its row and column; None when
        it answers.

    Returns
    -------
    dict of str to str
        The diagnostics by cell.

    Raises
    ------
    SystemExit
        If a cell refuses that is not recorded, a recorded cell does not
        refuse, or a refusing cell answers when asked.
    """
    added = sorted(set(refusing) - set(recorded))
    dropped = sorted(set(recorded) - set(refusing))
    if added or dropped:
        raise SystemExit(
            f"the refusing cells changed: added {added}, dropped {dropped}"
        )
    diagnostics: dict[str, str] = {}
    for key in sorted(refusing):
        row, column = key.rsplit("/", 1)
        diagnostic = diagnose(row, column)
        if diagnostic is None:
            raise SystemExit(f"{key} no longer refuses")
        diagnostics[key] = diagnostic
    return diagnostics


def write_refusals() -> None:
    """Record the diagnostic each refusing cell raises now.

    Raises
    ------
    SystemExit
        If the refusing cells are not the recorded ones, or one of them
        no longer refuses.
    """
    grid = cells(Counter((check.executor, check.question) for check in CHECKS.values()))
    refusing = [
        f"{row}/{column}"
        for (row, column), cell in grid.items()
        if cell.status in ("refuses", HOST_TYPE_ERROR)
    ]
    diagnostics = refusal_record(refusing, recorded_refusals(), refusal)
    REFUSALS_FILE.write_text(
        json.dumps(diagnostics, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    )


def write() -> None:
    """Write the pins, keeping every cell that passed before.

    Raises
    ------
    SystemExit
        If a cell that passed no longer passes.
    """
    before: list[str] = []
    if PINS.exists():
        before = json.loads(PINS.read_text()).get("passing cells", [])
    now = passing_cells()
    lost = sorted(set(before) - set(now))
    if lost:
        raise SystemExit(f"cells that passed no longer pass: {lost}")
    PINS.write_text(
        json.dumps({"files": digests(), "passing cells": now}, indent=1, sort_keys=True)
        + "\n"
    )


if __name__ == "__main__":
    write_refusals()
    write()
