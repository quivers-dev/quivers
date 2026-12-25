"""Finds names a message writes as a flat program stores them.

A flat program names an item of a module by the module's display and the
item's name, ``main.Run#K:Input``, which no source writes. A message an
author reads must hold none; `tests/conftest.py` checks each one the
reporters write during a test.
"""

from __future__ import annotations

import re

from quivers.dsl.ast_nodes.module import Spellings


def stored_names(text: str, spellings: Spellings | None) -> tuple[str, ...]:
    """The names a message holds as they are stored.

    Parameters
    ----------
    text : str
        The message.
    spellings : Spellings | None
        The program's scope spellings, whose modules qualify the names.

    Returns
    -------
    tuple[str, ...]
        Each occurrence of a name qualified by the display of a module some
        scope names, in order; the root module, whose items are stored
        under their own names, qualifies none.
    """
    scopes = () if spellings is None else spellings.scopes
    displays = {
        entry.flat
        for scope in scopes
        for entry in scope.modules
        if re.search(r"[.#(]", entry.flat)
    }
    if not displays:
        return ()
    named = "|".join(map(re.escape, sorted(displays, key=len, reverse=True)))
    return tuple(re.findall(rf"(?<![\w.])(?:{named}):[A-Za-z_]\w*", text))
