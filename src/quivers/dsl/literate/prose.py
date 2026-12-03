"""Prose references to declarations in a literate document.

The prose of a literate document names declarations with the role
``{qvr:ref}`Name` ``. `prose_references` finds them outside the document's
fenced blocks, with the offsets of each target, so a checker can resolve
them in the module's scope (`quivers.literate.references`) and a migration
can rewrite them when a declaration is renamed.
"""

from __future__ import annotations

import re

import didactic.api as dx

ROLE = re.compile(r"\{qvr:ref\}`(?P<target>[^`\n]+)`")
"""A prose reference: ``{qvr:ref}`Name` ``."""

_ANY_FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```[^\n]*\n.*?^(?P=indent)```", re.M | re.S
)


class ProseReference(dx.Model):
    """One prose reference to a declaration.

    Parameters
    ----------
    target : str
        The name referred to, as written.
    line : int
        The 1-based document line of the target.
    column : int
        The 0-based column of the target.
    start : int
        The character offset of the target in the document.
    end : int
        The character offset one past the target.
    """

    target: str
    line: int
    column: int
    start: int
    end: int


def prose_references(text: str) -> tuple[ProseReference, ...]:
    """The prose references of a document, outside its fenced blocks.

    Parameters
    ----------
    text : str
        The document.

    Returns
    -------
    tuple[ProseReference, ...]
        Each ``{qvr:ref}`Name` `` occurrence, in document order.
    """
    fenced = [(match.start(), match.end()) for match in _ANY_FENCE.finditer(text)]
    found: list[ProseReference] = []
    for match in ROLE.finditer(text):
        if any(start <= match.start() < end for start, end in fenced):
            continue
        start = match.start("target")
        line_start = text.rfind("\n", 0, start) + 1
        found.append(
            ProseReference(
                target=match.group("target"),
                line=text.count("\n", 0, start) + 1,
                column=start - line_start,
                start=start,
                end=match.end("target"),
            )
        )
    return tuple(found)


__all__ = ["ProseReference", "ROLE", "prose_references"]
