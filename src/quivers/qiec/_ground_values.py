"""Ground index values and the strings among them.

A ground value is what an index term evaluates to: a number, a nullary
constructor by its label, a constructor applied to ground values, or a
string. A string is spelled with a head no constructor has, so every walk
over ground values tells it from a label and compares strings by content.
"""

from __future__ import annotations

type Ground = int | str | tuple[Ground, ...]
"""A ground index value: a natural number, a nullary constructor of a
closed sort by name, a constructor application as ``(name, *arguments)``,
or a string as ``(TEXT_HEAD, string)``.
"""

TEXT_HEAD = '"'
"""The head of a string's ground value, which no constructor is named."""


def text_ground(value: str) -> Ground:
    """The ground value of a string.

    A string is the application of `TEXT_HEAD` to the string, so that it is
    never mistaken for a nullary constructor, which is a bare label, and
    every walk over ground terms compares two strings by their contents.

    Parameters
    ----------
    value : str
        The string.

    Returns
    -------
    Ground
        ``(TEXT_HEAD, value)``.
    """
    return (TEXT_HEAD, value)


def ground_text(value: Ground) -> str | None:
    """The string a ground value holds, if it is one.

    Parameters
    ----------
    value : Ground
        The value.

    Returns
    -------
    str or None
        The string of a `text_ground` value, ``None`` for any other value.
    """
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and value[0] == TEXT_HEAD
        and isinstance(value[1], str)
    ):
        return value[1]
    return None


__all__ = ["TEXT_HEAD", "Ground", "ground_text", "text_ground"]
