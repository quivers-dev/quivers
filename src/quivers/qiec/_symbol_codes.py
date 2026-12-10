"""Read text as a word over an alphabet of multi-character symbols.

An alphabet is a set of nonempty symbol names. Text spells a word when it
is a concatenation of symbol names. The alphabet is *uniquely
decodable* when no text spells two different words, which the
Sardinas-Patterson test decides (Sardinas and Patterson 1953): starting
from the suffixes left when one symbol is a proper prefix of another, it
follows the dangling suffixes until one is a symbol (two spellings exist)
or no new suffix appears (none do). The search here keeps both spellings
so that a refusal can show them.

Decoding parses the text by dynamic programming over its positions,
which finds the spelling of a uniquely decodable alphabet even where
reading the longest symbol first fails: over ``{a, ab, bb}`` the text
``abb`` is ``a bb``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence


def ambiguous_spelling(
    symbols: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Find two different words with one spelling, if any exist.

    Parameters
    ----------
    symbols : Sequence[str]
        The alphabet's symbol names, nonempty and distinct.

    Returns
    -------
    tuple or None
        Two different symbol sequences whose concatenations are equal,
        found by breadth-first search so the text is short, or None when
        the alphabet is uniquely decodable.
    """
    table = tuple(dict.fromkeys(symbols))
    # a state is the dangling suffix of the longer side with both partial
    # spellings, the longer one first
    queue: deque[tuple[str, tuple[str, ...], tuple[str, ...]]] = deque()
    seen: set[str] = set()
    for short in table:
        for long in table:
            if long != short and long.startswith(short):
                suffix = long[len(short) :]
                if suffix not in seen:
                    seen.add(suffix)
                    queue.append((suffix, (long,), (short,)))
    while queue:
        suffix, ahead, behind = queue.popleft()
        for symbol in table:
            if symbol == suffix:
                return ahead, (*behind, symbol)
            if suffix.startswith(symbol):
                rest = suffix[len(symbol) :]
                if rest not in seen:
                    seen.add(rest)
                    queue.append((rest, ahead, (*behind, symbol)))
            elif symbol.startswith(suffix):
                rest = symbol[len(suffix) :]
                if rest not in seen:
                    seen.add(rest)
                    queue.append((rest, (*behind, symbol), ahead))
    return None


def decode(text: str, table: Mapping[str, int]) -> tuple[int, ...] | int:
    """Parse text as a word over an alphabet.

    Parameters
    ----------
    text : str
        The text.
    table : Mapping[str, int]
        Each symbol name's label.

    Returns
    -------
    tuple of int or int
        The labels of the word the text spells, or, when it spells none,
        the first position no spelling of a prefix reaches past: the
        position of the text's first character outside every symbol.
        Where several spellings exist, each step takes the longest symbol
        that leaves a spellable rest.
    """
    lengths = sorted({len(symbol) for symbol in table}, reverse=True)
    size = len(text)
    # step[i] is the length of the symbol read at i on a spelling of
    # text[i:], or 0 when text[i:] has none
    step = [0] * (size + 1)
    spellable = [False] * (size + 1)
    spellable[size] = True
    for position in range(size - 1, -1, -1):
        for length in lengths:
            end = position + length
            if end <= size and spellable[end] and text[position:end] in table:
                step[position] = length
                spellable[position] = True
                break
    if not spellable[0]:
        reached = [False] * (size + 1)
        reached[0] = True
        furthest = 0
        for position in range(size):
            if not reached[position]:
                continue
            furthest = max(furthest, position)
            for length in lengths:
                if text[position : position + length] in table:
                    reached[position + length] = True
        return furthest
    labels: list[int] = []
    position = 0
    while position < size:
        length = step[position]
        labels.append(table[text[position : position + length]])
        position += length
    return tuple(labels)


def render_spelling(spelling: Sequence[str]) -> str:
    """Show a word's symbols, each quoted, separated by spaces.

    Parameters
    ----------
    spelling : Sequence of str
        The symbols.

    Returns
    -------
    str
        The quoted symbols.
    """
    return " ".join(f'"{symbol}"' for symbol in spelling)


__all__ = ["ambiguous_spelling", "decode", "render_spelling"]
