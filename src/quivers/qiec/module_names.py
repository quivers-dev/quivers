"""Give a value lowered under a placeholder module name its real name.

A checked lowering derives identities from its module's name. Lowered once
under a placeholder inside `quivers.qiec.digests.recording_name`, the result
is given any name by `renamed`: every string is rewritten by the renaming of
the record (the placeholder by the name, each recorded digest and each
generated prefix of one by its re-derivation), and nothing of the placeholder
may remain.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from fractions import Fraction
from types import MappingProxyType
from typing import cast

import didactic.api as dx
import torch

from quivers.qiec.digests import Renamer, Renaming

_SCALARS: tuple[type, ...] = (
    bool,
    int,
    float,
    complex,
    bytes,
    Fraction,
    Enum,
    torch.Tensor,
    type(None),
)
"""Leaf values a lowering may hold that spell no name."""

type _Part = (
    str
    | bool
    | int
    | float
    | complex
    | bytes
    | Fraction
    | Enum
    | torch.Tensor
    | None
    | tuple[_Part, ...]
    | list[_Part]
    | frozenset[_Part]
    | dict[_Part, _Part]
    | MappingProxyType[_Part, _Part]
    | dx.Model
)
"""What a lowering is made of."""


class _Walk:
    """One renaming of one value, sharing the result of each shared part.

    Parameters
    ----------
    renamer : Renamer
        The string rewriting.
    """

    def __init__(self, renamer: Renamer) -> None:
        self.renamer = renamer
        self._done: dict[int, tuple[_Part, _Part]] = {}

    def value[T: _Part](self, value: T) -> T:
        """Rename a value.

        Parameters
        ----------
        value : T
            A part of the lowering.

        Returns
        -------
        T
            The renamed part, the same object when nothing in it changed.

        Raises
        ------
        TypeError
            If the part is of a type the walk cannot see into.
        ValueError
            If a renamed string still spells the placeholder or a fragment of
            a recorded digest.
        """
        key = id(value)
        done = self._done.get(key)
        if done is not None and done[0] is value:
            return cast(T, done[1])
        result = self._rename(value)
        self._done[key] = (value, result)
        return cast(T, result)

    def _rename(self, value: _Part) -> _Part:
        """Rename a value seen for the first time.

        Parameters
        ----------
        value : _Part
            The part.

        Returns
        -------
        _Part
            The renamed part.

        Raises
        ------
        TypeError
            If the part is of a type the walk cannot see into.
        ValueError
            If a renamed string still spells the placeholder or a fragment of
            a recorded digest.
        """
        if type(value) is str:
            text = self.renamer.text(value)
            left = self.renamer.leftover(text)
            if left is not None:
                raise ValueError(
                    f"renaming left {left!r} of the placeholder lowering in {text!r}"
                )
            return text
        if isinstance(value, _SCALARS):
            return value
        if type(value) is tuple:
            items = tuple(self.value(item) for item in value)
            return value if _same(items, value) else items
        if type(value) is list:
            listed = [self.value(item) for item in value]
            return value if _same(listed, value) else listed
        if type(value) is frozenset:
            members = frozenset(self.value(item) for item in value)
            return value if members == value else members
        if type(value) is dict:
            pairs = [(self.value(key), self.value(item)) for key, item in value.items()]
            unchanged = all(
                new_key is key and new_item is item
                for (new_key, new_item), (key, item) in zip(
                    pairs, value.items(), strict=True
                )
            )
            return value if unchanged else dict(pairs)
        if type(value) is MappingProxyType:
            pairs = [(self.value(key), self.value(item)) for key, item in value.items()]
            unchanged = all(
                new_key is key and new_item is item
                for (new_key, new_item), (key, item) in zip(
                    pairs, value.items(), strict=True
                )
            )
            return value if unchanged else MappingProxyType(dict(pairs))
        if isinstance(value, dx.Model):
            fields = {
                name: self.value(getattr(value, name))
                for name in type(value).__field_specs__
            }
            if all(fields[name] is getattr(value, name) for name in fields):
                return value
            return value.with_(**fields)
        raise TypeError(
            f"a lowering holds a {type(value).__qualname__}, which renaming "
            "cannot see into"
        )


def _same(new: Sequence[_Part], old: Sequence[_Part]) -> bool:
    """Whether a renamed sequence holds the very items it was made from.

    Parameters
    ----------
    new : Sequence
        The renamed items.
    old : Sequence
        The items.

    Returns
    -------
    bool
        True when every item is the same object.
    """
    return all(left is right for left, right in zip(new, old, strict=True))


def renamed[T: _Part](value: T, renaming: Renaming) -> T:
    """Give a value lowered under a placeholder module name its real name.

    Parameters
    ----------
    value : T
        A value of a lowering run under ``renaming.placeholder``.
    renaming : Renaming
        The renaming from its record.

    Returns
    -------
    T
        The value the same lowering makes under ``renaming.name``.

    Raises
    ------
    TypeError
        If the value holds a part of a type the renaming cannot see into.
    ValueError
        If a renamed string still spells the placeholder or a fragment of a
        recorded digest, so the record missed a derivation.
    """
    return _Walk(Renamer(renaming)).value(value)


__all__ = ["renamed"]
