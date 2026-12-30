"""Weak tables keyed by an object itself, never by its value.

A checked module is an immutable value whose equality compares every
declaration in it. A table that remembers something about a module must
not ask that question: where an equal module built apart from it is alive,
each lookup would walk both in full. The tables here tell keys apart by
which object they are, so a lookup costs the same for a module of any size,
and an equal module gets entries of its own.

This module imports only `quivers._values`, which imports nothing from
quivers, so every package can use it without an import cycle.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Self, overload

from quivers._values import HeldValue


class InstanceReference[K](weakref.ref[K]):
    """A weak reference that equals another only when both name one object.

    It hashes by the object's identity, so neither hashing nor comparing it
    reads the object. A reference to a collected object equals only itself,
    also when a later object takes the same address.

    Parameters
    ----------
    key : K
        The object to refer to.
    callback : Callable[[Self], None] or None
        Called with the reference once the object is collected.
    """

    __slots__ = ("_identity",)

    _identity: int

    def __new__(cls, key: K, callback: Callable[[Self], None] | None = None) -> Self:
        """Refer to an object.

        Parameters
        ----------
        key : K
            The object to refer to.
        callback : Callable[[Self], None] or None
            Called with the reference once the object is collected.

        Returns
        -------
        Self
            The reference.
        """
        made = super().__new__(cls, key, callback)
        made._identity = id(key)
        return made

    def __hash__(self) -> int:
        """Hash by the identity of the object, which outlives the object.

        Returns
        -------
        int
            The hash.
        """
        return hash(self._identity)

    def __eq__(  # type: ignore[override]
        self, other: InstanceReference[K] | HeldValue
    ) -> bool:
        """Compare the objects referred to by identity.

        Parameters
        ----------
        other : InstanceReference[K] or HeldValue
            The value to compare with.

        Returns
        -------
        bool
            True when both are the same reference, or refer to the same live
            object.
        """
        if self is other:
            return True
        if not isinstance(other, InstanceReference):
            return NotImplemented
        key = self()
        return key is not None and key is other()

    def __ne__(  # type: ignore[override]
        self, other: InstanceReference[K] | HeldValue
    ) -> bool:
        """The negation of `__eq__`.

        A weak reference defines its own inequality, which compares the
        objects by value, so it is replaced along with equality.

        Parameters
        ----------
        other : InstanceReference[K] or HeldValue
            The value to compare with.

        Returns
        -------
        bool
            True when the two do not refer to the same live object.
        """
        return not self == other


class InstanceTable[K, V]:
    """What is remembered of each live object, by the object itself.

    An entry is dropped when its key is collected. The table offers the
    lookups and updates of a mapping, and no iteration over its keys.
    """

    def __init__(self) -> None:
        self._entries: dict[InstanceReference[K], V] = {}

    def _forget(self, reference: InstanceReference[K]) -> None:
        """Drop the entry of a collected object.

        Parameters
        ----------
        reference : InstanceReference[K]
            The dead reference the entry is stored under.
        """
        self._entries.pop(reference, None)

    @overload
    def get(self, key: K) -> V | None: ...

    @overload
    def get(self, key: K, default: V) -> V: ...

    def get(self, key: K, default: V | None = None) -> V | None:
        """What is remembered of an object, or a default.

        Parameters
        ----------
        key : K
            The object.
        default : V or None
            What to return when nothing is remembered of it.

        Returns
        -------
        V or None
            The entry, or the default.
        """
        return self._entries.get(InstanceReference(key), default)

    def setdefault(self, key: K, default: V) -> V:
        """What is remembered of an object, remembering a default if nothing is.

        Parameters
        ----------
        key : K
            The object.
        default : V
            What to remember when nothing is.

        Returns
        -------
        V
            The entry.
        """
        return self._entries.setdefault(InstanceReference(key, self._forget), default)

    def clear(self) -> None:
        """Forget every object."""
        self._entries.clear()

    def __getitem__(self, key: K) -> V:
        """What is remembered of an object.

        Parameters
        ----------
        key : K
            The object.

        Returns
        -------
        V
            The entry.

        Raises
        ------
        KeyError
            If nothing is remembered of the object.
        """
        return self._entries[InstanceReference(key)]

    def __setitem__(self, key: K, value: V) -> None:
        """Remember something of an object, in place of any earlier entry.

        Parameters
        ----------
        key : K
            The object.
        value : V
            What to remember.
        """
        self._entries[InstanceReference(key, self._forget)] = value

    def __contains__(self, key: K) -> bool:
        """Whether anything is remembered of an object.

        Parameters
        ----------
        key : K
            The object.

        Returns
        -------
        bool
            True when the object has an entry.
        """
        return InstanceReference(key) in self._entries

    def __len__(self) -> int:
        """The number of live objects remembered.

        Returns
        -------
        int
            The number of entries.
        """
        return len(self._entries)
