"""Which declarations the recheck of one body read.

A body's recheck looks declarations up in a registry and reads nothing else
of the module, so it has the same outcome in any registry that answers the
same lookups alike. The recheck runs against a recording view of the
registry, and what it read is kept on the body: a module holding the very
same body rechecks it only when one of those declarations differs there.
"""

from __future__ import annotations

from collections.abc import Hashable, ItemsView, Iterator, KeysView, ValuesView
from contextlib import contextmanager
from typing import overload

from quivers.qiec._models import QiecModel
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.identifiers import TypeId
from quivers.qiec.types import TypeConstructorRef, TypeExpr

_KEPT = "_quivers_recheck_reads"
"""The instance entry of a rechecked body that holds its reads."""


class _RecordedTable[Key: Hashable, Value](dict[Key, Value]):
    """A declaration table that records what is looked up in it.

    Parameters
    ----------
    entries : dict[Key, Value]
        The table's entries.

    Attributes
    ----------
    found : dict[Key, Value | None]
        Each key looked up since the last `restart`, with its entry, or None
        where it has none.
    enumerated : bool
        Whether the table was read other than by one key, so that an outcome
        may depend on every entry.
    """

    def __init__(self, entries: dict[Key, Value]) -> None:
        super().__init__(entries)
        self.found: dict[Key, Value | None] = {}
        self.enumerated = False

    def restart(self) -> None:
        """Forget what was looked up."""
        self.found = {}
        self.enumerated = False

    def __getitem__(self, key: Key) -> Value:
        """The entry under a key.

        Parameters
        ----------
        key : Key
            The key.

        Returns
        -------
        Value
            The entry.

        Raises
        ------
        KeyError
            If there is none.
        """
        self.found[key] = super().get(key)
        return super().__getitem__(key)

    @overload
    def get(self, key: Key, default: None = None, /) -> Value | None:
        """Record a lookup, including a missing entry.

        Parameters
        ----------
        key : Key
            The key to look up.
        default : None
            The result when the key is absent.

        Returns
        -------
        Value | None
            The entry if present and the default otherwise.
        """
        ...

    @overload
    def get(self, key: Key, default: Value, /) -> Value:
        """Record a lookup, including a missing entry.

        Parameters
        ----------
        key : Key
            The key to look up.
        default : Value
            The result when the key is absent.

        Returns
        -------
        Value
            The entry if present and the default otherwise.
        """
        ...

    @overload
    def get[Other](self, key: Key, default: Other, /) -> Value | Other:
        """Record a lookup, including a missing entry.

        Parameters
        ----------
        key : Key
            The key to look up.
        default : Other
            The result when the key is absent.

        Returns
        -------
        Value | Other
            The entry if present and the default otherwise.
        """
        ...

    def get[Other](
        self, key: Key, default: Value | Other | None = None, /
    ) -> Value | Other | None:
        """The entry under a key, or a default.

        Parameters
        ----------
        key : Key
            The key.
        default : Value or Other or None
            What to answer when there is none.

        Returns
        -------
        Value or Other or None
            The entry or the default.
        """
        self.found[key] = super().get(key)
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        """Record a dependency on the whole table.

        Parameters
        ----------
        key : object
            The key to look up.

        Returns
        -------
        bool
            Whether the table has the key.
        """
        self.enumerated = True
        return super().__contains__(key)

    def __iter__(self) -> Iterator[Key]:
        """Record a dependency on the whole table.

        Returns
        -------
        Iterator[Key]
            The keys in insertion order.
        """
        self.enumerated = True
        return super().__iter__()

    def __len__(self) -> int:
        """Record a dependency on the whole table.

        Returns
        -------
        int
            The number of entries.
        """
        self.enumerated = True
        return super().__len__()

    def keys(self) -> KeysView[Key]:
        """Record a dependency on the whole table.

        Returns
        -------
        KeysView[Key]
            A view of the keys.
        """
        self.enumerated = True
        return super().keys()

    def values(self) -> ValuesView[Value]:
        """Record a dependency on the whole table.

        Returns
        -------
        ValuesView[Value]
            A view of the values.
        """
        self.enumerated = True
        return super().values()

    def items(self) -> ItemsView[Key, Value]:
        """Record a dependency on the whole table.

        Returns
        -------
        ItemsView[Key, Value]
            A view of the key and value pairs.
        """
        self.enumerated = True
        return super().items()


class _Lookups[Key: Hashable, Value]:
    """The lookups of one body in one table.

    Parameters
    ----------
    table : _RecordedTable[Key, Value]
        The table, after the body's recheck.
    """

    def __init__(self, table: _RecordedTable[Key, Value]) -> None:
        self.found = table.found

    def same_in(self, table: dict[Key, Value]) -> bool:
        """Whether a table answers every lookup alike.

        Parameters
        ----------
        table : dict[Key, Value]
            Another registry's table.

        Returns
        -------
        bool
            True when each key has an equal entry, or none, there too.
        """
        for key, value in self.found.items():
            other = table.get(key)
            if other is not value and other != value:
                return False
        return True


def _erasure(registry: KernelRegistry) -> tuple[bool, frozenset[TypeExpr]] | None:
    """What of a registry's layout its families do not say.

    Parameters
    ----------
    registry : KernelRegistry
        The registry.

    Returns
    -------
    tuple[bool, frozenset[TypeExpr]] or None
        Whether elements are ordinals and which instances are not, or
        ``None`` for a module that is not erased.
    """
    layout = registry.layout
    return None if layout is None else (layout.elements, layout.pinned)


class RecheckReads:
    """What the recheck of one body read of its module's declarations.

    Parameters
    ----------
    view : RecordingRegistry
        The recording view, after the body's recheck.
    """

    def __init__(self, view: RecordingRegistry) -> None:
        base = view.base
        self._erasure = _erasure(base)
        self._distributions = base.distribution_families
        self._bijectors = base.bijectors
        self._elaborated = base.elaborated
        self._type_constructors = tuple(view.registry.type_constructors.values())
        self._families = _Lookups(view.families)
        self._constructors = _Lookups(view.constructors)
        self._effects = _Lookups(view.effects)
        self._operations = _Lookups(view.operations)
        self._handlers = _Lookups(view.handlers)
        self._computations = _Lookups(view.computations)
        self._bodies = _Lookups(view.bodies)
        self._by_type = _Lookups(view.by_type)
        self._records = _Lookups(view.records)

    def same_in(self, registry: KernelRegistry) -> bool:
        """Whether a registry answers everything the recheck read alike.

        Parameters
        ----------
        registry : KernelRegistry
            The registry of a module that holds the body.

        Returns
        -------
        bool
            True when the recheck would have the same outcome there.
        """
        return (
            _erasure(registry) == self._erasure
            and registry.distribution_families == self._distributions
            and registry.bijectors == self._bijectors
            and registry.elaborated == self._elaborated
            and self._families.same_in(registry.families)
            and self._constructors.same_in(registry.constructors)
            and self._effects.same_in(registry.effects)
            and self._operations.same_in(registry.operations)
            and self._handlers.same_in(registry.handlers)
            and self._computations.same_in(registry.computations)
            and self._bodies.same_in(registry.computation_bodies)
            and self._by_type.same_in(registry._families_by_type)
            and self._records.same_in(registry._pure_records)
        )

    def record_type_constructors(self, registry: KernelRegistry) -> None:
        """Record the type constructors the body applies, as its recheck does.

        Parameters
        ----------
        registry : KernelRegistry
            The registry of a module that holds the body.

        Raises
        ------
        KernelError
            If the module gives one of them another telescope.
        """
        for constructor in self._type_constructors:
            registry._record_type_constructor(constructor)


class RecordingRegistry:
    """A view of a registry that records what one body's recheck reads.

    Parameters
    ----------
    base : KernelRegistry
        The registry of the module being rechecked.

    Attributes
    ----------
    registry : KernelRegistry
        The view, which the recheck runs against.
    """

    def __init__(self, base: KernelRegistry) -> None:
        self.base = base
        self.families = _RecordedTable(base.families)
        self.constructors = _RecordedTable(base.constructors)
        self.effects = _RecordedTable(base.effects)
        self.operations = _RecordedTable(base.operations)
        self.handlers = _RecordedTable(base.handlers)
        self.computations = _RecordedTable(base.computations)
        self.bodies = _RecordedTable(base.computation_bodies)
        self.by_type = _RecordedTable(base._families_by_type)
        self.records = _RecordedTable(base._pure_records)
        self._type_constructors: dict[TypeId, TypeConstructorRef] = {}
        self.registry = base.with_(
            families=self.families,
            constructors=self.constructors,
            effects=self.effects,
            operations=self.operations,
            handlers=self.handlers,
            computations=self.computations,
            computation_bodies=self.bodies,
            type_constructors=self._type_constructors,
        )
        self.registry.__dict__["_families_by_type"] = self.by_type
        self.registry.__dict__["_pure_records"] = self.records

    def restart(self) -> None:
        """Begin the recheck of another body."""
        for table in self._tables():
            table.restart()
        self._type_constructors.clear()
        # a proof kept from another body's recheck would hide what it read
        self.registry._inert_bodies.clear()

    def _tables(self) -> tuple[_RecordedTable, ...]:
        """Collect the tables for one recheck.

        Returns
        -------
        tuple[_RecordedTable, ...]
            The tables consulted when rechecking a body.
        """
        return (
            self.families,
            self.constructors,
            self.effects,
            self.operations,
            self.handlers,
            self.computations,
            self.bodies,
            self.by_type,
            self.records,
        )

    def keep(self, computation: QiecModel) -> None:
        """Keep what the recheck of a body read, once the body has passed.

        Parameters
        ----------
        computation : QiecModel
            The body rechecked since the last `restart`. Nothing is kept for
            one whose recheck enumerated a table.

        Raises
        ------
        KernelError
            If the body applies a type constructor at another telescope than
            the module does.
        """
        reads = RecheckReads(self)
        reads.record_type_constructors(self.base)
        if not any(table.enumerated for table in self._tables()):
            computation.__dict__[_KEPT] = reads


def rechecked_alike(computation: QiecModel, registry: KernelRegistry) -> bool:
    """Whether a body's earlier recheck decides its recheck in a module.

    Parameters
    ----------
    computation : QiecModel
        The body.
    registry : KernelRegistry
        The registry of the module that holds it.

    Returns
    -------
    bool
        True when the body passed a recheck and the registry answers all it
        read alike; its type constructors are then recorded in the registry.

    Raises
    ------
    KernelError
        If the module gives a type constructor the body applies another
        telescope.
    """
    reads = computation.__dict__.get(_KEPT)
    if not isinstance(reads, RecheckReads) or not reads.same_in(registry):
        return False
    reads.record_type_constructors(registry)
    return True


def carry_reads(rechecked: QiecModel, moved: QiecModel) -> None:
    """Give a body the reads of the one it is, apart from source positions.

    Parameters
    ----------
    rechecked : QiecModel
        A body, rechecked or not.
    moved : QiecModel
        The same body at other source origins, which no recheck reads.
    """
    reads = rechecked.__dict__.get(_KEPT)
    if reads is not None:
        moved.__dict__[_KEPT] = reads


_REUSED = "_quivers_reused"
"""The instance entry of a body one program takes from another."""

REFUSED_REUSES: list[str] = []
"""The names of the reused bodies a recheck refused in this process.

A body is reused only where all it refers to is the same, so a refusal means
that what it is held under does not say everything it depends on.
"""


def mark_reused(computation: QiecModel) -> None:
    """Record that a body was lowered for another program.

    Parameters
    ----------
    computation : QiecModel
        The body, as this program holds it.
    """
    computation.__dict__[_REUSED] = True


@contextmanager
def reuse_witnessed(name: str, computation: QiecModel) -> Iterator[None]:
    """Record a refusal within the block when the body is a reused one.

    Parameters
    ----------
    name : str
        The computation's name.
    computation : QiecModel
        Its body, which the block rechecks.

    Yields
    ------
    None
        Control. A refusal goes on to the caller.
    """
    try:
        yield
    except KernelError:
        if computation.__dict__.get(_REUSED):
            REFUSED_REUSES.append(name)
        raise


__all__ = [
    "REFUSED_REUSES",
    "RecheckReads",
    "RecordingRegistry",
    "carry_reads",
    "mark_reused",
    "rechecked_alike",
    "reuse_witnessed",
]
