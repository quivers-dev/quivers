"""Topology for finite-state relations with ordered, typed tapes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from functools import cached_property
from types import MappingProxyType

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.core.objects import StringSet

type Label = int | None
"""A symbol index or ``None`` for epsilon."""

type Words = tuple[tuple[int, ...], ...]
"""One word on each tape in tape order."""

EPSILON = None
"""An arc with epsilon on a tape consumes no symbol on that tape."""


def _check_index(value: int, name: str) -> None:
    """Check that a state, slot, or count is a nonnegative Python integer.

    Parameters
    ----------
    value : int
        The value.
    name : str
        What the value is, for the error.

    Raises
    ------
    TypeError
        If the value is not an `int` (a `bool` is not one).
    ValueError
        If the value is negative.
    """
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


class Arc(ValueModel):
    """One arc occurrence, identified by its position in the arc table.

    Parameters
    ----------
    source, target : int
        The states the arc leaves and enters.
    labels : tuple of Label
        One label per tape: a symbol index, or ``None`` for epsilon.
    weight : int
        The weight slot the arc reads.

    Raises
    ------
    didactic.ValidationError
        If a state or the slot is not a nonnegative integer, or a label is
        neither a nonnegative integer nor ``None``.
    """

    source: int = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    target: int = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    labels: tuple[Label, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    weight: int = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _check_arc(self) -> None:
        """Check the states, the slot, and the label of each tape.

        Raises
        ------
        TypeError
            If a field has the wrong type.
        ValueError
            If a state, slot, or symbol is negative.
        """
        _check_index(self.source, "an arc source")
        _check_index(self.target, "an arc target")
        _check_index(self.weight, "an arc weight slot")
        if type(self.labels) is not tuple:
            raise TypeError("arc labels must be a tuple")
        for label in self.labels:
            if label is not None:
                _check_index(label, "an arc label")


class Boundary(ValueModel):
    """An initial or final state with a weight slot.

    Parameters
    ----------
    state : int
        The state.
    weight : int
        The weight slot its initial or final weight reads.

    Raises
    ------
    didactic.ValidationError
        If the state or the slot is not a nonnegative integer.
    """

    state: int = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    weight: int = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _check_boundary(self) -> None:
        """Check the state and the slot.

        Raises
        ------
        TypeError
            If a field is not an `int`.
        ValueError
            If a field is negative.
        """
        _check_index(self.state, "a boundary state")
        _check_index(self.weight, "a boundary weight slot")


class RelationTopology(ValueModel):
    """Finite directed multigraph independent of its weight values.

    State and symbol IDs start at zero. Tape IDs are positions in
    ``tapes``. The first ``input_tapes`` tapes make up the domain
    and the other tapes make up the codomain. Arc IDs are positions in
    ``arcs``, which can include multiple identical arc records.
    The positions in ``weight_names`` are weight slots. Arc and boundary
    occurrences can refer to the same slot.

    Parameters
    ----------
    tapes : tuple of StringSet
        The tapes, inputs first.
    input_tapes : int
        The number of input tapes.
    n_states : int
        The number of states.
    arcs : tuple of Arc
        The arc table.
    initial, final : tuple of Boundary
        The initial and final states, each at most once.
    weight_names : tuple of str
        The distinct name of each weight slot.

    Raises
    ------
    didactic.ValidationError
        If a table is not a tuple, a state, slot, or symbol is out of
        range, an arc has the wrong number of labels, a boundary table
        repeats a state, or the slot names are empty or repeated.
    """

    tapes: tuple[StringSet, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    input_tapes: int = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    n_states: int = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arcs: tuple[Arc, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    initial: tuple[Boundary, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    final: tuple[Boundary, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    weight_names: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _check_topology(self) -> None:
        """Check the tapes, states, slots, labels, and boundary tables.

        Raises
        ------
        TypeError
            If a table is not a tuple or holds the wrong kind of record.
        ValueError
            If a count, state, slot, or symbol is out of range, an arc has
            the wrong number of labels, a boundary table repeats a state,
            or the slot names are empty or repeated.
        """
        for name in ("tapes", "arcs", "initial", "final", "weight_names"):
            if type(getattr(self, name)) is not tuple:
                raise TypeError(f"a relation's {name} must be a tuple")
        if not self.tapes or not all(
            isinstance(tape, StringSet) for tape in self.tapes
        ):
            raise TypeError("a relation must have one or more StringSet tapes")
        if type(self.input_tapes) is not int or not 0 <= self.input_tapes <= len(
            self.tapes
        ):
            raise ValueError("input_tapes must be between zero and the tape count")
        if type(self.n_states) is not int or self.n_states < 0:
            raise ValueError("n_states must be a nonnegative integer")
        if any(not isinstance(name, str) or not name for name in self.weight_names):
            raise ValueError("weight slot names must be nonempty strings")
        if len(set(self.weight_names)) != len(self.weight_names):
            raise ValueError("weight slot names must be distinct")
        for boundary in (self.initial, self.final):
            if not all(type(mark) is Boundary for mark in boundary):
                raise TypeError("a boundary table must hold Boundary records")
            if len({mark.state for mark in boundary}) != len(boundary):
                raise ValueError(
                    "a state may occur at most once in each boundary table"
                )
            for mark in boundary:
                self._check_state(mark.state)
                self._check_weight(mark.weight)
        alphabet_sizes = tuple(tape.alphabet.cardinality for tape in self.tapes)
        for arc in self.arcs:
            if type(arc) is not Arc:
                raise TypeError("an arc table must hold Arc records")
            self._check_state(arc.source)
            self._check_state(arc.target)
            self._check_weight(arc.weight)
            if len(arc.labels) != len(self.tapes):
                raise ValueError("an arc must have exactly one label per tape")
            for tape, (label, size) in enumerate(
                zip(arc.labels, alphabet_sizes, strict=True)
            ):
                if label is not None and not label < size:
                    raise ValueError(f"invalid symbol {label!r} on tape {tape}")

    @cached_property
    def _final_slots(self) -> Mapping[int, int]:
        """The weight slot of each final state.

        Returns
        -------
        Mapping
            The slot of each final state's weight, by state.
        """
        return MappingProxyType({mark.state: mark.weight for mark in self.final})

    @cached_property
    def _by_label(self) -> Mapping[tuple[int, int, int], tuple[int, ...]]:
        """The arc IDs from each state, grouped by their first label.

        An arc is keyed by its source and its first non-epsilon tape and
        symbol, or ``(-1, -1)`` when every label is epsilon; each group is
        ordered by encoded labels.

        Returns
        -------
        Mapping
            The arc IDs of each (source, tape, symbol) key.
        """
        groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for arc_id, arc in enumerate(self.arcs):
            anchor = (-1, -1)
            for tape, label in enumerate(arc.labels):
                if label is not None:
                    anchor = (tape, label)
                    break
            groups[arc.source, *anchor].append(arc_id)
        return MappingProxyType(
            {
                key: tuple(sorted(ids, key=self._encoded_labels))
                for key, ids in groups.items()
            }
        )

    def _check_state(self, state: int) -> None:
        """Check that a state ID names a state of the topology.

        Parameters
        ----------
        state : int
            The state ID.

        Raises
        ------
        ValueError
            If the ID is not an int in ``range(n_states)``.
        """
        if type(state) is not int or not 0 <= state < self.n_states:
            raise ValueError(f"invalid state ID {state!r}")

    def _check_weight(self, weight: int) -> None:
        """Check that a weight slot names a slot of the topology.

        Parameters
        ----------
        weight : int
            The slot.

        Raises
        ------
        ValueError
            If the slot is not an int indexing ``weight_names``.
        """
        if type(weight) is not int or not 0 <= weight < len(self.weight_names):
            raise ValueError(f"invalid weight slot {weight!r}")

    def _encoded_labels(self, arc_id: int) -> tuple[int, ...]:
        """An arc's labels with epsilon encoded as -1, its sort key in a group.

        Parameters
        ----------
        arc_id : int
            The arc.

        Returns
        -------
        tuple of int
            The encoded labels.
        """
        return tuple(
            -1 if label is None else label for label in self.arcs[arc_id].labels
        )

    def _validate_words(self, words: Words) -> None:
        """Check one word per tape over each tape's alphabet.

        Parameters
        ----------
        words : Words
            The observed words.

        Raises
        ------
        ValueError
            If the word count or a symbol is invalid.
        """
        _validate_tape_words(self.tapes, words)

    def _candidate_arcs(
        self, state: int, words: Words, offsets: tuple[int, ...]
    ) -> Iterator[int]:
        """The arcs from a state that may read the words at their offsets.

        Parameters
        ----------
        state : int
            The source state.
        words : Words
            The observed words.
        offsets : tuple of int
            The read position on each tape.

        Yields
        ------
        int
            The IDs of the candidate arcs, each once.
        """
        # each arc is indexed once by its first non-epsilon label, so every
        # compatible arc is reached without counting an arc of several labels
        # twice
        yield from self._by_label.get((state, -1, -1), ())
        for tape, (word, offset) in enumerate(zip(words, offsets)):
            if offset < len(word):
                yield from self._by_label.get((state, tape, word[offset]), ())


def _reached(roots: Iterable[int], successors: Mapping[int, list[int]]) -> set[int]:
    """Return the states reachable from the supplied roots.

    Parameters
    ----------
    roots : Iterable of int
        The starting states.
    successors : Mapping
        The successor states of each state.

    Returns
    -------
    set of int
        The roots and every state reachable from them.
    """
    reached = set(roots)
    pending = list(reached)
    while pending:
        state = pending.pop()
        for target in successors.get(state, ()):
            if target not in reached:
                reached.add(target)
                pending.append(target)
    return reached


def _validate_tape_words(tapes: tuple[StringSet, ...], words: Words) -> None:
    """Check one word per tape over each tape's alphabet.

    Parameters
    ----------
    tapes : tuple of StringSet
        The tapes.
    words : Words
        The observed words.

    Raises
    ------
    ValueError
        If the word count differs from the tape count or a symbol is outside
        its tape's alphabet.
    """
    if len(words) != len(tapes):
        raise ValueError("a query must supply exactly one word per tape")
    for index, (word, tape) in enumerate(zip(words, tapes)):
        size = tape.alphabet.cardinality
        if any(type(symbol) is not int or not 0 <= symbol < size for symbol in word):
            raise ValueError(f"query word contains an invalid symbol on tape {index}")


__all__ = [
    "Arc",
    "Boundary",
    "EPSILON",
    "Label",
    "RelationTopology",
    "Words",
]
