"""Flat machine arrays in the interchange schema of the structural backends.

Every convention that differs between a Quivers relation and the array
schema a structural backend reads is applied here and nowhere else:

- labels are tape-major, label ``0`` is epsilon and Quivers symbol ``k``
  is label ``k + 1``;
- a machine has one start state, so the weighted initial marks of a
  Quivers relation become all-epsilon arcs from a new start state ``0``,
  and Quivers state ``q`` is array state ``q + 1``;
- a structural backend never reads weight values: leaves carry the
  Boolean encoding with every weight one, and Quivers evaluates weights
  from the provenance of each plan arc through the side tables of its
  leaf;
- when values are exported, ``markov`` weights are probabilities and
  ``logprob`` weights are negated into the negated-logarithm encoding.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import didactic.api as dx
import numpy as np
import numpy.typing as npt

from quivers._values import ValueModel, opaque_by_value
from quivers.core.relations.engine import _faults
from quivers.core.relations.topology import RelationTopology

SCHEMA_VERSION = 2
"""The interchange schema version these arrays follow."""

EPSILON_LABEL = 0
"""The array label of epsilon."""

ABSENT_LABEL = -1
"""The array label of a tape an arc does not carry."""

type IntArray = npt.NDArray[np.int64]
type FloatArray = npt.NDArray[np.float64]


def _indices(values: IntArray) -> npt.NDArray[np.intp]:
    """Convert count and index vectors only at NumPy's pointer-width boundary."""
    if values.dtype == np.intp:
        return values
    limit = np.iinfo(np.intp)
    if values.size and (values.min() < limit.min or values.max() > limit.max):
        raise OverflowError("relation index exceeds this platform's address range")
    return values.astype(np.intp, copy=False)


def frozen_array(array: npt.ArrayLike, dtype: type[np.generic]) -> np.ndarray:
    """A read-only, contiguous array of one element type holding given values.

    Parameters
    ----------
    array : array_like
        The values.
    dtype : type
        The element type.

    Returns
    -------
    numpy.ndarray
        The array itself when it is already read-only, contiguous, of the
        element type, and owns its data (so no writable view reaches it);
        otherwise a read-only copy.
    """
    if (
        isinstance(array, np.ndarray)
        and array.dtype == dtype
        and array.flags.c_contiguous
        and array.flags.owndata
        and not array.flags.writeable
    ):
        return array
    result = np.array(array, dtype=dtype, order="C", copy=True)
    result.setflags(write=False)
    return result


def array_freezer(dtype: type[np.generic]) -> Callable[[npt.ArrayLike], np.ndarray]:
    """The freezer of a model field holding a NumPy array of one element type.

    A field declared
    ``dx.field(opaque=True, extras=opaque_by_value(array_freezer(dtype)))``
    holds a read-only, contiguous array of `dtype`: a value given as any
    array-like is converted (copied unless it is already such an array that
    owns its data), and the field enters the model's equality and hash by its
    element type, shape, and contents.

    Parameters
    ----------
    dtype : type
        The element type, a NumPy scalar type.

    Returns
    -------
    Callable
        The conversion of a value to the field's frozen array.
    """
    return partial(frozen_array, dtype=dtype)


class MachineArrays(ValueModel):
    """A weighted machine as flat arrays, its arcs grouped by source state.

    Parameters
    ----------
    num_tapes : int
        The number of tapes ``T``.
    start : int
        The start state.
    arc_offsets : numpy.ndarray
        ``S + 1`` offsets: the arcs of state ``s`` are ``arc_offsets[s]``
        up to ``arc_offsets[s + 1]``.
    arc_targets : numpy.ndarray
        The target state of each arc.
    arc_labels : numpy.ndarray
        Shape ``(T, A)``, tape-major, epsilon ``0``.
    arc_weights : numpy.ndarray
        The weight of each arc in `encoding`.
    final_weights : numpy.ndarray
        The final weight of each state, the encoding's zero when not final.
    encoding : str
        The weight encoding; ``"boolean"`` for a structural leaf.
    schema_version : int
        The interchange schema version.
    """

    num_tapes: int
    start: int
    arc_offsets: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    arc_targets: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    arc_labels: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    arc_weights: FloatArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.float64))
    )
    final_weights: FloatArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.float64))
    )
    encoding: str = "boolean"
    schema_version: int = SCHEMA_VERSION

    @dx.model_validator()
    def _check_schema(self) -> None:
        """Read flat labels as one row per tape and check the schema.

        Raises
        ------
        ValueError
            If an array has the wrong shape or an index is out of range.
        """
        if self.arc_labels.ndim == 1:
            self._store_opaque(
                "arc_labels",
                frozen_array(self.arc_labels.reshape(self.num_tapes, -1), np.int64),
            )
        self.validate()

    @property
    def num_states(self) -> int:
        """The number of states."""
        return len(self.arc_offsets) - 1

    @property
    def num_arcs(self) -> int:
        """The number of arcs."""
        return len(self.arc_targets)

    @property
    def arc_sources(self) -> IntArray:
        """The source state of each arc, from the offsets."""
        return np.repeat(
            np.arange(self.num_states, dtype=np.int64),
            _indices(np.diff(self.arc_offsets)),
        )

    def validate(self) -> None:
        """Check every invariant of the schema.

        Raises
        ------
        ValueError
            If an array has the wrong shape or an index is out of range.
        """
        states, arcs = self.num_states, self.num_arcs
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version {self.schema_version}")
        if states < 1 or not 0 <= self.start < states:
            raise ValueError("a machine needs a start state among its states")
        if (
            self.arc_offsets[0] != 0
            or self.arc_offsets[-1] != arcs
            or np.any(np.diff(self.arc_offsets) < 0)
        ):
            raise ValueError("arc offsets must rise from 0 to the arc count")
        if self.arc_labels.shape != (self.num_tapes, arcs):
            raise ValueError("arc labels must have one row per tape")
        if self.arc_weights.shape != (arcs,) or self.final_weights.shape != (states,):
            raise ValueError("one weight per arc and one final weight per state")
        if arcs and (self.arc_targets.min() < 0 or self.arc_targets.max() >= states):
            raise ValueError("an arc target is not a state")
        if arcs and self.arc_labels.min() < ABSENT_LABEL:
            raise ValueError("a label below the absent marker")


class LeafTables(ValueModel):
    """What Quivers keeps beside a leaf: the origin and weight slot of each arc.

    Parameters
    ----------
    arc_origin : numpy.ndarray
        The Quivers arc occurrence of each leaf arc, or ``-1 - i`` for the
        arc that carries initial mark ``i``.
    arc_slot : numpy.ndarray
        The Quivers weight slot of each leaf arc.
    final_slot : numpy.ndarray
        The Quivers weight slot of each leaf state's final mark, ``-1``
        when the state is not final.
    """

    arc_origin: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    arc_slot: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    final_slot: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )

    def global_slots(self, mapping: IntArray) -> tuple[IntArray, IntArray]:
        """The global slot of each arc and each state's final weight.

        Parameters
        ----------
        mapping : numpy.ndarray
            The global slot of each of the leaf's slots.

        Returns
        -------
        tuple of numpy.ndarray
            One global slot per arc, and one per state, ``-1`` for a state
            that is not final.
        """
        finals = np.full(len(self.final_slot), -1, dtype=np.int64)
        final = self.final_slot >= 0
        finals[final] = mapping[self.final_slot[final]]
        return np.asarray(mapping[self.arc_slot], dtype=np.int64), finals


def leaf_arrays(topology: RelationTopology) -> tuple[MachineArrays, LeafTables]:
    """Encode a relation topology as a structural leaf and its side tables.

    Parameters
    ----------
    topology : RelationTopology
        The sparse topology of a primitive or materialized relation.

    Returns
    -------
    tuple
        The leaf machine and the tables mapping its arcs and final states
        back to Quivers arc occurrences and weight slots.
    """
    tapes = len(topology.tapes)
    initial = topology.initial
    n_arcs = len(topology.arcs)
    sources = np.fromiter(
        (arc.source + 1 for arc in topology.arcs), dtype=np.int64, count=n_arcs
    )
    order = np.argsort(sources, kind="stable")
    labels = np.zeros((tapes, n_arcs), dtype=np.int64)
    targets = np.empty(n_arcs, dtype=np.int64)
    slots = np.empty(n_arcs, dtype=np.int64)
    for index, arc in enumerate(topology.arcs):
        targets[index] = arc.target + 1
        slots[index] = arc.weight
        for tape, label in enumerate(arc.labels):
            labels[tape, index] = to_array_label(label)
    states = topology.n_states + 1
    all_targets = np.concatenate(
        (np.array([mark.state + 1 for mark in initial], dtype=np.int64), targets[order])
    )
    all_labels = np.concatenate(
        (np.zeros((tapes, len(initial)), dtype=np.int64), labels[:, order]), axis=1
    )
    origin = np.concatenate((-1 - np.arange(len(initial), dtype=np.int64), order))
    all_slots = np.concatenate(
        (np.array([mark.weight for mark in initial], dtype=np.int64), slots[order])
    )
    if "tied_slot" in _faults.ACTIVE:
        # a tied weight read from the slot after its own
        shared = (
            np.bincount(_indices(all_slots), minlength=len(topology.weight_names)) > 1
        )
        wrong = shared[all_slots]
        all_slots = np.where(
            wrong, (all_slots + 1) % len(topology.weight_names), all_slots
        )
    counts = np.bincount(_indices(sources), minlength=states)
    counts[0] = len(initial)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    final_slot = np.full(states, -1, dtype=np.int64)
    for mark in topology.final:
        final_slot[mark.state + 1] = mark.weight
    machine = MachineArrays(
        num_tapes=tapes,
        start=0,
        arc_offsets=offsets,
        arc_targets=all_targets,
        arc_labels=all_labels,
        arc_weights=np.ones(len(all_targets)),
        final_weights=(final_slot >= 0).astype(np.float64),
    )
    return machine, LeafTables(
        arc_origin=origin, arc_slot=all_slots, final_slot=final_slot
    )


def to_array_label(symbol: int | None) -> int:
    """Encode a Quivers symbol or epsilon as an array label.

    Parameters
    ----------
    symbol : int or None
        A zero-based symbol, or None for epsilon.

    Returns
    -------
    int
        The array label.
    """
    if symbol is None:
        return EPSILON_LABEL
    return symbol + 1


def from_array_label(label: int) -> int | None:
    """Decode an array label as a Quivers symbol or epsilon.

    Parameters
    ----------
    label : int
        An array label other than the absent marker.

    Returns
    -------
    int or None
        The zero-based symbol, or None for epsilon.
    """
    if label == ABSENT_LABEL:
        raise ValueError("an absent label has no Quivers symbol")
    return None if label == EPSILON_LABEL else label - 1


def encode_weights(values: FloatArray, algebra: str) -> tuple[FloatArray, str]:
    """Encode Quivers weight values in a backend's weight encoding.

    Parameters
    ----------
    values : numpy.ndarray
        Weights in the relation's algebra.
    algebra : str
        ``"markov"`` (probabilities) or ``"logprob"`` (log probabilities).

    Returns
    -------
    tuple
        The encoded values and the encoding's name.
    """
    if algebra == "markov":
        return np.asarray(values, dtype=np.float64), "probability"
    if algebra == "logprob":
        return -np.asarray(values, dtype=np.float64), "log"
    raise ValueError(f"no weight encoding for the algebra {algebra!r}")


def decode_weights(values: FloatArray, encoding: str) -> tuple[FloatArray, str]:
    """Decode backend weights into a Quivers algebra.

    Parameters
    ----------
    values : numpy.ndarray
        Weights in the backend's encoding.
    encoding : str
        ``"probability"`` or ``"log"`` (negated logarithms).

    Returns
    -------
    tuple
        The values and the Quivers algebra's name.
    """
    if encoding == "probability":
        return np.asarray(values, dtype=np.float64), "markov"
    if encoding == "log":
        return -np.asarray(values, dtype=np.float64), "logprob"
    raise ValueError(f"no Quivers algebra for the encoding {encoding!r}")


__all__ = [
    "ABSENT_LABEL",
    "EPSILON_LABEL",
    "SCHEMA_VERSION",
    "LeafTables",
    "MachineArrays",
    "decode_weights",
    "encode_weights",
    "from_array_label",
    "leaf_arrays",
    "to_array_label",
]
