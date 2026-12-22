"""Constant leaves: a machine with no live weight, optimized once before planning.

A leaf whose every weight slot holds a constant, such as a lexicon or a
language model read from a file, denotes a fixed weighted relation, so any
machine with the same weighted relation may stand in for it in a plan.
`optimize_constant_leaf` trims the leaf to the states that are reachable
from the start and reach a final state along arcs of nonzero weight. When
asked to, and when the trimmed machine is acyclic, it then determinizes and
minimizes it through ArcWeight in the log semiring (Mohri 1997, 2000). Each
tuple of tape labels is read as one symbol of an acceptor, the all-epsilon
tuple included, so the weighted language over label tuples is unchanged and
with it the weighted relation, which is that language's image under
concatenation on every tape.

The optimized machine keeps the relation and not the paths: paths with one
label sequence become one path. A path sum over a recipe that contains the
leaf, and the derivative of that sum with respect to the weights of its
other leaves, are therefore unchanged, while the path law of the recipe
(its entropy, its best path, a sampled path) is not, and is answered on the
authored leaf.

Determinization of an acyclic machine always terminates. A cyclic machine
is only trimmed: weighted determinization of a cyclic machine need not
terminate, and minimizing one would push weights through a cycle, which
can only be approximated. When the minimized machine has more arcs than
the trimmed one, the trimmed one is kept, since both are exact.
"""

from __future__ import annotations

from collections import OrderedDict
from hashlib import blake2b
from types import ModuleType

import numpy as np

from quivers._numpy_indices import _indices
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers.core.relations.engine.interchange import (
    FloatArray,
    IntArray,
    LeafTables,
    MachineArrays,
)
from quivers.core.relations.engine.reference import _reached

_CACHE_SIZE = 32
"""The most optimized leaves kept, keyed by the content of their inputs."""

_CACHE: OrderedDict[bytes, tuple[MachineArrays, LeafTables, FloatArray]] = OrderedDict()


def _key(
    machine: MachineArrays,
    tables: LeafTables,
    log_values: FloatArray,
    determinize: bool,
) -> bytes:
    """A digest of everything the optimized leaf depends on."""
    digest = blake2b(digest_size=32)
    digest.update(np.array([machine.num_tapes, machine.start, determinize]).tobytes())
    for array in (
        machine.arc_offsets,
        machine.arc_targets,
        machine.arc_labels,
        tables.arc_slot,
        tables.final_slot,
        np.ascontiguousarray(log_values, dtype=np.float64),
    ):
        digest.update(np.array(array.shape).tobytes())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.digest()


def _trimmed(
    machine: MachineArrays, arc_log: FloatArray, final_log: FloatArray
) -> tuple[int, IntArray, IntArray, IntArray, FloatArray, FloatArray] | None:
    """The accessible and coaccessible part along arcs of nonzero weight.

    Returns the start, the arc sources, targets, and label columns, and the
    arc and final log weights over the kept states renumbered from zero, or
    None when no accepting path has nonzero weight.
    """
    count = machine.num_states
    live = arc_log > -np.inf
    sources = machine.arc_sources[live]
    targets = machine.arc_targets[live]
    forward = _reached(
        count, sources, targets, np.array([machine.start], dtype=np.int64)
    )
    finals = np.flatnonzero(final_log > -np.inf).astype(np.int64)
    backward = _reached(count, targets, sources, finals)
    kept = forward & backward
    if not kept[machine.start]:
        return None
    # These values become ArcWeight state IDs even on 32-bit workers.
    number = np.cumsum(kept, dtype=np.int64) - 1
    arcs = np.flatnonzero(live)[kept[sources] & kept[targets]]
    return (
        int(number[machine.start]),
        number[machine.arc_sources[arcs]],
        number[machine.arc_targets[arcs]],
        machine.arc_labels[:, arcs],
        arc_log[arcs],
        final_log[kept],
    )


def _minimal(
    aw: ModuleType,
    start: int,
    sources: IntArray,
    targets: IntArray,
    labels: IntArray,
    arc_log: FloatArray,
    final_log: FloatArray,
) -> tuple[int, IntArray, IntArray, IntArray, FloatArray, FloatArray] | None:
    """The determinized and minimized machine, or None when it is cyclic."""
    columns, codes = np.unique(labels, axis=1, return_inverse=True)
    codes = codes.reshape(-1).astype(np.int64) + 1
    order = np.argsort(sources, kind="stable")
    offsets = np.searchsorted(sources[order], np.arange(len(final_log) + 1))
    acceptor = aw.Fst.from_arrays(
        aw.MachineArrays.from_numpy(
            "log",
            start=start,
            final_weights=np.ascontiguousarray(-final_log),
            arc_offsets=offsets.astype(np.int64),
            arc_targets=np.ascontiguousarray(targets[order]),
            arc_labels=np.ascontiguousarray(np.stack((codes[order], codes[order]))),
            arc_weights=np.ascontiguousarray(-arc_log[order]),
        )
    )
    if not aw.is_acyclic(acceptor):
        return None
    result = aw.minimize(aw.determinize(acceptor)).to_arrays()
    if result.num_states == 0:
        return None
    count = int(result.num_states)
    new_sources = np.repeat(
        np.arange(count, dtype=np.int64),
        _indices(np.diff(np.asarray(result.arc_offsets))),
    )
    return (
        int(result.start),
        new_sources,
        np.asarray(result.arc_targets, dtype=np.int64),
        columns[:, np.asarray(result.arc_labels)[0] - 1],
        -np.asarray(result.arc_weights, dtype=np.float64),
        -np.asarray(result.final_weights, dtype=np.float64),
    )


def _leaf(
    num_tapes: int,
    start: int,
    sources: IntArray,
    targets: IntArray,
    labels: IntArray,
    arc_log: FloatArray,
    final_log: FloatArray,
) -> tuple[MachineArrays, LeafTables, FloatArray]:
    """A structural leaf whose slots are the distinct weights of its arcs and finals."""
    count = len(final_log)
    order = np.argsort(sources, kind="stable")
    final = final_log > -np.inf
    values, slots = np.unique(
        np.concatenate((arc_log[order], final_log[final])), return_inverse=True
    )
    slots = slots.reshape(-1).astype(np.int64)
    final_slot = np.full(count, -1, dtype=np.int64)
    final_slot[final] = slots[len(order) :]
    machine = MachineArrays(
        num_tapes=num_tapes,
        start=start,
        arc_offsets=np.searchsorted(sources[order], np.arange(count + 1)),
        arc_targets=targets[order],
        arc_labels=labels[:, order].reshape(num_tapes, len(order)),
        arc_weights=np.ones(len(order)),
        final_weights=final.astype(np.float64),
    )
    # recipe plans read a leaf through its slots only, never its arc origins
    tables = LeafTables(
        arc_origin=np.full(len(order), -1, dtype=np.int64),
        arc_slot=slots[: len(order)],
        final_slot=final_slot,
    )
    return machine, tables, values.astype(np.float64)


def optimize_constant_leaf(
    machine: MachineArrays,
    tables: LeafTables,
    log_values: FloatArray,
    determinize: bool,
) -> tuple[MachineArrays, LeafTables, FloatArray]:
    """A machine with the weighted relation of a constant leaf, trimmed and minimized.

    The result is cached by the content of the arguments, so a leaf shared
    by several queries or runs is optimized once.

    Parameters
    ----------
    machine : MachineArrays
        The structural leaf.
    tables : LeafTables
        Its weight-slot tables.
    log_values : numpy.ndarray
        The natural logarithm of the constant weight of each of the leaf's
        slots, minus infinity for a weight of zero.
    determinize : bool
        Whether an acyclic leaf is also determinized and minimized, which
        ArcWeight does.

    Returns
    -------
    tuple
        The optimized leaf, its tables, whose slots are local to it, and the
        log weight of each of those slots. A leaf with no accepting path of
        nonzero weight becomes one state with no arc and no final weight.

    Raises
    ------
    ValueError
        If a slot of the tables has no value.
    ImportError
        If `determinize` is set and the arcweight package is not installed.
    """
    log_values = np.asarray(log_values, dtype=np.float64)
    used = np.concatenate((tables.arc_slot, tables.final_slot[tables.final_slot >= 0]))
    if len(used) and int(used.max()) >= len(log_values):
        raise ValueError("every slot of a constant leaf needs a value")
    aw = arcweight_module() if determinize else None
    if determinize and aw is None:
        raise ImportError("determinizing a constant leaf needs the arcweight package")
    key = _key(machine, tables, log_values, determinize)
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        return cached
    arc_log = log_values[tables.arc_slot]
    final_log = np.where(
        tables.final_slot >= 0, log_values[np.maximum(tables.final_slot, 0)], -np.inf
    )
    trimmed = _trimmed(machine, arc_log, final_log)
    if trimmed is None:
        empty = np.zeros(0, dtype=np.int64)
        result = _leaf(
            machine.num_tapes,
            0,
            empty,
            empty,
            np.zeros((machine.num_tapes, 0), dtype=np.int64),
            np.zeros(0),
            np.array([-np.inf]),
        )
    else:
        result = _leaf(machine.num_tapes, *trimmed)
        if aw is not None:
            minimal = _minimal(aw, *trimmed)
            if minimal is not None and len(minimal[1]) <= len(trimmed[1]):
                result = _leaf(machine.num_tapes, *minimal)
    _CACHE[key] = result
    if len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return result


__all__ = ["optimize_constant_leaf"]
