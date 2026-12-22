"""The NumPy reference implementation of the structural backend interface.

The reference expands the observation of a machine breadth first over
arrays of frontier states: a plan state is a leaf state paired with an
offset into each observed word, every arc of a frontier state is matched
against the observed symbols at once, and new states are numbered in the
order they are found. The plan is then trimmed to the states that are
reachable from the start and reach a final state, and its strongly
connected components are numbered in topological order of the
condensation. Every other backend is compared against this one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from quivers._numpy_indices import _indices
from quivers._lazy import lazy_module
from quivers.core.relations._cyclic import _components
from quivers.core.relations.engine.backend import (
    Leaf,
    Limits,
    Observation,
    Recipe,
    StructuralPlan,
)
from quivers.core.relations.switches import CompileOptions
from quivers.core.relations.engine.interchange import (
    EPSILON_LABEL,
    IntArray,
    MachineArrays,
)
from quivers.core.relations.queries import RelationLimitError

if TYPE_CHECKING:
    import scipy.sparse as sparse
else:
    sparse = lazy_module("scipy.sparse")


def _ranges(starts: IntArray, counts: IntArray) -> tuple[IntArray, IntArray]:
    """Expand ``[start, start + count)`` ranges into flat indices and owners."""
    total = int(counts.sum())
    owners = np.repeat(np.arange(len(starts), dtype=np.int64), _indices(counts))
    if not total:
        return np.zeros(0, dtype=np.int64), owners
    first = np.repeat(
        starts - np.concatenate(([0], np.cumsum(counts)[:-1])), _indices(counts)
    )
    return first + np.arange(total, dtype=np.int64), owners


def _observe(
    leaf: MachineArrays, observation: Observation, limits: Limits
) -> tuple[IntArray, IntArray, IntArray, IntArray, IntArray, IntArray, int]:
    """Expand the observation graph of one machine from its start state.

    Returns
    -------
    tuple
        Plan-state leaf states, plan-state offsets ``(S, k)``, arc sources,
        targets, leaf arcs, final plan states, and the arc matches examined.
    """
    observed = [tape for tape, word in enumerate(observation) if word is not None]
    present = [word for word in observation if word is not None]
    lengths = np.array([len(word) for word in present], dtype=np.int64)
    # each word ends in a sentinel no label equals, so a position at the
    # end of its word reads it
    words = [
        np.concatenate((np.asarray(word, dtype=np.int64) + 1, [-2])) for word in present
    ]
    radix = np.concatenate(([1], np.cumprod(lengths + 1))).astype(np.int64)
    cells = int(radix[-1])
    labels = leaf.arc_labels[observed] if observed else np.zeros((0, leaf.num_arcs))
    moves = labels != EPSILON_LABEL
    degree = np.diff(leaf.arc_offsets)
    dense = leaf.num_states * cells <= 1 << 24
    index = np.full(leaf.num_states * cells, -1, dtype=np.int64) if dense else None
    table: dict[int, int] = {}

    state_q: list[np.ndarray] = [np.array([leaf.start], dtype=np.int64)]
    state_o: list[np.ndarray] = [np.zeros((1, len(observed)), dtype=np.int64)]
    start_key = leaf.start * cells
    if index is not None:
        index[start_key] = 0
    else:
        table[start_key] = 0
    count = 1
    frontier_ids = np.array([0], dtype=np.int64)
    frontier_q, frontier_o = state_q[0], state_o[0]
    arc_s, arc_t, arc_a = [], [], []
    examined = 0
    while len(frontier_ids):
        flat, owner = _ranges(leaf.arc_offsets[frontier_q], degree[frontier_q])
        offsets = frontier_o[owner]
        keep = np.ones(len(flat), dtype=bool)
        advanced = offsets.copy()
        for column, word in enumerate(words):
            label = labels[column, flat]
            move = moves[column, flat]
            position = offsets[:, column]
            keep &= ~move | (word[position] == label)
            advanced[:, column] = position + move
        flat, owner, advanced = flat[keep], owner[keep], advanced[keep]
        examined += len(flat)
        if limits.max_work is not None and examined > limits.max_work:
            raise RelationLimitError("fixed-word path plan exceeds max_work")
        targets = leaf.arc_targets[flat]
        keys = targets * cells + (advanced * radix[:-1]).sum(axis=1)
        if index is not None:
            found = index[keys]
        else:
            found = np.array([table.get(int(key), -1) for key in keys], dtype=np.int64)
        fresh_keys, first = np.unique(keys[found < 0], return_index=True)
        order = np.argsort(first, kind="stable")
        fresh_keys = fresh_keys[order]
        new_ids = count + np.arange(len(fresh_keys), dtype=np.int64)
        if index is not None:
            index[fresh_keys] = new_ids
            found = index[keys]
        else:
            table.update(zip(fresh_keys.tolist(), new_ids.tolist(), strict=True))
            found = np.array([table[int(key)] for key in keys], dtype=np.int64)
        count += len(fresh_keys)
        if limits.max_states is not None and count > limits.max_states:
            raise RelationLimitError("fixed-word path plan exceeds max_states")
        arc_s.append(frontier_ids[owner])
        arc_t.append(found)
        arc_a.append(flat)
        frontier_q = fresh_keys // cells
        rest = fresh_keys % cells
        frontier_o = (
            (rest[:, None] // radix[None, :-1]) % (lengths + 1)[None, :]
            if observed
            else np.zeros((len(fresh_keys), 0), dtype=np.int64)
        )
        frontier_ids = new_ids
        state_q.append(frontier_q)
        state_o.append(frontier_o)
    plan_q = np.concatenate(state_q)
    plan_o = np.concatenate(state_o)
    finished = np.all(plan_o == lengths[None, :], axis=1)
    finals = np.flatnonzero(finished & (leaf.final_weights[plan_q] != 0))
    return (
        plan_q,
        plan_o,
        np.concatenate(arc_s),
        np.concatenate(arc_t),
        np.concatenate(arc_a),
        finals,
        examined,
    )


def _reached(
    count: int, sources: IntArray, targets: IntArray, roots: IntArray
) -> np.ndarray:
    """Mark the states reachable from the roots along the given arcs."""
    reached = np.zeros(count, dtype=bool)
    reached[roots] = True
    order = np.argsort(sources, kind="stable")
    sources, targets = sources[order], targets[order]
    starts = np.searchsorted(sources, np.arange(count + 1))
    frontier = np.unique(roots)
    while len(frontier):
        flat, _ = _ranges(starts[frontier], starts[frontier + 1] - starts[frontier])
        nxt = np.unique(targets[flat])
        frontier = nxt[~reached[nxt]]
        reached[frontier] = True
    return reached


def _component_labels(
    count: int, sources: IntArray, targets: IntArray
) -> tuple[int, IntArray]:
    """Label strongly connected components, using SciPy when installed."""
    try:
        matrix = sparse.csr_matrix
    except ModuleNotFoundError as error:
        if error.name != "scipy":
            raise
        outgoing: list[list[tuple[int, int]]] = [[] for _ in range(count)]
        incoming: list[list[int]] = [[] for _ in range(count)]
        for arc, (source, target) in enumerate(zip(sources, targets, strict=True)):
            outgoing[source].append((int(target), arc))
            incoming[target].append(int(source))
        edges = [tuple(row) for row in outgoing]
        labels = np.empty(count, dtype=np.int64)
        number = 0
        for members in _components(edges, incoming, set(range(count))):
            labels[list(members)] = number
            number += 1
        return number, labels

    graph = matrix((np.ones(len(sources)), (sources, targets)), shape=(count, count))
    number, labels = sparse.csgraph.connected_components(
        graph, directed=True, connection="strong"
    )
    return number, labels.astype(np.int64, copy=False)


def components_in_order(
    count: int, sources: IntArray, targets: IntArray
) -> tuple[IntArray, np.ndarray]:
    """Number the strongly connected components in topological order.

    Parameters
    ----------
    count : int
        The number of states.
    sources, targets : numpy.ndarray
        The arcs.

    Returns
    -------
    tuple
        The component of each state, numbered so that every arc goes from
        a component to itself or to a later one, and whether each
        component has an internal arc.
    """
    if count == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
    number, labels = _component_labels(count, sources, targets)
    inner = labels[sources] == labels[targets]
    cyclic = np.zeros(number, dtype=bool)
    cyclic[labels[sources[inner]]] = True
    cross = ~inner
    cs, ct = labels[sources[cross]], labels[targets[cross]]
    pairs = np.unique(np.stack((cs, ct)), axis=1) if len(cs) else np.zeros((2, 0), int)
    indegree = np.bincount(_indices(pairs[1]), minlength=number)
    order = np.argsort(pairs[0], kind="stable")
    ps, pt = pairs[0][order], pairs[1][order]
    starts = np.searchsorted(ps, np.arange(number + 1))
    rank = np.full(number, -1, dtype=np.int64)
    frontier = np.flatnonzero(indegree == 0)
    position = 0
    while len(frontier):
        rank[frontier] = position + np.arange(len(frontier))
        position += len(frontier)
        flat, _ = _ranges(starts[frontier], starts[frontier + 1] - starts[frontier])
        nxt = pt[flat]
        np.subtract.at(indegree, nxt, 1)
        candidates = np.unique(nxt)
        frontier = candidates[indegree[candidates] == 0]
    if position != number:
        raise AssertionError("the condensation of a graph is acyclic")
    renumbered = np.empty(number, dtype=bool)
    renumbered[rank] = cyclic
    return rank[labels], renumbered


class NumpyBackend:
    """The reference structural backend: plain NumPy, no compiled code."""

    name = "numpy"

    def compile_plan(
        self,
        leaves: tuple[MachineArrays, ...],
        recipe: Recipe,
        observation: Observation,
        limits: Limits,
        options: CompileOptions = CompileOptions(),
    ) -> StructuralPlan:
        """Compile the trimmed observation plan of a recipe over leaves.

        Parameters
        ----------
        leaves : tuple of MachineArrays
            The leaf machines.
        recipe : Recipe
            The relation; the reference compiles a single leaf, and derived
            relations reach it materialized.
        observation : Observation
            One word or None per tape.
        limits : Limits
            The construction limits.
        options : CompileOptions
            Internal switches.

        Returns
        -------
        StructuralPlan
            The plan.

        Raises
        ------
        NotImplementedError
            For a recipe other than a single leaf.
        RelationLimitError
            If a limit is exceeded.
        """
        if not isinstance(recipe, Leaf):
            raise NotImplementedError(
                "the reference backend compiles a recipe once it is materialized"
            )
        leaf = leaves[recipe.index]
        if len(observation) != leaf.num_tapes:
            raise ValueError("an observation needs one entry per tape")
        q, o, sources, targets, arcs, finals, examined = _observe(
            leaf, observation, limits
        )
        visited = len(q)
        keep = _reached(visited, targets, sources, finals)
        if not keep[0]:
            keep[:] = False
        live = keep[sources] & keep[targets]
        renumber = np.full(visited, -1, dtype=np.int64)
        renumber[keep] = np.arange(int(keep.sum()), dtype=np.int64)
        sources, targets, arcs = (
            renumber[sources[live]],
            renumber[targets[live]],
            arcs[live],
        )
        q, o = q[keep], o[keep]
        finals = renumber[finals[keep[finals]]]
        count = len(q)
        if count == 0:
            q = np.array([leaf.start], dtype=np.int64)
            o = np.zeros((1, o.shape[1]), dtype=np.int64)
            count = 1
            finals = np.zeros(0, dtype=np.int64)
        order = np.lexsort((arcs, sources))
        sources, targets, arcs = sources[order], targets[order], arcs[order]
        offsets = np.searchsorted(sources, np.arange(count + 1)).astype(np.int64)
        final_weights = np.zeros(count)
        final_weights[finals] = 1.0
        machine = MachineArrays(
            num_tapes=leaf.num_tapes,
            start=0,
            arc_offsets=offsets,
            arc_targets=targets,
            arc_labels=leaf.arc_labels[:, arcs],
            arc_weights=np.ones(len(arcs)),
            final_weights=final_weights,
        )
        observed = o.shape[1]
        leaves_count = 1 + observed
        state_leaves = np.concatenate((q[:, None], o), axis=1)
        # one machine-leaf source per arc; an acceptor arc is its offset
        moves = (
            machine.arc_labels[
                [t for t, word in enumerate(observation) if word is not None]
            ]
            != EPSILON_LABEL
        )
        per_pair = np.concatenate(
            (np.ones((len(arcs), 1), dtype=np.int64), moves.T.astype(np.int64)), axis=1
        )
        source_offsets = np.concatenate(([0], np.cumsum(per_pair.reshape(-1))))
        indices = [arcs[:, None]]
        if observed:
            indices.append(o[sources][:, :])
        stacked = np.concatenate(indices, axis=1)
        source_indices = stacked.reshape(-1)[per_pair.reshape(-1).astype(bool)]
        final_pairs = np.zeros((count, leaves_count), dtype=np.int64)
        final_pairs[finals] = 1
        final_offsets = np.concatenate(([0], np.cumsum(final_pairs.reshape(-1))))
        final_states = state_leaves.reshape(-1)[final_pairs.reshape(-1).astype(bool)]
        components, cyclic = components_in_order(count, sources, targets)
        return StructuralPlan(
            machine=machine,
            num_leaves=leaves_count,
            num_nodes=0,
            state_leaves=state_leaves,
            state_filters=np.zeros((count, 0), dtype=np.int64),
            arc_source_offsets=source_offsets.astype(np.int64),
            arc_source_kinds=np.zeros(len(source_indices), dtype=np.uint8),
            arc_source_indices=source_indices.astype(np.int64),
            final_source_offsets=final_offsets.astype(np.int64),
            final_source_kinds=np.ones(len(final_states), dtype=np.uint8),
            final_source_indices=final_states.astype(np.int64),
            components=components,
            component_cyclic=cyclic,
            visited_states=visited,
            examined_arcs=examined,
        )


__all__ = ["NumpyBackend"]
