"""Wavefront evaluation of the regular lattice of a machine and observed words.

When at most two tapes are observed, the observation graph of a machine
is a grid of word positions times machine states, and no search is
needed: a cell's states are the machine's, and an arc either consumes a
symbol on some observed tapes or on none. The arcs that consume nothing
form one matrix ``E`` shared by every cell, closed once as ``E*``. The
arcs that consume a symbol on a set of observed tapes form one matrix
per symbol tuple, the linear representation of the weighted automaton.
All cells on an anti-diagonal of the grid depend only on the two before
it, so the forward recursion is one batched tensor step per
anti-diagonal (one per position for a single observed tape), as in the
vectorized forward algorithms of connectionist temporal classification
and transducer losses. An unobserved tape's labels are not read, which
sums over its words.

Words of a batch are padded with a symbol whose matrices are zero, so a
padded position is unreachable and each item reads its total at its own
final cell.
"""

from __future__ import annotations

from functools import cached_property
from math import inf

import didactic.api as dx
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from quivers._values import OPAQUE_BY_VALUE, ValueModel, opaque_by_value
from quivers.core.relations.engine import _faults
from quivers.core.relations.engine.evaluate import (
    LOG,
    kleene_star,
    safe_logsumexp,
    scatter_logsumexp,
)
from quivers.core.relations.engine.interchange import (
    EPSILON_LABEL,
    IntArray,
    MachineArrays,
    array_freezer,
)
from quivers.core.relations.queries import (
    ProductiveEpsilonCycleError,
    RelationLimitError,
)

_MAX_TABLE = 1 << 22


class LatticeMachine(ValueModel):
    """The arcs of a leaf machine classified by the observed tapes they consume.

    Parameters
    ----------
    leaf : MachineArrays
        The leaf machine.
    arc_slot : numpy.ndarray
        The weight slot of each leaf arc.
    final_slot : numpy.ndarray
        The final weight slot of each leaf state, ``-1`` when not final.
    observed : tuple of int
        The observed tapes, at most two.
    alphabets : tuple of int
        The number of symbols of each observed tape.
    """

    leaf: MachineArrays = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arc_slot: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    final_slot: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    observed: tuple[int, ...]
    alphabets: tuple[int, ...]

    @cached_property
    def moves(self) -> np.ndarray:
        """Which observed tapes each arc consumes, shape ``(A, k)``."""
        labels = self.leaf.arc_labels[list(self.observed)]
        return (labels != EPSILON_LABEL).T

    @cached_property
    def classes(
        self,
    ) -> tuple[tuple[tuple[bool, ...], torch.Tensor, torch.Tensor], ...]:
        """For each move pattern, its arcs and their cells in its matrix table."""
        size = self.leaf.num_states
        sources = self.leaf.arc_sources
        targets = self.leaf.arc_targets
        labels = self.leaf.arc_labels[list(self.observed)] - 1
        result = []
        for pattern in self._patterns:
            mask = np.all(self.moves == np.array(pattern, dtype=bool), axis=1)
            arcs = np.flatnonzero(mask)
            cell = sources[arcs] * size + targets[arcs]
            stride = size * size
            for column in reversed([c for c, moved in enumerate(pattern) if moved]):
                cell = cell + labels[column, arcs] * stride
                stride *= self.alphabets[column]
            result.append(
                (pattern, torch.as_tensor(arcs.copy()), torch.as_tensor(cell.copy()))
            )
        return tuple(result)

    @property
    def _patterns(self) -> tuple[tuple[bool, ...], ...]:
        count = len(self.observed)
        if count == 0:
            return ((),)
        if count == 1:
            return ((False,), (True,))
        return ((False, False), (True, False), (False, True), (True, True))

    def table_size(self) -> int:
        """Entries of the largest symbol matrix table."""
        size = self.leaf.num_states**2
        return size * int(np.prod(self.alphabets)) if self.alphabets else size

    def check_closure(self, closure: int | None) -> None:
        """Refuse a cycle of non-consuming arcs beyond the closure limit.

        Parameters
        ----------
        closure : int or None
            The largest component order solved; zero refuses any cycle.

        Raises
        ------
        ProductiveEpsilonCycleError
            If a cycle exists and the limit is zero.
        RelationLimitError
            If a cyclic component is larger than the limit.
        """
        arcs = self.classes[0][1].numpy()
        size = self.leaf.num_states
        sources = self.leaf.arc_sources[arcs]
        targets = self.leaf.arc_targets[arcs]
        graph = csr_matrix((np.ones(len(arcs)), (sources, targets)), shape=(size, size))
        _, labels = connected_components(graph, directed=True, connection="strong")
        inner = labels[sources] == labels[targets]
        if not inner.any():
            return
        if closure == 0:
            raise ProductiveEpsilonCycleError(
                "fixed-word path sum requires closure of a productive epsilon cycle"
            )
        order = np.bincount(labels)[np.unique(labels[sources[inner]])].max()
        if closure is not None and order > closure:
            raise RelationLimitError("fixed-word closure exceeds max_closure_size")

    def tables(self, log_slots: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The log matrix table of every move pattern at the slot weights.

        The first table is the star of the non-consuming arcs.

        Parameters
        ----------
        log_slots : torch.Tensor
            The log weight of each slot.

        Returns
        -------
        tuple of torch.Tensor
            ``E*`` of shape ``(Q, Q)``, then one table per consuming
            pattern of shape ``(symbols..., Q, Q)``.
        """
        size = self.leaf.num_states
        slots = torch.as_tensor(self.arc_slot.copy())
        result = []
        for pattern, arcs, cells in self.classes:
            shape = tuple(
                self.alphabets[c] for c, moved in enumerate(pattern) if moved
            ) + (size, size)
            weights = log_slots.index_select(0, slots.index_select(0, arcs))
            table = scatter_logsumexp(weights, cells, int(np.prod(shape))).reshape(
                shape
            )
            if not any(pattern):
                if "skip_closure" in _faults.ACTIVE:
                    table = torch.where(
                        torch.eye(size, dtype=torch.bool), 0.0, -inf
                    ).to(table.dtype)
                else:
                    table = kleene_star(table.unsqueeze(0), LOG).squeeze(0)
            result.append(table)
        return tuple(result)

    def final(self, log_slots: torch.Tensor) -> torch.Tensor:
        """The log final weight of each machine state."""
        slots = torch.as_tensor(self.final_slot.copy())
        # a non-final state reads an appended zero, so a machine with no
        # slot at all (no final state) needs no slot to read
        padded = torch.cat((log_slots, log_slots.new_full((1,), -inf)))
        return padded.index_select(0, torch.where(slots >= 0, slots, len(log_slots)))


def _apply(vectors: torch.Tensor, matrices: torch.Tensor) -> torch.Tensor:
    """Log vector-matrix products: ``vectors (..., Q)``, ``matrices (..., Q, Q)``."""
    return safe_logsumexp(vectors.unsqueeze(-1) + matrices, -2)


def wavefront(
    machine: LatticeMachine,
    log_slots: torch.Tensor,
    words: tuple[tuple[tuple[int, ...], ...], ...],
) -> torch.Tensor:
    """Log path sums of a batch of observations by anti-diagonal steps.

    Parameters
    ----------
    machine : LatticeMachine
        The classified machine.
    log_slots : torch.Tensor
        The log slot weights, shared by the batch.
    words : tuple
        For each batch item, one word per observed tape.

    Returns
    -------
    torch.Tensor
        One log path sum per batch item.
    """
    count = len(machine.observed)
    size = machine.leaf.num_states
    tables = machine.tables(log_slots)
    star = tables[0]
    final = machine.final(log_slots)
    batch = len(words)
    start = log_slots.new_full((batch, size), -inf)
    start[:, machine.leaf.start] = 0.0
    origin = _apply(start, star)
    if count == 0:
        return safe_logsumexp(origin + final, -1)
    lengths = np.array([[len(word) for word in item] for item in words], dtype=np.int64)
    longest = lengths.max(axis=0)
    padded = []
    for column in range(count):
        # the pad symbol indexes a zero matrix appended to each table
        pad = machine.alphabets[column]
        array = np.full((batch, int(longest[column])), pad, dtype=np.int64)
        for row, item in enumerate(words):
            array[row, : len(item[column])] = item[column]
        padded.append(torch.as_tensor(array))
    closed = bool(machine.classes[0][1].numel())
    if closed:
        # every consuming step is followed by the closure, so it is folded
        # into each symbol's matrix once per call
        tables = (star, *(_apply(table, star) for table in tables[1:]))
    if count == 1:
        table = torch.cat((tables[1], tables[1].new_full((1, size, size), -inf)))
        steps = [origin]
        alpha = origin
        every = table.index_select(0, padded[0].reshape(-1)).reshape(
            batch, -1, size, size
        )
        for matrices in every.unbind(1):
            alpha = _apply(alpha, matrices)
            steps.append(alpha)
        stacked = torch.stack(steps, dim=1)
        ends = torch.as_tensor(lengths[:, 0])
        last = stacked[torch.arange(batch), ends]
        return safe_logsumexp(last + final, -1)
    return _grid(machine, tables, final, origin, padded, lengths)


def _grid(
    machine: LatticeMachine,
    tables: tuple[torch.Tensor, ...],
    final: torch.Tensor,
    origin: torch.Tensor,
    padded: list[torch.Tensor],
    lengths: np.ndarray,
) -> torch.Tensor:
    size = machine.leaf.num_states
    star, right, down, both = tables
    sx, sy = machine.alphabets
    pad = -inf
    right = torch.cat((right, right.new_full((1, size, size), pad)))
    down = torch.cat((down, down.new_full((1, size, size), pad)))
    both = torch.cat((both, both.new_full((sx, 1, size, size), -inf)), dim=1)
    both = torch.cat((both, both.new_full((1, sy + 1, size, size), -inf)))
    both = both.reshape(-1, size, size)
    xs, ys = padded
    batch, n, m = xs.shape[0], xs.shape[1], ys.shape[1]
    # a diagonal holds every input position i; cell (i, d - i) reads the
    # input symbol before i and the output symbol before d - i, and a
    # position outside a word reads the pad symbol, whose matrices are zero
    pad_column = torch.full((batch, 1), sx, dtype=torch.long)
    x_before = torch.cat((pad_column, xs), dim=1)
    y_padded = torch.cat((ys, torch.full((batch, 1), sy, dtype=torch.long)), dim=1)
    steps = n + m
    j = np.arange(1, steps + 1)[:, None] - np.arange(n + 1)[None, :]
    y_index = torch.as_tensor(np.where((j >= 1) & (j <= m), j - 1, m))
    y_before = y_padded[:, y_index]
    pair = x_before[:, None, :] * (sy + 1) + y_before
    shape = (batch, steps, n + 1, size, size)
    # the matrices of the three moves into every cell of every diagonal,
    # gathered once, side by side along the source dimension
    joined = torch.cat(
        (
            right.index_select(0, x_before.reshape(-1))
            .reshape(batch, 1, n + 1, size, size)
            .expand(shape),
            down.index_select(0, y_before.reshape(-1)).reshape(shape),
            both.index_select(0, pair.reshape(-1)).reshape(shape),
        ),
        dim=-2,
    )
    # one view per diagonal, so the backward pass assembles one gradient
    moves = joined.unbind(1)
    blank = origin.new_full((batch, 1, size), -inf)
    first = torch.cat(
        (origin.unsqueeze(1), origin.new_full((batch, n, size), -inf)), dim=1
    )
    empty = first.new_full(first.shape, -inf)
    diagonals = [first]
    for d in range(1, steps + 1):
        previous = diagonals[-1]
        earlier = (
            diagonals[-1 if "shift_diagonal" in _faults.ACTIVE else -2]
            if d >= 2
            else empty
        )
        stacked = torch.cat(
            (
                torch.cat((blank, previous[:, :-1]), dim=1),
                previous,
                torch.cat((blank, earlier[:, :-1]), dim=1),
            ),
            dim=-1,
        )
        diagonals.append(_apply(stacked, moves[d - 1]))
    if "padded_readout" in _faults.ACTIVE:
        lengths = np.broadcast_to(np.array([n, m]), lengths.shape)
    ends = torch.as_tensor(lengths[:, 0] + lengths[:, 1])
    rows = torch.arange(batch)
    stacked_all = torch.stack(diagonals, dim=1)
    last = stacked_all[rows, ends, torch.as_tensor(lengths[:, 0])]
    return safe_logsumexp(last + final, -1)


def lattice_machine(
    leaf: MachineArrays,
    arc_slot: np.ndarray,
    final_slot: np.ndarray,
    observed: tuple[int, ...],
    alphabets: tuple[int, ...],
) -> LatticeMachine | None:
    """Classify a machine for wavefront evaluation, or None when it does not apply.

    Parameters
    ----------
    leaf : MachineArrays
        The leaf machine.
    arc_slot, final_slot : numpy.ndarray
        Its weight-slot tables.
    observed : tuple of int
        The observed tapes.
    alphabets : tuple of int
        The number of symbols of each observed tape.

    Returns
    -------
    LatticeMachine or None
        The classified machine, or None for more than two observed tapes
        or symbol matrix tables beyond the size budget.
    """
    if len(observed) > 2:
        return None
    machine = LatticeMachine(
        leaf=leaf,
        arc_slot=arc_slot,
        final_slot=final_slot,
        observed=observed,
        alphabets=alphabets,
    )
    if machine.table_size() > _MAX_TABLE:
        return None
    return machine


__all__: list[str] = []
