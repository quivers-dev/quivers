"""Observation-first plans of recipes, expanded on demand, in NumPy.

Every node of a recipe is a machine that is never built in full: it
expands a frontier of its states into their arcs when a consumer asks,
interns the states it reaches, and caches what it expanded. The
observation is pushed down the recipe before anything is expanded, so
each observed word is matched at the leaf that writes its tape, and the
plan is the accessible part of the product of the observed leaves.

Composition, join, and intersection are products on one tape pair under
the epsilon-sequencing filter of Mohri, Pereira, and Riley (2002): between
two synchronized moves, the left operand's moves that leave the shared
tape unread come first and the right operand's after them, so each pair
of operand paths agreeing on the shared word is one plan path and no
redundant interleaving is counted. A chain of compositions is a nested
product, expanded jointly from the observation outward.

Provenance codes number the arcs and then the final weights of each leaf
occurrence; a plan arc's weight is the product of its sources' weights.
"""

from __future__ import annotations

import didactic.api as dx
import numpy as np

from quivers._numpy_indices import _indices
from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.core.relations.engine import _faults
from quivers.core.relations.engine.backend import (
    Leaf,
    Limits,
    Observation,
    Operation,
    Recipe,
    StructuralPlan,
)
from quivers.core.relations.switches import CompileOptions
from quivers.core.relations.engine.interchange import (
    EPSILON_LABEL,
    IntArray,
    MachineArrays,
)
from quivers.core.relations.engine.reference import (
    _ranges,
    _reached,
    components_in_order,
)
from quivers.core.relations.queries import RelationLimitError

_FIELD = 1 << 30
"""The bound on a node's state ids, so a pair of them packs into one int64."""


class _Budget:
    """The states interned and the arcs produced over every node of one plan."""

    def __init__(self, limits: Limits) -> None:
        self.limits = limits
        self.states = 0
        self.work = 0

    def add_states(self, count: int) -> None:
        self.states += count
        bound = self.limits.max_states
        if (bound is not None and self.states > bound) or self.states >= _FIELD:
            raise RelationLimitError("fixed-word path plan exceeds max_states")

    def add_work(self, count: int) -> None:
        self.work += count
        bound = self.limits.max_work
        if bound is not None and self.work > bound:
            raise RelationLimitError("fixed-word path plan exceeds max_work")


class _Arcs(ValueModel):
    """Arcs of a frontier, scratch arrays of one expansion step.

    Parameters
    ----------
    owner : numpy.ndarray
        The frontier index of each arc's source.
    target : numpy.ndarray
        The target state of each arc.
    labels : numpy.ndarray
        Shape ``(T, n)``: the label of each arc on each tape.
    sources : numpy.ndarray
        Shape ``(n, K)``: the provenance codes of each arc.
    """

    owner: IntArray = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    target: IntArray = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    labels: IntArray = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    sources: IntArray = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    def take(self, index: IntArray) -> _Arcs:
        """The arcs at some positions.

        Parameters
        ----------
        index : numpy.ndarray
            The positions kept.

        Returns
        -------
        _Arcs
            The kept arcs, in the order of `index`.
        """
        return _Arcs(
            owner=self.owner[index],
            target=self.target[index],
            labels=self.labels[:, index],
            sources=self.sources[index],
        )


def _pad(sources: IntArray, width: int) -> IntArray:
    """Widen a source matrix with ``-1`` columns."""
    if sources.shape[1] >= width:
        return sources
    extra = np.full((len(sources), width - sources.shape[1]), -1, dtype=np.int64)
    return np.concatenate((sources, extra), axis=1)


def _stack(parts: list[IntArray], width: int) -> IntArray:
    if not parts:
        return np.zeros((0, width), dtype=np.int64)
    return np.concatenate([_pad(part, width) for part in parts])


class _Interner:
    """Ids for packed int64 keys, numbered in order of first appearance."""

    def __init__(self, budget: _Budget) -> None:
        self.ids: dict[int, int] = {}
        self.keys: list[int] = []
        self.budget = budget

    def __call__(self, keys: IntArray) -> IntArray:
        table = self.ids
        listed = keys.tolist()
        found = [table.get(key, -1) for key in listed]
        fresh = [key for key, value in zip(listed, found, strict=True) if value < 0]
        if fresh:
            fresh = list(dict.fromkeys(fresh))
            self.budget.add_states(len(fresh))
            base = len(self.keys)
            table.update(zip(fresh, range(base, base + len(fresh)), strict=True))
            self.keys.extend(fresh)
            found = [table[key] for key in listed]
        return np.asarray(found, dtype=np.int64).reshape(len(listed))

    def key_of(self, ids: IntArray) -> IntArray:
        keys = np.asarray(self.keys, dtype=np.int64)
        return keys[ids]

    def __len__(self) -> int:
        return len(self.keys)


class _Node:
    """A machine expanded on demand; subclasses define `_expand` and `_final`."""

    tapes: int
    width: int
    final_width: int

    def __init__(self, budget: _Budget) -> None:
        self.budget = budget
        self._done: dict[int, tuple[int, int]] = {}
        self._store: list[_Arcs] = []
        self._chunks: list[tuple[int, int]] = []
        self._flat: _Arcs | None = None

    def expand(self, states: IntArray) -> _Arcs:
        """The arcs of the given states, each with its owner's index in `states`."""
        unique = np.unique(states)
        missing = [s for s in unique.tolist() if s not in self._done]
        if missing:
            produced = self._expand(np.asarray(missing, dtype=np.int64))
            self.budget.add_work(len(produced.owner))
            order = np.argsort(produced.owner, kind="stable")
            produced = produced.take(order)
            counts = np.bincount(_indices(produced.owner), minlength=len(missing))
            base = sum(len(part.owner) for part in self._store)
            starts = base + np.concatenate(([0], np.cumsum(counts)[:-1]))
            for state, start, count in zip(
                missing, starts.tolist(), counts.tolist(), strict=True
            ):
                self._done[state] = (start, count)
            self._store.append(produced)
            self._flat = None
        flat = self._flatten()
        spans = np.array([self._done[s] for s in states.tolist()], dtype=np.int64)
        spans = spans.reshape(len(states), 2)
        index, owner = _ranges(spans[:, 0], spans[:, 1])
        taken = flat.take(index)
        return _Arcs(
            owner=owner, target=taken.target, labels=taken.labels, sources=taken.sources
        )

    def _flatten(self) -> _Arcs:
        if self._flat is None:
            parts = self._store
            width = max([self.width, *(part.sources.shape[1] for part in parts)])
            self._flat = _Arcs(
                owner=np.concatenate([part.owner for part in parts])
                if parts
                else np.zeros(0, dtype=np.int64),
                target=np.concatenate([part.target for part in parts])
                if parts
                else np.zeros(0, dtype=np.int64),
                labels=np.concatenate([part.labels for part in parts], axis=1)
                if parts
                else np.zeros((self.tapes, 0), dtype=np.int64),
                sources=_stack([part.sources for part in parts], width),
            )
            self._store = [self._flat]
        return self._flat

    def final(self, states: IntArray) -> tuple[np.ndarray, IntArray]:
        """Whether each state is final, and the sources of its final weight."""
        return self._final(states)

    def _expand(self, states: IntArray) -> _Arcs:
        raise NotImplementedError

    def _final(self, states: IntArray) -> tuple[np.ndarray, IntArray]:
        raise NotImplementedError


class _LeafNode(_Node):
    def __init__(
        self, budget: _Budget, machine: MachineArrays, arc_base: int, final_base: int
    ) -> None:
        super().__init__(budget)
        self.machine = machine
        self.tapes = machine.num_tapes
        self.width = 1
        self.final_width = 1
        self.arc_base = arc_base
        self.final_base = final_base
        self.degree = np.diff(machine.arc_offsets)

    def expand(self, states: IntArray) -> _Arcs:
        machine = self.machine
        flat, owner = _ranges(machine.arc_offsets[states], self.degree[states])
        self.budget.add_work(len(flat))
        return _Arcs(
            owner=owner,
            target=machine.arc_targets[flat],
            labels=machine.arc_labels[:, flat],
            sources=(self.arc_base + flat)[:, None],
        )

    def _final(self, states: IntArray) -> tuple[np.ndarray, IntArray]:
        mask = self.machine.final_weights[states] != 0
        return mask, (self.final_base + states)[:, None]


class _MapNode(_Node):
    """The same machine with its tapes selected and reordered."""

    def __init__(self, budget: _Budget, child: _Node, order: tuple[int, ...]) -> None:
        super().__init__(budget)
        self.child = child
        self.order = np.asarray(order, dtype=np.int64)
        self.tapes = len(order)
        self.width = child.width
        self.final_width = child.final_width

    def expand(self, states: IntArray) -> _Arcs:
        arcs = self.child.expand(states)
        return _Arcs(
            owner=arcs.owner,
            target=arcs.target,
            labels=arcs.labels[self.order],
            sources=arcs.sources,
        )

    def _final(self, states: IntArray) -> tuple[np.ndarray, IntArray]:
        return self.child.final(states)


class _ObserveNode(_Node):
    """The product of a node with a linear acceptor on each observed tape."""

    def __init__(
        self, budget: _Budget, child: _Node, words: tuple[tuple[int, ...] | None, ...]
    ) -> None:
        super().__init__(budget)
        self.child = child
        self.tapes = child.tapes
        self.width = child.width
        self.final_width = child.final_width
        self.observed = [t for t, word in enumerate(words) if word is not None]
        present = [word for word in words if word is not None]
        self.lengths = np.array([len(word) for word in present], dtype=np.int64)
        # each word ends in a sentinel no label equals
        self.words = [
            np.concatenate((np.asarray(word, dtype=np.int64) + 1, [-2]))
            for word in present
        ]
        self.radix = np.concatenate(([1], np.cumprod(self.lengths + 1))).astype(
            np.int64
        )
        self.cells = int(self.radix[-1])
        self.interner = _Interner(budget)
        self.interner(np.array([0], dtype=np.int64))

    def _split(self, states: IntArray) -> tuple[IntArray, IntArray]:
        keys = self.interner.key_of(states)
        child = keys // self.cells
        rest = keys % self.cells
        offsets = (rest[:, None] // self.radix[None, :-1]) % (self.lengths + 1)[None, :]
        return child, offsets

    def _expand(self, states: IntArray) -> _Arcs:
        child, offsets = self._split(states)
        arcs = self.child.expand(child)
        position = offsets[arcs.owner]
        keep = np.ones(len(arcs.owner), dtype=bool)
        advanced = position.copy()
        for column, (tape, word) in enumerate(
            zip(self.observed, self.words, strict=True)
        ):
            label = arcs.labels[tape]
            move = label != EPSILON_LABEL
            here = position[:, column]
            keep &= ~move | (word[here] == label)
            advanced[:, column] = here + move
        arcs = arcs.take(np.flatnonzero(keep))
        advanced = advanced[keep]
        keys = arcs.target * self.cells + (advanced * self.radix[:-1]).sum(axis=1)
        return _Arcs(
            owner=arcs.owner,
            target=self.interner(keys),
            labels=arcs.labels,
            sources=arcs.sources,
        )

    def _final(self, states: IntArray) -> tuple[np.ndarray, IntArray]:
        child, offsets = self._split(states)
        mask, sources = self.child.final(child)
        done = np.all(offsets == self.lengths[None, :], axis=1)
        return mask & done, sources


class _ProductNode(_Node):
    """Two machines synchronized on one tape each, under the sequence filter."""

    def __init__(
        self,
        budget: _Budget,
        left: _Node,
        right: _Node,
        left_tape: int,
        right_tape: int,
        layout: tuple[tuple[int, int], ...],
        filtered: bool,
    ) -> None:
        super().__init__(budget)
        self.left, self.right = left, right
        self.left_tape, self.right_tape = left_tape, right_tape
        self.layout = layout
        self.tapes = len(layout)
        self.width = left.width + right.width
        self.final_width = left.final_width + right.final_width
        self.filtered = filtered
        self.interner = _Interner(budget)
        self.interner(np.array([0], dtype=np.int64))

    def _split(self, states: IntArray) -> tuple[IntArray, IntArray, IntArray]:
        keys = self.interner.key_of(states)
        return keys >> 32, (keys >> 2) & (_FIELD - 1), keys & 3

    def _labels(
        self, left: IntArray | None, right: IntArray | None, count: int
    ) -> IntArray:
        rows = []
        for side, tape in self.layout:
            source = left if side == 0 else right
            if source is None:
                rows.append(np.zeros(count, dtype=np.int64))
            else:
                rows.append(source[tape])
        return np.stack(rows) if rows else np.zeros((0, count), dtype=np.int64)

    def _expand(self, states: IntArray) -> _Arcs:
        l_state, r_state, flag = self._split(states)
        lefts = self.left.expand(l_state)
        rights = self.right.expand(r_state)
        l_shared = lefts.labels[self.left_tape]
        r_shared = rights.labels[self.right_tape]
        owners, targets_l, targets_r, flags, labels, sources = [], [], [], [], [], []
        # left moves that leave the shared tape unread: filter state 0 only
        allowed = flag[lefts.owner] == 0
        if "drop_filter" in _faults.ACTIVE or not self.filtered:
            allowed = np.ones_like(allowed)
        alone = np.flatnonzero((l_shared == EPSILON_LABEL) & allowed)
        owners.append(lefts.owner[alone])
        targets_l.append(lefts.target[alone])
        targets_r.append(r_state[lefts.owner[alone]])
        flags.append(np.zeros(len(alone), dtype=np.int64))
        labels.append(self._labels(lefts.labels[:, alone], None, len(alone)))
        sources.append(
            np.concatenate(
                (
                    _pad(lefts.sources[alone], self.left.width),
                    np.full((len(alone), self.right.width), -1, dtype=np.int64),
                ),
                axis=1,
            )
        )
        # right moves that leave the shared tape unread: to filter state 1
        alone = np.flatnonzero(r_shared == EPSILON_LABEL)
        owners.append(rights.owner[alone])
        targets_l.append(l_state[rights.owner[alone]])
        targets_r.append(rights.target[alone])
        flags.append(
            np.ones(len(alone), dtype=np.int64)
            if self.filtered
            else np.zeros(len(alone), dtype=np.int64)
        )
        labels.append(self._labels(None, rights.labels[:, alone], len(alone)))
        sources.append(
            np.concatenate(
                (
                    np.full((len(alone), self.left.width), -1, dtype=np.int64),
                    _pad(rights.sources[alone], self.right.width),
                ),
                axis=1,
            )
        )
        # synchronized moves: equal symbols on the shared tapes
        lm = np.flatnonzero(l_shared != EPSILON_LABEL)
        rm = np.flatnonzero(r_shared != EPSILON_LABEL)
        span = int(max(l_shared.max(initial=0), r_shared.max(initial=0))) + 1
        r_keys = rights.owner[rm] * span + r_shared[rm]
        order = np.argsort(r_keys, kind="stable")
        rm, r_keys = rm[order], r_keys[order]
        l_keys = lefts.owner[lm] * span + l_shared[lm]
        first = np.searchsorted(r_keys, l_keys, side="left")
        last = np.searchsorted(r_keys, l_keys, side="right")
        flat, pair = _ranges(first, last - first)
        li, ri = lm[pair], rm[flat]
        owners.append(lefts.owner[li])
        targets_l.append(lefts.target[li])
        targets_r.append(rights.target[ri])
        flags.append(np.zeros(len(li), dtype=np.int64))
        labels.append(self._labels(lefts.labels[:, li], rights.labels[:, ri], len(li)))
        sources.append(
            np.concatenate(
                (
                    _pad(lefts.sources[li], self.left.width),
                    _pad(rights.sources[ri], self.right.width),
                ),
                axis=1,
            )
        )
        target_l = np.concatenate(targets_l)
        target_r = np.concatenate(targets_r)
        keys = (target_l << 32) | (target_r << 2) | np.concatenate(flags)
        return _Arcs(
            owner=np.concatenate(owners),
            target=self.interner(keys),
            labels=np.concatenate(labels, axis=1),
            sources=_stack(sources, self.width),
        )

    def _final(self, states: IntArray) -> tuple[np.ndarray, IntArray]:
        l_state, r_state, _ = self._split(states)
        l_mask, l_sources = self.left.final(l_state)
        r_mask, r_sources = self.right.final(r_state)
        return l_mask & r_mask, np.concatenate(
            (
                _pad(l_sources, self.left.final_width),
                _pad(r_sources, self.right.final_width),
            ),
            axis=1,
        )


class _UnionNode(_Node):
    """A new start state with an arc of weight one to each operand's start."""

    def __init__(self, budget: _Budget, children: tuple[_Node, ...]) -> None:
        super().__init__(budget)
        self.children = children
        self.tapes = children[0].tapes
        self.width = max(child.width for child in children)
        self.final_width = max(child.final_width for child in children)
        self.interner = _Interner(budget)
        self.interner(np.array([0], dtype=np.int64))

    def _expand(self, states: IntArray) -> _Arcs:
        keys = self.interner.key_of(states)
        branch, inner = keys >> 40, keys & ((1 << 40) - 1)
        owners, targets, labels, sources = [], [], [], []
        hubs = np.flatnonzero(branch == 0)
        for index in range(len(self.children)):
            owners.append(hubs)
            targets.append(np.full(len(hubs), (index + 1) << 40, dtype=np.int64))
            labels.append(np.zeros((self.tapes, len(hubs)), dtype=np.int64))
            sources.append(np.full((len(hubs), 1), -1, dtype=np.int64))
        for index, child in enumerate(self.children):
            mine = np.flatnonzero(branch == index + 1)
            if not len(mine):
                continue
            arcs = child.expand(inner[mine])
            owners.append(mine[arcs.owner])
            targets.append(((index + 1) << 40) | arcs.target)
            labels.append(arcs.labels)
            sources.append(arcs.sources)
        return _Arcs(
            owner=np.concatenate(owners),
            target=self.interner(np.concatenate(targets)),
            labels=np.concatenate(labels, axis=1),
            sources=_stack(sources, self.width),
        )

    def _final(self, states: IntArray) -> tuple[np.ndarray, IntArray]:
        keys = self.interner.key_of(states)
        branch, inner = keys >> 40, keys & ((1 << 40) - 1)
        mask = np.zeros(len(states), dtype=bool)
        sources = np.full((len(states), self.final_width), -1, dtype=np.int64)
        for index, child in enumerate(self.children):
            mine = np.flatnonzero(branch == index + 1)
            if len(mine):
                found, where = child.final(inner[mine])
                mask[mine] = found
                sources[mine] = _pad(where, self.final_width)
        return mask, sources


class _ChainNode(_Node):
    """Concatenation (two operands) or closure (one operand, with a hub state).

    A concatenation's left final states move to the right operand's start
    by an epsilon arc carrying the left final weight; a closure's hub is its
    start and its only final state (weight one), moves to the operand's
    start with weight one, and each operand final state returns to it
    carrying that final weight.
    """

    def __init__(self, budget: _Budget, children: tuple[_Node, ...]) -> None:
        super().__init__(budget)
        self.children = children
        self.closure = len(children) == 1
        self.tapes = children[0].tapes
        self.width = max(
            *(child.width for child in children),
            *(child.final_width for child in children),
        )
        self.final_width = children[-1].final_width
        self.interner = _Interner(budget)
        # a closure's hub is key 0; operand states are keys (side + 1) << 40
        self.interner(np.array([0 if self.closure else 1 << 40], dtype=np.int64))

    def _expand(self, states: IntArray) -> _Arcs:
        keys = self.interner.key_of(states)
        side, inner = (keys >> 40) - 1, keys & ((1 << 40) - 1)
        owners, targets, labels, sources = [], [], [], []

        def jump(rows: IntArray, target: int, factors: IntArray) -> None:
            owners.append(rows)
            targets.append(np.full(len(rows), target, dtype=np.int64))
            labels.append(np.zeros((self.tapes, len(rows)), dtype=np.int64))
            sources.append(factors)

        if self.closure:
            hubs = np.flatnonzero(side < 0)
            jump(hubs, 1 << 40, np.full((len(hubs), 1), -1, dtype=np.int64))
        for index, child in enumerate(self.children):
            mine = np.flatnonzero(side == index)
            if not len(mine):
                continue
            arcs = child.expand(inner[mine])
            owners.append(mine[arcs.owner])
            targets.append(((index + 1) << 40) | arcs.target)
            labels.append(arcs.labels)
            sources.append(arcs.sources)
            if self.closure or index == 0:
                mask, factors = child.final(inner[mine])
                ends = np.flatnonzero(mask)
                target = 0 if self.closure else 2 << 40
                jump(mine[ends], target, factors[ends])
        return _Arcs(
            owner=np.concatenate(owners),
            target=self.interner(np.concatenate(targets)),
            labels=np.concatenate(labels, axis=1),
            sources=_stack(sources, self.width),
        )

    def _final(self, states: IntArray) -> tuple[np.ndarray, IntArray]:
        keys = self.interner.key_of(states)
        side, inner = (keys >> 40) - 1, keys & ((1 << 40) - 1)
        if self.closure:
            return side < 0, np.full((len(states), 1), -1, dtype=np.int64)
        mask = np.zeros(len(states), dtype=bool)
        sources = np.full((len(states), self.final_width), -1, dtype=np.int64)
        mine = np.flatnonzero(side == 1)
        if len(mine):
            found, where = self.children[1].final(inner[mine])
            mask[mine] = found
            sources[mine] = _pad(where, self.final_width)
        return mask, sources


class _Shape(ValueModel):
    """The tape count and input tape count of a recipe node.

    Parameters
    ----------
    tapes : int
        The number of tapes.
    inputs : int
        The number of leading input tapes.
    """

    tapes: int
    inputs: int


def _join_layout(
    left: _Shape, right: _Shape, l_tape: int, r_tape: int, keep: bool
) -> tuple[tuple[int, int], ...]:
    """Result tapes of a join: inputs then outputs, each as ``(side, tape)``."""
    ins, outs = [], []
    for side, shape in enumerate((left, right)):
        for tape in range(shape.tapes):
            if (side == 0 and tape == l_tape and not keep) or (
                side == 1 and tape == r_tape
            ):
                continue
            (ins if tape < shape.inputs else outs).append((side, tape))
    return (*ins, *outs)


def recipe_shape(recipe: Recipe, leaves: tuple[MachineArrays, ...]) -> _Shape:
    """The tape and input counts of a recipe's result.

    Parameters
    ----------
    recipe : Recipe
        The recipe.
    leaves : tuple of MachineArrays
        The leaf machines.

    Returns
    -------
    _Shape
        Tape and input tape counts.
    """
    if isinstance(recipe, Leaf):
        return _Shape(tapes=leaves[recipe.index].num_tapes, inputs=recipe.inputs)
    shapes = [recipe_shape(operand, leaves) for operand in recipe.operands]
    first = shapes[0]
    match recipe.name:
        case "compose":
            return _Shape(tapes=2, inputs=1)
        case "join" | "intersect":
            l_tape, r_tape = recipe.tapes if recipe.name == "join" else (0, 0)
            keep = recipe.keep_shared or recipe.name == "intersect"
            layout = _join_layout(shapes[0], shapes[1], l_tape, r_tape, keep)
            inputs = sum(tape < shapes[side].inputs for side, tape in layout)
            return _Shape(tapes=len(layout), inputs=inputs)
        case "invert":
            return _Shape(tapes=first.tapes, inputs=first.tapes - first.inputs)
        case "project":
            return _Shape(
                tapes=len(recipe.tapes),
                inputs=sum(tape < first.inputs for tape in recipe.tapes),
            )
        case "condition":
            kept = [t for t in range(first.tapes) if t != recipe.tapes[0]]
            return _Shape(tapes=len(kept), inputs=sum(t < first.inputs for t in kept))
        case _:
            return first


def lazy_supported(recipe: Recipe) -> bool:
    """Whether every node of a recipe is expanded on demand (not auto-intersection)."""
    if isinstance(recipe, Leaf):
        return True
    return recipe.name != "auto_intersect" and all(
        lazy_supported(operand) for operand in recipe.operands
    )


class _Builder:
    def __init__(
        self,
        leaves: tuple[MachineArrays, ...],
        budget: _Budget,
        options: CompileOptions,
    ) -> None:
        self.leaves = leaves
        self.budget = budget
        self.options = options
        self.occurrences: list[int] = []
        self.arc_bases: list[int] = []
        self.final_bases: list[int] = []
        self.codes = 0

    def leaf(self, index: int) -> _LeafNode:
        machine = self.leaves[index]
        self.occurrences.append(index)
        self.arc_bases.append(self.codes)
        self.final_bases.append(self.codes + machine.num_arcs)
        self.codes += machine.num_arcs + machine.num_states
        return _LeafNode(self.budget, machine, self.arc_bases[-1], self.final_bases[-1])

    def observed(self, node: _Node, words: tuple[tuple[int, ...] | None, ...]) -> _Node:
        if all(word is None for word in words):
            return node
        return _ObserveNode(self.budget, node, words)

    def build(self, recipe: Recipe, words: tuple[tuple[int, ...] | None, ...]) -> _Node:
        """The node of a recipe with the observation pushed as deep as it goes."""
        if isinstance(recipe, Leaf):
            return self.observed(self.leaf(recipe.index), words)
        operands = recipe.operands
        shapes = [recipe_shape(operand, self.leaves) for operand in operands]
        first = shapes[0]
        none = (None,)
        match recipe.name:
            case "trim":
                return self.build(operands[0], words)
            case "project":
                full: list[tuple[int, ...] | None] = list(none * first.tapes)
                for tape, word in zip(recipe.tapes, words, strict=True):
                    full[tape] = word
                return _MapNode(
                    self.budget, self.build(operands[0], tuple(full)), recipe.tapes
                )
            case "invert":
                order = (*range(first.inputs, first.tapes), *range(first.inputs))
                full = list(none * first.tapes)
                for position, tape in enumerate(order):
                    full[tape] = words[position]
                return _MapNode(
                    self.budget, self.build(operands[0], tuple(full)), order
                )
            case "condition":
                fixed = recipe.tapes[0]
                kept = tuple(t for t in range(first.tapes) if t != fixed)
                full = list(none * first.tapes)
                full[fixed] = recipe.word
                for position, tape in enumerate(kept):
                    full[tape] = words[position]
                return _MapNode(self.budget, self.build(operands[0], tuple(full)), kept)
            case "union":
                return _UnionNode(
                    self.budget, tuple(self.build(o, words) for o in operands)
                )
            case "concatenate" | "closure":
                children = tuple(
                    self.build(o, none * s.tapes)
                    for o, s in zip(operands, shapes, strict=True)
                )
                return self.observed(_ChainNode(self.budget, children), words)
            case "compose" | "join" | "intersect":
                return self._product(recipe, shapes, words)
            case _:
                raise NotImplementedError(
                    f"the lazy compiler does not expand {recipe.name!r}"
                )

    def _product(
        self,
        recipe: Operation,
        shapes: list[_Shape],
        words: tuple[tuple[int, ...] | None, ...],
    ) -> _Node:
        if recipe.name == "compose":
            # folded left: tape 1 of the chain so far meets tape 0 of the next
            operands = list(recipe.operands)
            left_recipe: Recipe = operands[0]
            left_words: list[tuple[int, ...] | None] = [words[0], None]
            node = self.build(left_recipe, tuple(left_words))
            for position, operand in enumerate(operands[1:], start=1):
                last = position == len(operands) - 1
                right = self.build(operand, (None, words[1] if last else None))
                node = _ProductNode(
                    self.budget,
                    node,
                    right,
                    1,
                    0,
                    ((0, 0), (1, 1)),
                    self.options.filter != "none",
                )
            return node
        l_tape, r_tape = recipe.tapes if recipe.name == "join" else (0, 0)
        keep = recipe.keep_shared or recipe.name == "intersect"
        layout = _join_layout(shapes[0], shapes[1], l_tape, r_tape, keep)
        sides: list[list[tuple[int, ...] | None]] = [
            [None] * shapes[0].tapes,
            [None] * shapes[1].tapes,
        ]
        for (side, tape), word in zip(layout, words, strict=True):
            sides[side][tape] = word
            if side == 0 and tape == l_tape:
                sides[1][r_tape] = word
        left = self.build(recipe.operands[0], tuple(sides[0]))
        right = self.build(recipe.operands[1], tuple(sides[1]))
        return _ProductNode(
            self.budget,
            left,
            right,
            l_tape,
            r_tape,
            layout,
            self.options.filter != "none",
        )


def compile_recipe(
    leaves: tuple[MachineArrays, ...],
    recipe: Recipe,
    observation: Observation,
    limits: Limits,
    options: CompileOptions = CompileOptions(),
) -> StructuralPlan:
    """Compile the trimmed observation plan of a recipe, expanding nothing unobserved.

    Parameters
    ----------
    leaves : tuple of MachineArrays
        The leaf machines (initial marks as arcs from state 0).
    recipe : Recipe
        The relation; leaves are occurrences, numbered in recipe order.
    observation : Observation
        One word or None per result tape.
    limits : Limits
        `max_states` bounds the states interned over every node,
        `max_work` the arcs every node expansion produces.
    options : CompileOptions
        The composition filter (``"sequence"``, or ``"none"`` for tests).

    Returns
    -------
    StructuralPlan
        The plan. Its leaves are the leaf occurrences of the recipe;
        its `occurrences` are the leaf machine of each.

    Raises
    ------
    RelationLimitError
        If a limit is exceeded.
    """
    budget = _Budget(limits)
    builder = _Builder(leaves, budget, options)
    root = builder.build(recipe, observation)
    if root.tapes != len(observation):
        raise ValueError("an observation needs one entry per result tape")
    budget.add_states(1)
    arc_parts: list[_Arcs] = []
    sources_of: list[IntArray] = []
    frontier = np.array([0], dtype=np.int64)
    seen = 1
    while len(frontier):
        arcs = root.expand(frontier)
        arc_parts.append(
            _Arcs(
                owner=frontier[arcs.owner],
                target=arcs.target,
                labels=arcs.labels,
                sources=arcs.sources,
            )
        )
        sources_of.append(arcs.sources)
        top = int(arcs.target.max(initial=-1)) + 1
        frontier = np.arange(seen, max(seen, top), dtype=np.int64)
        seen = max(seen, top)
    count = seen
    width = max([1, *(part.sources.shape[1] for part in arc_parts)])
    sources = np.concatenate([part.owner for part in arc_parts])
    targets = np.concatenate([part.target for part in arc_parts])
    labels = np.concatenate([part.labels for part in arc_parts], axis=1)
    factors = _stack([part.sources for part in arc_parts], width)
    states = np.arange(count, dtype=np.int64)
    final_mask, final_factors = root.final(states)
    finals = np.flatnonzero(final_mask)
    keep = _reached(count, targets, sources, finals)
    if not keep[0]:
        keep[:] = False
    live = keep[sources] & keep[targets]
    renumber = np.full(count, -1, dtype=np.int64)
    renumber[keep] = np.arange(int(keep.sum()), dtype=np.int64)
    sources, targets = renumber[sources[live]], renumber[targets[live]]
    labels, factors = labels[:, live], factors[live]
    kept_finals = finals[keep[finals]]
    final_factors = final_factors[kept_finals]
    finals = renumber[kept_finals]
    size = int(keep.sum())
    if size == 0:
        size = 1
        finals = np.zeros(0, dtype=np.int64)
        final_factors = np.zeros((0, 1), dtype=np.int64)
    order = np.argsort(sources, kind="stable")
    sources, targets = sources[order], targets[order]
    labels, factors = labels[:, order], factors[order]
    offsets = np.searchsorted(sources, np.arange(size + 1)).astype(np.int64)
    final_weights = np.zeros(size)
    final_weights[finals] = 1.0
    machine = MachineArrays(
        num_tapes=root.tapes,
        start=0,
        arc_offsets=offsets,
        arc_targets=targets,
        arc_labels=labels,
        arc_weights=np.ones(len(targets)),
        final_weights=final_weights,
    )
    bases = np.asarray(builder.arc_bases, dtype=np.int64)
    finals_base = np.asarray(builder.final_bases, dtype=np.int64)
    leaves_count = len(builder.occurrences)
    arc_csr = _provenance(factors, bases, finals_base, leaves_count)
    full_final = np.full((size, final_factors.shape[1]), -1, dtype=np.int64)
    full_final[finals] = final_factors
    final_csr = _provenance(full_final, bases, finals_base, leaves_count)
    components, cyclic = components_in_order(size, sources, targets)
    return StructuralPlan(
        machine=machine,
        num_leaves=leaves_count,
        num_nodes=0,
        state_leaves=np.full((size, leaves_count), -1, dtype=np.int64),
        state_filters=np.zeros((size, 0), dtype=np.int64),
        arc_source_offsets=arc_csr[0],
        arc_source_kinds=arc_csr[1].astype(np.uint8),
        arc_source_indices=arc_csr[2],
        final_source_offsets=final_csr[0],
        final_source_kinds=final_csr[1].astype(np.uint8),
        final_source_indices=final_csr[2],
        components=components,
        component_cyclic=cyclic,
        visited_states=budget.states,
        examined_arcs=budget.work,
        occurrences=tuple(builder.occurrences),
    )


def _provenance(
    factors: IntArray, arc_bases: IntArray, final_bases: IntArray, leaves: int
) -> tuple[IntArray, IntArray, IntArray]:
    """Codes per row as a CSR over ``(row, leaf)`` pairs: offsets, kinds, indices."""
    rows = len(factors)
    row, column = np.nonzero(factors >= 0)
    codes = factors[row, column]
    leaf = np.searchsorted(arc_bases, codes, side="right") - 1
    is_final = codes >= final_bases[leaf] if len(codes) else np.zeros(0, dtype=bool)
    index = np.where(is_final, codes - final_bases[leaf], codes - arc_bases[leaf])
    key = row * leaves + leaf
    order = np.lexsort((column, key))
    key, index, is_final = key[order], index[order], is_final[order]
    offsets = np.searchsorted(key, np.arange(rows * leaves + 1)).astype(np.int64)
    return offsets, is_final.astype(np.int64), index.astype(np.int64)


__all__: list[str] = []
