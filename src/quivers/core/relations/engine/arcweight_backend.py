"""The ArcWeight structural backend, assembled from ArcWeight's multi-tape join.

ArcWeight is optional. This backend joins the leaf machine with one
linear acceptor per observed tape through `arcweight.join`, which
handles epsilons on the joined tape exactly and returns provenance, and
composes the provenance of the successive joins back to the leaf's arcs.
Trimming and the component order use the same array passes as the
reference backend until ArcWeight's single plan compiler, which returns
every field of a `StructuralPlan` with a work budget, is bound.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

import numpy as np

from quivers.core.relations.engine.backend import (
    CompileOptions,
    Leaf,
    Limits,
    Observation,
    Recipe,
    StructuralPlan,
)
from quivers.core.relations.engine.interchange import EPSILON_LABEL, MachineArrays
from quivers.core.relations.engine.reference import _reached, components_in_order
from quivers.core.relations.queries import RelationLimitError


def arcweight_module() -> ModuleType | None:
    """The `arcweight` module when it is installed, else None.

    Returns
    -------
    module or None
        The imported module.
    """
    try:
        return import_module("arcweight")
    except ImportError:
        return None


def _machine(aw: ModuleType, arrays: MachineArrays) -> object:
    return aw.MultiTapeFst.from_arrays(
        aw.MachineArrays.from_numpy(
            "boolean",
            start=int(arrays.start),
            final_weights=np.ascontiguousarray(arrays.final_weights, dtype=np.float64),
            arc_weights=np.ascontiguousarray(arrays.arc_weights, dtype=np.float64),
            arc_offsets=np.ascontiguousarray(arrays.arc_offsets, dtype=np.int64),
            arc_targets=np.ascontiguousarray(arrays.arc_targets, dtype=np.int64),
            arc_labels=np.ascontiguousarray(arrays.arc_labels, dtype=np.int64),
        )
    )


def _acceptor(aw: ModuleType, word: tuple[int, ...]) -> object:
    length = len(word)
    finals = np.zeros(length + 1)
    finals[length] = 1.0
    return aw.MultiTapeFst.from_arrays(
        aw.MachineArrays.from_numpy(
            "boolean",
            start=0,
            final_weights=finals,
            arc_weights=np.ones(length),
            arc_offsets=np.concatenate((np.arange(length), [length, length])).astype(
                np.int64
            ),
            arc_targets=np.arange(1, length + 1, dtype=np.int64),
            arc_labels=(np.asarray(word, dtype=np.int64) + 1).reshape(1, length),
        )
    )


def _first_source(prov: object, leaf: int) -> np.ndarray:
    """The first leaf-``leaf`` arc source of every output arc, ``-1`` when none."""
    offsets = np.asarray(prov.arc_source_offsets)  # type: ignore[attr-defined]
    indices = np.asarray(prov.arc_source_indices)  # type: ignore[attr-defined]
    kinds = np.asarray(prov.arc_source_kinds)  # type: ignore[attr-defined]
    leaves = int(prov.num_leaves)  # type: ignore[attr-defined]
    rows = offsets[leaf::leaves][: (len(offsets) - 1) // leaves]
    ends = offsets[leaf + 1 :: leaves]
    present = ends > rows
    result = np.full(len(rows), -1, dtype=np.int64)
    first = rows[present]
    if np.any(kinds[first] != 0):
        raise AssertionError("a joined arc's first source is a leaf arc")
    result[present] = indices[first]
    return result


class ArcWeightBackend:
    """Structural plans from ArcWeight's exact multi-tape join with provenance."""

    name = "arcweight"

    def __init__(self) -> None:
        module = arcweight_module()
        if module is None:
            raise ImportError("the ArcWeight backend needs the arcweight package")
        self.aw = module

    def compile_plan(
        self,
        leaves: tuple[MachineArrays, ...],
        recipe: Recipe,
        observation: Observation,
        limits: Limits,
        options: CompileOptions = CompileOptions(),
    ) -> StructuralPlan:
        """Compile the trimmed observation plan of one leaf.

        Parameters
        ----------
        leaves : tuple of MachineArrays
            The leaf machines.
        recipe : Recipe
            A single leaf.
        observation : Observation
            One word or None per tape.
        limits : Limits
            The construction limits.
        options : CompileOptions
            Internal switches.

        Returns
        -------
        StructuralPlan
            The plan, in the reference backend's layout.
        """
        if not isinstance(recipe, Leaf):
            raise NotImplementedError("the ArcWeight backend compiles a single leaf")
        aw = self.aw
        leaf = leaves[recipe.index]
        current = _machine(aw, leaf)
        arrays = current.to_arrays()  # type: ignore[attr-defined]
        origin = np.arange(leaf.num_arcs, dtype=np.int64)
        state_leaf = np.arange(leaf.num_states, dtype=np.int64)
        offsets: list[np.ndarray] = []
        observed = [t for t, word in enumerate(observation) if word is not None]
        for tape in observed:
            word = observation[tape]
            assert word is not None
            joined, prov = aw.join(current, tape, _acceptor(aw, word), 0)
            leaves_state = np.asarray(prov.state_leaves)
            sources = _first_source(prov, 0)
            if np.any(sources < 0):
                raise AssertionError("every joined arc has a machine arc")
            origin = origin[sources]
            state_leaf = state_leaf[leaves_state[:, 0]]
            offsets = [column[leaves_state[:, 0]] for column in offsets]
            offsets.append(leaves_state[:, 1].astype(np.int64))
            current = joined
            arrays = current.to_arrays()
        count = len(np.asarray(arrays.arc_offsets)) - 1
        arc_offsets = np.asarray(arrays.arc_offsets, dtype=np.int64)
        targets = np.asarray(arrays.arc_targets, dtype=np.int64)
        sources = np.repeat(np.arange(count, dtype=np.int64), np.diff(arc_offsets))
        final_mask = np.asarray(arrays.final_weights) != 0
        finals = np.flatnonzero(final_mask)
        start = int(arrays.start)
        # the limits count what is accessible from the start, as the
        # reference's expansion does
        accessible = _reached(count, sources, targets, np.array([start]))
        visited = int(accessible.sum())
        examined = int(accessible[sources].sum())
        if limits.max_states is not None and visited > limits.max_states:
            raise RelationLimitError("fixed-word path plan exceeds max_states")
        if limits.max_work is not None and examined > limits.max_work:
            raise RelationLimitError("fixed-word path plan exceeds max_work")
        keep = _reached(count, targets, sources, finals) & accessible
        live = keep[sources] & keep[targets]
        renumber = np.full(count, -1, dtype=np.int64)
        # the start state is numbered first, as in the reference layout
        order = np.flatnonzero(keep)
        order = (
            np.concatenate(([start], order[order != start])) if keep[start] else order
        )
        renumber[order] = np.arange(len(order), dtype=np.int64)
        s, t, a = renumber[sources[live]], renumber[targets[live]], origin[live]
        o = (
            np.stack([column[order] for column in offsets], axis=1)
            if offsets
            else (np.zeros((len(order), 0), dtype=np.int64))
        )
        q = state_leaf[order]
        kept = renumber[finals[keep[finals]]]
        size = max(len(order), 1)
        if not len(order):
            q = np.array([leaf.start], dtype=np.int64)
            o = np.zeros((1, len(observed)), dtype=np.int64)
        arrangement = np.lexsort((a, s))
        s, t, a = s[arrangement], t[arrangement], a[arrangement]
        machine = MachineArrays(
            num_tapes=leaf.num_tapes,
            start=0,
            arc_offsets=np.searchsorted(s, np.arange(size + 1)).astype(np.int64),
            arc_targets=t,
            arc_labels=leaf.arc_labels[:, a],
            arc_weights=np.ones(len(a)),
            final_weights=np.isin(np.arange(size), kept).astype(np.float64),
        )
        moves = machine.arc_labels[observed] != EPSILON_LABEL
        per_pair = np.concatenate(
            (np.ones((len(a), 1), dtype=np.int64), moves.T.astype(np.int64)), axis=1
        )
        source_indices = np.concatenate((a[:, None], o[s]), axis=1).reshape(-1)[
            per_pair.reshape(-1).astype(bool)
        ]
        state_leaves = np.concatenate((q[:, None], o), axis=1)
        final_pairs = np.zeros(state_leaves.shape, dtype=np.int64)
        final_pairs[kept] = 1
        components, cyclic = components_in_order(size, s, t)
        return StructuralPlan(
            machine=machine,
            num_leaves=1 + len(observed),
            num_nodes=0,
            state_leaves=state_leaves,
            state_filters=np.zeros((size, 0), dtype=np.int64),
            arc_source_offsets=np.concatenate(
                ([0], np.cumsum(per_pair.reshape(-1)))
            ).astype(np.int64),
            arc_source_kinds=np.zeros(len(source_indices), dtype=np.uint8),
            arc_source_indices=source_indices.astype(np.int64),
            final_offsets=np.concatenate(
                ([0], np.cumsum(final_pairs.reshape(-1)))
            ).astype(np.int64),
            final_states=state_leaves.reshape(-1)[final_pairs.reshape(-1).astype(bool)],
            components=components,
            component_cyclic=cyclic,
            visited_states=visited,
            examined_arcs=examined,
        )


__all__ = ["ArcWeightBackend", "arcweight_module"]
