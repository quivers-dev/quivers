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


_UNBOUNDED = 1 << 62
"""The budget passed to ArcWeight for a limit Quivers leaves unbounded."""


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


def _machine(
    aw: ModuleType, arrays: MachineArrays, encoding: str = "boolean"
) -> object:
    """A structural leaf as an ArcWeight machine, Boolean or log encoded.

    In the log (negated logarithm) encoding a weight of one is ``0`` and
    zero is ``inf``, so a non-final state has final weight ``inf``.
    """
    finals = np.ascontiguousarray(arrays.final_weights, dtype=np.float64)
    arcs = np.ascontiguousarray(arrays.arc_weights, dtype=np.float64)
    if encoding == "log":
        finals = np.where(finals != 0, 0.0, np.inf)
        arcs = np.where(arcs != 0, 0.0, np.inf)
    return aw.MultiTapeFst.from_arrays(
        aw.MachineArrays.from_numpy(
            encoding,
            start=int(arrays.start),
            final_weights=finals,
            arc_weights=arcs,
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

    def compile_recipe(
        self,
        leaves: tuple[MachineArrays, ...],
        recipe: Recipe,
        observation: Observation,
        limits: Limits,
        options: CompileOptions = CompileOptions(),
    ) -> StructuralPlan:
        """Compile the trimmed observation plan of a recipe with `arcweight.compile_plan`.

        The recipe is translated node by node. ArcWeight orders a join's
        tapes as the left operand's then the right operand's, and reverses
        the tapes of an inversion and keeps the tape of a conditioning, so
        each of those nodes is followed by a projection to Quivers' tape
        order (inputs first). The acceptors of the observation weigh one and
        are removed from the provenance, so the plan's leaves are the leaf
        occurrences of the recipe, as `compile_recipe` of the reference
        returns them.

        Parameters
        ----------
        leaves : tuple of MachineArrays
            The leaf machines.
        recipe : Recipe
            The relation over the leaves; no auto-intersection.
        observation : Observation
            One word or None per result tape.
        limits : Limits
            The state and work budgets.
        options : CompileOptions
            The composition filter.

        Returns
        -------
        StructuralPlan
            The plan, with ``metadata["occurrences"]``.

        Raises
        ------
        RelationLimitError
            If a budget is exceeded.
        """
        aw = self.aw
        # log-encoded inputs, so the compiled plan can be evaluated in the
        # log or real semiring by ArcWeight with weights supplied per call
        inputs = [_machine(aw, leaf, "log") for leaf in leaves]
        translated = translate_recipe(aw, leaves, recipe)

        words = [
            None if word is None else [symbol + 1 for symbol in word]
            for word in observation
        ]
        try:
            plan = aw.compile_plan(
                inputs,
                translated,
                observation=words,
                # ArcWeight reads a budget of None as its default budget;
                # Quivers' None is unbounded, so it is passed as the widest
                max_states=_UNBOUNDED
                if limits.max_states is None
                else limits.max_states,
                max_work=_UNBOUNDED if limits.max_work is None else limits.max_work,
                filter=options.filter if options.filter != "none" else "sequence",
            )
        except aw.WorkBudgetExceededError as error:
            raise RelationLimitError("fixed-word path plan exceeds max_work") from error
        except aw.BudgetExceededError as error:
            raise RelationLimitError(
                "fixed-word path plan exceeds max_states"
            ) from error
        arrays = plan.machine.to_arrays()
        leaf_inputs = np.asarray(plan.leaf_inputs, dtype=np.int64)
        machine_leaves = np.flatnonzero(leaf_inputs < len(leaves))
        prov = plan.provenance
        total = int(prov.num_leaves)
        arc_csr = _keep_leaves(
            np.asarray(prov.arc_source_offsets, dtype=np.int64),
            np.asarray(prov.arc_source_kinds, dtype=np.int64),
            np.asarray(prov.arc_source_indices, dtype=np.int64),
            total,
            machine_leaves,
        )
        final_csr = _keep_leaves(
            np.asarray(prov.final_offsets, dtype=np.int64),
            np.ones(len(np.asarray(prov.final_states)), dtype=np.int64),
            np.asarray(prov.final_states, dtype=np.int64),
            total,
            machine_leaves,
        )
        count = len(np.asarray(arrays.arc_offsets)) - 1
        if count == 0:
            # no accepting path: one state, no arcs, not final
            empty = np.zeros(0, dtype=np.int64)
            return StructuralPlan(
                machine=MachineArrays(
                    num_tapes=int(plan.machine.num_tapes),
                    start=0,
                    arc_offsets=np.zeros(2, dtype=np.int64),
                    arc_targets=empty,
                    arc_labels=np.zeros((int(plan.machine.num_tapes), 0), np.int64),
                    arc_weights=np.zeros(0),
                    final_weights=np.zeros(1),
                ),
                num_leaves=len(machine_leaves),
                num_nodes=0,
                state_leaves=np.full((1, len(machine_leaves)), -1, dtype=np.int64),
                state_filters=np.zeros((1, 0), dtype=np.int64),
                arc_source_offsets=np.zeros(1, dtype=np.int64),
                arc_source_kinds=np.zeros(0, dtype=np.uint8),
                arc_source_indices=empty,
                final_offsets=np.zeros(len(machine_leaves) + 1, dtype=np.int64),
                final_states=empty,
                components=np.zeros(1, dtype=np.int64),
                component_cyclic=np.zeros(1, dtype=bool),
                visited_states=int(plan.stats.visited_states),
                examined_arcs=int(plan.stats.examined_arcs),
                metadata={
                    "occurrences": tuple(leaf_inputs[machine_leaves].tolist()),
                    "arcweight_plan": None,
                    "compiled_by": "arcweight",
                },
            )
        machine = MachineArrays(
            num_tapes=int(plan.machine.num_tapes),
            start=int(arrays.start),
            arc_offsets=np.asarray(arrays.arc_offsets, dtype=np.int64),
            arc_targets=np.asarray(arrays.arc_targets, dtype=np.int64),
            arc_labels=np.asarray(arrays.arc_labels, dtype=np.int64),
            arc_weights=np.ones(len(np.asarray(arrays.arc_targets))),
            # the inputs are log encoded: a final weight is finite
            final_weights=np.isfinite(np.asarray(arrays.final_weights)).astype(
                np.float64
            ),
        )
        state_leaves = np.asarray(prov.state_leaves, dtype=np.int64).reshape(
            count, total
        )[:, machine_leaves]
        return StructuralPlan(
            machine=machine,
            num_leaves=len(machine_leaves),
            num_nodes=0,
            state_leaves=state_leaves,
            state_filters=np.zeros((count, 0), dtype=np.int64),
            arc_source_offsets=arc_csr[0],
            arc_source_kinds=arc_csr[1].astype(np.uint8),
            arc_source_indices=arc_csr[2],
            final_offsets=final_csr[0],
            final_states=final_csr[2],
            components=np.asarray(plan.components, dtype=np.int64),
            component_cyclic=np.asarray(plan.component_cyclic, dtype=bool),
            visited_states=int(plan.stats.visited_states),
            examined_arcs=int(plan.stats.examined_arcs),
            metadata={
                "occurrences": tuple(leaf_inputs[machine_leaves].tolist()),
                "arcweight_plan": plan,
                "compiled_by": "arcweight",
            },
        )


def translate_recipe(
    aw: ModuleType, leaves: tuple[MachineArrays, ...], recipe: Recipe
) -> object:
    """Translate an engine recipe to an ArcWeight recipe in Quivers' tape order.

    ArcWeight orders a join's tapes as the left operand's then the right
    operand's, reverses the tapes of an inversion and keeps the tape of a
    conditioning, so each of those nodes is followed by a projection to
    Quivers' tape order (inputs first).

    Parameters
    ----------
    aw : module
        The ArcWeight module.
    leaves : tuple of MachineArrays
        The leaf machines.
    recipe : Recipe
        The relation over the leaves; no auto-intersection.

    Returns
    -------
    object
        The ArcWeight recipe.
    """
    from quivers.core.relations.engine.lazy import _join_layout, recipe_shape

    R = aw.Recipe

    def translate(node: Recipe) -> object:
        if isinstance(node, Leaf):
            return R.leaf(node.index)
        operands = [translate(operand) for operand in node.operands]
        shapes = [recipe_shape(operand, leaves) for operand in node.operands]
        first = shapes[0]
        match node.name:
            case "compose":
                return R.compose(operands)
            case "union":
                return R.union(operands)
            case "concatenate":
                return R.concat(operands)
            case "closure":
                return R.closure(operands[0])
            case "trim":
                return R.trim(operands[0])
            case "project":
                return R.project(operands[0], list(node.tapes))
            case "invert":
                order = [*range(first.inputs, first.tapes), *range(first.inputs)]
                return R.project(operands[0], order)
            case "condition":
                (tape,) = node.tapes
                assert node.word is not None
                kept = [t for t in range(first.tapes) if t != tape]
                conditioned = R.condition(
                    operands[0], tape, [symbol + 1 for symbol in node.word]
                )
                return R.project(conditioned, kept)
            case "join" | "intersect":
                l_tape, r_tape = node.tapes if node.name == "join" else (0, 0)
                keep = node.keep_shared or node.name == "intersect"
                joined = R.join(operands[0], operands[1], l_tape, r_tape, keep)
                # arcweight's order: left tapes (the shared one when kept),
                # then the right's without its shared tape
                arcweight_order = [
                    (0, t) for t in range(first.tapes) if keep or t != l_tape
                ] + [(1, t) for t in range(shapes[1].tapes) if t != r_tape]
                wanted = _join_layout(first, shapes[1], l_tape, r_tape, keep)
                return R.project(
                    joined, [arcweight_order.index(item) for item in wanted]
                )
            case _:
                raise NotImplementedError(
                    f"the ArcWeight recipe compiler does not take {node.name!r}"
                )

    return translate(recipe)


def _keep_leaves(
    offsets: np.ndarray,
    kinds: np.ndarray,
    indices: np.ndarray,
    leaves: int,
    kept: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restrict a ``(row, leaf)`` CSR to some leaves, renumbered in order."""
    rows = (len(offsets) - 1) // leaves
    counts = np.diff(offsets).reshape(rows, leaves)
    owner = np.repeat(np.arange(rows * leaves), np.diff(offsets)) % leaves
    mask = np.isin(owner, kept)
    new_counts = counts[:, kept].reshape(-1)
    new_offsets = np.concatenate(([0], np.cumsum(new_counts))).astype(np.int64)
    return new_offsets, kinds[mask], indices[mask]


__all__ = ["ArcWeightBackend", "arcweight_module"]
