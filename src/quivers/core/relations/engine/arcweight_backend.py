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

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from types import ModuleType
from typing import Protocol

import didactic.api as dx
import numpy as np

from quivers._values import ValueModel, opaque_by_value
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
    SCHEMA_VERSION,
    IntArray,
    MachineArrays,
    array_freezer,
)
from quivers.core.relations.engine.lazy import _join_layout, recipe_shape
from quivers.core.relations.engine.reference import _reached, components_in_order
from quivers.core.relations.queries import RelationLimitError


_UNBOUNDED = 1 << 62
"""The budget passed to ArcWeight for a limit Quivers leaves unbounded."""


_CLOSED: ContextVar[bool] = ContextVar("arcweight_closed", default=False)


@contextmanager
def without_arcweight() -> Iterator[None]:
    """Refuse every look for ArcWeight while the block runs.

    A result stored for environments that may or may not have ArcWeight must
    not depend on it. Within the block `arcweight_module` raises, so such a
    result is one that never asked.

    Yields
    ------
    None
        Control, with ArcWeight refused.
    """
    token = _CLOSED.set(True)
    try:
        yield
    finally:
        _CLOSED.reset(token)


def arcweight_module() -> ModuleType | None:
    """The `arcweight` module when it is installed, else None.

    Returns
    -------
    module or None
        The imported module.

    Raises
    ------
    ImportError
        If the installed ArcWeight writes another interchange schema than
        the one Quivers' arrays follow.
    RuntimeError
        If the caller runs within `without_arcweight`.
    """
    if _CLOSED.get():
        raise RuntimeError(
            "a result kept for every environment asked whether arcweight is installed"
        )
    try:
        module = import_module("arcweight")
    except ImportError:
        return None
    if not hasattr(module, "ARRAY_SCHEMA_VERSION"):
        raise ImportError(
            "the installed arcweight declares no interchange schema; the "
            f"ArcWeight backend reads schema {SCHEMA_VERSION}"
        )
    check_schema(int(module.ARRAY_SCHEMA_VERSION))
    return module


def check_schema(version: int) -> None:
    """Refuse ArcWeight arrays of another interchange schema than Quivers'.

    Parameters
    ----------
    version : int
        The schema version ArcWeight declares.

    Raises
    ------
    ImportError
        If the version is not `SCHEMA_VERSION`, naming both.
    """
    if version != SCHEMA_VERSION:
        raise ImportError(
            f"the installed arcweight writes interchange schema {version}; the "
            f"ArcWeight backend reads schema {SCHEMA_VERSION}"
        )


class ArcWeightProvenance(Protocol):
    """The provenance arrays ArcWeight returns with a plan or a composition.

    Rows are CSR offsets over ``(row, leaf)`` pairs, ``row * n + leaf``
    for ``n`` leaves: an output arc's rows list the leaf arcs and leaf
    final weights its weight multiplies, and an output state's rows list
    the leaf arcs its final weight passed (the failure arcs a phi matcher
    followed) and then the leaf final weights.
    """

    @property
    def schema_version(self) -> int:
        """The interchange schema of the arrays."""
        ...

    @property
    def num_leaves(self) -> int:
        """The number of leaves ``n``."""
        ...

    @property
    def state_leaves(self) -> IntArray:
        """The leaf state of each output state, row-major ``(S, n)``."""
        ...

    @property
    def arc_source_offsets(self) -> IntArray:
        """``A * n + 1`` offsets over the arcs' rows."""
        ...

    @property
    def arc_source_kinds(self) -> np.ndarray:
        """``0`` for a leaf arc, ``1`` for a leaf final weight."""
        ...

    @property
    def arc_source_indices(self) -> IntArray:
        """The leaf arc, or the leaf state of a final-weight source."""
        ...

    @property
    def final_arc_offsets(self) -> IntArray:
        """``S * n + 1`` offsets over the leaf arcs of the final weights."""
        ...

    @property
    def final_arc_indices(self) -> IntArray:
        """The leaf arcs a final weight passed, in path order."""
        ...

    @property
    def final_offsets(self) -> IntArray:
        """``S * n + 1`` offsets over the leaf final weights."""
        ...

    @property
    def final_states(self) -> IntArray:
        """The leaf states whose final weights a final weight multiplies."""
        ...


class SourceRows(ValueModel):
    """The sources of each ``(row, leaf)`` pair of a plan, as CSR rows.

    Parameters
    ----------
    offsets : numpy.ndarray
        ``R * n + 1`` offsets over ``(row, leaf)`` pairs.
    kinds : numpy.ndarray
        ``0`` for a leaf arc, ``1`` for a leaf final weight.
    indices : numpy.ndarray
        The leaf arc, or the leaf state of a final-weight source.
    """

    offsets: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    kinds: np.ndarray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.uint8))
    )
    indices: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )

    def keep_leaves(self, leaves: int, kept: IntArray) -> SourceRows:
        """The rows of some leaves only, renumbered in order.

        Parameters
        ----------
        leaves : int
            The number of leaves ``n`` the rows are over.
        kept : numpy.ndarray
            The leaves kept, in increasing order.

        Returns
        -------
        SourceRows
            The rows over the kept leaves, each in its listed order.
        """
        pairs = np.diff(self.offsets)
        rows = len(pairs) // leaves
        owner = np.repeat(np.arange(rows * leaves), pairs) % leaves
        mask = np.isin(owner, kept)
        counts = pairs.reshape(rows, leaves)[:, kept].reshape(-1)
        return SourceRows(
            offsets=np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
            kinds=self.kinds[mask],
            indices=self.indices[mask],
        )


def provenance_sources(prov: ArcWeightProvenance) -> tuple[SourceRows, SourceRows]:
    """Read ArcWeight's provenance as the source rows of arcs and final weights.

    A final weight's row for a leaf lists the leaf arcs it passed, in path
    order, and then the leaf's final weights, the order in which ArcWeight
    multiplies them, so no factor of a phi composition is dropped.

    Parameters
    ----------
    prov : ArcWeightProvenance
        The provenance, in the interchange schema Quivers reads.

    Returns
    -------
    tuple of SourceRows
        The rows of the output arcs and of the output final weights.

    Raises
    ------
    ImportError
        If the provenance is in another interchange schema.
    """
    check_schema(int(prov.schema_version))
    arcs = SourceRows(
        offsets=np.asarray(prov.arc_source_offsets, dtype=np.int64),
        kinds=np.asarray(prov.arc_source_kinds, dtype=np.uint8),
        indices=np.asarray(prov.arc_source_indices, dtype=np.int64),
    )
    arc_offsets = np.asarray(prov.final_arc_offsets, dtype=np.int64)
    arc_indices = np.asarray(prov.final_arc_indices, dtype=np.int64)
    final_offsets = np.asarray(prov.final_offsets, dtype=np.int64)
    final_states = np.asarray(prov.final_states, dtype=np.int64)
    if len(arc_offsets) != len(final_offsets):
        raise ValueError("final arc and final weight rows differ in number")
    arc_counts, final_counts = np.diff(arc_offsets), np.diff(final_offsets)
    rows = np.arange(len(arc_counts), dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(arc_counts + final_counts))).astype(
        np.int64
    )
    kinds = np.empty(int(offsets[-1]), dtype=np.uint8)
    indices = np.empty(int(offsets[-1]), dtype=np.int64)
    # within a row, the passed arcs first and then the final weights
    arc_rows = np.repeat(rows, arc_counts)
    at = offsets[arc_rows] + np.arange(len(arc_indices)) - arc_offsets[arc_rows]
    kinds[at], indices[at] = 0, arc_indices
    final_rows = np.repeat(rows, final_counts)
    at = (
        offsets[final_rows]
        + arc_counts[final_rows]
        + np.arange(len(final_states))
        - final_offsets[final_rows]
    )
    kinds[at], indices[at] = 1, final_states
    return arcs, SourceRows(offsets=offsets, kinds=kinds, indices=indices)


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
            schema_version=arrays.schema_version,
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


def _first_source(prov: ArcWeightProvenance, leaf: int) -> np.ndarray:
    """The first leaf-``leaf`` arc source of every output arc, ``-1`` when none."""
    arcs, _ = provenance_sources(prov)
    offsets, indices, kinds = arcs.offsets, arcs.indices, arcs.kinds
    leaves = int(prov.num_leaves)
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
            final_source_offsets=np.concatenate(
                ([0], np.cumsum(final_pairs.reshape(-1)))
            ).astype(np.int64),
            final_source_kinds=np.ones(int(final_pairs.sum()), dtype=np.uint8),
            final_source_indices=state_leaves.reshape(-1)[
                final_pairs.reshape(-1).astype(bool)
            ],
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
            The plan, with the input leaf of each plan leaf.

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
        arc_csr, final_csr = provenance_sources(prov)
        arc_csr = arc_csr.keep_leaves(total, machine_leaves)
        final_csr = final_csr.keep_leaves(total, machine_leaves)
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
                final_source_offsets=np.zeros(len(machine_leaves) + 1, dtype=np.int64),
                final_source_kinds=np.zeros(0, dtype=np.uint8),
                final_source_indices=empty,
                components=np.zeros(1, dtype=np.int64),
                component_cyclic=np.zeros(1, dtype=bool),
                visited_states=int(plan.stats.visited_states),
                examined_arcs=int(plan.stats.examined_arcs),
                occurrences=tuple(leaf_inputs[machine_leaves].tolist()),
                backend=self.name,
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
            arc_source_offsets=arc_csr.offsets,
            arc_source_kinds=arc_csr.kinds,
            arc_source_indices=arc_csr.indices,
            final_source_offsets=final_csr.offsets,
            final_source_kinds=final_csr.kinds,
            final_source_indices=final_csr.indices,
            components=np.asarray(plan.components, dtype=np.int64),
            component_cyclic=np.asarray(plan.component_cyclic, dtype=bool),
            visited_states=int(plan.stats.visited_states),
            examined_arcs=int(plan.stats.examined_arcs),
            occurrences=tuple(leaf_inputs[machine_leaves].tolist()),
            backend=self.name,
            arcweight_plan=plan,
        )


def translate_recipe(
    aw: ModuleType, leaves: tuple[MachineArrays, ...], recipe: Recipe
) -> object:
    """Translate an engine recipe to an ArcWeight recipe in Quivers' tape order.

    ArcWeight orders a join's tapes as the left operand's then the right
    operand's and reverses the tapes of an inversion, so each of those
    nodes is followed by a projection to Quivers' tape order (inputs
    first); a conditioning drops its tape, as Quivers' does.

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
                return R.condition(
                    operands[0],
                    tape,
                    [symbol + 1 for symbol in node.word],
                    drop_tape=True,
                )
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


__all__ = ["ArcWeightBackend"]
