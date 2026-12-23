"""The structural backend interface: compile a plan, return flat arrays with provenance.

A structural backend reads leaf machines in the interchange schema, a
recipe over them, an observation, and limits, and returns the trimmed
machine of the observation with the provenance of every state, arc, and
final weight, and the strongly connected components of the plan in
topological order. It never reads weight values. Quivers evaluates the
plan in PyTorch.
"""

from __future__ import annotations

from collections.abc import Sequence
import sys
from typing import Protocol

import didactic.api as dx
import numpy as np

from quivers._values import (
    OPAQUE_BY_IDENTITY,
    OPAQUE_BY_VALUE,
    ValueModel,
    opaque_by_value,
)
from quivers.core.relations.switches import CompileOptions
from quivers.core.relations.engine.interchange import (
    IntArray,
    MachineArrays,
    array_freezer,
)

type Word = tuple[int, ...]
"""A word on one tape, as symbol indices of the tape's alphabet."""

type Observation = tuple[Word | None, ...]
"""One word per tape of a relation, or None for a tape left unobserved."""


class Leaf(ValueModel):
    """A leaf machine of a recipe.

    Parameters
    ----------
    index : int
        The leaf's position in the sequence passed to the backend.
    inputs : int
        The number of leading input tapes of the leaf, which orders the
        result tapes of a join.
    """

    index: int
    inputs: int = 1


class Operation(ValueModel):
    """An operation of a recipe over other recipes.

    Parameters
    ----------
    name : str
        ``compose`` (n-ary, tape 1 of each operand against tape 0 of the
        next), ``intersect``, ``join``, ``union``, ``concatenate``,
        ``closure``, ``project``, ``invert``, ``condition``, ``trim``, or
        ``auto_intersect``.
    operands : tuple
        The operand recipes in order.
    tapes : tuple of int
        The tapes the operation names: the retained tapes of a
        projection, the conditioned tape, the shared tapes of a join, the
        equal tapes of an auto-intersection.
    word : tuple of int or None
        The word of a conditioning.
    keep_shared : bool
        Whether a join keeps its shared tape.
    """

    name: str
    operands: tuple[Recipe, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tapes: tuple[int, ...] = ()
    word: Word | None = None
    keep_shared: bool = False

    if sys.platform == "emscripten":
        __del__ = ValueModel._release_recursive


type Recipe = Leaf | Operation
"""A relation built from leaf machines by a tree of operations."""


class Limits(ValueModel):
    """Construction limits of a structural plan.

    Parameters
    ----------
    max_states : int or None
        The most plan states visited before trimming.
    max_work : int or None
        The most leaf arc matches examined.
    """

    max_states: int | None
    max_work: int | None


class PlanTotals(Protocol):
    """One evaluation of a plan compiled by ArcWeight."""

    @property
    def total(self) -> float:
        """The path sum ``Z``."""
        ...

    @property
    def log_total(self) -> float:
        """The natural logarithm of the path sum."""
        ...

    @property
    def gradient(self) -> Sequence[float]:
        """The derivative of ``ln Z`` with respect to each parameter."""
        ...


class CompiledPlanEvaluator(Protocol):
    """ArcWeight's evaluator of one compiled plan in one semiring."""

    @property
    def num_params(self) -> int:
        """The number of weight parameters an evaluation reads."""
        ...

    def evaluate(self, weights: np.ndarray) -> PlanTotals:
        """Evaluate the plan at one parameter vector.

        Parameters
        ----------
        weights : numpy.ndarray
            One weight per parameter: negated logarithms in the log
            semiring, values in the real one.

        Returns
        -------
        PlanTotals
            The path sum and its gradient.
        """
        ...


class CompiledPlan(Protocol):
    """A plan compiled by ArcWeight, which ArcWeight can evaluate itself."""

    def evaluator(
        self, *, semiring: str, **settings: float | int
    ) -> CompiledPlanEvaluator:
        """Build the plan's evaluator in a semiring.

        Parameters
        ----------
        semiring : str
            ``"log"`` or ``"real"``.
        **settings
            The closure settings of the evaluation.

        Returns
        -------
        CompiledPlanEvaluator
            The evaluator.
        """
        ...


class StructuralPlan(ValueModel):
    """The trimmed machine of an observation with its provenance and components.

    The weight of a plan arc or final state is the left fold, under the
    semiring's product, of the sources its rows list: leaf by leaf in
    order and, within a leaf, in the order listed, so a leaf's arcs come
    in path order before its final weight. That is the canonical order of
    ArcWeight's provenance, in which a weight it composes is multiplied.

    Parameters
    ----------
    machine : MachineArrays
        The plan machine, Boolean encoding, labels on every result tape.
    num_leaves : int
        The machine leaves followed by one acceptor per observed tape.
    num_nodes : int
        The composition nodes whose filter states are recorded.
    state_leaves : numpy.ndarray
        Shape ``(S, n)``: the leaf state of each plan state, ``-1`` where
        a construction added the state; for an acceptor, the offset.
    state_filters : numpy.ndarray
        Shape ``(S, m)``: the filter state of each composition node.
    arc_source_offsets : numpy.ndarray
        ``A * n + 1`` CSR offsets over ``(arc, leaf)`` pairs.
    arc_source_kinds : numpy.ndarray
        ``0`` for a leaf arc, ``1`` for a leaf final weight.
    arc_source_indices : numpy.ndarray
        The leaf arc index, or the leaf state for a final-weight source.
    final_source_offsets : numpy.ndarray
        ``S * n + 1`` CSR offsets over ``(state, leaf)`` pairs.
    final_source_kinds : numpy.ndarray
        ``0`` for a leaf arc, such as a failure arc a composition passed
        before it reached a final state, ``1`` for a leaf final weight.
    final_source_indices : numpy.ndarray
        The leaf arc index, or the leaf state for a final-weight source.
    components : numpy.ndarray
        The component of each plan state, numbered in topological order.
    component_cyclic : numpy.ndarray
        Whether each component has an internal arc.
    visited_states : int
        Plan states visited before trimming.
    examined_arcs : int
        Leaf arc matches examined.
    reweighted : bool
        Always false: weights are never pushed through live machines.
    occurrences : tuple of int or None
        For a plan of a recipe, the input leaf machine of each plan leaf (a
        leaf used twice is two plan leaves); None for a plan whose leaves
        are the input leaf and one acceptor per observed tape.
    backend : str
        The name of the structural backend that compiled the plan.
    arcweight_plan : CompiledPlan or None
        ArcWeight's own compiled plan, which ArcWeight can evaluate; None
        for a plan compiled by Quivers or one with no accepting path.
    """

    machine: MachineArrays = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    num_leaves: int
    num_nodes: int
    state_leaves: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    state_filters: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    arc_source_offsets: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    arc_source_kinds: np.ndarray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.uint8))
    )
    arc_source_indices: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    final_source_offsets: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    final_source_kinds: np.ndarray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.uint8))
    )
    final_source_indices: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    components: IntArray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.int64))
    )
    component_cyclic: np.ndarray = dx.field(
        opaque=True, extras=opaque_by_value(array_freezer(np.bool_))
    )
    visited_states: int
    examined_arcs: int
    reweighted: bool = False
    occurrences: tuple[int, ...] | None = None
    backend: str = "numpy"
    arcweight_plan: CompiledPlan | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @property
    def num_components(self) -> int:
        """The number of strongly connected components."""
        return len(self.component_cyclic)


class StructuralBackend(Protocol):
    """Compile structural plans; never read weight values."""

    name: str

    def compile_plan(
        self,
        leaves: tuple[MachineArrays, ...],
        recipe: Recipe,
        observation: Observation,
        limits: Limits,
        options: CompileOptions = ...,
    ) -> StructuralPlan:
        """Compile the plan of an observation of a recipe over leaves.

        Parameters
        ----------
        leaves : tuple of MachineArrays
            The leaf machines.
        recipe : Recipe
            The relation built from the leaves.
        observation : Observation
            One word or None per result tape.
        limits : Limits
            The construction limits.
        options : CompileOptions
            The internal switches.

        Returns
        -------
        StructuralPlan
            The trimmed plan with provenance.
        """
        ...


__all__ = [
    "CompiledPlan",
    "CompiledPlanEvaluator",
    "Leaf",
    "Limits",
    "Observation",
    "Operation",
    "PlanTotals",
    "Recipe",
    "StructuralBackend",
    "StructuralPlan",
    "Word",
]
