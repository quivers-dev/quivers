"""The structural backend interface: compile a plan, return flat arrays with provenance.

A structural backend reads leaf machines in the interchange schema, a
recipe over them, an observation, and limits, and returns the trimmed
machine of the observation with the provenance of every state, arc, and
final weight, and the strongly connected components of the plan in
topological order. It never reads weight values. Quivers evaluates the
plan in PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from quivers.core.relations.engine.interchange import IntArray, MachineArrays

type Word = tuple[int, ...]
"""A word on one tape, as symbol indices of the tape's alphabet."""

type Observation = tuple[Word | None, ...]
"""One word per tape of a relation, or None for a tape left unobserved."""


@dataclass(frozen=True, slots=True)
class Leaf:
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


@dataclass(frozen=True, slots=True)
class Operation:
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
    operands: tuple[Recipe, ...]
    tapes: tuple[int, ...] = ()
    word: Word | None = None
    keep_shared: bool = False


type Recipe = Leaf | Operation
"""A relation built from leaf machines by a tree of operations."""


@dataclass(frozen=True, slots=True)
class Limits:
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


@dataclass(frozen=True, slots=True)
class CompileOptions:
    """Internal switches of a structural compilation, each compared by the tests.

    Parameters
    ----------
    filter : str
        The composition filter: ``"sequence"`` (default) or ``"match"``.
    lookahead : bool
        Whether composition blocks moves to states that cannot read a
        common next symbol.
    lazy : bool
        Whether a composition is expanded from the observation, or
        materialized before the observation is joined.
    nway : bool
        Whether a chain of compositions is expanded jointly.
    """

    filter: str = "sequence"
    lookahead: bool = True
    lazy: bool = True
    nway: bool = True


@dataclass(frozen=True, slots=True, eq=False)
class StructuralPlan:
    """The trimmed machine of an observation with its provenance and components.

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
    final_offsets : numpy.ndarray
        ``S * n + 1`` CSR offsets over ``(state, leaf)`` pairs.
    final_states : numpy.ndarray
        The leaf states whose final weights multiply into a plan state's.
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
    """

    machine: MachineArrays
    num_leaves: int
    num_nodes: int
    state_leaves: IntArray
    state_filters: IntArray
    arc_source_offsets: IntArray
    arc_source_kinds: np.ndarray
    arc_source_indices: IntArray
    final_offsets: IntArray
    final_states: IntArray
    components: IntArray
    component_cyclic: np.ndarray
    visited_states: int
    examined_arcs: int
    reweighted: bool = False
    metadata: dict[str, object] = field(default_factory=dict)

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
    "CompileOptions",
    "Leaf",
    "Limits",
    "Observation",
    "Operation",
    "Recipe",
    "StructuralBackend",
    "StructuralPlan",
    "Word",
]
