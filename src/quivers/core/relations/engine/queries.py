"""Queries of one observation of a machine, evaluated by the engine.

An observation is served by the wavefront when at most two tapes are
observed and the whole lattice fits the query's limits, so no limit can
be exceeded; otherwise the structural backend compiles the plan under
the limits, which refuses exactly when the plan exceeds them. Expected
counts are derivatives of the log path sum, so one reverse pass is the
forward-backward algorithm; entropy is ``log Z - sum_s E[n_s] log w_s``
from the same pass.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import torch

from quivers.core.relations.engine.backend import Leaf, Limits, Observation, Recipe
from quivers.core.relations.engine.evaluate import LOG, REAL, PlanEvaluator
from quivers.core.relations.engine.fused import first_order
from quivers.core.relations.engine.interchange import LeafTables, MachineArrays
from quivers.core.relations.engine.lattice import (
    LatticeMachine,
    lattice_machine,
    wavefront,
)
from quivers.core.relations.engine.lazy import compile_recipe
from quivers.core.relations.engine.options import EngineOptions
from quivers.core.relations.engine.reference import NumpyBackend

_BACKEND = NumpyBackend()

LATTICE_BUDGET = 1 << 24
"""The most entries of the largest tensor a wavefront allocates.

The wavefront folds the star of the non-consuming arcs into one matrix per
combination of observed symbols, a tensor of ``symbols * Q * Q * Q``
entries before its reduction, and closes the non-consuming arcs by a
``Q``-pivot elimination over ``Q * Q`` matrices. A machine whose largest
such tensor exceeds the budget is evaluated by the general plan, whose
size follows the observation instead (a two-tape observation of a
276-state machine over seven symbols asked for 1.2 GB in one wavefront
allocation).
"""


def _lattice_size(states: int, alphabets: tuple[int, ...]) -> int:
    """The entries of the largest tensor of a wavefront over a machine."""
    symbols = int(np.prod(alphabets)) if alphabets else 1
    return max(symbols, 1) * states**3


class ObservationQuery:
    """One observation of a machine, compiled for the engine.

    Parameters
    ----------
    leaf : MachineArrays
        The machine.
    tables : LeafTables
        Its weight-slot tables.
    alphabets : tuple of int
        The number of symbols of every tape.
    observation : Observation
        A word or None per tape.
    states, work : int or None
        The construction limits.
    closure : int or None
        The largest component order solved; zero refuses a productive
        cycle.
    options : EngineOptions
        The engine switches.
    """

    def __init__(
        self,
        leaf: MachineArrays,
        tables: LeafTables,
        alphabets: tuple[int, ...],
        observation: Observation,
        states: int | None,
        work: int | None,
        closure: int | None,
        options: EngineOptions,
    ) -> None:
        self.leaf = leaf
        self.tables = tables
        self.observation = observation
        self.limits = Limits(states, work)
        self.closure = closure
        self.options = options
        observed = tuple(t for t, word in enumerate(observation) if word is not None)
        self.words = tuple(word for word in observation if word is not None)
        self.lattice: LatticeMachine | None = None
        if options.wavefront:
            lattice = lattice_machine(
                leaf,
                tables.arc_slot,
                tables.final_slot,
                observed,
                tuple(alphabets[t] for t in observed),
            )
            cells = int(np.prod([len(word) + 1 for word in self.words]))
            if (
                lattice is not None
                and self._fits(cells)
                and _lattice_size(leaf.num_states, lattice.alphabets) <= LATTICE_BUDGET
            ):
                lattice.check_closure(closure)
                self.lattice = lattice
        if self.lattice is None:
            _ = self.evaluator

    def _fits(self, cells: int) -> bool:
        states, work = self.limits.max_states, self.limits.max_work
        return (states is None or self.leaf.num_states * cells <= states) and (
            work is None or self.leaf.num_arcs * cells <= work
        )

    @cached_property
    def evaluator(self) -> PlanEvaluator:
        """The compiled plan of the observation."""
        backend = _BACKEND
        if self.options.backend == "arcweight":
            from quivers.core.relations.engine.arcweight_backend import (
                ArcWeightBackend,
            )

            backend = ArcWeightBackend()
        elif self.options.backend != "numpy":
            raise ValueError(f"unknown structural backend {self.options.backend!r}")
        plan = backend.compile_plan(
            (self.leaf,), Leaf(0), self.observation, self.limits, self.options.compile
        )
        return PlanEvaluator(plan, self.tables, self.closure, self.options.closure)

    def log_total(self, log_slots: torch.Tensor) -> torch.Tensor:
        """The log path sum at log slot weights.

        Parameters
        ----------
        log_slots : torch.Tensor
            The log weight of each slot.

        Returns
        -------
        torch.Tensor
            The log path sum.
        """
        return first_order(self._log_total, log_slots, self.options.fused)

    def _log_total(self, log_slots: torch.Tensor) -> torch.Tensor:
        if self.lattice is not None:
            return wavefront(self.lattice, log_slots, (self.words,))[0]
        return self.evaluator.forward(log_slots, LOG)

    def real_total(self, slots: torch.Tensor) -> torch.Tensor:
        """The path sum in real arithmetic, exact in a zero weight's derivative.

        Parameters
        ----------
        slots : torch.Tensor
            The real weight of each slot.

        Returns
        -------
        torch.Tensor
            The path sum.
        """
        evaluator = self.evaluator
        return first_order(
            lambda inputs: evaluator.forward(inputs, REAL), slots, self.options.fused
        )

    def slot_uses(
        self, log_slots: torch.Tensor, create_graph: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expected uses of each slot and the log path sum.

        Parameters
        ----------
        log_slots : torch.Tensor
            The log slot weights; derivatives flow through them when
            `create_graph` is set.
        create_graph : bool
            Whether the uses carry derivatives.

        Returns
        -------
        tuple
            The expected uses and the log path sum.

        Raises
        ------
        ValueError
            If the observation has no accepting path of positive weight.
        """
        with torch.enable_grad():
            leaf = (
                log_slots
                if log_slots.requires_grad
                else log_slots.detach().requires_grad_(True)
            )
            total = self.log_total(leaf)
            if not bool(torch.isfinite(total)):
                raise ValueError(
                    "the observation has no accepting path of positive weight"
                )
            (uses,) = torch.autograd.grad(total, leaf, create_graph=create_graph)
        return uses, total

    def entropy(self, log_slots: torch.Tensor, create_graph: bool) -> torch.Tensor:
        """The entropy of the normalized path law.

        Parameters
        ----------
        log_slots : torch.Tensor
            The log slot weights.
        create_graph : bool
            Whether the entropy carries derivatives.

        Returns
        -------
        torch.Tensor
            ``log Z - sum_s E[n_s] log w_s``.
        """
        uses, total = self.slot_uses(log_slots, create_graph)
        used = torch.where(uses != 0, uses * log_slots, torch.zeros_like(uses))
        return total - used.sum()

    def arc_traversals(
        self, log_slots: torch.Tensor, arcs: int, create_graph: bool = False
    ) -> torch.Tensor:
        """Expected traversals of every arc of the machine's source relation.

        Parameters
        ----------
        log_slots : torch.Tensor
            The log slot weights.
        arcs : int
            The number of source arcs.
        create_graph : bool
            Whether the counts carry derivatives.

        Returns
        -------
        torch.Tensor
            One expected count per source arc, in source order.
        """
        evaluator = self.evaluator
        counts, _, _ = evaluator.expected_traversals(log_slots, create_graph)
        origin = torch.as_tensor(evaluator.arc_origin.copy())
        keep = origin >= 0
        return counts.new_zeros(arcs).index_add(0, origin[keep], counts[keep])


class RecipeQuery(ObservationQuery):
    """One observation of a recipe over leaves, compiled observation first.

    The plan is compiled by `compile_recipe`: the observation is pushed to
    the leaves that write each observed tape and nothing unobserved is
    built. Its slots are global: each leaf slot maps to one through the
    leaf's slot map, and a plan arc weighs the product of its sources.

    Parameters
    ----------
    leaves : tuple of MachineArrays
        The leaf machines.
    tables : tuple
        One ``(LeafTables, slot map)`` pair per leaf machine.
    recipe : Recipe
        The relation over the leaves.
    slot_count : int
        The number of global slots.
    observation : Observation
        A word or None per result tape.
    states, work : int or None
        The construction limits.
    closure : int or None
        The largest component order solved; zero refuses a productive
        cycle.
    options : EngineOptions
        The engine switches.
    """

    def __init__(
        self,
        leaves: tuple[MachineArrays, ...],
        tables: tuple[tuple[LeafTables, np.ndarray], ...],
        recipe: Recipe,
        slot_count: int,
        observation: Observation,
        states: int | None,
        work: int | None,
        closure: int | None,
        options: EngineOptions,
    ) -> None:
        self.leaves = leaves
        self.recipe_tables = tables
        self.recipe = recipe
        self.slot_count = slot_count
        self.observation = observation
        self.limits = Limits(states, work)
        self.closure = closure
        self.options = options
        self.words = tuple(word for word in observation if word is not None)
        self.lattice = None
        _ = self.evaluator

    @cached_property
    def evaluator(self) -> PlanEvaluator:
        """The compiled plan of the observation."""
        if self.options.backend == "arcweight":
            from quivers.core.relations.engine.arcweight_backend import (
                ArcWeightBackend,
            )

            plan = ArcWeightBackend().compile_recipe(
                self.leaves,
                self.recipe,
                self.observation,
                self.limits,
                self.options.compile,
            )
        elif self.options.backend == "numpy":
            plan = compile_recipe(
                self.leaves,
                self.recipe,
                self.observation,
                self.limits,
                self.options.compile,
            )
        else:
            raise ValueError(f"unknown structural backend {self.options.backend!r}")
        occurrences = plan.metadata["occurrences"]
        assert isinstance(occurrences, tuple)
        tables = tuple(self.recipe_tables[index] for index in occurrences)
        return PlanEvaluator(
            plan, tables, self.closure, self.options.closure, self.slot_count
        )


__all__ = ["ObservationQuery", "RecipeQuery"]
