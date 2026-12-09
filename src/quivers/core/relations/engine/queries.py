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

from functools import cached_property, lru_cache

import numpy as np
import torch

from quivers.core.relations.engine.backend import Leaf, Limits, Observation, Recipe
from quivers.core.relations.engine.evaluate import LOG, REAL, PlanEvaluator
from quivers.core.relations.engine.fused import first_order, use_fused
from quivers.core.relations.engine.interchange import LeafTables, MachineArrays
from quivers.core.relations.engine.lattice import (
    LatticeMachine,
    lattice_machine,
    wavefront,
)
from quivers.core.relations.engine.lazy import compile_recipe
from quivers.core.relations.engine.options import (
    EngineOptions,
    arcweight_closure,
    current_options,
)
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
        elif self.options.backend not in ("numpy", "auto"):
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
        backend = self.options.backend
        if backend == "auto":
            from quivers.core.relations.engine.arcweight_backend import (
                arcweight_module,
            )

            backend = "arcweight" if arcweight_module() is not None else "numpy"
        if backend == "arcweight":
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
        elif backend == "numpy":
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

    def kernel_for(self, slots: torch.Tensor, semiring: str):
        """ArcWeight's evaluation of this plan as an eager kernel, when the rule selects it.

        The rule: the plan was compiled by the ArcWeight backend (it carries
        ArcWeight's plan), the slots are float64 tensors on the CPU, and the
        `kernel` switch is not ``"torch"``. Otherwise None, and the PyTorch
        evaluator serves the call. Second derivatives always come from the
        PyTorch evaluator (`first_order` re-evaluates differentiably when a
        backward graph is requested).

        Parameters
        ----------
        slots : torch.Tensor
            The slot weights (log weights for ``"log"``, reals for ``"real"``).
        semiring : str
            ``"log"`` or ``"real"``.

        Returns
        -------
        callable or None
            A function of the slots returning the value and its gradient.

        Raises
        ------
        ValueError
            If the switch requires ArcWeight and the rule cannot apply.
        """
        setting = self.options.kernel
        plan = self.evaluator.plan.metadata.get("arcweight_plan")
        usable = (
            plan is not None
            and slots.dtype == torch.float64
            and slots.device.type == "cpu"
        )
        compiled = self.evaluator.plan.metadata.get("compiled_by") == "arcweight"
        if setting == "torch" or not usable:
            # an empty plan (no accepting path) carries no ArcWeight plan;
            # its path sum is zero on either evaluator
            if setting == "arcweight" and not (compiled and plan is None):
                raise ValueError(
                    "ArcWeight's plan evaluation needs a plan compiled by ArcWeight "
                    "and float64 slots on the CPU"
                )
            return None
        evaluator, parameters = self._arcweight(
            semiring, arcweight_closure(current_options())
        )
        valid = parameters >= 0
        chosen = parameters[valid]
        size = self.slot_count

        def eager(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            from quivers.core.algebras import DivergentClosureError
            from quivers.core.relations.engine.arcweight_backend import (
                arcweight_module,
            )

            aw = arcweight_module()
            assert aw is not None
            values = inputs.detach().numpy()
            if semiring == "log":
                weights = np.full(len(parameters), np.inf)
                weights[valid] = -values[chosen]
            else:
                weights = np.zeros(len(parameters))
                weights[valid] = values[chosen]
            try:
                result = evaluator.evaluate(np.ascontiguousarray(weights))  # type: ignore[attr-defined]
            except aw.DivergenceError as error:
                if "did not converge" in str(error):
                    raise DivergentClosureError(
                        f"the iterative closure stopped short ({error}); the "
                        "spectral radius may be at least one (the limits "
                        "'iterations' and 'tolerance' bound this solve)"
                    ) from error
                raise DivergentClosureError(
                    "a cycle of the observation has spectral radius at least one, "
                    "so its path sum diverges"
                ) from error
            gradient = np.zeros(size)
            raw = np.asarray(result.gradient, dtype=np.float64)[valid]
            if semiring == "log":
                # weights are negated logs: d ln Z / d ln w = -d ln Z / d weight
                np.add.at(gradient, chosen, -raw)
                if not np.isfinite(result.log_total):
                    gradient[:] = 0.0
                return (
                    torch.tensor(float(result.log_total), dtype=torch.float64),
                    torch.from_numpy(gradient),
                )
            total = float(result.total)
            np.add.at(gradient, chosen, total * raw)
            return (
                torch.tensor(total, dtype=torch.float64),
                torch.from_numpy(gradient),
            )

        return eager

    @lru_cache(maxsize=2)  # noqa: B019
    def _arcweight(
        self, semiring: str, settings: tuple[tuple[str, float | int], ...]
    ) -> tuple[object, np.ndarray]:
        """ArcWeight's evaluator of the plan and the global slot of each parameter."""
        plan = self.evaluator.plan.metadata["arcweight_plan"]
        evaluator = plan.evaluator(semiring=semiring, **dict(settings))  # type: ignore[attr-defined]
        parts = []
        for leaf, (table, mapping) in zip(self.leaves, self.recipe_tables, strict=True):
            arcs = mapping[table.arc_slot]
            finals = np.where(
                table.final_slot >= 0, mapping[np.maximum(table.final_slot, 0)], -1
            )
            assert len(arcs) == leaf.num_arcs and len(finals) == leaf.num_states
            parts.extend((arcs, finals))
        parameters = np.concatenate(parts).astype(np.int64)
        if len(parameters) != int(evaluator.num_params):  # type: ignore[attr-defined]
            raise AssertionError("ArcWeight's parameter layout differs from the leaves")
        return evaluator, parameters

    def log_total(self, log_slots: torch.Tensor) -> torch.Tensor:
        """The log path sum, by ArcWeight's evaluation when the rule selects it."""
        eager = self.kernel_for(log_slots, "log")
        if eager is None:
            return super().log_total(log_slots)
        if not use_fused(log_slots, self.options.fused):
            if torch.is_grad_enabled() and log_slots.requires_grad:
                return self._log_total(log_slots)
            return eager(log_slots)[0]
        return first_order(self._log_total, log_slots, True, eager)

    def real_total(self, slots: torch.Tensor) -> torch.Tensor:
        """The path sum, by ArcWeight's evaluation when the rule selects it."""
        eager = self.kernel_for(slots, "real")
        evaluator = self.evaluator

        def plain(inputs: torch.Tensor) -> torch.Tensor:
            return evaluator.forward(inputs, REAL)

        if eager is None:
            return super().real_total(slots)
        value, _ = eager(slots.detach())
        if float(value) == 0.0:
            # the derivative at a zero path sum is not a multiple of the
            # log-total gradient; the PyTorch evaluator gives it exactly
            return super().real_total(slots)
        if not use_fused(slots, self.options.fused):
            if torch.is_grad_enabled() and slots.requires_grad:
                return plain(slots)
            return value
        return first_order(plain, slots, True, eager)


__all__ = ["ObservationQuery", "RecipeQuery"]
