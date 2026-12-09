"""Path sums over a structural plan, in PyTorch, by components in topological order.

A plan's strongly connected components are grouped into levels: a
component's level is one more than the largest level of a component with
an arc into it. All components of a level depend only on lower levels, so
each level is one batched step. A level's acyclic states take the sum of
their incoming arcs with one scatter; its cyclic components are closed
together, each by the star of its internal arc matrix, solved exactly by
the Floyd-Warshall-Kleene elimination, by a dense linear solve, or by an
iteration with an implicit adjoint, and applied to the weight entering it.

Every reduction in the log semiring is written so that a sum of zero
weights is zero with a zero derivative, so derivatives never become NaN
where a weight is zero.
"""

from __future__ import annotations

from collections.abc import Callable
from math import inf

import didactic.api as dx
import numpy as np
import torch

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.core.algebras import DivergentClosureError
from quivers.core.relations.engine import _faults
from quivers.core.relations.engine.backend import StructuralPlan
from quivers.core.relations.engine.interchange import LeafTables
from quivers.core.relations.queries import (
    ProductiveEpsilonCycleError,
    RelationLimitError,
)

_TINY = torch.finfo(torch.float64).tiny


def safe_logsumexp(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Log-sum-exp whose value at all minus infinity is minus infinity with zero gradient.

    Parameters
    ----------
    values : torch.Tensor
        Log weights.
    dim : int
        The dimension summed.

    Returns
    -------
    torch.Tensor
        The log of the sum of the weights.
    """
    if values.shape[dim] == 0:
        shape = list(values.shape)
        del shape[dim]
        return values.new_full(shape, -inf)
    peak = values.detach().amax(dim=dim, keepdim=True)
    peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
    total = (values - peak).exp().sum(dim=dim)
    peak = peak.squeeze(dim)
    return torch.where(total > 0, total.clamp_min(_TINY).log() + peak, -inf)


def scatter_logsumexp(
    values: torch.Tensor, index: torch.Tensor, size: int
) -> torch.Tensor:
    """Log-sum-exp of log weights grouped by an index, safe at zero weight.

    Parameters
    ----------
    values : torch.Tensor
        Log weights, one per entry.
    index : torch.Tensor
        The group of each entry.
    size : int
        The number of groups.

    Returns
    -------
    torch.Tensor
        The log sum of each group, minus infinity for an empty group.
    """
    detached = values.detach()
    peak = detached.new_full((size,), -inf).scatter_reduce(
        0, index, detached, reduce="amax", include_self=True
    )
    peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
    shifted = (values - peak.index_select(0, index)).exp()
    total = values.new_zeros(size).index_add(0, index, shifted)
    return torch.where(total > 0, total.clamp_min(_TINY).log() + peak, -inf)


class Semiring(ValueModel):
    """The operations a path sum needs, on tensors.

    Parameters
    ----------
    name : str
        ``"log"`` or ``"real"``.
    """

    name: str

    @property
    def zero(self) -> float:
        """The additive identity."""
        return -inf if self.name == "log" else 0.0

    @property
    def one(self) -> float:
        """The multiplicative identity."""
        return 0.0 if self.name == "log" else 1.0

    def times(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """Multiply weights."""
        return left + right if self.name == "log" else left * right

    def sum(self, values: torch.Tensor, dim: int) -> torch.Tensor:
        """Add weights along a dimension."""
        return safe_logsumexp(values, dim) if self.name == "log" else values.sum(dim)

    def scatter(
        self, values: torch.Tensor, index: torch.Tensor, size: int
    ) -> torch.Tensor:
        """Add weights grouped by an index."""
        if self.name == "log":
            return scatter_logsumexp(values, index, size)
        return values.new_zeros(size).index_add(0, index, values)

    def plus(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """Add two tensors of weights entrywise."""
        if self.name == "log":
            return safe_logsumexp(torch.stack((left, right)), 0)
        return left + right

    def star(self, value: torch.Tensor) -> torch.Tensor:
        """The star ``1 / (1 - a)`` of weights below one.

        Raises
        ------
        DivergentClosureError
            If a weight is at least one, so its series diverges.
        """
        if self.name == "log":
            if bool((value.detach() >= 0).any()):
                raise DivergentClosureError(
                    "a cycle of the observation has spectral radius at least one, "
                    "so its path sum diverges"
                )
            return -torch.log1p(-value.exp())
        if bool((value.detach() >= 1).any()):
            raise DivergentClosureError(
                "a cycle of the observation has spectral radius at least one, "
                "so its path sum diverges"
            )
        return 1.0 / (1.0 - value)

    def lift(self, log_weights: torch.Tensor) -> torch.Tensor:
        """Weights of this semiring from log weights."""
        return log_weights if self.name == "log" else log_weights.exp()


LOG = Semiring(name="log")
"""The log semiring: weights are natural logarithms."""

REAL = Semiring(name="real")
"""The real semiring: weights are nonnegative reals."""


def kleene_star(matrix: torch.Tensor, semiring: Semiring) -> torch.Tensor:
    """The star of a batch of square matrices by Floyd-Warshall-Kleene elimination.

    Exact in a closed semiring: after eliminating every intermediate
    state, entry ``(i, j)`` is the sum of the weights of the nonempty
    paths from ``i`` to ``j``, and the star adds the identity.

    Parameters
    ----------
    matrix : torch.Tensor
        Shape ``(B, k, k)``.
    semiring : Semiring
        The semiring.

    Returns
    -------
    torch.Tensor
        The stars, shape ``(B, k, k)``.

    Raises
    ------
    DivergentClosureError
        If a pivot is at least one, which for a nonnegative matrix means
        the spectral radius is at least one.
    """
    size = matrix.shape[-1]
    current = matrix
    for pivot in range(size):
        loop = semiring.star(current[:, pivot, pivot])
        column = current[:, :, pivot]
        row = current[:, pivot, :]
        through = semiring.times(
            semiring.times(column[:, :, None], loop[:, None, None]), row[:, None, :]
        )
        current = semiring.plus(current, through)
    identity = torch.eye(size, dtype=matrix.dtype, device=matrix.device)
    if semiring.name == "log":
        identity = torch.where(identity > 0, 0.0, -inf).to(matrix.dtype)
    return semiring.plus(current, identity.expand_as(current))


def dense_star_apply(
    entry: torch.Tensor, matrix: torch.Tensor, semiring: Semiring
) -> torch.Tensor:
    """Apply the star of each matrix to its entry vector by one dense linear solve.

    Solves ``x (I - C) = b`` in real arithmetic, shifting each log entry
    vector by its largest value.

    Parameters
    ----------
    entry : torch.Tensor
        Shape ``(B, k)``.
    matrix : torch.Tensor
        Shape ``(B, k, k)``.
    semiring : Semiring
        The semiring.

    Returns
    -------
    torch.Tensor
        ``b C*``, shape ``(B, k)``.
    """
    real = matrix.exp() if semiring.name == "log" else matrix
    size = real.shape[-1]
    system = torch.eye(size, dtype=real.dtype, device=real.device) - real
    if semiring.name == "log":
        peak = entry.detach().amax(dim=1, keepdim=True)
        peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
        rhs = (entry - peak).exp()
    else:
        peak, rhs = None, entry
    solved = torch.linalg.solve(system.transpose(1, 2), rhs.unsqueeze(-1)).squeeze(-1)
    if bool((solved.detach() < -1e-12 * solved.detach().abs().amax()).any()):
        raise DivergentClosureError(
            "a cycle of the observation has spectral radius at least one, "
            "so its path sum diverges"
        )
    if semiring.name == "log":
        assert peak is not None
        return torch.where(
            solved > 0,
            solved.clamp_min(_TINY).log() + peak,
            torch.full_like(solved, -inf),
        )
    return solved


class _ImplicitStar(torch.autograd.Function):
    """``x = b + x C`` solved by iteration, differentiated by one adjoint solve."""

    @staticmethod
    def forward(ctx, entry, matrix, tolerance, iterations):  # type: ignore[override]
        solution = _iterate(entry, matrix, tolerance, iterations)
        ctx.save_for_backward(solution, matrix)
        ctx.settings = (tolerance, iterations)
        return solution

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        solution, matrix = ctx.saved_tensors
        tolerance, iterations = ctx.settings
        # the adjoint of x = b + x C is y = g + y C^T, then db = y and
        # dC = x^T y
        adjoint = _iterate(grad, matrix.transpose(1, 2), tolerance, iterations)
        if "no_adjoint" in _faults.ACTIVE:
            adjoint = grad
        return adjoint, solution.unsqueeze(-1) * adjoint.unsqueeze(-2), None, None


def _iterate(
    entry: torch.Tensor, matrix: torch.Tensor, tolerance: float, iterations: int
) -> torch.Tensor:
    solution = entry
    residual = float("inf")
    for _ in range(iterations):
        following = entry + torch.bmm(solution.unsqueeze(1), matrix).squeeze(1)
        change = (following - solution).abs().amax()
        solution = following
        scale = float(solution.abs().amax().clamp_min(_TINY))
        if float(change) <= tolerance * scale:
            return solution
        residual = float(change) / scale
    raise DivergentClosureError(_unconverged(tolerance, iterations, residual))


def _unconverged(tolerance: float, iterations: int, residual: float) -> str:
    """The refusal of an iterative closure that stopped short, with its residual.

    Parameters
    ----------
    tolerance : float
        The relative change the solve had to reach.
    iterations : int
        The sweeps it was allowed.
    residual : float
        The relative change of its last sweep.

    Returns
    -------
    str
        The message.
    """
    return (
        f"the iterative closure did not reach its tolerance {tolerance} within "
        f"{iterations} iterations (last relative change {residual:.3g}); the spectral "
        "radius may be at least one (the limits 'iterations' and 'tolerance' bound this "
        "solve)"
    )


def iterative_star_apply(
    entry: torch.Tensor,
    matrix: torch.Tensor,
    semiring: Semiring,
    tolerance: float,
    iterations: int,
    implicit: bool,
) -> torch.Tensor:
    """Apply the star by the Jacobi iteration ``x = b + x C`` to a relative tolerance.

    Parameters
    ----------
    entry, matrix : torch.Tensor
        Shapes ``(B, k)`` and ``(B, k, k)``.
    semiring : Semiring
        The semiring of the arguments.
    tolerance : float
        The relative change at which the iteration stops.
    iterations : int
        The most iterations.
    implicit : bool
        Whether the derivative is one adjoint solve instead of the
        unrolled iteration.

    Returns
    -------
    torch.Tensor
        ``b C*``.
    """
    if semiring.name == "log":
        peak = entry.detach().amax(dim=1, keepdim=True)
        peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
        real_entry, real_matrix = (entry - peak).exp(), matrix.exp()
    else:
        peak, real_entry, real_matrix = None, entry, matrix
    if implicit:
        solved = _ImplicitStar.apply(real_entry, real_matrix, tolerance, iterations)
    else:
        solved = _iterate(real_entry, real_matrix, tolerance, iterations)
    if semiring.name == "log":
        assert peak is not None
        return torch.where(
            solved > 0,
            solved.clamp_min(_TINY).log() + peak,
            torch.full_like(solved, -inf),
        )
    return solved


class _SparseStar(torch.autograd.Function):
    """``x = b + x C`` over a sparse ``C``, by iteration, with an adjoint backward."""

    @staticmethod
    def forward(ctx, entry, weights, sources, targets, tolerance, iterations):  # type: ignore[override]
        solution = _sparse_iterate(
            entry, weights, sources, targets, tolerance, iterations
        )
        ctx.save_for_backward(solution, weights, sources, targets)
        ctx.settings = (tolerance, iterations)
        return solution

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        solution, weights, sources, targets = ctx.saved_tensors
        tolerance, iterations = ctx.settings
        # the adjoint of x = b + x C is y = g + y C^T
        adjoint = _sparse_iterate(
            grad, weights, targets, sources, tolerance, iterations
        )
        return (
            adjoint,
            solution.index_select(0, sources) * adjoint.index_select(0, targets),
            None,
            None,
            None,
            None,
        )


def _sparse_iterate(
    entry: torch.Tensor,
    weights: torch.Tensor,
    sources: torch.Tensor,
    targets: torch.Tensor,
    tolerance: float,
    iterations: int,
) -> torch.Tensor:
    solution = entry
    residual = float("inf")
    for _ in range(iterations):
        following = entry.index_add(
            0, targets, solution.index_select(0, sources) * weights
        )
        change = float((following - solution).abs().amax())
        solution = following
        scale = float(solution.abs().amax().clamp_min(_TINY))
        if change <= tolerance * scale:
            return solution
        residual = change / scale
    raise DivergentClosureError(_unconverged(tolerance, iterations, residual))


def sparse_star_apply(
    entry: torch.Tensor,
    weights: torch.Tensor,
    sources: torch.Tensor,
    targets: torch.Tensor,
    semiring: Semiring,
    tolerance: float,
    iterations: int,
) -> torch.Tensor:
    """Apply the star of a sparse matrix to a vector, by iteration.

    The derivative is one adjoint solve of the transposed system.

    Parameters
    ----------
    entry : torch.Tensor
        The vector ``b``, one entry per state.
    weights, sources, targets : torch.Tensor
        The internal arcs: weight, local source, and local target.
    semiring : Semiring
        The semiring of `entry` and `weights`.
    tolerance : float
        The relative change at which the iteration stops.
    iterations : int
        The most iterations.

    Returns
    -------
    torch.Tensor
        ``b C*``.
    """
    if semiring.name == "log":
        peak = entry.detach().amax()
        peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
        solved = _SparseStar.apply(
            (entry - peak).exp(), weights.exp(), sources, targets, tolerance, iterations
        )
        return torch.where(
            solved > 0,
            solved.clamp_min(_TINY).log() + peak,
            torch.full_like(solved, -inf),
        )
    return _SparseStar.apply(entry, weights, sources, targets, tolerance, iterations)


class ClosureOptions(ValueModel):
    """How a cyclic component is closed; each choice is compared by the tests.

    Parameters
    ----------
    solver : str
        ``"exact"`` (Floyd-Warshall-Kleene), ``"dense"`` (LU), or
        ``"iterative"``.
    per_component : bool
        Whether each component is closed alone, or the whole plan as one.
    tolerance : float
        The relative tolerance of the iterative solve.
    iterations : int
        The iteration limit of the iterative solve.
    implicit : bool
        Whether the iterative solve is differentiated by an adjoint solve.
    exact_order : int
        The largest component closed by the dense solver; a larger one is
        solved sparsely by iteration with an adjoint derivative.
    """

    solver: str = "exact"
    per_component: bool = True
    tolerance: float = 1e-13
    iterations: int = 100_000
    implicit: bool = True
    exact_order: int = 64


class _Level(ValueModel):
    """One level of a plan: components that depend only on lower levels.

    Parameters
    ----------
    acyclic : torch.Tensor
        The states of the level outside every cyclic component.
    incoming : torch.Tensor
        The arcs entering the level from lower levels.
    cyclic : tuple
        Per group of cyclic components closed together: the states of each
        component (one row per component), the internal arcs, their cells
        in the stacked arc matrices (or, for a component solved sparsely,
        their local sources and targets), and the order (negated for a
        sparse solve).
    """

    acyclic: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    incoming: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    cyclic: tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...
    ] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


def _longest_levels(count: int, sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The longest-path level of each node of a directed acyclic graph, by layers."""
    level = np.zeros(count, dtype=np.int64)
    if not len(sources):
        return level
    pairs = np.unique(np.stack((sources, targets)), axis=1)
    indegree = np.bincount(pairs[1], minlength=count)
    order = np.argsort(pairs[0], kind="stable")
    ps, pt = pairs[0][order], pairs[1][order]
    starts = np.searchsorted(ps, np.arange(count + 1))
    frontier = np.flatnonzero(indegree == 0)
    depth = 0
    while len(frontier):
        level[frontier] = depth
        lengths = starts[frontier + 1] - starts[frontier]
        flat = np.repeat(
            starts[frontier] - np.concatenate(([0], np.cumsum(lengths)[:-1])), lengths
        ) + np.arange(int(lengths.sum()))
        following = pt[flat]
        np.subtract.at(indegree, following, 1)
        candidates = np.unique(following)
        frontier = candidates[indegree[candidates] == 0]
        depth += 1
    return level


class PlanEvaluator:
    """A structural plan bound to the weight slots of its leaves.

    Parameters
    ----------
    plan : StructuralPlan
        The compiled plan.
    tables : LeafTables or tuple
        The side tables of the plan's single machine leaf; or, for a
        recipe plan, one ``(LeafTables, slot map)`` pair per leaf
        occurrence, the slot map sending each leaf slot to a global slot.
    closure : int or None
        The largest component order solved; zero refuses any productive
        cycle, None places no bound.
    options : ClosureOptions
        How cyclic components are closed.
    slot_count : int
        The number of global slots of a recipe plan.
    """

    def __init__(
        self,
        plan: StructuralPlan,
        tables: LeafTables | tuple[tuple[LeafTables, np.ndarray], ...],
        closure: int | None,
        options: ClosureOptions = ClosureOptions(),
        slot_count: int = 0,
    ) -> None:
        machine = plan.machine
        self.plan = plan
        self.options = options
        self.size = machine.num_states
        sources = machine.arc_sources
        targets = machine.arc_targets
        final = np.flatnonzero(machine.final_weights != 0)
        self.final_state = torch.as_tensor(final.copy())
        self.arc_source = torch.as_tensor(sources.copy())
        self.arc_target = torch.as_tensor(targets.copy())
        self.arc_slots: torch.Tensor | None = None
        self.final_slots: torch.Tensor | None = None
        if isinstance(tables, LeafTables):
            offsets = plan.arc_source_offsets[:: plan.num_leaves]
            # the first source of every arc is its machine-leaf arc
            leaf_arcs = plan.arc_source_indices[offsets[:-1]]
            self.arc_slot = torch.as_tensor(tables.arc_slot[leaf_arcs])
            self.arc_origin = tables.arc_origin[leaf_arcs]
            leaf_state = plan.state_leaves[final, 0]
            self.final_slot = torch.as_tensor(tables.final_slot[leaf_state])
        else:
            # a recipe plan: each arc and final weight is a product of
            # sources over leaf occurrences, read as global slots
            arc_slots = torch.as_tensor(
                _source_slots(
                    plan.arc_source_offsets,
                    plan.arc_source_kinds,
                    plan.arc_source_indices,
                    plan.num_leaves,
                    len(targets),
                    tables,
                    slot_count,
                )
            )
            finals = _source_slots(
                plan.final_offsets,
                np.ones(len(plan.final_states), dtype=np.int64),
                plan.final_states,
                plan.num_leaves,
                self.size,
                tables,
                slot_count,
            )
            final_slots = torch.as_tensor(finals[final].copy())
            self.arc_slots, self.final_slots = arc_slots, final_slots
            self.arc_slot = arc_slots[:, 0]
            self.final_slot = final_slots[:, 0]
            self.arc_origin = np.full(len(targets), -1, dtype=np.int64)
        self.slot_count = slot_count
        self.start = machine.start
        components = plan.components
        cyclic = plan.component_cyclic
        self.cyclic = bool(cyclic.any())
        if self.cyclic and closure == 0:
            raise ProductiveEpsilonCycleError(
                "fixed-word path sum requires closure of a productive epsilon cycle"
            )
        sizes = np.bincount(components, minlength=len(cyclic))
        if closure is not None and self.cyclic and sizes[cyclic].max() > closure:
            raise RelationLimitError("fixed-word closure exceeds max_closure_size")
        # the limit bounds the plan's components; closing the whole plan as
        # one is the reference the per-component closure is compared with
        if not options.per_component and self.cyclic:
            components = np.zeros_like(components)
            cyclic = np.array([True])
        self.levels = self._schedule(components, cyclic, sources, targets)

    def _schedule(
        self,
        components: np.ndarray,
        cyclic: np.ndarray,
        sources: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[_Level, ...]:
        count = len(cyclic)
        cs, ct = components[sources], components[targets]
        cross = cs != ct
        level = _longest_levels(count, cs[cross], ct[cross])
        state_level = level[components]
        arc_level = state_level[targets]
        depth = int(level.max()) + 1 if count else 0
        by_level = np.argsort(state_level, kind="stable")
        bounds = np.searchsorted(state_level[by_level], np.arange(depth + 1))
        arcs_by_level = np.argsort(arc_level, kind="stable")
        arc_bounds = np.searchsorted(arc_level[arcs_by_level], np.arange(depth + 1))
        state_cyclic = cyclic[components]
        levels = []
        for index in range(depth):
            states = by_level[bounds[index] : bounds[index + 1]]
            arcs = arcs_by_level[arc_bounds[index] : arc_bounds[index + 1]]
            inner = ~cross[arcs]
            acyclic = states[~state_cyclic[states]]
            members = states[state_cyclic[states]]
            groups = self._groups(members, components, arcs[inner], sources, targets)
            levels.append(
                _Level(
                    acyclic=torch.as_tensor(acyclic.copy()),
                    incoming=torch.as_tensor(arcs[~inner].copy()),
                    cyclic=tuple(groups),
                )
            )
        return tuple(levels)

    def _groups(
        self,
        members: np.ndarray,
        components: np.ndarray,
        internal: np.ndarray,
        sources: np.ndarray,
        targets: np.ndarray,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Group a level's cyclic components by order, for batched closure."""
        if not len(members):
            return []
        order = np.argsort(components[members], kind="stable")
        members = members[order]
        labels, first, sizes = np.unique(
            components[members], return_index=True, return_counts=True
        )
        local = np.full(self.size, -1, dtype=np.int64)
        local[members] = np.arange(len(members)) - np.repeat(first, sizes)
        block_of = np.full(self.size, -1, dtype=np.int64)
        groups = []
        for size in np.unique(sizes):
            chosen = np.flatnonzero(sizes == size)
            stacked = first[chosen][:, None] + np.arange(size)[None, :]
            stacked = members[stacked]
            block_of[stacked.reshape(-1)] = np.repeat(np.arange(len(chosen)), size)
            mine = internal[block_of[sources[internal]] >= 0]
            batch = block_of[sources[mine]]
            if size > self.options.exact_order and self.options.per_component:
                order_arcs = np.argsort(batch, kind="stable")
                mine, batch = mine[order_arcs], batch[order_arcs]
                edges = np.searchsorted(batch, np.arange(len(chosen) + 1))
                for block in range(len(chosen)):
                    arcs = mine[edges[block] : edges[block + 1]]
                    groups.append(
                        (
                            torch.as_tensor(stacked[block][None, :].copy()),
                            torch.as_tensor(arcs.copy()),
                            torch.as_tensor(
                                np.stack((local[sources[arcs]], local[targets[arcs]]))
                            ),
                            torch.as_tensor(-int(size)),
                        )
                    )
            else:
                groups.append(
                    (
                        torch.as_tensor(stacked.copy()),
                        torch.as_tensor(mine.copy()),
                        torch.as_tensor(
                            batch * size * size
                            + local[sources[mine]] * size
                            + local[targets[mine]]
                        ),
                        torch.as_tensor(int(size)),
                    )
                )
            block_of[stacked.reshape(-1)] = -1
        del labels
        return groups

    def arc_weights(
        self, slots: torch.Tensor, marks: torch.Tensor | None, semiring: Semiring
    ) -> torch.Tensor:
        """The weight of every plan arc from the slot weights.

        Parameters
        ----------
        slots : torch.Tensor
            The weight of each slot in the semiring.
        marks : torch.Tensor or None
            Log factors added to each arc, whose derivatives are the
            expected traversals.
        semiring : Semiring
            The semiring.

        Returns
        -------
        torch.Tensor
            One weight per plan arc.
        """
        weights = self._gather(slots, self.arc_slots, self.arc_slot, semiring)
        if marks is not None:
            weights = semiring.times(weights, semiring.lift(marks))
        return weights

    def forward(
        self,
        slots: torch.Tensor,
        semiring: Semiring,
        arc_marks: torch.Tensor | None = None,
        final_marks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The path sum of the plan.

        Parameters
        ----------
        slots : torch.Tensor
            The weight of each slot in the semiring.
        semiring : Semiring
            The semiring.
        arc_marks, final_marks : torch.Tensor or None
            Log factors on arcs and final weights, for derivatives.

        Returns
        -------
        torch.Tensor
            The sum of the weights of the accepting paths.
        """
        alpha = self.state_totals(slots, semiring, arc_marks)
        final = self._gather(slots, self.final_slots, self.final_slot, semiring)
        if final_marks is not None:
            final = semiring.times(final, semiring.lift(final_marks))
        return semiring.sum(
            semiring.times(alpha.index_select(0, self.final_state), final), 0
        )

    def final_weights(self, slots: torch.Tensor, semiring: Semiring) -> torch.Tensor:
        """The final weight of every final plan state, in `final_state` order.

        Parameters
        ----------
        slots : torch.Tensor
            The weight of each slot in the semiring.
        semiring : Semiring
            The semiring.

        Returns
        -------
        torch.Tensor
            One weight per state of `final_state`.
        """
        return self._gather(slots, self.final_slots, self.final_slot, semiring)

    def state_totals(
        self,
        slots: torch.Tensor,
        semiring: Semiring,
        arc_marks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The sum of the weights of the paths from the start to every state.

        Parameters
        ----------
        slots : torch.Tensor
            The weight of each slot in the semiring.
        semiring : Semiring
            The semiring.
        arc_marks : torch.Tensor or None
            Log factors on arcs, for derivatives.

        Returns
        -------
        torch.Tensor
            One forward weight per plan state; the start state's counts the
            empty path.
        """
        weights = self.arc_weights(slots, arc_marks, semiring)
        alpha = slots.new_full((self.size,), semiring.zero)
        levels = self.levels
        if "components_out_of_order" in _faults.ACTIVE and len(levels) > 2:
            levels = (levels[0], *levels[2:], levels[1])
        for index, level in enumerate(levels):
            incoming = level.incoming
            entry = semiring.scatter(
                semiring.times(
                    alpha.index_select(0, self.arc_source.index_select(0, incoming)),
                    weights.index_select(0, incoming),
                ),
                self.arc_target.index_select(0, incoming),
                self.size,
            )
            if index == 0:
                start = torch.zeros(self.size, dtype=torch.bool)
                start[self.start] = True
                entry = torch.where(start, entry.new_tensor(semiring.one), entry)
            updated = level.acyclic
            values = entry.index_select(0, updated)
            for members, internal, cells, size in level.cyclic:
                if int(size) < 0:
                    block = entry.index_select(0, members.reshape(-1))
                    closed = sparse_star_apply(
                        block,
                        weights.index_select(0, internal),
                        cells[0],
                        cells[1],
                        semiring,
                        self.options.tolerance,
                        self.options.iterations,
                    )
                    updated = torch.cat((updated, members.reshape(-1)))
                    values = torch.cat((values, closed))
                    continue
                count, order = members.shape[0], int(size)
                matrix = semiring.scatter(
                    weights.index_select(0, internal), cells, count * order * order
                ).reshape(count, order, order)
                block = entry.index_select(0, members.reshape(-1)).reshape(count, order)
                closed = self._close(block, matrix, semiring)
                updated = torch.cat((updated, members.reshape(-1)))
                values = torch.cat((values, closed.reshape(-1)))
            alpha = alpha.index_put((updated,), values)
        return alpha

    @staticmethod
    def _gather(
        slots: torch.Tensor,
        matrix: torch.Tensor | None,
        single: torch.Tensor,
        semiring: Semiring,
    ) -> torch.Tensor:
        """The product of each row's slot weights; a padded entry weighs one."""
        if matrix is None:
            return slots.index_select(0, single)
        extended = torch.cat((slots, slots.new_full((1,), semiring.one)))
        picked = extended.index_select(0, matrix.reshape(-1)).reshape(matrix.shape)
        return picked.sum(1) if semiring.name == "log" else picked.prod(1)

    def _close(
        self, entry: torch.Tensor, matrix: torch.Tensor, semiring: Semiring
    ) -> torch.Tensor:
        options = self.options
        if "skip_closure" in _faults.ACTIVE:
            return entry
        if options.solver == "exact":
            star = kleene_star(matrix, semiring)
            return semiring.sum(semiring.times(entry[:, :, None], star), 1)
        if options.solver == "dense":
            return dense_star_apply(entry, matrix, semiring)
        if options.solver == "iterative":
            return iterative_star_apply(
                entry,
                matrix,
                semiring,
                options.tolerance,
                options.iterations,
                options.implicit,
            )
        raise ValueError(f"unknown closure solver {options.solver!r}")

    def expected_traversals(
        self, log_slots: torch.Tensor, create_graph: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expected traversals of every plan arc and final weight, and log Z.

        Parameters
        ----------
        log_slots : torch.Tensor
            The log slot weights.
        create_graph : bool
            Whether the counts carry derivatives.

        Returns
        -------
        tuple
            Arc counts, final counts, and the log path sum.
        """
        with torch.enable_grad():
            arc_marks = log_slots.new_zeros(len(self.arc_slot), requires_grad=True)
            final_marks = log_slots.new_zeros(len(self.final_slot), requires_grad=True)
            total = self.forward(log_slots, LOG, arc_marks, final_marks)
            if not bool(torch.isfinite(total)):
                raise ValueError(
                    "the observation has no accepting path of positive weight"
                )
            arcs, finals = torch.autograd.grad(
                total, (arc_marks, final_marks), create_graph=create_graph
            )
        return arcs, finals, total

    def slot_counts(
        self, arcs: torch.Tensor, finals: torch.Tensor, slots: int
    ) -> torch.Tensor:
        """Expected uses of each weight slot from arc and final counts."""
        if self.arc_slots is None or self.final_slots is None:
            counts = arcs.new_zeros(slots).index_add(0, self.arc_slot, arcs)
            return counts.index_add(0, self.final_slot, finals)
        counts = arcs.new_zeros(slots + 1)
        for column in self.arc_slots.unbind(1):
            counts = counts.index_add(0, column, arcs)
        for column in self.final_slots.unbind(1):
            counts = counts.index_add(0, column, finals)
        return counts[:slots]


def _source_slots(
    offsets: np.ndarray,
    kinds: np.ndarray,
    indices: np.ndarray,
    leaves: int,
    rows: int,
    tables: tuple[tuple[LeafTables, np.ndarray], ...],
    slot_count: int,
) -> np.ndarray:
    """Global slots of every row's sources, padded with ``slot_count`` (weight one)."""
    pairs = np.diff(offsets)
    owner = np.repeat(np.arange(rows * leaves, dtype=np.int64), pairs)
    row, leaf = owner // leaves, owner % leaves
    slot = np.empty(len(indices), dtype=np.int64)
    for occurrence, (table, mapping) in enumerate(tables):
        mine = leaf == occurrence
        arcs = kinds[mine] == 0
        sources = indices[mine]
        local = np.empty(len(sources), dtype=np.int64)
        local[arcs] = table.arc_slot[sources[arcs]]
        local[~arcs] = table.final_slot[sources[~arcs]]
        slot[mine] = mapping[local]
    width = int(np.bincount(row, minlength=rows).max(initial=1)) if rows else 1
    position = np.arange(len(row)) - np.searchsorted(row, row)
    matrix = np.full((rows, max(width, 1)), slot_count, dtype=np.int64)
    matrix[row, position] = slot
    return matrix


Transform = Callable[[torch.Tensor], torch.Tensor]

__all__ = [
    "LOG",
    "REAL",
    "ClosureOptions",
    "PlanEvaluator",
    "Semiring",
]
