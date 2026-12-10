"""Batched path sums: many observations of one relation in one engine call.

A batch is a sequence of compiled observations (`ObservationQuery` or
`RecipeQuery`) of one relation, sharing its slot weights. `batch_totals`
returns one path sum per item as one autograd node: its forward computes
every value and the matrix of per-item gradients in slot space, its
backward multiplies the upstream vector by that matrix, so a fit step that
scores a batch makes one backward call into the kernels. A backward that
records a graph (a second derivative) re-evaluates each item
differentiably, as `fused.first_order` does.

Items are grouped by the kernel that serves them, by this rule, in order:

1. fully observed items of one relation to which `ObservedKernel.form`
   assigns one of ArcWeight's direct evaluations (ArcWeight installed,
   float64 slots on the CPU, and the relation's unobserved expansion
   within the item's limits): the ``"shared"`` form, one
   `arcweight.ObservedEvaluator` whose expansion every observation
   shares, or the ``"pushed"`` form, one whose every observation is
   compiled into the recipe under the item's limits, each by
   `evaluate_many`;
2. items whose plan ArcWeight compiled: `arcweight.evaluate_batch` over
   their cached plan evaluators;
3. single-machine items served by the wavefront, grouped by lattice: one
   padded wavefront call, whose per-item gradients are the rows of its
   Jacobian;
4. any other item: its own PyTorch evaluation and reverse pass, which
   for an item of the first group that ArcWeight refused compiles its
   single query, so the single path decides the refusal.

The `batch` engine switch set to False evaluates the items one at a time
through the single-query path; the tests compare both.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence

import didactic.api as dx
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.core.relations.engine import _faults
from quivers.core.relations.engine.arcweight_backend import (
    _machine,
    arcweight_module,
    translate_recipe,
)
from quivers.core.relations.engine.backend import Leaf, Limits, Recipe
from quivers.core.relations.engine.evaluate import REAL
from quivers.core.relations.engine.fused import eager_gradient
from quivers.core.relations.engine.interchange import LeafTables, MachineArrays
from quivers.core.relations.engine.lattice import wavefront
from quivers.core.relations.engine.lazy import compile_recipe, recipe_shape
from quivers.core.relations.engine.options import arcweight_closure
from quivers.core.relations.switches import (
    EngineOptions,
    current_options,
)
from quivers.core.relations.engine.queries import ObservationQuery, RecipeQuery
from quivers.core.relations.queries import RelationLimitError

type Kernel = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]

_PLAN_CACHE = 4096
"""The most ArcWeight plan evaluators an observed kernel keeps."""


def _aw_weights(
    values: np.ndarray, parameters: np.ndarray, semiring: str
) -> np.ndarray:
    """ArcWeight's parameter vector from slot values (log: negated log weights)."""
    valid = parameters >= 0
    if semiring == "log":
        weights = np.full(len(parameters), np.inf)
        weights[valid] = -values[parameters[valid]]
    else:
        weights = np.zeros(len(parameters))
        weights[valid] = values[parameters[valid]]
    return np.ascontiguousarray(weights)


def _aw_gradient(
    raw: np.ndarray,
    total: float,
    log_total: float,
    parameters: np.ndarray,
    size: int,
    semiring: str,
) -> tuple[float, np.ndarray]:
    """The value and the slot gradient from one ArcWeight evaluation."""
    valid = parameters >= 0
    gradient = np.zeros(size)
    raw = np.asarray(raw, dtype=np.float64)[valid]
    if semiring == "log":
        # weights are negated logs: d ln Z / d ln w = -d ln Z / d weight
        if np.isfinite(log_total):
            np.add.at(gradient, parameters[valid], -raw)
        return float(log_total), gradient
    np.add.at(gradient, parameters[valid], total * raw)
    return float(total), gradient


class ObservedKernel:
    """ArcWeight's direct evaluation of fully observed words of one relation.

    Two forms, each an `arcweight.ObservedEvaluator` built on first use and
    kept: the shared form expands the relation once and every observation
    shares the expansion; the pushed form (`ObservedEvaluator.new_pushed`)
    compiles each observation into the recipe, as the single query's
    ArcWeight plan is compiled, under the item's limits. Neither decides a
    refusal: `form` assigns the shared form only when a sufficient bound
    shows that the single query's plan fits the item's limits, and an
    item the pushed form refuses is answered by the single query's path.

    Parameters
    ----------
    leaves : tuple of MachineArrays
        The leaf machines.
    tables : tuple
        One ``(LeafTables, slot map)`` pair per leaf.
    recipe : Recipe
        The relation over the leaves (``Leaf(0)`` for a single machine).
    slot_count : int
        The number of slots the kernel's gradient has.
    """

    def __init__(
        self,
        leaves: tuple[MachineArrays, ...],
        tables: tuple[tuple[LeafTables, np.ndarray], ...],
        recipe: Recipe,
        slot_count: int,
    ) -> None:
        self.leaves = leaves
        self.tables = tables
        self.recipe = recipe
        self.slot_count = slot_count
        self._evaluators: dict[
            tuple[str, tuple[tuple[str, float | int], ...]], object
        ] = {}
        self._pushed: dict[
            tuple[str, tuple[tuple[str, float | int], ...], int, int], object
        ] = {}
        self._plans: OrderedDict[tuple, object] = OrderedDict()
        self._bounds: dict[tuple[int, int], tuple[int, int, int] | None] = {}
        parts = []
        for leaf, (table, mapping) in zip(leaves, tables, strict=True):
            parts.extend(table.global_slots(mapping))
            assert len(parts[-2]) == leaf.num_arcs and len(parts[-1]) == leaf.num_states
        self.parameters = np.concatenate(parts).astype(np.int64)

    def _unobserved(self, states: int, work: int) -> tuple[int, int, int] | None:
        """Interned states, arcs and the largest epsilon cycle of the unobserved expansion."""
        key = (states, work)
        if key not in self._bounds:
            self._bounds[key] = self._measure(states, work)
        return self._bounds[key]

    def _measure(self, states: int, work: int) -> tuple[int, int, int] | None:
        if isinstance(self.recipe, Leaf) and len(self.leaves) == 1:
            machine = self.leaves[0]
            visited, examined = machine.num_states, machine.num_arcs
        else:
            unobserved = tuple(None for _ in range(self._tapes()))
            try:
                plan = compile_recipe(
                    self.leaves,
                    self.recipe,
                    unobserved,
                    Limits(max_states=states, max_work=work),
                )
            except RelationLimitError:
                return None
            machine = plan.machine
            visited, examined = plan.visited_states, plan.examined_arcs
        # the largest strongly connected component of the all-epsilon arcs:
        # every cycle of an observed product lies inside one cell on them
        size = machine.num_states
        sources = np.repeat(np.arange(size), np.diff(machine.arc_offsets))
        epsilon = (machine.arc_labels == 0).all(axis=0)
        loops = sources[epsilon] == machine.arc_targets[epsilon]
        graph = coo_matrix(
            (
                np.ones(int(epsilon.sum())),
                (sources[epsilon], machine.arc_targets[epsilon]),
            ),
            shape=(size, size),
        )
        _, labels = connected_components(graph, directed=True, connection="strong")
        counts = np.bincount(labels, minlength=1)
        largest = int(counts.max()) if size else 0
        if largest == 1 and not loops.any():
            largest = 0
        return visited, examined, largest

    def _tapes(self) -> int:
        return recipe_shape(self.recipe, self.leaves).tapes

    def form(
        self,
        observation: tuple[tuple[int, ...] | None, ...],
        states: int | None,
        work: int | None,
        closure: int | None,
        options: EngineOptions,
        slots: torch.Tensor,
    ) -> str | None:
        """The form of this kernel that serves an item, or None for none.

        Either form needs ArcWeight installed, the `kernel` switch not
        ``"torch"`` and the backend not ``"numpy"``, float64 slots on the
        CPU, every tape observed, and the unobserved expansion within the
        item's limits, with the largest cycle of its epsilon arcs within
        the closure limit (every cycle of an observed plan is one of those
        paired with a cell, so this bounds the plan's components). The
        shared form also needs the bound on the observed plan: with
        ``cells`` the product of the word lengths plus one, ``U_s`` and
        ``U_a`` the states and arcs the unobserved expansion interns,
        ``4 * cells * (U_s + 1) <= states`` and the same for arcs and work
        (each state or arc of the observed plan is one of the unobserved
        expansion's paired with a cell, plus the acceptors'). The pushed
        form compiles the observation under the item's own limits, which
        ArcWeight checks as the single query's compilation does.

        The `observed` switch chooses: ``"shared"`` or ``"pushed"`` that
        form where it applies, ``"plan"`` neither, and None the rule. The
        rule gives the shared form where its bound holds, since it
        compiles the relation's expansion once for every observation and
        every call. Beyond the bound, the `evaluations` switch decides
        between the two forms that compile per observation: the pushed
        form compiles each observation into the recipe on every call and
        keeps nothing, while an item's own plan is compiled once per
        observation and kept, then evaluated alone. So ``"repeated"``
        gives the item its own plan (None) and ``"once"`` the pushed form;
        undeclared (None), the queries are read as repeated.

        Parameters
        ----------
        observation : tuple
            One word or None per tape.
        states, work, closure : int or None
            The item's limits.
        options : EngineOptions
            The engine switches.
        slots : torch.Tensor
            The slot weights.

        Returns
        -------
        str or None
            ``"shared"``, ``"pushed"``, or None when the item takes its
            own plan.

        Raises
        ------
        ValueError
            If the `observed` switch names no form, or the `evaluations`
            switch is none of None, ``"repeated"`` and ``"once"``.
        """
        choice = options.observed
        if choice not in (None, "shared", "pushed", "plan"):
            raise ValueError(f"unknown observed form {choice!r}")
        if options.evaluations not in (None, "repeated", "once"):
            raise ValueError(
                f"unknown evaluations {options.evaluations!r}: "
                "expected 'repeated' or 'once'"
            )
        if (
            choice == "plan"
            or options.kernel == "torch"
            or options.backend == "numpy"
            or slots.dtype != torch.float64
            or slots.device.type != "cpu"
            or any(word is None for word in observation)
            or arcweight_module() is None
        ):
            return None
        bound = self._unobserved(
            states if states is not None else 1 << 62,
            work if work is not None else 1 << 62,
        )
        if bound is None:
            return None
        visited, examined, largest = bound
        if not (largest == 0 or (closure is not None and largest <= closure)):
            return None
        cells = int(
            np.prod([len(word) + 1 for word in observation if word is not None])
        )
        shared = not (
            (states is not None and 4 * cells * (visited + 1) > states)
            or (work is not None and 4 * cells * (examined + 1) > work)
        )
        if choice == "shared":
            return "shared" if shared else None
        if choice == "pushed":
            return "pushed"
        if shared:
            return "shared"
        return "pushed" if options.evaluations == "once" else None

    def evaluator(self, semiring: str) -> object:
        """ArcWeight's evaluator of the relation in a semiring, built once."""
        settings = arcweight_closure(current_options())
        evaluator = self._evaluators.get((semiring, settings))
        if evaluator is None:
            aw = arcweight_module()
            assert aw is not None
            inputs = [_machine(aw, leaf, "log") for leaf in self.leaves]
            evaluator = aw.ObservedEvaluator(
                inputs,
                translate_recipe(aw, self.leaves, self.recipe),
                semiring=semiring,
                max_states=1 << 62,
                max_work=1 << 62,
                **dict(settings),
            )
            if int(evaluator.num_params) != len(self.parameters):  # type: ignore[attr-defined]
                raise AssertionError(
                    "ArcWeight's parameter layout differs from the leaves"
                )
            self._evaluators[semiring, settings] = evaluator
        return evaluator

    def pushed_evaluator(self, semiring: str, states: int, work: int) -> object:
        """ArcWeight's pushed evaluator of the relation under limits, built once.

        Parameters
        ----------
        semiring : str
            ``"log"`` or ``"real"``.
        states, work : int
            The items' construction limits, ArcWeight's budgets for each
            observation's compilation.

        Returns
        -------
        object
            The `arcweight.ObservedEvaluator` that compiles each
            observation into the recipe.

        Raises
        ------
        AssertionError
            If ArcWeight's parameter layout differs from the leaves'.
        """
        settings = arcweight_closure(current_options())
        key = (semiring, settings, states, work)
        evaluator = self._pushed.get(key)
        if evaluator is None:
            aw = arcweight_module()
            assert aw is not None
            inputs = [_machine(aw, leaf, "log") for leaf in self.leaves]
            evaluator = aw.ObservedEvaluator.new_pushed(
                inputs,
                translate_recipe(aw, self.leaves, self.recipe),
                semiring=semiring,
                max_states=states,
                max_work=work,
                **dict(settings),
            )
            if int(evaluator.num_params) != len(self.parameters):  # type: ignore[attr-defined]
                raise AssertionError(
                    "ArcWeight's parameter layout differs from the leaves"
                )
            self._pushed[key] = evaluator
        return evaluator

    def usable(self, options: EngineOptions, slots: torch.Tensor) -> bool:
        """Whether ArcWeight may evaluate for this kernel under the switches."""
        return not (
            options.kernel == "torch"
            or options.backend == "numpy"
            or slots.dtype != torch.float64
            or slots.device.type != "cpu"
            or arcweight_module() is None
        )

    def plan_evaluators(
        self, observations: Sequence[tuple[tuple[int, ...] | None, ...]], semiring: str
    ) -> list[object]:
        """ArcWeight's plan evaluators of observations, compiled once each and cached.

        Used only for items whose single query cannot be refused by a limit
        (a single machine whose lattice fits the limits), so the plans are
        compiled under ArcWeight's widest budgets; a plan is compiled once
        per distinct observation (missing plans in one parallel call) and
        kept, with its evaluator per semiring, in a bounded cache.
        """
        aw = arcweight_module()
        assert aw is not None
        settings = arcweight_closure(current_options())
        keys = [(observation, semiring, settings) for observation in observations]
        missing = list(dict.fromkeys(key for key in keys if key not in self._plans))
        if missing:
            inputs = [_machine(aw, leaf, "log") for leaf in self.leaves]
            recipe = translate_recipe(aw, self.leaves, self.recipe)
            jobs = [
                (
                    inputs,
                    recipe,
                    [None if w is None else [s + 1 for s in w] for w in observation],
                )
                for observation, _, _ in missing
            ]
            # the items fit their limits, so the widest budgets are used
            compiled = aw.compile_plan_batch(jobs, max_states=1 << 62, max_work=1 << 62)
            for key, plan in zip(missing, compiled, strict=True):
                self._plans[key] = plan.evaluator(semiring=key[1], **dict(settings))
        found = []
        for key in keys:
            self._plans.move_to_end(key)
            found.append(self._plans[key])
        while len(self._plans) > _PLAN_CACHE:
            self._plans.popitem(last=False)
        return found

    def evaluate(
        self,
        words: Sequence[tuple[tuple[int, ...], ...]],
        slots: torch.Tensor,
        semiring: str,
        pushed: tuple[int, ...] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Values and slot gradients of fully observed items, or None on any refusal.

        Parameters
        ----------
        words : sequence of tuple
            One word per tape of each item.
        slots : torch.Tensor
            The slot weights.
        semiring : str
            ``"log"`` or ``"real"``.
        pushed : tuple of int or None
            The items' state and work limits for the pushed form; None for
            the shared form.

        Returns
        -------
        tuple of numpy.ndarray or None
            The values and the gradient rows, or None when ArcWeight
            refuses any item (a divergence, or a budget of the pushed
            form).
        """
        aw = arcweight_module()
        assert aw is not None
        weights = _aw_weights(slots.detach().numpy(), self.parameters, semiring)
        jobs = [([[s + 1 for s in word] for word in item], weights) for item in words]
        evaluator = (
            self.evaluator(semiring)
            if pushed is None
            else self.pushed_evaluator(semiring, pushed[0], pushed[1])
        )
        try:
            totals, log_totals, _, gradients, _ = evaluator.evaluate_many(  # type: ignore[attr-defined]
                jobs
            )
        except aw.ArcWeightError:  # type: ignore[attr-defined]
            # a refusal (divergence, budget) is decided by the single path
            return None
        values = np.zeros(len(jobs))
        rows = np.zeros((len(jobs), self.slot_count))
        for index in range(len(jobs)):
            values[index], rows[index] = _aw_gradient(
                gradients[index],
                float(totals[index]),
                float(log_totals[index]),
                self.parameters,
                self.slot_count,
                semiring,
            )
        return values, rows


class BatchItem(ValueModel):
    """One item of a batch: its compiled observation, or its fully observed words.

    Parameters
    ----------
    query : ObservationQuery or None
        The compiled observation; None when the item is served by the
        observed kernel without a plan.
    words : tuple
        One word per observed tape.
    form : str or None
        The observed kernel's form that serves the item (``"shared"`` or
        ``"pushed"``, as `ObservedKernel.form` assigns), or None.
    limits : tuple of int or None
        The item's state and work limits, for the pushed form.
    """

    query: ObservationQuery | None = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    words: tuple[tuple[int, ...], ...]
    form: str | None = None
    limits: tuple[int, ...] | None = None


def options_of(item: BatchItem) -> EngineOptions:
    """The engine switches an item was compiled under."""
    assert item.query is not None
    return item.query.options


def _single(
    query: ObservationQuery, semiring: str
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The differentiable single evaluation of an item."""
    if semiring == "log":
        return query._log_total
    evaluator = query.evaluator
    return lambda inputs: evaluator.forward(inputs, REAL)


def _kernel(
    items: Sequence[BatchItem],
    observed: ObservedKernel | None,
    semiring: str,
    single: Callable[[int], Callable[[torch.Tensor], torch.Tensor]] | None,
) -> Kernel:
    """The batch kernel: every item's value and slot gradient, grouped by evaluator.

    Parameters
    ----------
    items : sequence of BatchItem
        The items, in order.
    observed : ObservedKernel or None
        The relation's observed kernel, for the items it serves.
    semiring : str
        ``"log"`` or ``"real"``.
    single : callable or None
        The differentiable single evaluation of item ``i``, for an item
        with no compiled query that ArcWeight refused.

    Returns
    -------
    callable
        A function of the slots returning every item's value and its
        gradient rows.
    """

    def run(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        count, size = len(items), len(inputs)
        values = torch.zeros(count, dtype=inputs.dtype)
        rows = torch.zeros(count, size, dtype=inputs.dtype)
        done = [False] * count
        # 1. fully observed items through one ObservedEvaluator per form
        # and, for the pushed form, per limits
        forms: dict[tuple[int, ...] | None, list[int]] = {}
        for i, item in enumerate(items):
            if item.form == "shared":
                forms.setdefault(None, []).append(i)
            elif item.form == "pushed":
                assert item.limits is not None
                forms.setdefault(item.limits, []).append(i)
        for pushed, chosen in forms.items():
            assert observed is not None
            result = observed.evaluate(
                [items[i].words for i in chosen], inputs, semiring, pushed
            )
            if result is not None:
                index = torch.tensor(chosen, dtype=torch.long)
                values[index] = torch.from_numpy(result[0]).to(inputs.dtype)
                rows[index] = torch.from_numpy(result[1]).to(inputs.dtype)
                for i in chosen:
                    done[i] = True
        # 2. plans compiled by ArcWeight through one evaluate_batch
        jobs: list[tuple[int, object, np.ndarray]] = []
        for i, item in enumerate(items):
            query = item.query
            if done[i] or not isinstance(query, RecipeQuery):
                continue
            if query.kernel_for(inputs, semiring) is None:
                continue
            evaluator, parameters = query._arcweight(
                semiring, arcweight_closure(current_options())
            )
            jobs.append((i, evaluator, parameters))
        if jobs:
            aw = arcweight_module()
            assert aw is not None
            array = inputs.detach().numpy()
            try:
                results = aw.evaluate_batch(
                    [(ev, _aw_weights(array, p, semiring)) for _, ev, p in jobs]
                )
            except aw.ArcWeightError:
                results = None
            if results is not None:
                for (i, _, parameters), result in zip(jobs, results, strict=True):
                    if semiring == "real" and float(result.total) == 0.0:
                        # the derivative at a zero path sum is not a multiple
                        # of the log-total gradient: the single path gives it
                        continue
                    value, gradient = _aw_gradient(
                        result.gradient,
                        float(result.total),
                        float(result.log_total),
                        parameters,
                        size,
                        semiring,
                    )
                    values[i] = value
                    rows[i] = torch.from_numpy(gradient).to(inputs.dtype)
                    done[i] = True
        # 2b. single-machine items whose lattice fits their limits (so no
        # limit can refuse them) on ArcWeight plans cached per observation
        plain = [
            i
            for i, item in enumerate(items)
            if not done[i]
            and item.query is not None
            and not isinstance(item.query, RecipeQuery)
            and item.query.lattice is not None
        ]
        if (
            plain
            and observed is not None
            and observed.usable(options_of(items[plain[0]]), inputs)
        ):
            aw = arcweight_module()
            assert aw is not None
            weights = _aw_weights(
                inputs.detach().numpy(), observed.parameters, semiring
            )
            try:
                evaluators = observed.plan_evaluators(
                    [items[i].query.observation for i in plain],  # type: ignore[union-attr]
                    semiring,
                )
                results = aw.evaluate_batch([(ev, weights) for ev in evaluators])
            except aw.ArcWeightError:
                # a refusal (divergence) is decided by the other kernels
                results = None
            for i, result in zip(plain, results or (), strict=False):
                if semiring == "real" and float(result.total) == 0.0:
                    continue
                value, gradient = _aw_gradient(
                    result.gradient,
                    float(result.total),
                    float(result.log_total),
                    observed.parameters,
                    size,
                    semiring,
                )
                values[i] = value
                rows[i] = torch.from_numpy(gradient).to(inputs.dtype)
                done[i] = True
        # 3. single-machine items on one wavefront per lattice
        groups: dict[tuple[int, tuple[int, ...]], list[int]] = {}
        for i, item in enumerate(items):
            query = item.query
            if done[i] or semiring != "log" or query is None or query.lattice is None:
                continue
            if isinstance(query, RecipeQuery):
                continue
            # one lattice serves every observation of the same machine on
            # the same tapes: it depends on the machine and the tapes only
            tapes = tuple(
                t for t, word in enumerate(query.observation) if word is not None
            )
            groups.setdefault((id(query.leaf), tapes), []).append(i)
        for members in groups.values():
            lattice = items[members[0]].query.lattice  # type: ignore[union-attr]
            assert lattice is not None
            # one row of slots per item: the items are independent, so one
            # backward pass of the sum of their totals leaves each item's
            # gradient in its own row, in memory linear in the group; each
            # item builds its own tables, so a call takes as many items as
            # the table budget holds
            step = lattice.items_per_call()
            for begin in range(0, len(members), step):
                chunk = members[begin : begin + step]
                with torch.enable_grad():
                    leaf = (
                        inputs.detach()
                        .unsqueeze(0)
                        .repeat(len(chunk), 1)
                        .requires_grad_(True)
                    )
                    totals = wavefront(
                        lattice, leaf, tuple(items[i].words for i in chunk)
                    )
                    gradient = None
                    if totals.requires_grad:
                        (gradient,) = torch.autograd.grad(
                            totals.sum(), leaf, allow_unused=True
                        )
                index = torch.tensor(chunk, dtype=torch.long)
                values[index] = totals.detach()
                rows[index] = torch.zeros_like(leaf) if gradient is None else gradient
            for i in members:
                done[i] = True
        # 4. every other item on its own: an item of the first group that
        # ArcWeight refused compiles its single query, which decides
        for i, item in enumerate(items):
            if done[i]:
                continue
            if item.query is not None:
                function = _single(item.query, semiring)
            else:
                assert single is not None
                function = single(i)
            value, gradient = eager_gradient(function)(inputs)
            values[i] = value
            rows[i] = gradient
        if "batch_rows" in _faults.ACTIVE and count > 1:
            rows = rows.roll(1, dims=0)
        return values, rows

    return run


class _BatchFirstOrder(torch.autograd.Function):
    """A vector of item values with their gradient rows computed in the forward call."""

    @staticmethod
    def forward(ctx, functions, kernel, inputs):  # type: ignore[override]
        values, rows = kernel(inputs)
        ctx.functions = functions
        ctx.save_for_backward(inputs, rows)
        return values

    @staticmethod
    def backward(ctx, upstream):  # type: ignore[override]
        inputs, rows = ctx.saved_tensors
        if torch.is_grad_enabled():
            # a graph of the backward pass is requested: differentiate fresh
            # differentiable evaluations, so higher derivatives are exact
            values = torch.stack([function(inputs) for function in ctx.functions])
            (gradient,) = torch.autograd.grad(
                values, inputs, upstream, create_graph=True, allow_unused=True
            )
            if gradient is None:
                gradient = torch.zeros_like(inputs)
            return None, None, gradient
        return None, None, upstream @ rows


def batch_totals(
    items: Sequence[BatchItem],
    slots: torch.Tensor,
    semiring: str,
    observed: ObservedKernel | None = None,
    single: Callable[[int], Callable[[torch.Tensor], torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Path sums of a batch, as one autograd node, with their gradient rows.

    Parameters
    ----------
    items : sequence of BatchItem
        The items, in order.
    slots : torch.Tensor
        The slot weights shared by the batch: log weights for ``"log"``,
        reals for ``"real"``.
    semiring : str
        ``"log"`` (values ``ln Z_i``) or ``"real"`` (values ``Z_i``).
    observed : ObservedKernel or None
        The relation's observed kernel, for items it serves.
    single : callable or None
        The differentiable single evaluation of item ``i``, for items with
        no compiled query (compiled on demand for a second derivative).

    Returns
    -------
    tuple
        The values (one autograd node when `slots` carries derivatives)
        and the detached gradient rows, ``d value_i / d slots``.
    """

    def function(index: int) -> Callable[[torch.Tensor], torch.Tensor]:
        query = items[index].query
        if query is not None:
            return _single(query, semiring)
        assert single is not None
        return single(index)

    kernel = _kernel(items, observed, semiring, single)
    if not (torch.is_grad_enabled() and slots.requires_grad):
        values, rows = kernel(slots.detach())
        return values, rows
    functions = [function(index) for index in range(len(items))]
    holder: list[torch.Tensor] = []

    def keep(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values, rows = kernel(inputs)
        holder.append(rows)
        return values, rows

    values = _BatchFirstOrder.apply(functions, keep, slots)
    return values, holder[0]


__all__ = ["BatchItem", "ObservedKernel", "batch_totals"]
