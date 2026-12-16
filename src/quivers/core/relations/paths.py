"""Decoding, sampling, and inside–outside statistics for string paths."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from math import isfinite

import torch

from quivers.core.algebras import (
    BOOLEAN,
    LOG_PROB,
    MARKOV,
    FreeSemimodule,
    LogProbAlgebra,
    MarkovAlgebra,
    OrderPreservingSemiring,
    Semiring,
)
from quivers.core.carriers import ExpectationSemiring
from quivers.core.relations._packed import _PackedPaths, _pack_paths, _take
from quivers.core.relations.queries import (
    ProductiveEpsilonCycleError,
    RelationLimitError,
    _PathPlan,
    _observe,
    _productive_graph,
    _trim_paths,
)
from quivers.core.relations.ranking import GraphRanking, ranking_work
from quivers.core.relations.topology import RelationTopology, Words


@dataclass(frozen=True, slots=True)
class RelationPath:
    """An accepting path, including its original arc occurrence IDs.

    The initial and final states distinguish paths with no arcs. The
    weight is in the relation's algebra, with floating-point rounding
    at the input dtype, and retains its derivatives.
    """

    initial_state: int
    arc_ids: tuple[int, ...]
    final_state: int
    weight: torch.Tensor


@dataclass(frozen=True, slots=True)
class ArcCounts:
    """Sparse expected traversal counts conditional on the observed words.

    The one-dimensional counts tensor aligns with the original arc IDs
    and uses ordinary nonnegative reals. The normalizer is the observed
    path sum in the relation's algebra.
    """

    arc_ids: tuple[int, ...]
    counts: torch.Tensor
    normalizer: torch.Tensor


@dataclass(frozen=True, slots=True)
class PathStatistics:
    """Statistics of the conditional distribution over accepting paths.

    The entropy is in nats. The normalizer is represented in log
    space for both input algebras. The expected cost sums the supplied
    feature or loss tensors along each path, including boundary marks.
    """

    log_normalizer: torch.Tensor
    entropy: torch.Tensor
    expected_cost: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class PathStatisticRightAction:
    """A scalar path statistic and its action along an explicit affine ray.

    At an entropy support opening of first order, the value is defined
    and the right derivative is positive infinity. The reason is given
    in `missing` and the finite `tangent` is absent.

    Parameters
    ----------
    value
        The scalar statistic at the base point.
    tangent
        The finite directional action, if available.
    missing
        The reason that the direction has no finite action, if any.
    """

    value: torch.Tensor
    tangent: torch.Tensor | None
    missing: str | None = None


@dataclass(frozen=True, slots=True)
class _PathCostCoefficients:
    """Exact mass and weighted-cost coefficients of a sum of path prefixes."""

    mass: Fraction
    mass_direction: Fraction
    weighted_cost: Fraction
    cost_direction: Fraction

    def __add__(self, other: _PathCostCoefficients) -> _PathCostCoefficients:
        return _PathCostCoefficients(
            self.mass + other.mass,
            self.mass_direction + other.mass_direction,
            self.weighted_cost + other.weighted_cost,
            self.cost_direction + other.cost_direction,
        )

    def extend(
        self, weight: Fraction, direction: Fraction, cost: Fraction
    ) -> _PathCostCoefficients:
        """Append one weighted occurrence with a fixed additive cost."""
        weighted_cost = self.weighted_cost + cost * self.mass
        cost_direction = self.cost_direction + cost * self.mass_direction
        return _PathCostCoefficients(
            weight * self.mass,
            weight * self.mass_direction + direction * self.mass,
            weight * weighted_cost,
            weight * cost_direction + direction * weighted_cost,
        )


@dataclass(frozen=True, slots=True)
class _PathEvents:
    original_ids: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    prefix: tuple[int, ...]
    suffix: tuple[int, ...]
    denominator: tuple[int, ...]
    slots: tuple[int, ...]

    def costs(
        self,
        probabilities: torch.Tensor,
        feature_groups: tuple[torch.Tensor | None, ...],
        size_groups: tuple[int, ...],
    ) -> torch.Tensor | None:
        expected = None
        for masses, indices, features, size in zip(
            probabilities.split(tuple(map(len, self.original_ids))),
            self.original_ids,
            feature_groups,
            size_groups,
            strict=True,
        ):
            if features is None:
                continue
            if (
                not isinstance(features, torch.Tensor)
                or features.ndim == 0
                or features.shape[0] != size
                or features.device != probabilities.device
                or features.is_complex()
                or not bool(torch.isfinite(features).all())
            ):
                raise ValueError(
                    "each path cost tensor must have one finite real row per occurrence "
                    "on the weight device"
                )
            if expected is not None and features.shape[1:] != expected.shape:
                raise ValueError("path cost tensors must have the same trailing shape")
            scale = masses.reshape((len(indices),) + (1,) * (features.ndim - 1))
            term = (scale * _take(features, indices)).sum(0)
            expected = term if expected is None else expected + term
        if expected is not None and not bool(torch.isfinite(expected).all()):
            raise OverflowError(
                "the expected path cost is outside the evaluation precision"
            )
        return expected


@dataclass(frozen=True, slots=True)
class _Chart:
    plan: _PathPlan
    positions: dict[int, int]
    visit_count: int

    @classmethod
    def build(
        cls,
        arcs: list[list[tuple[int, int]]],
        initial: list[tuple[int, int]],
        final: list[tuple[int, int]],
        max_closure_size: int | None,
        weight_slots: int,
        *,
        max_closure_cells: int | None = None,
    ) -> _Chart:
        states: list[int] = []
        exits: dict[int, int] = {}
        plan = _trim_paths(
            arcs,
            initial,
            final,
            0,
            max_closure_size=max_closure_size,
            max_closure_cells=max_closure_cells,
            weight_slots=weight_slots,
            visit_order=states,
            closed_exits=exits,
        )
        # Within a closed component, the exit prefix includes every
        # possible internal segment from an entry to that original state.
        visits = {state: position for position, state in enumerate(states)}
        positions = {
            state: visits[exits.get(state, state)]
            for state in states
            if state < len(arcs)
        }
        return cls(plan, positions, len(states))

    def evaluate(
        self, weights: torch.Tensor, algebra: Semiring
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visits: list[torch.Tensor] = []
        total = self.plan.evaluate(weights, algebra, visits=visits)
        return total, torch.cat(visits) if visits else weights[:0]

    def evaluate_acyclic(
        self, weights: torch.Tensor, algebra: OrderPreservingSemiring
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate packed values and visits when no closure is required.

        Parameters
        ----------
        weights, algebra
            The original slot weights and their packed execution algebra.

        Returns
        -------
        tuple
            The packed total and all packed visits in the chart's order.
        """
        assert not self.plan.closures
        visits: list[torch.Tensor] = []
        total = self.plan.packed.evaluate(weights, algebra, visits=visits)
        return total, torch.cat(visits) if visits else weights[:0]


def _probability_algebra(weights: torch.Tensor, algebra: Semiring) -> Semiring:
    if type(algebra) not in (MarkovAlgebra, LogProbAlgebra):
        raise TypeError("path operations require Markov or LogProb weights")
    if not weights.is_floating_point():
        raise TypeError("path operations require floating-point probability weights")
    return LOG_PROB if type(algebra) is LogProbAlgebra else MARKOV


def _markov_log_weights(weights: torch.Tensor) -> torch.Tensor:
    # Preserve zero support without differentiating a logarithm at zero.
    positive = weights > 0
    return torch.where(positive, weights, 1).log().masked_fill(~positive, -torch.inf)


def _require_normalizer(total: torch.Tensor, algebra: Semiring) -> None:
    if not torch.isfinite(total).item() or (algebra is MARKOV and total.item() <= 0):
        raise ValueError("path operation requires a positive finite normalizer")


def _conditional_log_ratio(
    score: torch.Tensor, mass: torch.Tensor, algebra: Semiring
) -> torch.Tensor:
    _require_normalizer(mass, algebra)
    if not algebra.contains(score).item():
        raise OverflowError("a conditional weight is outside the evaluation precision")
    if algebra is LOG_PROB:
        ratio = score - mass
        if bool(torch.isfinite(score) & ~torch.isfinite(ratio)):
            raise OverflowError(
                "the conditional log ratio is outside the evaluation precision"
            )
        return ratio
    positive = score > 0
    safe_score = torch.where(positive, score, torch.ones_like(score))
    return torch.where(positive, safe_score.log() - mass.log(), -torch.inf)


class _PathWalks:
    def __init__(
        self,
        topology: RelationTopology,
        words: Words,
        max_states: int | None,
        max_work: int | None,
        max_closure_size: int | None,
        *,
        max_closure_cells: int | None = None,
    ) -> None:
        observation = _observe(
            topology, words, max_states=max_states, max_work=max_work, arc_ids=True
        )
        self._topology = topology
        self._max_closure_size = max_closure_size
        self._max_closure_cells = max_closure_cells
        self._original = tuple(state for state, _ in observation.states)
        self._observed = (
            observation.arcs,
            list(observation.initial),
            list(observation.final),
        )
        self._live_views: dict[frozenset[int], _PathWalks] = {}
        self._adopt(*self._observed)

    def _adopt(
        self,
        arcs: list[list[tuple[int, int]]],
        initial: list[tuple[int, int]],
        final: list[tuple[int, int]],
    ) -> None:
        """Take a fixed-word lattice's productive part as this walk's graph.

        Parameters
        ----------
        arcs : list[list[tuple[int, int]]]
            Each lattice state's arcs, as ``(target, arc id)``.
        initial : list[tuple[int, int]]
            The initial states and their weight slots.
        final : list[tuple[int, int]]
            The final states and their weight slots.
        """
        graph = _productive_graph(arcs, initial, final)
        self._cyclic = len(graph.order) != len(graph.states)
        self._order = sorted(graph.states) if self._cyclic else graph.order
        self._arcs = graph.arcs
        self._initial = graph.initial
        self._final = dict(final)

    def _live(self, weights: torch.Tensor, algebra: Semiring) -> _PathWalks:
        """The walks whose every arc, start, and stop has a nonzero weight.

        A slot whose weight is the algebra's zero labels no path of
        positive weight. Leaving its arcs, starts, and stops out of the
        lattice changes neither a draw's distribution nor a path
        statistic, whose log weight at zero has no derivative, while the
        charts and closures built cover only what carries mass. The view
        keeps the states a start still reaches, and is kept per set of
        zero slots.

        Only draws and path statistics take the view. A path sum and the
        expected counts keep every arc: they are evaluated in the weights'
        own algebra, where a path through one arc of weight zero adds
        nothing to the value but its prefix times its suffix to the
        derivative in that weight, so leaving the arc out would change the
        gradient of a weight at zero.

        Parameters
        ----------
        weights : torch.Tensor
            The weight of each slot.
        algebra : Semiring
            Their algebra, whose zero test decides which slots are dead.

        Returns
        -------
        _PathWalks
            This walk when no slot is zero, else its view without the
            zero-weight arcs, starts, and stops.
        """
        dead = frozenset(
            int(slot)
            for slot in torch.nonzero(algebra.is_zero(weights.detach()))
            .flatten()
            .tolist()
        )
        if not dead:
            return self
        view = self._live_views.get(dead)
        if view is None:
            arcs, initial, final = self._observed
            # a fresh instance, so no chart cached on this one carries over
            view = _PathWalks.__new__(_PathWalks)
            view._topology = self._topology
            view._max_closure_size = self._max_closure_size
            view._max_closure_cells = self._max_closure_cells
            view._original = self._original
            view._observed = self._observed
            view._live_views = {}
            rows = [
                [
                    (target, arc_id)
                    for target, arc_id in row
                    if self._topology.arcs[arc_id].weight not in dead
                ]
                for row in arcs
            ]
            starts = [(state, slot) for state, slot in initial if slot not in dead]
            # the observation holds only states reached from a start, and
            # so does the view: a state reached only through a zero arc goes
            reached = {state for state, _ in starts}
            agenda = list(reached)
            while agenda:
                for target, _ in rows[agenda.pop()]:
                    if target not in reached:
                        reached.add(target)
                        agenda.append(target)
            view._adopt(
                [row if state in reached else [] for state, row in enumerate(rows)],
                starts,
                [
                    (state, slot)
                    for state, slot in final
                    if slot not in dead and state in reached
                ],
            )
            self._live_views[dead] = view
        return view

    @cached_property
    def max_path_length(self) -> int | None:
        if self._cyclic:
            raise ProductiveEpsilonCycleError(
                "a finite trace capacity requires an acyclic productive graph"
            )
        longest: dict[int, int] = {}
        for state in reversed(self._order):
            longest[state] = max(
                (1 + longest[target] for target, _ in self._arcs[state]), default=0
            )
        return max((longest[state] for state, _ in self._initial), default=None)

    def path_log_prob(
        self,
        words: Words,
        initial: int,
        arcs: tuple[int, ...],
        final: int,
        log_weights: torch.Tensor,
        total: torch.Tensor,
    ) -> torch.Tensor:
        slots = self._path_slots(words, initial, arcs, final)
        if slots is None:
            return log_weights.new_full((), -torch.inf)
        values = _take(log_weights, slots)
        if bool(torch.isneginf(values).any()):
            return log_weights.new_full((), -torch.inf)
        result = values.sum() - total
        if not bool(torch.isfinite(result)):
            raise OverflowError("normalized trace score is outside the input precision")
        return result

    @cached_property
    def _initial_by_state(self) -> dict[int, int]:
        return {mark.state: mark.weight for mark in self._topology.initial}

    def _path_slots(
        self, words: Words, initial: int, ids: tuple[int, ...], final: int
    ) -> tuple[int, ...] | None:
        topology = self._topology
        if type(initial) is not int or type(final) is not int:
            return None
        start = self._initial_by_state.get(initial)
        end = topology._final_slots.get(final)
        if start is None or end is None:
            return None
        offsets = [0] * len(words)
        locations = [start]
        current = initial
        for arc_id in ids:
            if type(arc_id) is not int or not 0 <= arc_id < len(topology.arcs):
                return None
            arc = topology.arcs[arc_id]
            if arc.source != current:
                return None
            for tape, (symbol, word) in enumerate(zip(arc.labels, words, strict=True)):
                if symbol is not None:
                    offset = offsets[tape]
                    if offset == len(word) or word[offset] != symbol:
                        return None
                    offsets[tape] += 1
            current = arc.target
            locations.append(arc.weight)
        if current != final or any(
            offset != len(word) for offset, word in zip(offsets, words, strict=True)
        ):
            return None
        return (*locations, end)

    @cached_property
    def _forward(self) -> _Chart:
        arcs = [
            [(target, self._topology.arcs[arc_id].weight) for target, arc_id in row]
            for row in self._arcs
        ]
        return _Chart.build(
            arcs,
            list(self._initial),
            list(self._final.items()),
            self._max_closure_size,
            len(self._topology.weight_names),
            max_closure_cells=self._max_closure_cells,
        )

    @cached_property
    def _backward(self) -> _Chart:
        reverse: list[list[tuple[int, int]]] = [[] for _ in self._arcs]
        for source in self._order:
            for target, arc_id in self._arcs[source]:
                reverse[target].append((source, self._topology.arcs[arc_id].weight))
        return _Chart.build(
            reverse,
            list(self._final.items()),
            list(self._initial),
            self._max_closure_size,
            len(self._topology.weight_names),
            max_closure_cells=self._max_closure_cells,
        )

    @cached_property
    def _occurrences(
        self,
    ) -> tuple[
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
    ]:
        # The same original arc can occur at more than one observed offset.
        # Keep its appearances in each chart separate up to normalization.
        arc_index: dict[int, int] = {}
        rows: list[tuple[int, int, int, int]] = []
        for source in self._order:
            for target, arc_id in self._arcs[source]:
                rows.append(
                    (
                        self._forward.positions[source],
                        self._backward.positions[target],
                        self._topology.arcs[arc_id].weight,
                        arc_index.setdefault(arc_id, len(arc_index)),
                    )
                )
        if not rows:
            return (), (), (), (), ()
        starts, ends, slots, destinations = map(tuple, zip(*rows, strict=True))
        return tuple(arc_index), starts, ends, slots, destinations

    def _path(
        self,
        start: int,
        initial_slot: int,
        arcs: tuple[int, ...],
        end: int,
        weights: torch.Tensor,
        algebra: Semiring,
    ) -> RelationPath:
        slots = (
            initial_slot,
            *(self._topology.arcs[arc_id].weight for arc_id in arcs),
            self._final[end],
        )
        values = _take(weights, slots)
        score = values.sum() if algebra is LOG_PROB else values.prod()
        if not torch.isfinite(score).item() or (
            algebra is MARKOV and score.item() == 0
        ):
            raise OverflowError("positive path weight is outside the input precision")
        return RelationPath(self._original[start], arcs, self._original[end], score)

    @staticmethod
    def _log_weights(weights: torch.Tensor, algebra: Semiring) -> torch.Tensor:
        values = weights.detach().to(device="cpu", dtype=torch.float64)
        return values if algebra is LOG_PROB else values.log()

    def _ranking(
        self, weights: torch.Tensor, algebra: Semiring
    ) -> tuple[GraphRanking, tuple[int, ...]]:
        """The ranking of this observation's paths at fixed weights.

        A virtual start state precedes the initial marks, each an arc read
        in mark order; the observation's arcs follow in the order of their
        occurrence IDs, so among paths that tie on weight and uses the one
        whose occurrence IDs come first ranks first.

        Parameters
        ----------
        weights : torch.Tensor
            The weight of each slot.
        algebra : Semiring
            Markov or LogProb.

        Returns
        -------
        tuple
            The ranking, and the occurrence ID of each ranked arc after the
            initial marks.
        """
        start, sources, targets, slots, arc_ids = self._ranked_graph
        ranking = GraphRanking(
            start + 1,
            start,
            sources,
            targets,
            slots,
            [()] * len(slots),
            {state: (slot,) for state, slot in self._final.items()},
            weights.detach().cpu().tolist(),
            algebra is LOG_PROB,
            0,
        )
        return ranking, arc_ids

    @cached_property
    def _ranked_graph(
        self,
    ) -> tuple[
        int,
        tuple[int, ...],
        tuple[int, ...],
        tuple[tuple[int, ...], ...],
        tuple[int, ...],
    ]:
        """The graph `_ranking` ranks, with a virtual start state.

        Returns
        -------
        tuple
            The start state, the source, target, and slots of every arc
            (the initial marks first, then the observation's arcs by
            occurrence ID), and the occurrence ID of each arc after the
            initial marks.
        """
        start = len(self._arcs)
        sources: list[int] = []
        targets: list[int] = []
        slots: list[tuple[int, ...]] = []
        for state, slot in self._initial:
            sources.append(start)
            targets.append(state)
            slots.append((slot,))
        arcs = sorted(
            (arc_id, source, target)
            for source in range(start)
            for target, arc_id in self._arcs[source]
        )
        for arc_id, source, target in arcs:
            sources.append(source)
            targets.append(target)
            slots.append((self._topology.arcs[arc_id].weight,))
        ids = tuple(arc_id for arc_id, _, _ in arcs)
        return start, tuple(sources), tuple(targets), tuple(slots), ids

    def ranking_work(self, k: int) -> int:
        """Bound the work of ranking this observation's first `k` paths.

        Parameters
        ----------
        k : int
            The number of paths.

        Returns
        -------
        int
            The `ranking_work` bound of the ranked graph.
        """
        start, sources, targets, _, _ = self._ranked_graph
        return ranking_work(start + 1, start, sources, targets, self._final, k)

    def k_best(
        self, k: int, weights: torch.Tensor, algebra: Semiring
    ) -> tuple[RelationPath, ...]:
        algebra = _probability_algebra(weights, algebra)
        if k == 0:
            return ()
        ranking, arc_ids = self._ranking(weights, algebra)
        initials = len(self._initial)
        paths: list[RelationPath] = []
        for ranked in ranking.ranked(k):
            first, *rest = ranked.arcs
            state, slot = self._initial[first]
            arcs = tuple(arc_ids[arc - initials] for arc in rest)
            paths.append(self._path(state, slot, arcs, ranked.final, weights, algebra))
        return tuple(paths)

    def sample(
        self,
        weights: torch.Tensor,
        algebra: Semiring,
        generator: torch.Generator | None,
        max_steps: int | None,
    ) -> RelationPath:
        result = self._draw(weights, algebra, generator, max_steps)
        assert result is not None  # The uncapped-outcome ABI raises on overflow.
        return result

    def _draw(
        self,
        weights: torch.Tensor,
        algebra: Semiring,
        generator: torch.Generator | None,
        max_steps: int | None,
        *,
        overflow_to_tail: bool = False,
    ) -> RelationPath | None:
        """Draw one path in proportion to its weight.

        Parameters
        ----------
        weights : torch.Tensor
            The weight of each slot.
        algebra : Semiring
            Their algebra, Markov or LogProb.
        generator : torch.Generator or None
            The generator of the draw's choices.
        max_steps : int or None
            The most arcs a drawn path may take.
        overflow_to_tail : bool
            Whether a path longer than ``max_steps`` ends the draw with
            ``None`` instead of a refusal.

        Returns
        -------
        RelationPath or None
            The drawn path, or ``None`` for an overflow sent to the tail.

        Raises
        ------
        TypeError
            If the algebra is not a probability algebra or the weights are
            not floating point.
        ValueError
            If ``max_steps`` is not a nonnegative integer, or the generator
            is not on the CPU.
        ProductiveEpsilonCycleError
            If the walks are cyclic and ``max_steps`` is not given.
        RelationLimitError
            If a drawn path exceeds ``max_steps``, or a closure exceeds
            its limits.
        """
        algebra = _probability_algebra(weights, algebra)
        return self._live(weights, algebra)._draw_live(
            weights,
            algebra,
            generator,
            max_steps,
            overflow_to_tail=overflow_to_tail,
        )

    def _draw_live(
        self,
        weights: torch.Tensor,
        algebra: Semiring,
        generator: torch.Generator | None,
        max_steps: int | None,
        *,
        overflow_to_tail: bool = False,
    ) -> RelationPath | None:
        """Draw one path from walks whose every weight is nonzero.

        Parameters
        ----------
        weights : torch.Tensor
            The weight of each slot.
        algebra : Semiring
            Their probability algebra.
        generator : torch.Generator or None
            The generator of the draw's choices.
        max_steps : int or None
            The most arcs a drawn path may take.
        overflow_to_tail : bool
            Whether a path longer than ``max_steps`` ends the draw with
            ``None`` instead of a refusal.

        Returns
        -------
        RelationPath or None
            The drawn path, or ``None`` for an overflow sent to the tail.

        Raises
        ------
        ValueError
            If ``max_steps`` is not a nonnegative integer, or the generator
            is not on the CPU.
        ProductiveEpsilonCycleError
            If the walks are cyclic and ``max_steps`` is not given.
        RelationLimitError
            If a drawn path exceeds ``max_steps``, or a closure exceeds
            its limits.
        """
        if max_steps is not None and (type(max_steps) is not int or max_steps < 0):
            raise ValueError("max_steps must be a nonnegative integer")
        if self._cyclic and max_steps is None:
            raise ProductiveEpsilonCycleError(
                "cyclic path sampling requires explicit max_steps"
            )
        if generator is not None and generator.device.type != "cpu":
            raise ValueError("path sampling requires a CPU generator")
        log_weights = self._log_weights(weights, algebra)
        normalizer, suffix = self._backward.evaluate(log_weights, LOG_PROB)
        _require_normalizer(normalizer, LOG_PROB)
        start_logits = torch.stack(
            [
                log_weights[slot] + suffix[self._backward.positions[state]]
                for state, slot in self._initial
            ]
        )
        initial = int(
            torch.multinomial(start_logits.softmax(0), 1, generator=generator).item()
        )
        start, initial_slot = self._initial[initial]
        state = start
        arcs: list[int] = []
        while True:
            edges = self._arcs[state]
            stop_slot = self._final.get(state)
            logits = [
                log_weights[self._topology.arcs[arc_id].weight]
                + suffix[self._backward.positions[target]]
                for target, arc_id in edges
            ]
            if stop_slot is not None:
                logits.append(log_weights[stop_slot])
            choice = int(
                torch.multinomial(
                    torch.stack(logits).softmax(0), 1, generator=generator
                ).item()
            )
            if choice == len(edges):
                return self._path(
                    start, initial_slot, tuple(arcs), state, weights, algebra
                )
            if max_steps is not None and len(arcs) == max_steps:
                if overflow_to_tail:
                    return None
                raise RelationLimitError("sampled path exceeds max_steps")
            state, arc_id = edges[choice]
            arcs.append(arc_id)

    @cached_property
    def _events(self) -> _PathEvents:
        prefix_count = self._forward.visit_count
        suffix_count = self._backward.visit_count
        prefix = self._forward.positions
        suffix = self._backward.positions
        initial_ids = {
            mark.state: index for index, mark in enumerate(self._topology.initial)
        }
        final_ids = {
            mark.state: index for index, mark in enumerate(self._topology.final)
        }
        original_starts, original_arcs, original_stops = [], [], []
        events: list[tuple[int, int, int, int]] = []
        for state, slot in self._initial:
            original_starts.append(initial_ids[self._original[state]])
            events.append((prefix_count, suffix[state], suffix_count + 1, slot))
        for state in self._order:
            for target, arc_id in self._arcs[state]:
                original_arcs.append(arc_id)
                events.append(
                    (
                        prefix[state],
                        suffix[target],
                        suffix[state],
                        self._topology.arcs[arc_id].weight,
                    )
                )
        for state in self._order:
            if (slot := self._final.get(state)) is not None:
                original_stops.append(final_ids[self._original[state]])
                events.append((prefix[state], suffix_count, suffix[state], slot))
        prefixes, suffixes, denominators, slots = map(tuple, zip(*events, strict=True))
        return _PathEvents(
            (tuple(original_starts), tuple(original_arcs), tuple(original_stops)),
            prefixes,
            suffixes,
            denominators,
            slots,
        )

    def statistics(
        self,
        weights: torch.Tensor,
        algebra: Semiring,
        initial_costs: torch.Tensor | None,
        arc_costs: torch.Tensor | None,
        final_costs: torch.Tensor | None,
    ) -> PathStatistics:
        algebra = _probability_algebra(weights, algebra)
        # a zero weight's arcs carry no mass, and its log weight has no
        # derivative, so the statistics over the live walks are the same
        walks = self._live(weights, algebra)
        if algebra is MARKOV:
            weights = _markov_log_weights(weights)
        normalizer, prefix = walks._forward.evaluate(weights, LOG_PROB)
        _require_normalizer(normalizer, LOG_PROB)
        _, suffix = walks._backward.evaluate(weights, LOG_PROB)
        events = walks._events
        unit = weights.new_zeros(1)
        prefix = torch.cat((prefix, unit))
        suffix = torch.cat((suffix, unit, normalizer.reshape(1)))
        local = _take(weights, events.slots) + _take(suffix, events.suffix)
        log_mass = _take(prefix, events.prefix) + local - normalizer
        if not bool(LOG_PROB.contains(log_mass).all()):
            raise OverflowError("posterior paths are outside the evaluation precision")
        supported = torch.isfinite(log_mass)
        choices = local.masked_fill(~supported, 0) - _take(
            suffix, events.denominator
        ).masked_fill(~supported, 0)
        masses = log_mass.exp()
        entropy = -(masses * choices).sum()
        if not bool(torch.isfinite(entropy)):
            raise OverflowError("path entropy is outside the evaluation precision")
        costs = events.costs(
            masses,
            (initial_costs, arc_costs, final_costs),
            (
                len(self._topology.initial),
                len(self._topology.arcs),
                len(self._topology.final),
            ),
        )
        return PathStatistics(normalizer, entropy, costs)

    def statistic_right_action(
        self,
        weights: torch.Tensor,
        direction: torch.Tensor,
        algebra: Semiring,
        groups: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    ) -> PathStatisticRightAction:
        """Evaluate one fixed-word statistic along an affine raw weight ray.

        Parameters
        ----------
        weights, direction, algebra
            The live slot weights and one finite direction in Markov
            coordinates. A zero slot must have a nonnegative direction.
        groups
            Fixed scalar costs on the original initial marks, arcs and
            final marks. Three absent groups select path entropy.

        Returns
        -------
        PathStatisticRightAction
            The statistic and its finite right action, or the entropy
            value and named missing action at a first-order opening.

        Raises
        ------
        TypeError
            If the weights are outside the float64 Markov fragment.
        ValueError
            If the direction is inadmissible or the path mass is zero.
        ProductiveEpsilonCycleError
            If the explicitly differentiated observation is cyclic.
        FloatingPointError
            If a required value or finite action is outside working precision.
        """
        if (
            _probability_algebra(weights, algebra) is not MARKOV
            or weights.dtype != torch.float64
        ):
            raise TypeError("path right action requires float64 raw Markov weights")
        if (
            direction.shape != weights.shape
            or direction.dtype != weights.dtype
            or direction.device != weights.device
            or not bool(torch.isfinite(direction).all())
            or bool(((weights == 0) & (direction < 0)).any())
        ):
            raise ValueError(
                "path right action requires a finite admissible affine direction"
            )
        if self._cyclic:
            raise ProductiveEpsilonCycleError(
                "path right action requires an acyclic productive observation"
            )
        if any(group is not None for group in groups):
            return self._cost_right_action(weights, direction, groups)
        return self._entropy_right_action(weights, direction)

    def _cost_right_action(
        self,
        weights: torch.Tensor,
        direction: torch.Tensor,
        groups: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    ) -> PathStatisticRightAction:
        """Sum the exact dyadic first-order coefficients on the observed DAG.

        Each topological state accumulates the mass and its first-order
        coefficient, and the same two coefficients weighted by additive
        path cost. Extension multiplies the mass by the occurrence's
        weight and adds its cost before multiplying the moment. The
        product rule preserves a reachable zero with a nonzero direction.
        Only the final normalized value and action are rounded.

        There are a constant number of rational operations per observed
        state and occurrence, with one row per pending state. The
        coefficient bit sizes also depend on path length, input exponents,
        and the logarithm of prefix multiplicity. The graph limits do
        not bound runtime in machine-word arithmetic steps.

        Parameters
        ----------
        weights, direction
            Finite raw Markov coordinates and their admitted affine ray.
        groups
            One optional fixed scalar cost for every occurrence group.

        Returns
        -------
        PathStatisticRightAction
            The normalized signed expectation and its raw right action.

        Raises
        ------
        ValueError
            If the cost tensors or the path normalizer are invalid.
        FloatingPointError
            If a result overflows or a nonzero result rounds to zero.
        """
        topology = self._topology
        sizes = (len(topology.initial), len(topology.arcs), len(topology.final))
        costs: list[tuple[Fraction, ...]] = []
        for group, size in zip(groups, sizes, strict=True):
            if group is None:
                costs.append(())
                continue
            if (
                group.shape != (size,)
                or group.dtype != weights.dtype
                or group.device != weights.device
                or not bool(torch.isfinite(group).all())
            ):
                raise ValueError(
                    "path right action needs one fixed float64 cost per occurrence"
                )
            costs.append(tuple(map(Fraction.from_float, group.detach().tolist())))
        start_costs, arc_costs, end_costs = costs
        primals = tuple(map(Fraction.from_float, weights.tolist()))
        tangents = tuple(map(Fraction.from_float, direction.tolist()))

        zero = Fraction()
        empty = _PathCostCoefficients(zero, zero, zero, zero)
        unit = _PathCostCoefficients(Fraction(1), zero, zero, zero)
        starts = (
            {
                mark.state: cost
                for mark, cost in zip(topology.initial, start_costs, strict=True)
            }
            if start_costs
            else {}
        )
        ends = (
            {
                mark.state: cost
                for mark, cost in zip(topology.final, end_costs, strict=True)
            }
            if end_costs
            else {}
        )
        prefixes: dict[int, _PathCostCoefficients] = {}
        for state, slot in self._initial:
            cost = starts.get(self._original[state], zero)
            prefixes[state] = unit.extend(primals[slot], tangents[slot], cost)
        total = empty
        for state in self._order:
            prefix = prefixes.pop(state, empty)
            for target, arc_id in self._arcs[state]:
                slot = topology.arcs[arc_id].weight
                cost = arc_costs[arc_id] if arc_costs else zero
                extended = prefix.extend(primals[slot], tangents[slot], cost)
                prefixes[target] = prefixes.get(target, empty) + extended
            if (slot := self._final.get(state)) is not None:
                cost = ends.get(self._original[state], zero)
                total += prefix.extend(primals[slot], tangents[slot], cost)

        if total.mass <= 0:
            raise ValueError("path operation requires a positive finite normalizer")
        mean = total.weighted_cost / total.mass
        action = (total.cost_direction - mean * total.mass_direction) / total.mass
        rounded: list[torch.Tensor] = []
        for name, exact in (("value", mean), ("tangent", action)):
            message = (
                f"path expected cost {name} cannot be represented in linear float64"
            )
            try:
                value = float(exact)
            except OverflowError as error:
                raise FloatingPointError(message) from error
            if not isfinite(value) or (value == 0 and exact):
                raise FloatingPointError(message)
            rounded.append(weights.new_tensor(value))
        return PathStatisticRightAction(value=rounded[0], tangent=rounded[1])

    def _entropy_right_action(
        self, weights: torch.Tensor, direction: torch.Tensor
    ) -> PathStatisticRightAction:
        """Detect exact first-order support openings before finite entropy AD.

        Parameters
        ----------
        weights, direction
            The raw Markov coordinates of the acyclic observation and their
            admitted affine direction.

        Returns
        -------
        PathStatisticRightAction
            The entropy and its finite right action when no accepting
            path gains mass of first order.

        Raises
        ------
        ValueError
            If no path has positive mass at the base point.
        FloatingPointError
            If the finite action is outside working precision.
        """
        positive = weights > 0
        total, prefix = self._forward.evaluate_acyclic(positive, BOOLEAN)
        if not bool(total):
            raise ValueError("path operation requires a positive finite normalizer")
        _, suffix = self._backward.evaluate_acyclic(positive, BOOLEAN)
        events = self._events
        unit = torch.ones(1, dtype=torch.bool, device=weights.device)
        opening = (
            _take(torch.cat((prefix, unit)), events.prefix)
            & _take(torch.cat((suffix, unit)), events.suffix)
            & _take(~positive & (direction > 0), events.slots)
        )

        def entropy(all_weights: torch.Tensor) -> torch.Tensor:
            """Evaluate the same log-domain entropy on this graph.

            Parameters
            ----------
            all_weights
                The raw Markov weights on the fixed observation.

            Returns
            -------
            torch.Tensor
                The entropy of the normalized path law in nats.
            """
            return self.statistics(all_weights, MARKOV, None, None, None).entropy

        if bool(opening.any()):
            return PathStatisticRightAction(
                entropy(weights), None, "entropy support opens at first order"
            )
        pair = torch.func.jvp(entropy, (weights,), (direction,))
        value, tangent = pair[0], pair[1]
        if not bool(torch.isfinite(tangent)):
            raise FloatingPointError(
                "path entropy right action exceeds float64 precision"
            )
        # Reconstruct an exact zero only when the live law is stationary.
        # The bound selects when to try the certificate, which is exact.
        residual = abs(float(tangent.detach()))
        if 0 < residual <= 4 * torch.finfo(weights.dtype).eps:
            if self._common_path_rate(weights, direction):
                tangent = tangent - tangent.detach()
        return PathStatisticRightAction(value, tangent)

    def _common_path_rate(self, weights: torch.Tensor, direction: torch.Tensor) -> bool:
        """Certify equal relative first-order weight changes on all live paths.

        Each occurrence contributes its direction divided by its positive
        weight to the path's relative rate. A common path rate cancels
        when the path weights are normalized. Here first-order support
        openings have already been ruled out.
        """
        walks = self._live(weights, MARKOV)
        rates = {
            slot: Fraction(delta) / Fraction(weight)
            for slot, (weight, delta) in enumerate(
                zip(weights.detach().tolist(), direction.detach().tolist(), strict=True)
            )
            if weight
        }
        suffix: dict[int, Fraction] = {}
        for state in reversed(walks._order):
            alternatives = [
                rates[walks._topology.arcs[arc_id].weight] + suffix[target]
                for target, arc_id in walks._arcs[state]
            ]
            if (slot := walks._final.get(state)) is not None:
                alternatives.append(rates[slot])
            first = alternatives[0]
            if any(rate != first for rate in alternatives[1:]):
                return False
            suffix[state] = first
        starts = [rates[slot] + suffix[state] for state, slot in walks._initial]
        return all(rate == starts[0] for rate in starts[1:])

    def counts(self, weights: torch.Tensor, algebra: Semiring) -> ArcCounts:
        algebra = _probability_algebra(weights, algebra)
        normalizer, prefix = self._forward.evaluate(weights, algebra)
        _require_normalizer(normalizer, algebra)
        _, suffix = self._backward.evaluate(weights, algebra)
        ids, starts, ends, slots, destinations = self._occurrences
        terms = algebra.tensor_op(
            algebra.tensor_op(_take(prefix, starts), _take(weights, slots)),
            _take(suffix, ends),
        )
        normalized = (
            (terms - normalizer).exp() if algebra is LOG_PROB else terms / normalizer
        )
        if not torch.isfinite(normalized).all().item():
            raise OverflowError(
                "path expectations are outside the evaluation precision"
            )
        index = torch.tensor(destinations, dtype=torch.long, device=weights.device)
        counts = normalized.new_zeros((len(ids),)).index_add(0, index, normalized)
        return ArcCounts(ids, counts, normalizer)

    @cached_property
    def _feature_plan(self) -> _PackedPaths:
        if self._cyclic:
            raise ProductiveEpsilonCycleError(
                "feature moments require an acyclic productive observation"
            )
        topology = self._topology
        arc_start = len(topology.initial)
        final_start = arc_start + len(topology.arcs)
        final_rows = {mark.state: index for index, mark in enumerate(topology.final)}
        # The first observations are the initial marks in topology order.
        # Arc payloads are original occurrence IDs, including occurrences
        # that share scalar weight slots or repeat at different offsets.
        return _pack_paths(
            self._order,
            [
                tuple((target, arc_start + arc_id) for target, arc_id in edges)
                for edges in self._arcs
            ],
            tuple((state, state) for state, _ in self._initial),
            [
                (state, final_start + final_rows[self._original[state]])
                for state in self._final
            ],
        )

    def log_feature_moments(
        self,
        weights: torch.Tensor,
        algebra: Semiring,
        arc_logs: torch.Tensor,
        initial_logs: torch.Tensor | None,
        final_logs: torch.Tensor | None,
        *,
        allow_cyclic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        plan = None if self._cyclic and allow_cyclic else self._feature_plan
        algebra = _probability_algebra(weights, algebra)
        if algebra is MARKOV:
            weights = _markov_log_weights(weights)
        if (
            not isinstance(arc_logs, torch.Tensor)
            or arc_logs.ndim != 2
            or not arc_logs.shape[1]
        ):
            raise ValueError("arc log features require a nonempty feature axis")
        width = arc_logs.shape[1]
        topology = self._topology
        features: list[torch.Tensor] = []
        slots: list[int] = []
        for name, values, marks in (
            ("initial", initial_logs, topology.initial),
            ("arc", arc_logs, topology.arcs),
            ("final", final_logs, topology.final),
        ):
            slots.extend(mark.weight for mark in marks)
            shape = (len(marks), width)
            if values is None:
                features.append(weights.new_full(shape, -torch.inf))
                continue
            if (
                not isinstance(values, torch.Tensor)
                or values.shape != shape
                or values.dtype != weights.dtype
                or values.device != weights.device
                or values.layout != torch.strided
                or not bool(LOG_PROB.contains(values).all())
            ):
                raise ValueError(
                    f"{name} log features require one log-space row per occurrence "
                    "on the weight dtype and device"
                )
            features.append(values)
        if plan is None:
            return self._closed_log_feature_moments(weights, features)
        carrier = ExpectationSemiring(FreeSemimodule(LOG_PROB, width))
        local_weights = _take(weights, tuple(slots))
        local_moments = carrier.module.act(local_weights, torch.cat(features))
        result = plan.evaluate(carrier.pack(local_weights, local_moments), carrier)
        if not bool(carrier.contains(result)):
            raise OverflowError(
                "log feature moments are outside the evaluation precision"
            )
        return carrier.parts(result)

    def _closed_log_feature_moments(
        self, weights: torch.Tensor, features: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total, prefix = self._forward.evaluate(weights, LOG_PROB)
        _, suffix = self._backward.evaluate(weights, LOG_PROB)
        events = self._events
        unit = weights.new_zeros(1)
        # The marked occurrence splits each walk into an arbitrary prefix,
        # one original occurrence, and an arbitrary suffix. In a component
        # this is A* B A*, with one term for every possible mark of a walk.
        left = _take(torch.cat((prefix, unit)), events.prefix)
        right = _take(torch.cat((suffix, unit)), events.suffix)
        marked = left + _take(weights, events.slots) + right
        rows = torch.cat(
            tuple(
                _take(group, indices)
                for group, indices in zip(features, events.original_ids, strict=True)
            )
        )
        moments = LOG_PROB.join(marked.unsqueeze(-1) + rows, dim=0)
        if not bool(LOG_PROB.contains(total) & LOG_PROB.contains(moments).all()):
            raise OverflowError(
                "log feature moments are outside the evaluation precision"
            )
        return total, moments


__all__ = ["ArcCounts", "PathStatisticRightAction", "PathStatistics", "RelationPath"]
