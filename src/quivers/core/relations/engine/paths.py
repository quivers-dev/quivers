"""Best, ranked, and sampled accepting paths of a compiled plan.

A path of a plan is a sequence of plan arcs from the start state followed
by a final weight. `PathRanking` ranks them by the exact order of
`quivers.core.relations.ranking.GraphRanking`, whose last criterion, plan
arcs in plan order, separates only paths that agree in weight, uses, and
words, so the result does not depend on how the plan was compiled
(backend, composition filter, lazy or materialized composition) whenever
paths differ in what a caller can see.

Sampling is forward filtering with backward sampling: the forward weights
of the plan's states come from one pass of the evaluator, a final state
is drawn in proportion to its forward weight times its final weight, and
each arc into the current state in proportion to its source's forward
weight times its own, back to the start.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from quivers.core.relations.engine.evaluate import LOG, PlanEvaluator, Semiring
from quivers.core.relations.queries import RelationLimitError
from quivers.core.relations.ranking import GraphRanking, RankedPath, Units, Words


class PlanPath(RankedPath):
    """An accepting path of a compiled plan.

    Parameters
    ----------
    arcs : tuple of int
        The plan arcs in order from the start state.
    final : int
        The plan state whose final weight ends the path.
    """


class PathRanking(GraphRanking):
    """The accepting paths of a plan at fixed weights, ranked.

    The order is that of `GraphRanking`, with plan arcs in plan order as
    its last criterion.

    Parameters
    ----------
    evaluator : PlanEvaluator
        The plan bound to its slots.
    values : Sequence of float
        The weight of every unit in the semiring's encoding: log weights
        for the log semiring, values for the real one.
    semiring : Semiring
        The semiring the weights are read in.
    tapes : tuple of int
        The tapes whose words distinguish paths: those not observed.
    units : Sequence of Units or None
        The units each slot is the product of, with their exponents; None
        makes each slot its own unit, so `values` are the slot weights.

    Raises
    ------
    ValueError
        If a cycle of the plan has weight above one, so that no path has
        maximum weight, or a weight is not a number.
    """

    def __init__(
        self,
        evaluator: PlanEvaluator,
        values: Sequence[float],
        semiring: Semiring,
        tapes: tuple[int, ...],
        units: Sequence[Units] | None = None,
    ) -> None:
        machine = evaluator.plan.machine
        rows = _slot_rows(evaluator.arc_slots, evaluator.arc_slot)
        labels = machine.arc_labels[list(tapes)].T.tolist() if tapes else None
        words: list[Words] = [
            ()
            if labels is None
            else tuple((label - 1,) if label > 0 else () for label in labels[arc])
            for arc in range(len(rows))
        ]
        final_rows = _slot_rows(evaluator.final_slots, evaluator.final_slot)
        super().__init__(
            machine.num_states,
            int(machine.start),
            machine.arc_sources.tolist(),
            machine.arc_targets.tolist(),
            rows,
            words,
            dict(zip(evaluator.final_state.tolist(), final_rows, strict=True)),
            values,
            semiring.name == "log",
            len(tapes),
            units,
        )

    def best(self) -> PlanPath:
        """The first path in the ranking.

        Returns
        -------
        PlanPath
            The best path.

        Raises
        ------
        ValueError
            If no accepting path has positive weight.
        """
        found = super().best()
        return PlanPath(arcs=found.arcs, final=found.final)

    def ranked(
        self, k: int, distinct: bool = False, max_work: int | None = None
    ) -> tuple[PlanPath, ...]:
        """The first `k` paths of the ranking, or of distinct words.

        Parameters
        ----------
        k : int
            The number of paths; fewer are returned when fewer exist.
        distinct : bool
            Whether to return the best path of each of the `k` best distinct
            words (words on the free tapes), ranked by that path.
        max_work : int or None
            The most prefixes taken from the search queue.

        Returns
        -------
        tuple of PlanPath
            The paths in ranking order.

        Raises
        ------
        ValueError
            If `k` is negative.
        RelationLimitError
            If the search takes more than `max_work` prefixes.
        """
        return tuple(
            PlanPath(arcs=path.arcs, final=path.final)
            for path in super().ranked(k, distinct, max_work)
        )


def _slot_rows(matrix: torch.Tensor | None, single: torch.Tensor) -> list[list[int]]:
    """The slots each row reads, from the evaluator's slot layout.

    Parameters
    ----------
    matrix : torch.Tensor or None
        For a recipe plan, the padded slots of every row.
    single : torch.Tensor
        For a single machine, the one slot of every row.

    Returns
    -------
    list of list of int
        The slots of each row; a padded entry is past the last slot.
    """
    if matrix is None:
        return [[slot] for slot in single.tolist()]
    return matrix.tolist()


def path_slots(evaluator: PlanEvaluator, path: PlanPath) -> list[int]:
    """The slots a path reads, once per use, padding left out.

    Parameters
    ----------
    evaluator : PlanEvaluator
        The plan bound to its slots.
    path : PlanPath
        The path.

    Returns
    -------
    list of int
        The slots of its arcs in order, then those of its final weight.
    """
    rows = _slot_rows(evaluator.arc_slots, evaluator.arc_slot)
    final_rows = _slot_rows(evaluator.final_slots, evaluator.final_slot)
    finals = dict(zip(evaluator.final_state.tolist(), final_rows, strict=True))
    bound = evaluator.slot_count if evaluator.arc_slots is not None else None
    used = [slot for arc in path.arcs for slot in rows[arc]]
    used.extend(finals[path.final])
    return [slot for slot in used if bound is None or slot < bound]


def path_words(evaluator: PlanEvaluator, path: PlanPath) -> tuple[tuple[int, ...], ...]:
    """The word a path writes on every tape of the plan.

    Parameters
    ----------
    evaluator : PlanEvaluator
        The plan bound to its slots.
    path : PlanPath
        The path.

    Returns
    -------
    tuple of tuple of int
        The symbols of each tape in order, epsilon left out.
    """
    labels = evaluator.plan.machine.arc_labels[:, list(path.arcs)]
    return tuple(tuple(int(label) - 1 for label in row if label > 0) for row in labels)


class PathSampler:
    """Draws of accepting paths of a plan, in proportion to their weights.

    The forward weights are computed once; each draw picks a final state
    and then, back to the start, an arc into the current state, each in
    proportion to the forward weight of what precedes it times its own
    weight. At the start state the empty prefix, of weight one, competes
    with the arcs into it and ends the draw. A final state or an arc of
    probability zero is not a candidate, so a plan with arcs whose weight
    is the algebra's zero draws what the plan without them draws.

    Parameters
    ----------
    evaluator : PlanEvaluator
        The plan bound to its slots.
    log_slots : torch.Tensor
        The log weight of each slot.

    Raises
    ------
    ValueError
        If no accepting path has positive weight or the path weights do
        not have a finite sum.
    """

    def __init__(self, evaluator: PlanEvaluator, log_slots: torch.Tensor) -> None:
        with torch.no_grad():
            logs = log_slots.detach().to(torch.float64)
            self.alpha = evaluator.state_totals(logs, LOG)
            self.weights = evaluator.arc_weights(logs, None, LOG)
            finals = evaluator.final_weights(logs, LOG)
        ending = self.alpha.index_select(0, evaluator.final_state) + finals
        if not bool(torch.isfinite(torch.logsumexp(ending, 0))):
            raise ValueError("path operation requires a positive finite normalizer")
        live = ending > -torch.inf
        self.final_states = evaluator.final_state[live]
        self.ending = ending[live].softmax(0)
        machine = evaluator.plan.machine
        targets = machine.arc_targets
        self.order = np.argsort(targets, kind="stable")
        self.bounds = np.searchsorted(
            targets[self.order], np.arange(machine.num_states + 1)
        )
        self.sources = evaluator.arc_source
        self.start = int(machine.start)
        self._choices: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _incoming(self, state: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The arcs into a state and the probability of each as its last arc.

        Parameters
        ----------
        state : int
            The plan state.

        Returns
        -------
        tuple of torch.Tensor
            The arcs of positive probability, and their probabilities; at
            the start state the probabilities lead with that of the empty
            prefix.
        """
        found = self._choices.get(state)
        if found is None:
            arcs = torch.as_tensor(
                self.order[self.bounds[state] : self.bounds[state + 1]].copy()
            )
            logits = self.alpha.index_select(
                0, self.sources.index_select(0, arcs)
            ) + self.weights.index_select(0, arcs)
            live = logits > -torch.inf
            arcs, logits = arcs[live], logits[live]
            if state == self.start:
                logits = torch.cat((logits.new_zeros(1), logits))
            found = (arcs, logits.softmax(0))
            self._choices[state] = found
        return found

    def draw(
        self, generator: torch.Generator | None, max_steps: int | None
    ) -> PlanPath:
        """Draw one path.

        Parameters
        ----------
        generator : torch.Generator or None
            The source of randomness, on the CPU.
        max_steps : int or None
            The most arcs a drawn path may have.

        Returns
        -------
        PlanPath
            The drawn path.

        Raises
        ------
        ValueError
            If the generator is not on the CPU.
        RelationLimitError
            If the drawn path has more than `max_steps` arcs.
        """
        if generator is not None and generator.device.type != "cpu":
            raise ValueError("path sampling requires a CPU generator")
        pick = int(torch.multinomial(self.ending, 1, generator=generator).item())
        final = int(self.final_states[pick])
        state = final
        arcs: list[int] = []
        while True:
            incoming, probabilities = self._incoming(state)
            pick = int(torch.multinomial(probabilities, 1, generator=generator).item())
            if state == self.start:
                if pick == 0:
                    return PlanPath(arcs=tuple(reversed(arcs)), final=final)
                pick -= 1
            if max_steps is not None and len(arcs) == max_steps:
                raise RelationLimitError("sampled path exceeds max_steps")
            arc = int(incoming[pick])
            arcs.append(arc)
            state = int(self.sources[arc])


__all__ = [
    "PathRanking",
    "PathSampler",
    "PlanPath",
    "Units",
    "path_slots",
    "path_words",
]
