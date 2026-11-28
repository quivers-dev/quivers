"""Sequential importance sampling of fixed-length paths with live target scores."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import log

import torch

from quivers.inference.smc import resample


@dataclass(frozen=True, slots=True)
class SequenceParticleResult:
    """A weighted terminal population of ordered action histories.

    Parameters
    ----------
    paths : torch.Tensor
        The chosen action indices in particle and step order. Duplicate
        histories retain their distinct population slots.
    target_log_scores : torch.Tensor
        The cumulative original log potentials along each returned
        history, with gradients through the chosen target states.
    log_probabilities : torch.Tensor
        Detached normalized terminal importance weights in log space.
    log_normalizer : torch.Tensor
        The detached log of the product of mean incremental weights.
    candidate_count : int
        The number of candidate slots evaluated across the stages.
    """

    paths: torch.Tensor
    target_log_scores: torch.Tensor
    log_probabilities: torch.Tensor
    log_normalizer: torch.Tensor
    candidate_count: int

    def score_surrogate(self, event: torch.Tensor | None = None) -> torch.Tensor:
        """Supply a target derivative estimate for unnormalized path mass.

        The derivative uses the sampled target log-score gradients,
        weighted by detached unnormalized particle mass. With exact
        arithmetic and sampling, its expectation equals the derivative
        of the partition, restricted to the event when supplied.

        Parameters
        ----------
        event : torch.Tensor or None
            One Boolean indicator per returned history. The event is
            a fixed function of the path. None includes every history.

        Returns
        -------
        torch.Tensor
            A scalar surrogate whose derivative is the estimate. Its
            value is a weighted sum of log scores.

        Raises
        ------
        ValueError
            The supplied event has the wrong shape, dtype, or device.
        OverflowError
            A positive coefficient or the scalar sum cannot be
            represented in the evaluation precision.
        """
        if event is not None and (
            not isinstance(event, torch.Tensor)
            or event.shape != self.log_probabilities.shape
            or event.dtype != torch.bool
            or event.device != self.log_probabilities.device
        ):
            raise ValueError(
                "the event requires one Boolean per particle on its device"
            )
        log_weights = (self.log_normalizer + self.log_probabilities).detach()
        if event is not None:
            log_weights = log_weights.masked_fill(~event, -torch.inf)
        weights = log_weights.exp()
        active_weights = weights if event is None else weights[event]
        if not bool(((active_weights > 0) & torch.isfinite(active_weights)).all()):
            raise OverflowError(
                "unnormalized particle weights exceed the evaluation range"
            )
        value = torch.dot(weights, self.target_log_scores)
        if not bool(torch.isfinite(value)):
            raise OverflowError(
                "the particle score surrogate exceeds the evaluation range"
            )
        return value


def _check_tensor(
    name: str, value: torch.Tensor, shape: tuple[int, ...], template: torch.Tensor
) -> None:
    """Require a candidate tensor with the declared extent and number domain.

    Parameters
    ----------
    name : str
        The diagnostic name of the candidate field.
    value : torch.Tensor
        The callback's candidate field.
    shape : tuple of int
        The required exact shape.
    template : torch.Tensor
        The original state's dtype and device.

    Raises
    ------
    ValueError
        The candidate field has a wrong shape, dtype, or device.
    """
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.dtype != template.dtype
        or value.device != template.device
        or value.layout != torch.strided
    ):
        raise ValueError(f"{name} must be a dense float64 tensor of shape {shape}")


def sequence_particle_filter(
    initial_state: torch.Tensor,
    advance: Callable[[int, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    propose: Callable[
        [int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
    ],
    *,
    steps: int,
    particles: int,
    actions: int,
    max_candidates: int,
    max_state_elements: int,
    generator: torch.Generator | None = None,
) -> SequenceParticleResult:
    """Estimate unnormalized path mass by sequential multinomial resampling.

    At each step each particle proposes one action. Its incremental
    weight is the target potential times the current positive lookahead
    twist, divided by the proposal probability and the previous twist.
    The initial twist is one and every eligible terminal twist must
    be one. The mean incremental weight contributes to the normalizer
    before each reset, including the final weighted population.

    The callbacks batch independent evaluations of each path prefix.
    A row depends only on that path, the step, and the data and
    parameters fixed for the run. Action positions identify the same
    actions across population slots. The target's original autodiff
    graph is live along the selected histories. The proposal and
    lookahead are evaluated on detached candidate values. Ordered
    categorical draws and multinomial ancestry carry no gradient.

    Parameters
    ----------
    initial_state : torch.Tensor
        One dense, finite float64 state vector, copied across slots by
        broadcasting. The callbacks treat state arguments as read-only.
    advance : Callable
        Given the zero-based step and a particles-by-state tensor,
        return the successor states and their finite target log
        potentials, in particle and action order. Use constant -inf
        for a structurally forbidden action. Every eligible prefix
        must extend to a complete valid history.
    propose : Callable
        Given the step, detached successor states and detached target
        log potentials, return proposal logits and log twists with
        the same particle and action axes. The proposal must be
        positive exactly on the eligible actions. Eligible log twists
        must be finite and zero at the final step.
    steps : int
        Positive length shared by every admitted history.
    particles : int
        Positive fixed population size.
    actions : int
        Positive number of candidate action positions per step.
    max_candidates : int
        Limit on the total number of evaluated candidate slots,
        including structurally forbidden ones.
    max_state_elements : int
        Limit on the number of scalar entries in one candidate-state
        batch. Callback-internal work and buffers are caller-owned.
    generator : torch.Generator or None
        The generator for proposal draws and multinomial ancestry.

    Returns
    -------
    SequenceParticleResult
        Final weighted paths, live target scores, and sampled evidence.
        Normalized finite population expectations and the log of the
        normalizer estimate can be biased.

    Raises
    ------
    ValueError
        A bound, state, callback output, support, or terminal twist
        violates the contract.
    OverflowError
        A positive sampling weight or a finite stage score is outside
        the binary64 evaluation range.
    """
    if any(type(size) is not int or size < 1 for size in (steps, particles, actions)):
        raise ValueError("steps, particles, and actions must be positive integers")
    if any(
        type(limit) is not int or limit < 0
        for limit in (max_candidates, max_state_elements)
    ):
        raise ValueError("particle work limits must be nonnegative integers")
    if (
        not isinstance(initial_state, torch.Tensor)
        or initial_state.ndim != 1
        or initial_state.numel() == 0
        or initial_state.dtype != torch.float64
        or initial_state.layout != torch.strided
        or not bool(torch.isfinite(initial_state).all())
    ):
        raise ValueError("the initial state must be a finite dense float64 vector")

    width = initial_state.numel()
    slots = particles * actions
    candidate_count = steps * slots
    state_elements = slots * width
    if max(candidate_count, state_elements) > torch.iinfo(torch.int64).max:
        raise ValueError("sequence particle dimensions exceed the Int range")
    if candidate_count > max_candidates:
        raise ValueError("sequence particle filtering exceeds max_candidates")
    if state_elements > max_state_elements:
        raise ValueError("sequence particle filtering exceeds max_state_elements")

    positions = torch.arange(particles, device=initial_state.device)
    states = initial_state.expand(particles, width)
    path_scores = initial_state.new_zeros(particles)
    previous_twist = initial_state.new_zeros(particles)
    log_normalizer = initial_state.new_zeros(())
    log_probabilities = initial_state.new_full((particles,), -log(particles))
    choices: list[torch.Tensor] = []
    ancestry: list[torch.Tensor] = []
    row_shape = (particles, actions)
    for step in range(steps):
        candidates, log_target = advance(step, states)
        _check_tensor(
            "candidate states", candidates, (*row_shape, width), initial_state
        )
        _check_tensor("target log potentials", log_target, row_shape, initial_state)
        if not bool(torch.isfinite(candidates).all()):
            raise ValueError("candidate states must be finite")

        final_step = step == steps - 1
        with torch.no_grad():
            eligible = torch.isfinite(log_target)
            if not bool((eligible | torch.isneginf(log_target)).all()):
                raise ValueError("target log potentials must be finite or -inf")
            if not bool(eligible.any(dim=1).all()):
                raise ValueError("an active path has no eligible action")
            logits, twist = propose(step, candidates.detach(), log_target.detach())
            _check_tensor("proposal logits", logits, row_shape, initial_state)
            _check_tensor("log twists", twist, row_shape, initial_state)
            if not torch.equal(torch.isfinite(logits), eligible) or not bool(
                torch.isneginf(logits[~eligible]).all()
            ):
                raise ValueError("proposal support must equal target support")
            log_twists = twist[eligible]
            if not bool(torch.isfinite(log_twists).all()):
                raise ValueError("eligible log twists must be finite")
            if final_step and bool((log_twists != 0).any()):
                raise ValueError("terminal log twists must be zero")

            log_q = torch.log_softmax(logits, dim=1)
            probabilities = log_q.exp()
            if not bool((probabilities[eligible] > 0).all()):
                raise OverflowError("the proposal underflowed on its positive support")
            delta = log_target + twist - previous_twist[:, None] - log_q
            if not bool(
                torch.isfinite(delta[eligible]).all()
                & torch.isfinite((path_scores[:, None] + log_target)[eligible]).all()
            ):
                raise OverflowError(
                    "an eligible particle extension exceeds the evaluation range"
                )

            selected = torch.multinomial(probabilities, 1, generator=generator)[:, 0]
            incremental = delta[positions, selected]
            log_mean_weight = torch.logsumexp(incremental, dim=0) - log(particles)
            log_normalizer = log_normalizer + log_mean_weight
            log_probabilities = torch.log_softmax(incremental, dim=0)
            weights = log_probabilities.exp()
            if not bool(torch.isfinite(log_normalizer) & (weights > 0).all()):
                raise OverflowError(
                    "a particle normalizer or weight exceeds the evaluation range"
                )
            choices.append(selected)
            parent = None if final_step else resample(weights, "multinomial", generator)
            if parent is not None:
                ancestry.append(parent)
                previous_twist = twist[positions, selected].index_select(0, parent)

        path_scores = path_scores + log_target[positions, selected]
        if parent is not None:
            states = candidates[positions, selected].index_select(0, parent)
            path_scores = path_scores.index_select(0, parent)

    histories = [choices[-1]]
    for selected, parent in zip(
        reversed(choices[:-1]), reversed(ancestry), strict=True
    ):
        positions = parent.index_select(0, positions)
        histories.append(selected.index_select(0, positions))
    return SequenceParticleResult(
        torch.stack(histories[::-1], dim=1),
        path_scores,
        log_probabilities,
        log_normalizer,
        candidate_count,
    )


__all__ = ["SequenceParticleResult", "sequence_particle_filter"]
