"""Inclusive group-penalized projection of sparse regular language weights."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from math import nextafter
from typing import Literal

import torch
from torch import nn

from quivers.core.algebras import LOG_PROB
from quivers.core.relations import RationalRelation, _weight_snapshot
from quivers.core.relations.ngram_message import NgramMessagePlan
from quivers.core.relations.paths import _require_normalizer
from quivers.core.relations.projection import (
    _prefix_indices,
    _prefix_prox,
    _validate_projection_settings,
)
from quivers.core.relations.queries import RelationLimitError, _validate_limits
from quivers.core.relations.transforms import intersect, trim

type _Feature = tuple[int, ...]
type _ProjectionOptimizer = Literal["backtracking", "fixed_lipschitz"]


def _validate_regular_optimizer(optimizer: _ProjectionOptimizer) -> None:
    if optimizer not in ("backtracking", "fixed_lipschitz"):
        raise ValueError("unknown regular n-gram projection optimizer")


def _validate_projection_resources(
    max_moment_evaluations: int | None, max_prefix_group_cells: int | None
) -> None:
    for name, limit in (
        ("max_moment_evaluations", max_moment_evaluations),
        ("max_prefix_group_cells", max_prefix_group_cells),
    ):
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError(f"{name} must be a nonnegative integer or None")


class _RegularZeroMassError(ValueError):
    """An evaluated regular distribution has a log-zero normalizer."""


def _require_regular_normalizer(total: torch.Tensor, distribution: str) -> None:
    try:
        _require_normalizer(total, LOG_PROB)
    except ValueError:
        if total.isneginf().item():
            raise _RegularZeroMassError(
                f"the {distribution} has log-zero evaluated mass"
            ) from None
        raise


@dataclass(frozen=True, slots=True)
class RegularNgramProjection:
    """An inclusive projection and the compact message for its active features.

    The full coefficients and both moment vectors follow candidate
    feature order. The message uses a frozen weight snapshot and has
    unnormalized mass exp(log_normalizer). Its density relative to the
    original base is the exponential of the fitted feature score.
    The objective change is relative to the unpenalized base at zero.
    Moment evaluations count both initial distributions and every trial
    fitted distribution, including rejected backtracking trials.
    A finite frontier records the candidate count at each stage, the
    number of full-domain residual checks, and the number of moments
    evaluated with a strict subset of the candidate dictionary.
    """

    status: Literal["converged", "limit", "stalled"]
    iterations: int
    coefficients: torch.Tensor
    active_features: tuple[_Feature, ...]
    target_moments: torch.Tensor
    fitted_moments: torch.Tensor
    log_base_mass: torch.Tensor
    log_tilt_mass: torch.Tensor
    log_normalizer: torch.Tensor
    objective_change: torch.Tensor
    regularization: torch.Tensor
    optimality_residual: float
    message: RationalRelation
    full_candidate_states: int
    retained_states: int
    optimizer: _ProjectionOptimizer = "backtracking"
    moment_evaluations: int = 0
    frontier_sizes: tuple[int, ...] = ()
    frontier_checks: int = 0
    restricted_moment_evaluations: int = 0

    @property
    def log_site_scale(self) -> torch.Tensor:
        """Log scale making the fitted tilt's total mass equal the target's."""
        return self.log_tilt_mass - self.log_normalizer


class _MomentPlan:
    def __init__(
        self,
        plan: NgramMessagePlan,
        anchor: torch.Tensor,
        max_states: int,
        max_work: int,
        max_closure_size: int | None,
        *,
        distribution: str,
    ) -> None:
        self._distribution = distribution
        self._probe = nn.Parameter(anchor.new_zeros(len(plan.features)))
        self._query = plan.bind(self._probe)._total_query(
            max_states, max_work, max_closure_size
        )

    def __call__(self, coefficients: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            self._probe.copy_(coefficients)
        with torch.enable_grad(), _weight_snapshot():
            normalizer = self._query.weight()
            _require_regular_normalizer(normalizer, self._distribution)
            if len(self._probe) and normalizer.requires_grad:
                (moment,) = torch.autograd.grad(
                    normalizer, self._probe, allow_unused=True
                )
            else:
                moment = None
        return normalizer.detach(), torch.zeros_like(
            self._probe
        ) if moment is None else moment.detach()


@dataclass(frozen=True, slots=True)
class _Optimum:
    coefficients: torch.Tensor
    normalizer: torch.Tensor
    moments: torch.Tensor
    status: Literal["converged", "limit", "stalled"]
    iterations: int
    residual: float


def _proximal_candidate(
    coefficients: torch.Tensor,
    gradient: torch.Tensor,
    step: float,
    groups: tuple[torch.Tensor, ...],
    penalty: float,
) -> torch.Tensor:
    candidate = coefficients - step * gradient
    return _prefix_prox(candidate, groups, step * penalty) if penalty else candidate


def _residual(displacement: torch.Tensor, step: float) -> float:
    return displacement.abs().max().item() / step if displacement.numel() else 0.0


def _fit_coefficients(
    coefficients: torch.Tensor,
    normalizer: torch.Tensor,
    fitted: torch.Tensor,
    target: torch.Tensor,
    evaluate: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    groups: tuple[torch.Tensor, ...],
    *,
    penalty: float,
    tolerance: float,
    max_iterations: int,
    guaranteed_step: float,
    optimizer: _ProjectionOptimizer,
) -> _Optimum:
    step = 1.0 if optimizer == "backtracking" else guaranteed_step
    roundoff = 8 * torch.finfo(coefficients.dtype).eps
    status: Literal["converged", "limit", "stalled"] = "limit"
    iteration = 0
    residual = float("inf")
    for iteration in range(max_iterations + 1):
        accepted = None
        gradient = fitted - target
        while True:
            candidate = _proximal_candidate(
                coefficients, gradient, step, groups, penalty
            )
            displacement = candidate - coefficients
            residual = _residual(displacement, step)
            if not residual < float("inf"):
                status = "stalled"
                break
            if residual <= tolerance:
                status = "converged"
                break
            if iteration == max_iterations:
                break

            proposed_normalizer, proposed_moments = evaluate(candidate)
            if step != guaranteed_step:
                linear = fitted @ displacement
                quadratic = displacement.square().sum() / (2 * step)
                gain = proposed_normalizer - normalizer
                slack = (
                    roundoff
                    * torch.stack(
                        (
                            normalizer.abs(),
                            proposed_normalizer.abs(),
                            linear.abs(),
                            quadratic,
                        )
                    ).max()
                )
                upper = linear + quadratic + slack
                if not (torch.isfinite(gain) & torch.isfinite(upper) & (gain <= upper)):
                    step = max(guaranteed_step, step / 2)
                    continue
            accepted = candidate, proposed_normalizer, proposed_moments
            break
        if accepted is None:
            break
        coefficients, normalizer, fitted = accepted
        if optimizer == "backtracking":
            step = min(1.0, 2 * step)
    return _Optimum(coefficients, normalizer, fitted, status, iteration, residual)


def _groups(
    features: tuple[_Feature, ...], device: torch.device, penalty: float
) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.tensor(group, dtype=torch.long, device=device)
        for group in (_prefix_indices(features) if penalty else ())
    )


def _frontier_indices(
    features: tuple[_Feature, ...], seed: tuple[_Feature, ...]
) -> tuple[int, ...]:
    selected = frozenset(seed)
    order = tuple(i for i, feature in enumerate(features) if feature in selected)
    if tuple(features[i] for i in order) != seed:
        raise ValueError(
            "the feature frontier seed must follow the full candidate order"
        )
    return order


def _fit_frontier(
    coefficients: torch.Tensor,
    normalizer: torch.Tensor,
    moments: torch.Tensor,
    target: torch.Tensor,
    *,
    features: tuple[_Feature, ...],
    indices: tuple[int, ...],
    full: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    restrict: Callable[
        [tuple[_Feature, ...]],
        Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    ],
    groups: tuple[torch.Tensor, ...],
    penalty: float,
    tolerance: float,
    max_iterations: int,
    max_prefix_group_cells: int | None,
    step: float,
) -> tuple[_Optimum, tuple[int, ...], int]:
    full_group_cells = sum(group.numel() for group in groups)
    sizes = []
    checks = 0
    iterations = 0
    while True:
        sizes.append(len(indices))
        if len(indices) == len(features):
            optimum = _fit_coefficients(
                coefficients,
                normalizer,
                moments,
                target,
                full,
                groups,
                penalty=penalty,
                tolerance=tolerance,
                max_iterations=max_iterations - iterations,
                guaranteed_step=step,
                optimizer="fixed_lipschitz",
            )
            completed = _Optimum(
                optimum.coefficients,
                optimum.normalizer,
                optimum.moments,
                optimum.status,
                iterations + optimum.iterations,
                optimum.residual,
            )
            # The full inner solve already checks the whole-domain residual.
            return completed, tuple(sizes), checks + 1

        selected = torch.tensor(indices, dtype=torch.long, device=coefficients.device)
        active = tuple(features[i] for i in indices)
        if (
            penalty
            and max_prefix_group_cells is not None
            and full_group_cells + sum(len(gram) + 1 for gram in active)
            > max_prefix_group_cells
        ):
            raise RelationLimitError(
                "regular projection exceeds max_prefix_group_cells"
            )
        optimum = _fit_coefficients(
            coefficients.index_select(0, selected),
            normalizer,
            moments.index_select(0, selected),
            target.index_select(0, selected),
            restrict(active),
            _groups(active, coefficients.device, penalty),
            penalty=penalty,
            tolerance=tolerance,
            max_iterations=max_iterations - iterations,
            guaranteed_step=step,
            optimizer="fixed_lipschitz",
        )
        iterations += optimum.iterations
        if optimum.iterations:
            coefficients = coefficients.index_copy(0, selected, optimum.coefficients)
            normalizer, moments = full(coefficients)
        candidate = _proximal_candidate(
            coefficients, moments - target, step, groups, penalty
        )
        residual = _residual(candidate - coefficients, step)
        checks += 1
        if residual <= tolerance:
            status = "converged"
            break
        if optimum.status != "converged":
            status = optimum.status
            break
        if not residual < float("inf"):
            status = "stalled"
            break
        if iterations == max_iterations:
            status = "limit"
            break
        present = frozenset(indices)
        expanded = tuple(
            i
            for i, value in enumerate(candidate.tolist())
            if i in present or value != 0
        )
        if len(expanded) == len(indices):
            status = "stalled"
            break
        # Every new coordinate was exactly zero in the previous iterate.
        indices = expanded
    return (
        _Optimum(coefficients, normalizer, moments, status, iterations, residual),
        tuple(sizes),
        checks,
    )


def _maximum_length(base: RationalRelation) -> int:
    topology = trim(base).topology
    children: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for arc in topology.arcs:
        children[arc.source].append((arc.target, int(arc.labels[0] is not None)))
    for mark in topology.final:
        children.setdefault(mark.state, [])
    dependencies = {
        state: [target for target, _ in edges] for state, edges in children.items()
    }
    try:
        order = tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as error:
        raise ValueError(
            "regular n-gram projection requires acyclic productive base support"
        ) from error
    suffix: dict[int, int] = {}
    for state in order:
        suffix[state] = max(
            (suffix[target] + increment for target, increment in children[state]),
            default=0,
        )
    return max((suffix[mark.state] for mark in topology.initial), default=0)


def _snapshot(relation: RationalRelation) -> RationalRelation:
    weights = relation._weights()
    return RationalRelation(
        relation.topology, weights.detach().clone(), algebra=LOG_PROB
    )


@torch.inference_mode(False)
def penalized_regular_ngram_projection(
    base: RationalRelation,
    likelihood: RationalRelation,
    features: tuple[tuple[int, ...], ...],
    *,
    penalty: float,
    tolerance: float = 1e-9,
    max_iterations: int = 512,
    max_states: int,
    max_work: int,
    max_closure_size: int | None = None,
    optimizer: _ProjectionOptimizer = "backtracking",
    max_moment_evaluations: int | None = None,
    max_prefix_group_cells: int | None = None,
    frontier_seed: tuple[tuple[int, ...], ...] | None = None,
) -> RegularNgramProjection:
    """Fit an active n-gram family to a regular tilted distribution.

    The target multiplies the base by the supplied likelihood. The
    fitted exponential tilt minimizes forward KL from that target plus
    a sum of prefix-group coefficient norms. Complete string tables
    are unnecessary: moments are derivatives of sparse log path sums.

    Parameters
    ----------
    base : RationalRelation
        One float64 LogProb language with acyclic productive support.
    likelihood : RationalRelation
        One float64 LogProb language on the same tape. The product
        with the base must have positive finite mass.
    features : tuple[tuple[int, ...], ...]
        Candidate feature vocabulary in coefficient order.
    penalty : float
        Nonnegative finite coefficient on the sum of prefix norms.
        Zero uses the unpenalized forward-KL objective.
    tolerance : float
        Tolerance on the proximal gradient mapping's infinity norm.
    max_iterations : int
        Upper bound on accepted proximal gradient steps.
    max_states : int
        Reached state limit for each sparse relation and query.
    max_work : int
        Work limit for each sparse relation and query.
    max_closure_size : int or None
        Explicit component limit if the tilted likelihood has
        productive epsilon cycles.
    optimizer : {"backtracking", "fixed_lipschitz"}
        Convex proximal gradient with adaptive majorization tests or
        with the global feature-covariance step bound.
    max_moment_evaluations : int or None
        Cap on target, base and trial moment evaluations in this fit.
    max_prefix_group_cells : int or None
        Cap on stored coefficient indices across all prefix groups,
        including the root. With a frontier it covers the full and
        restricted groups allocated together. Applies at positive penalty.
    frontier_seed : tuple or None
        Ordered starting subset of the full dictionary, which may be
        empty. With a fixed Lipschitz step, restrict each fit stage to
        that subset and expand it after a full-domain residual check.
        None uses the full dictionary at every fit step.

    Returns
    -------
    RegularNgramProjection
        The optimizer status and current fit. The returned relation
        includes only active features. Inputs are read once and
        snapshotted and the optimizer is not differentiated.

    Raises
    ------
    RelationLimitError
        If the moment or prefix-group budget is exhausted.
    ValueError
        If the declared frontier or optimizer policy is invalid.
    """
    if base.algebra is not LOG_PROB or likelihood.algebra is not LOG_PROB:
        raise TypeError("regular n-gram projection requires LogProb relations")
    if (
        len(base.topology.tapes) != 1
        or base.topology.tapes != likelihood.topology.tapes
    ):
        raise TypeError(
            "regular n-gram projection requires matching one-tape languages"
        )
    if max_states is None or max_work is None:
        raise ValueError(
            "regular n-gram projection requires explicit state and work limits"
        )
    _validate_limits(max_states, max_work, max_closure_size)
    _validate_projection_settings(tolerance, max_iterations, 0)
    _validate_regular_optimizer(optimizer)
    _validate_projection_resources(max_moment_evaluations, max_prefix_group_cells)
    if frontier_seed is not None and optimizer != "fixed_lipschitz":
        raise ValueError("the feature frontier requires the fixed_lipschitz optimizer")
    if not 0 <= penalty < float("inf"):
        raise ValueError("n-gram projection penalty must be nonnegative and finite")
    length = _maximum_length(base)
    with _weight_snapshot(), torch.no_grad():
        base = _snapshot(base)
        likelihood = _snapshot(likelihood)
    anchor = base._weights()
    other = likelihood._weights()
    if (
        anchor.dtype != torch.float64
        or other.dtype != anchor.dtype
        or other.device != anchor.device
    ):
        raise TypeError(
            "regular n-gram projection requires float64 weights on a common device"
        )

    base_plan = NgramMessagePlan(
        base, features, max_states=max_states, max_work=max_work
    )
    features = base_plan.features
    frontier = (
        None if frontier_seed is None else _frontier_indices(features, frontier_seed)
    )
    if (
        penalty
        and max_prefix_group_cells is not None
        and sum(len(gram) + 1 for gram in features) > max_prefix_group_cells
    ):
        raise RelationLimitError("regular projection exceeds max_prefix_group_cells")
    tilted = intersect(base, likelihood, max_states=max_states, max_work=max_work)
    tilt_plan = NgramMessagePlan(
        tilted, features, max_states=max_states, max_work=max_work
    )
    evaluate_base = _MomentPlan(
        base_plan, anchor, max_states, max_work, None, distribution="regular reference"
    )
    evaluate_tilt = _MomentPlan(
        tilt_plan,
        anchor,
        max_states,
        max_work,
        max_closure_size,
        distribution="tilted distribution",
    )
    moment_evaluations = 0
    restricted_moment_evaluations = 0

    def evaluate(
        plan: _MomentPlan, coefficients: torch.Tensor, *, restricted: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal moment_evaluations, restricted_moment_evaluations
        if (
            max_moment_evaluations is not None
            and moment_evaluations == max_moment_evaluations
        ):
            raise RelationLimitError(
                "regular projection exceeds max_moment_evaluations"
            )
        moment_evaluations += 1
        restricted_moment_evaluations += int(restricted)
        return plan(coefficients)

    coefficients = anchor.new_zeros(len(features))
    tilt_mass, target = evaluate(evaluate_tilt, coefficients)
    del evaluate_tilt, tilt_plan, tilted
    base_mass, fitted = evaluate(evaluate_base, coefficients)
    # The variance of each count is at most one quarter of its
    # squared range. Their sum bounds the covariance operator norm.
    range_squares = sum(max(0, length - len(gram) + 1) ** 2 for gram in features)
    denominator = max(4, range_squares)
    guaranteed_step = 4 / denominator
    numerator, divisor = guaranteed_step.as_integer_ratio()
    if numerator * denominator > 4 * divisor:
        guaranteed_step = nextafter(guaranteed_step, 0.0)
    if guaranteed_step == 0 or (penalty and guaranteed_step * penalty == 0):
        raise OverflowError(
            "regular n-gram projection step exceeds the evaluation precision"
        )
    groups = _groups(features, anchor.device, penalty)

    def full(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return evaluate(evaluate_base, value)

    frontier_sizes: tuple[int, ...] = ()
    frontier_checks = 0
    if frontier is None:
        optimum = _fit_coefficients(
            coefficients,
            base_mass,
            fitted,
            target,
            full,
            groups,
            penalty=penalty,
            tolerance=tolerance,
            max_iterations=max_iterations,
            guaranteed_step=guaranteed_step,
            optimizer=optimizer,
        )
    else:

        def restrict(
            active: tuple[_Feature, ...],
        ) -> Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
            plan = NgramMessagePlan(
                base, active, max_states=max_states, max_work=max_work
            )
            evaluate_active = _MomentPlan(
                plan,
                anchor,
                max_states,
                max_work,
                None,
                distribution="regular reference",
            )
            return lambda value: evaluate(evaluate_active, value, restricted=True)

        optimum, frontier_sizes, frontier_checks = _fit_frontier(
            coefficients,
            base_mass,
            fitted,
            target,
            features=features,
            indices=frontier,
            full=full,
            restrict=restrict,
            groups=groups,
            penalty=penalty,
            tolerance=tolerance,
            max_iterations=max_iterations,
            max_prefix_group_cells=max_prefix_group_cells,
            step=guaranteed_step,
        )
    coefficients, normalizer, fitted = (
        optimum.coefficients,
        optimum.normalizer,
        optimum.moments,
    )
    norms = sum(
        (
            torch.linalg.vector_norm(coefficients.index_select(0, group))
            for group in groups
        ),
        anchor.new_zeros(()),
    )
    regularization = penalty * norms
    objective = normalizer - base_mass - coefficients @ target + regularization
    active = tuple(i for i, value in enumerate(coefficients.tolist()) if value)
    retained = tuple(features[i] for i in active)
    compact = NgramMessagePlan(base, retained, max_states=max_states, max_work=max_work)
    active_ids = torch.tensor(active, dtype=torch.long, device=anchor.device)
    message = compact.bind(coefficients.index_select(0, active_ids))
    return RegularNgramProjection(
        optimum.status,
        optimum.iterations,
        coefficients,
        retained,
        target,
        fitted,
        base_mass,
        tilt_mass,
        normalizer,
        objective,
        regularization,
        optimum.residual,
        message,
        base_plan.n_states,
        compact.n_states,
        optimizer,
        moment_evaluations,
        frontier_sizes,
        frontier_checks,
        restricted_moment_evaluations,
    )


__all__ = ["RegularNgramProjection", "penalized_regular_ngram_projection"]
