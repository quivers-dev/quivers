"""Total variation bounds for finite string beliefs by Gibbs comparison."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import isfinite
from types import MappingProxyType

import torch

from quivers.core.algebras import MARKOV
from quivers.core.relations import _weight_snapshot
from quivers.core.relations.accuracy import (
    RelationAccuracyError,
    _RationalBudget,
    _UnsupportedAccuracyPrecision,
    _suffix_intervals,
)
from quivers.core.relations.beliefs import (
    FiniteStringBeliefPlan,
    PrunedStringBeliefResult,
    _FactorTable,
    _validate_pruned_settings,
)
from quivers.core.relations.log_accuracy import (
    _DirectedDecimal,
    _rational,
    _validate_decimal_settings,
)
from quivers.core.relations.queries import (
    ProductiveEpsilonCycleError,
    RelationLimitError,
    _compile_paths,
)

type _Row = tuple[Fraction, ...]
type _Index = tuple[int, ...]
type _Table = dict[_Index, Fraction]

_ZERO = Fraction(0)
_ONE = Fraction(1)
_TWO = Fraction(2)


@dataclass(frozen=True, slots=True)
class PrunedStringBeliefCertificate:
    """The returned pruned beliefs and rational true marginal error bounds.

    Each total variation bound compares the exact normalization of the
    corresponding returned binary64 log scores with the exact marginal
    on the effective finite model. The model uses the same evaluated
    binary64 Markov weight slots as the belief run. The maximum influence
    is the exact maximum Dobrushin row sum. The conditional cell count
    counts normalized single-site conditional entries across blankets.
    Boundary pairs count one-coordinate comparisons in those blankets.
    Exact and Decimal counters count verification arithmetic only.
    """

    result: PrunedStringBeliefResult
    total_variation: Mapping[str, Fraction]
    maximum_influence: Fraction
    conditional_cells: int
    boundary_pairs: int
    exact_work: int
    exact_bits: int
    decimal_work: int


def _sum(values: Iterable[Fraction], budget: _RationalBudget) -> Fraction:
    total = _ZERO
    for value in values:
        total = budget.add(total, value)
    return total


def _product(values: Iterable[Fraction], budget: _RationalBudget) -> Fraction:
    total = _ONE
    for value in values:
        total = budget.multiply(total, value)
    return total


def _minimum(left: Fraction, right: Fraction, budget: _RationalBudget) -> Fraction:
    return left if budget.less(left, right) else right


def _tv(left: _Row, right: _Row, budget: _RationalBudget) -> Fraction:
    difference = _sum(
        (
            abs(budget.add(a, b, subtract=True))
            for a, b in zip(left, right, strict=True)
        ),
        budget,
    )
    return budget.divide(difference, _TWO)


def _exact_table(
    factor: _FactorTable, values: torch.Tensor, budget: _RationalBudget
) -> _Table:
    weights = tuple(budget.value(value) for value in values.detach().tolist())
    table = {}
    axes = tuple(range(size) for size in factor.shape)
    for index, query in zip(product(*axes), factor.queries, strict=True):
        plan = _compile_paths(
            factor.relation.topology,
            query._words,
            max_states=query.work.visited_states,
            max_work=query.work.candidate_arcs,
            retain_observation=True,
        )
        graph = plan.observation
        assert graph is not None
        suffix = _suffix_intervals(graph, (), weights, budget)
        weight = _sum(
            (
                budget.multiply(weights[slot], suffix[state][0])
                for state, slot in graph.initial
            ),
            budget,
        )
        if not weight:
            raise RelationAccuracyError(
                "finite string belief certificate requires full positive factor support"
            )
        table[index] = weight
    return table


def _blankets(
    plan: FiniteStringBeliefPlan, max_cells: int
) -> tuple[dict[str, tuple[str, ...]], int]:
    blankets = {}
    cells = 0
    for name, incident in plan._occurrences.items():
        neighbors = tuple(
            dict.fromkeys(
                other
                for index, _ in incident
                for other in plan._tables[index].variables
                if other != name
            )
        )
        count = len(plan.supports[name])
        for other in neighbors:
            extent = len(plan.supports[other])
            if count > (max_cells - cells) // extent:
                raise RelationLimitError(
                    "finite string beliefs exceed max_conditional_cells"
                )
            count *= extent
        cells += count
        if cells > max_cells:
            raise RelationLimitError(
                "finite string beliefs exceed max_conditional_cells"
            )
        blankets[name] = neighbors
    return blankets, cells


def _reference(
    scores: torch.Tensor, decimal: _DirectedDecimal, budget: _RationalBudget
) -> tuple[_Row, Fraction]:
    lower = []
    upper = []
    for value in scores.detach().tolist():
        if value == -float("inf"):
            low = high = _ZERO
        else:
            if not isfinite(value):
                raise RelationAccuracyError(
                    "returned log belief must be finite or log zero"
                )
            left, right = decimal.exp(value)
            low, high = _rational(left, budget), _rational(right, budget)
        lower.append(low)
        upper.append(high)
    low_sum = _sum(lower, budget)
    if not low_sum:
        raise RelationAccuracyError("returned log belief has no positive mass")
    high_sum = _sum(upper, budget)
    probabilities = tuple(budget.divide(value, low_sum) for value in lower)
    # Exact normalization of the emitted weights contains the reference
    # as a mixture component of mass at least low_sum / high_sum.
    conversion = budget.add(_ONE, budget.divide(low_sum, high_sum), subtract=True)
    return probabilities, conversion


def _local_comparison(
    name: str,
    neighbors: tuple[str, ...],
    factors: tuple[tuple[tuple[str, ...], _Table], ...],
    reference: dict[str, _Row],
    budget: _RationalBudget,
) -> tuple[Fraction, Fraction, Fraction, int]:
    extents = tuple(len(reference[other]) for other in neighbors)
    conditionals: dict[_Index, _Row] = {}
    expected = worst = _ZERO
    for boundary in product(*(range(size) for size in extents)):
        coordinates = dict(zip(neighbors, boundary, strict=True))
        weights = []
        for index in range(len(reference[name])):
            coordinates[name] = index
            weights.append(
                _product(
                    (
                        table[tuple(coordinates[key] for key in scope)]
                        for scope, table in factors
                    ),
                    budget,
                )
            )
        normalizer = _sum(weights, budget)
        row = tuple(budget.divide(weight, normalizer) for weight in weights)
        conditionals[boundary] = row
        defect = _tv(row, reference[name], budget)
        worst = budget.maximum(worst, defect)
        probability = _product(
            (
                reference[other][value]
                for other, value in zip(neighbors, boundary, strict=True)
            ),
            budget,
        )
        expected = budget.add(expected, budget.multiply(probability, defect))

    influence = _ZERO
    pairs = 0
    for axis, extent in enumerate(extents):
        direction = _ZERO
        for boundary, row in conditionals.items():
            for value in range(boundary[axis] + 1, extent):
                altered = (*boundary[:axis], value, *boundary[axis + 1 :])
                distance = _tv(row, conditionals[altered], budget)
                direction = budget.maximum(direction, distance)
                pairs += 1
        influence = budget.add(influence, direction)
    return expected, worst, influence, pairs


def certify_pruned_string_beliefs(
    plan: FiniteStringBeliefPlan,
    *,
    beam: int,
    max_sweeps: int,
    max_conditional_cells: int,
    max_exact_work: int,
    max_exact_bits: int,
    decimal_precision: int,
    max_decimal_exponent: int,
    max_decimal_work: int,
    tolerance: float | None = 1e-9,
    damping: float = 0.0,
) -> PrunedStringBeliefCertificate:
    """Certify the actual finite pruned scores against true marginals.

    Uses exact path sums of one live binary64 Markov snapshot on
    acyclic observed-word queries. All factor entries must be positive.
    Each site uses its untruncated effective blanket and the exact
    worst change of its conditional for one changed neighbor. A
    maximum row sum strictly below one admits Gibbs comparison.

    Parameters
    ----------
    plan : FiniteStringBeliefPlan
        The original finite graph, observations, and ordered word axes.
    beam, max_sweeps, tolerance, damping
        The existing pruned schedule and its own convergence settings.
    max_conditional_cells : int
        Cumulative bound on local conditional entries.
    max_exact_work, max_exact_bits : int
        Bound exact arithmetic operations and unreduced intermediate bits.
    decimal_precision, max_decimal_exponent, max_decimal_work : int
        Bounds for directed exponentiation of the actual emitted log scores.

    Returns
    -------
    PrunedStringBeliefCertificate
        The approximate run and exact rational total variation bounds.
        The certificate concerns values. Scores retain the derivative of
        the executed pruned schedule.

    Raises
    ------
    TypeError
        A factor uses a different algebra or evaluation precision.
    ProductiveEpsilonCycleError
        A factor-table query contains a productive cycle.
    RelationLimitError
        A declared resource limit is insufficient.
    RelationAccuracyError
        Full positive model support, the contraction condition, or
        the returned belief cannot be verified.
    """
    _validate_pruned_settings(beam, max_sweeps, tolerance, damping)
    _validate_decimal_settings(decimal_precision, max_decimal_exponent)
    for name, limit in (
        ("max_conditional_cells", max_conditional_cells),
        ("max_exact_work", max_exact_work),
        ("max_exact_bits", max_exact_bits),
        ("max_decimal_work", max_decimal_work),
    ):
        if type(limit) is not int or limit < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if decimal_precision > max_exact_bits:
        raise RelationLimitError("belief Decimal precision exceeds max_exact_bits")
    if any(factor.relation.algebra is not MARKOV for factor in plan._tables):
        raise TypeError("finite string belief certification requires Markov factors")
    if any(query._plan.closures for factor in plan._tables for query in factor.queries):
        raise ProductiveEpsilonCycleError(
            "finite string belief certification requires acyclic queries"
        )
    blankets, cells = _blankets(plan, max_conditional_cells)
    slots = sum(len(factor.relation.topology.weight_names) for factor in plan._tables)
    if slots > max_exact_work:
        raise RelationLimitError(
            "finite string beliefs exceed max_exact_work reading weights"
        )

    with _weight_snapshot():
        weights = tuple(factor.relation._weights().clone() for factor in plan._tables)
    if any(values.dtype != torch.float64 for values in weights):
        raise _UnsupportedAccuracyPrecision(
            "finite string belief certification requires float64 weights"
        )
    budget = _RationalBudget(max_exact_bits, max_exact_work)
    decimal = _DirectedDecimal(
        decimal_precision, max_decimal_exponent, max_decimal_work
    )
    tables = tuple(
        (factor.variables, _exact_table(factor, values, budget))
        for factor, values in zip(plan._tables, weights, strict=True)
    )
    result = plan._run_pruned(
        *plan._start(weights),
        beam=beam,
        max_sweeps=max_sweeps,
        tolerance=tolerance,
        damping=damping,
    )
    if result.log_marginals is None:
        raise RelationAccuracyError(
            "finite string beliefs have no returned probability rows"
        )
    references = {}
    conversions = {}
    for name, scores in result.log_marginals.items():
        references[name], conversions[name] = _reference(scores, decimal, budget)

    maximum = defect = _ZERO
    local = {}
    pairs = 0
    for name, neighbors in blankets.items():
        factors = tuple(tables[index] for index, _ in plan._occurrences[name])
        expected, worst, influence, compared = _local_comparison(
            name, neighbors, factors, references, budget
        )
        maximum = budget.maximum(maximum, influence)
        if not budget.less(maximum, _ONE):
            raise RelationAccuracyError(
                "finite string beliefs do not certify Dobrushin contraction"
            )
        defect = budget.maximum(defect, expected)
        local[name] = expected, worst, influence
        pairs += compared
    global_bound = _minimum(
        _ONE, budget.divide(defect, budget.add(_ONE, maximum, subtract=True)), budget
    )
    bounds = {}
    for name, (expected, worst, influence) in local.items():
        mismatch = budget.add(expected, budget.multiply(influence, global_bound))
        tv = budget.add(_minimum(worst, mismatch, budget), conversions[name])
        bounds[name] = _minimum(_ONE, tv, budget)
    return PrunedStringBeliefCertificate(
        result,
        MappingProxyType(bounds),
        maximum,
        cells,
        pairs,
        budget.work,
        budget.bits,
        decimal.work,
    )


__all__ = ["PrunedStringBeliefCertificate", "certify_pruned_string_beliefs"]
