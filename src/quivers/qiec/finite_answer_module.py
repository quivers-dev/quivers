"""Exact answer tables for one checked ranked weighted handler."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import prod

from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.finite_elimination import (
    FiniteAlgebra,
    FiniteAlgebraLawError,
    FiniteAlgebraProof,
    FiniteEliminationStep,
    FiniteEliminationWork,
    FiniteFactor,
    FiniteSourceFactor,
    _algebra_check_count,
    _check_weighted_factor_handlers,
    _checked_bag_area,
    _contract,
    _elimination_steps,
    _evaluate_finite,
    _factor_geometry,
    _IndexedFactor,
    _OperationTable,
    _replace_factors,
    _require_pure_factors,
    _Tables,
    _tables,
    _weighted_chain_bound,
    _weighted_chain_cell,
    _WeightedOperations,
    _WeightedTables,
)
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.laws import (
    FiniteLawCounterexample,
    FiniteLawLimit,
    FiniteLawUnsupported,
    FiniteValue,
    _observed,
    _shape,
    _size,
    _validate_limit,
    _values,
)
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.serialization import dumps
from quivers.qiec.types import TypeExpr


@dataclass(frozen=True, slots=True)
class FiniteAnswerModule:
    """A finite scalar algebra acting on a finite additive answer carrier.

    Parameters
    ----------
    scalar : FiniteAlgebra
        The named scalar operations and their identities.
    addition : ComputationId
        The closed named sum of two answers.
    zero : FiniteValue
        The declared additive identity of the answer carrier.
    action : ComputationId
        The closed named left action of a scalar on an answer.
    """

    scalar: FiniteAlgebra
    addition: ComputationId
    zero: FiniteValue
    action: ComputationId


@dataclass(frozen=True, slots=True)
class FiniteAnswerModuleProof:
    """Exhaustive evidence for the checked operations at both carrier types.

    Parameters
    ----------
    answer_module : FiniteAnswerModule
        The nominal answer operators and declared identity.
    scalar : FiniteAlgebraProof
        The exact scalar law evidence from the same checked module.
    answer_type : TypeExpr
        The common checked argument and result type of answer addition.
    answer_values : int
        The cardinality of the complete answer domain.
    fingerprint : str
        The binding to the module, all operator identities and both carriers' units.
    checks : int
        The combined count of scalar and answer-module entries and comparisons.
    """

    answer_module: FiniteAnswerModule
    scalar: FiniteAlgebraProof
    answer_type: TypeExpr
    answer_values: int
    fingerprint: str
    checks: int


@dataclass(frozen=True, slots=True)
class FiniteWeightedAnswerResult:
    """A complete ranked answer table and separately counted proof and work.

    Parameters
    ----------
    table : FiniteFactor
        The output of each outer argument tuple in positional table order.
    proof : FiniteAnswerModuleProof
        The checked named operators used by the tabulation.
    state_bound : int
        The total preflight bound on reached layer and state pairs, including
        terminal states, across every outer argument tuple.
    state_cells : int
        The number of reached layer and state pairs actually evaluated.
    helper_calls : int
        The checked calls to initialize, weight, advance and finish the chain.
    actions : int
        The scalar-action lookups for its ordered resumption occurrences.
    additions : int
        The answer addition lookups within each weighted clause.
    """

    table: FiniteFactor
    proof: FiniteAnswerModuleProof
    state_bound: int
    state_cells: int
    helper_calls: int
    actions: int
    additions: int


@dataclass(frozen=True, slots=True)
class FiniteAnswerEliminationResult:
    """Elimination with one answer factor and checked scalar weights.

    Parameters
    ----------
    factor : FiniteFactor
        The resulting answer table in the requested axis order.
    proof : FiniteAnswerModuleProof
        The exhaustive proof for the actual scalar and answer operators.
    steps : tuple[FiniteEliminationStep, ...]
        The scheduled buckets, with positions in the current factor list.
        The input order places the distinguished answer after the scalars.
    largest : int
        The largest logical table area, including inputs, bags and output.
    scalar_work : FiniteEliminationWork
        Scalar sums and products across all contractions.
    answer_additions, actions : int
        Answer additions and scalar actions across the mixed contractions.
    """

    factor: FiniteFactor
    proof: FiniteAnswerModuleProof
    steps: tuple[FiniteEliminationStep, ...]
    largest: int
    scalar_work: FiniteEliminationWork
    answer_additions: int
    actions: int


def _prove_answer_operations(
    scalar: _Tables,
    answers: tuple[FiniteValue, ...],
    zero: int,
    add: _OperationTable,
    act: _OperationTable,
) -> None:
    """Check the additive answer monoid and all left-action laws.

    Parameters
    ----------
    scalar : _Tables
        The already checked scalar operations and units.
    answers : tuple[FiniteValue, ...]
        The answer carrier in table order.
    zero : int
        The index of the proposed answer zero.
    add, act : _OperationTable
        The exact answer addition and left action.

    Raises
    ------
    FiniteAlgebraLawError
        If a required equation fails, with its exact heterogeneous assignment.
    """

    def assert_law(
        law: str, arguments: tuple[FiniteValue, ...], left: int, right: int
    ) -> None:
        """Reject unequal results with the concrete checked values.

        Parameters
        ----------
        law : str
            The name of the equality.
        arguments : tuple[FiniteValue, ...]
            Its ordered scalar or answer operands.
        left, right : int
            The two result indices in the answer domain.

        Raises
        ------
        FiniteAlgebraLawError
            If the finite results differ.
        """
        if left != right:
            raise FiniteAlgebraLawError(
                law, FiniteLawCounterexample(arguments, answers[left], answers[right])
            )

    answer_indices = range(len(answers))
    weight_indices = range(len(scalar.values))
    for a in answer_indices:
        arguments = (answers[a],)
        assert_law("left answer zero identity", arguments, add[zero][a], a)
        assert_law("right answer zero identity", arguments, add[a][zero], a)
        assert_law("scalar identity action", arguments, act[scalar.one][a], a)
        assert_law("scalar zero action", arguments, act[scalar.zero][a], zero)
    for k in weight_indices:
        assert_law("action on answer zero", (scalar.values[k],), act[k][zero], zero)
    for a, b in product(answer_indices, repeat=2):
        assert_law(
            "answer commutativity", (answers[a], answers[b]), add[a][b], add[b][a]
        )
    for a, b, c in product(answer_indices, repeat=3):
        assert_law(
            "answer associativity",
            (answers[a], answers[b], answers[c]),
            add[add[a][b]][c],
            add[a][add[b][c]],
        )
    for k, a, b in product(weight_indices, answer_indices, answer_indices):
        assert_law(
            "left action distributes over answer addition",
            (scalar.values[k], answers[a], answers[b]),
            act[k][add[a][b]],
            add[act[k][a]][act[k][b]],
        )

    for k, j, a in product(weight_indices, weight_indices, answer_indices):
        operands = (scalar.values[k], scalar.values[j], answers[a])
        assert_law(
            "left action composition",
            operands,
            act[scalar.multiply[k][j]][a],
            act[k][act[j][a]],
        )
        assert_law(
            "left action distributes over scalar addition",
            operands,
            act[scalar.add[k][j]][a],
            add[act[k][a]][act[j][a]],
        )


def _answer_signature(
    owners: dict[ComputationId, NamedComputation], answer_module: FiniteAnswerModule
) -> _WeightedOperations:
    """Read and verify the two nominal sides of a finite answer declaration.

    Parameters
    ----------
    owners : dict[ComputationId, NamedComputation]
        The checked definitions keyed by source identity.
    answer_module : FiniteAnswerModule
        The explicitly selected scalar algebra, answer sum and action.

    Returns
    -------
    _WeightedOperations
        The exact scalar and answer types and the two handler operators.

    Raises
    ------
    FiniteLawUnsupported
        If a declaration is missing or differs from the required closed type.
    """
    if any(
        identity not in owners
        for identity in (
            answer_module.scalar.addition,
            answer_module.scalar.multiplication,
            answer_module.addition,
            answer_module.action,
        )
    ):
        raise FiniteLawUnsupported("unknown named finite answer-module operator")
    weight_type = owners[answer_module.scalar.addition].type.result
    answer_type = owners[answer_module.addition].type.result
    for identity, arguments, result in (
        (answer_module.scalar.addition, (weight_type, weight_type), weight_type),
        (answer_module.scalar.multiplication, (weight_type, weight_type), weight_type),
        (answer_module.addition, (answer_type, answer_type), answer_type),
        (answer_module.action, (weight_type, answer_type), answer_type),
    ):
        owner = owners[identity]
        if (
            owner.telescope
            or owner.type.effects != EMPTY_ROW
            or tuple(parameter.type for parameter in owner.parameters) != arguments
            or owner.type.result != result
        ):
            raise FiniteLawUnsupported(
                f"finite answer-module operator `{owner.name}` needs its exact closed type"
            )
    return _WeightedOperations(
        weight_type, answer_type, answer_module.addition, answer_module.action
    )


def _answer_tables(
    module: QiecModule,
    owners: dict[ComputationId, NamedComputation],
    answer_module: FiniteAnswerModule,
    signature: _WeightedOperations,
    max_checks: int,
    fuel: int,
) -> tuple[FiniteAnswerModuleProof, _Tables, _WeightedTables]:
    """Prove and index both carriers' operators within the combined budget.

    Parameters
    ----------
    module : QiecModule
        The validated module containing every named operator.
    owners : dict[ComputationId, NamedComputation]
        The exact named definitions in that module.
    answer_module : FiniteAnswerModule
        The nominal operator and unit declaration.
    signature : _WeightedOperations
        The independently checked signature of the declaration.
    max_checks : int
        The combined table-entry and equality-check limit.
    fuel : int
        The step limit for each checked call.

    Returns
    -------
    tuple[FiniteAnswerModuleProof, _Tables, _WeightedTables]
        Exact law evidence and the typed scalar and answer tables.

    Raises
    ------
    FiniteLawLimit
        If the proof or any operator evaluation exceeds its bound.
    FiniteAlgebraLawError
        If a scalar or answer-module law fails.
    """
    weight_shape = _shape(signature.weight_type)
    answer_shape = _shape(signature.answer_type)
    k, a = _size(weight_shape), _size(answer_shape)
    checks = a**3 + 2 * a**2 + 4 * a + k + k * a + 2 * k**2 * a + k * a**2
    total_checks = _algebra_check_count(k) + checks
    if total_checks > max_checks:
        raise FiniteLawLimit(
            f"finite answer-module proof needs {total_checks} checks, exceeding {max_checks}"
        )
    answer_zero = _observed(answer_shape, answer_module.zero)
    _require_pure_factors(
        (
            owners[answer_module.scalar.addition],
            owners[answer_module.scalar.multiplication],
            owners[signature.addition],
            owners[signature.action],
        ),
        owners,
        require_acyclic=True,
    )
    scalar = _tables(module, answer_module.scalar, max_checks - checks, fuel)
    answers = _values(answer_shape)
    answer_indices = {value: i for i, value in enumerate(answers)}
    zero = answer_indices[answer_zero]

    def entries(
        operator: ComputationId, left: tuple[FiniteValue, ...]
    ) -> _OperationTable:
        """Evaluate the named operation on ordered heterogeneous pairs.

        Parameters
        ----------
        operator : ComputationId
            The exact bound operation identity.
        left : tuple[FiniteValue, ...]
            The finite carrier of the first argument.

        Returns
        -------
        _OperationTable
            The indexed answers for all operand pairs.
        """
        name = owners[operator].name
        return tuple(
            tuple(
                answer_indices[
                    _evaluate_finite(module, name, (u, v), answer_shape, fuel)
                ]
                for v in answers
            )
            for u in left
        )

    add = entries(signature.addition, answers)
    act = entries(signature.action, scalar.values)
    _prove_answer_operations(scalar, answers, zero, add, act)
    proof = FiniteAnswerModuleProof(
        answer_module,
        scalar.proof,
        signature.answer_type,
        a,
        sha256(
            dumps(
                (
                    "finite-answer-module-v1",
                    scalar.proof.fingerprint,
                    answer_module.addition,
                    answer_module.zero,
                    answer_module.action,
                )
            ).encode("utf-8")
        ).hexdigest(),
        total_checks,
    )
    return (
        proof,
        scalar,
        _WeightedTables(
            weight_shape,
            answer_shape,
            {value: i for i, value in enumerate(scalar.values)},
            answer_indices,
            answers,
            add,
            act,
        ),
    )


def tabulate_ranked_weighted_answers(
    module: QiecModule,
    answer_module: FiniteAnswerModule,
    factor: FiniteSourceFactor,
    *,
    max_checks: int = 65_536,
    max_source_cells: int = 65_536,
    max_weighted_state_cells: int = 65_536,
    fuel: int = 65_536,
) -> FiniteWeightedAnswerResult:
    """Tabulate a ranked weighted handler with a checked finite answer module.

    The computation directly installs one authored weighted clause. Its
    exact left action and answer sum match the operators in the declaration.
    Ordinary helpers have closed acyclic pure call graphs. The guarded
    recursive callee starts at a fixed nonnegative literal rank and may
    inspect the outer arguments, current finite state and current response
    through the checked helper calls. Tabulation preserves the branch
    occurrence order and shares equal suffix states at each layer. It
    returns the finite answer for every input and discards dynamic request
    and shot traces. An answer multiplication is unnecessary.

    Parameters
    ----------
    module : QiecModule
        The original checked source and its nominal definitions.
    answer_module : FiniteAnswerModule
        The declared scalar semiring and its left action on the answers.
    factor : FiniteSourceFactor
        The ranked entry and its positional finite argument axis names.
    max_checks : int
        The combined bound on operator table entries and law comparisons.
    max_source_cells : int
        The bound on the size of the returned table.
    max_weighted_state_cells : int
        The total logical state-cell bound, including terminal cells and
        every input point. Tuple representations and evaluator fuel have
        separate costs.
    fuel : int
        The evaluation step limit for each individual checked call.

    Returns
    -------
    FiniteWeightedAnswerResult
        The exact answer table, law evidence and measured tabulation work.

    Raises
    ------
    ValueError
        If the axis names, axis count or limits are invalid.
    FiniteLawUnsupported
        If the clause, scope, operators or types are outside the fragment.
    FiniteLawLimit
        If the proof, output, state bound or an evaluation exceeds its limit.
    FiniteAlgebraLawError
        If any required equation fails on a finite assignment.
    """
    _validate_limit("max_checks", max_checks)
    _validate_limit("max_source_cells", max_source_cells)
    _validate_limit("max_weighted_state_cells", max_weighted_state_cells)
    _validate_limit("fuel", fuel)
    registry = validate_module(module)
    owners = {item.id: item for item in module.computations}
    signature = _answer_signature(owners, answer_module)
    owner = owners.get(factor.computation)
    if owner is None or owner.type.result != signature.answer_type:
        raise FiniteLawUnsupported(
            "ranked weighted answer tabulation needs a named factor at the exact answer type"
        )
    if len(factor.axes) != len(owner.parameters):
        raise ValueError(f"source factor `{owner.name}` needs one axis per parameter")
    shapes = tuple(_shape(parameter.type) for parameter in owner.parameters)
    extents = {
        axis: _size(shape) for axis, shape in zip(factor.axes, shapes, strict=True)
    }
    _, (source_cells,) = _factor_geometry((factor.axes,), factor.axes, extents)
    if source_cells > max_source_cells:
        raise FiniteLawLimit(
            f"weighted answer table needs {source_cells} source cells, exceeding {max_source_cells}"
        )
    _, chains = _check_weighted_factor_handlers(
        (owner,), owners, registry, signature, ranked_only=True
    )
    chain = chains.get(owner.id)
    if chain is None:
        raise FiniteLawUnsupported(
            "weighted answer tabulation requires a literal-rank source tail call"
        )
    per_point, exact = _weighted_chain_bound(chain, max_weighted_state_cells)
    bound = per_point * source_cells
    if bound > max_weighted_state_cells:
        qualifier = "" if exact else "at least "
        raise FiniteLawLimit(
            f"weighted answers need a bound of {qualifier}{bound} state cells, "
            f"exceeding {max_weighted_state_cells}"
        )
    proof, _, tables = _answer_tables(
        module, owners, answer_module, signature, max_checks, fuel
    )
    values: list[FiniteValue] = []
    state_cells = helper_calls = actions = additions = 0
    for point in product(*(_values(shape) for shape in shapes)):
        value, cells, calls, work = _weighted_chain_cell(
            module, owners, chain, point, tables, fuel
        )
        values.append(value)
        state_cells += cells
        helper_calls += calls
        actions += work.multiplications
        additions += work.additions
    return FiniteWeightedAnswerResult(
        FiniteFactor(factor.axes, tuple(values)),
        proof,
        bound,
        state_cells,
        helper_calls,
        actions,
        additions,
    )


def _contract_answer(
    scalar: _Tables,
    tables: _WeightedTables,
    zero: int,
    factors: tuple[_IndexedFactor, ...],
    answer: _IndexedFactor,
    output: tuple[str, ...],
    summed: tuple[str, ...],
    extents: Mapping[str, int],
) -> tuple[_IndexedFactor, int]:
    """Sum scalar products acting on the single answer in a mixed bucket.

    Parameters
    ----------
    scalar : _Tables
        The proved scalar semiring.
    tables : _WeightedTables
        The proved left action and answer addition.
    zero : int
        The index of the checked answer zero.
    factors : tuple[_IndexedFactor, ...]
        The selected scalar factors in positional order.
    answer : _IndexedFactor
        The only answer factor in this bucket.
    output : tuple[str, ...]
        The axes retained by this operation.
    summed : tuple[str, ...]
        The axes removed by this operation.
    extents : Mapping[str, int]
        The exact sizes of all axes.

    Returns
    -------
    tuple[_IndexedFactor, int]
        The answer table and the number of visited assignments.
    """
    if any(extents[axis] == 0 for axis in output):
        return _IndexedFactor(output, ()), 0
    cells = []
    assignments = 0
    for selected in product(*(range(extents[axis]) for axis in output)):
        coordinates = dict(zip(output, selected, strict=True))
        total = zero
        for assignment in product(*(range(extents[axis]) for axis in summed)):
            coordinates.update(zip(summed, assignment, strict=True))
            weight = scalar.one
            for factor in factors:
                weight = scalar.multiply[weight][factor.at(coordinates, extents)]
            term = tables.act[weight][answer.at(coordinates, extents)]
            total = tables.add[total][term]
            assignments += 1
        cells.append(total)
    return _IndexedFactor(output, tuple(cells)), assignments


def eliminate_finite_answer_module(
    module: QiecModule,
    answer_module: FiniteAnswerModule,
    scalar_factors: tuple[FiniteFactor, ...],
    answer_factor: FiniteFactor,
    output: tuple[str, ...],
    extents: Mapping[str, int],
    *,
    permute: bool = True,
    max_checks: int = 65_536,
    max_cells: int = 65_536,
    fuel: int = 65_536,
) -> FiniteAnswerEliminationResult:
    """Sum a scalar product acting on one distinguished finite answer.

    Each assignment contributes its scalar factors' product acting on
    its answer cell. With ``permute=True``, proved scalar commutativity
    allows noncontiguous buckets. With ``permute=False``, each bucket takes
    a contiguous interval in written order. The rightmost factor carries
    the answer, so a mixed interval replaces a suffix and leaves the new
    answer factor rightmost. The last axis of each table varies fastest.

    Parameters
    ----------
    module : QiecModule
        The checked source containing the named operators.
    answer_module : FiniteAnswerModule
        The scalar and answer operations and their declared identities.
    scalar_factors : tuple[FiniteFactor, ...]
        Zero or more tables of scalar entries.
    answer_factor : FiniteFactor
        The distinguished table in the answer carrier.
    output : tuple[str, ...]
        The distinct retained axes in result order, possibly empty.
    extents : Mapping[str, int]
        Nonnegative cardinality of each axis occurring in the input tables.
    permute : bool
        Permit noncontiguous buckets only with proved scalar commutativity.
        False chooses ordered intervals for every admitted scalar algebra.
    max_checks : int
        Bound on operator entries and comparisons in the finite proof.
    max_cells : int
        Bound on any one input, intermediate bag or table, or output.
        The selected schedule is checked before evaluating the operators.
    fuel : int
        The evaluation step limit for each checked operator call.

    Returns
    -------
    FiniteAnswerEliminationResult
        The exact answer table, proved laws, schedule and lookup counts.

    Raises
    ------
    ValueError
        If the axes, extents, cell counts or limits are invalid.
    FiniteLawUnsupported
        If a factor value fails its carrier check or scalar products
        may depend on order while ``permute=True``.
    FiniteLawLimit
        If the finite proof, one table or an operator call exceeds its bound.
    FiniteAlgebraLawError
        If a required scalar or answer-module law fails.
    """
    _validate_limit("max_checks", max_checks)
    _validate_limit("max_cells", max_cells)
    _validate_limit("fuel", fuel)
    factors = (*scalar_factors, answer_factor)
    scopes = tuple(factor.axes for factor in factors)
    axes, sizes = _factor_geometry(scopes, output, extents)
    if any(
        len(factor.cells) != size for factor, size in zip(factors, sizes, strict=True)
    ):
        raise ValueError("finite factor cells do not match their axis extents")
    initial = max((*sizes, prod(extents[axis] for axis in output)))
    if initial > max_cells:
        raise FiniteLawLimit(
            f"finite table needs {initial} cells, exceeding {max_cells}"
        )
    steps = _elimination_steps(scopes, output, axes, extents, permute=permute)
    largest = _checked_bag_area(initial, steps, extents, max_cells)
    validate_module(module)
    owners = {item.id: item for item in module.computations}
    signature = _answer_signature(owners, answer_module)
    proof, scalar, tables = _answer_tables(
        module, owners, answer_module, signature, max_checks, fuel
    )
    if permute and proof.scalar.noncommutative is not None:
        raise FiniteLawUnsupported(
            "finite answer elimination requires commutative scalar multiplication"
        )
    active = [
        _IndexedFactor(
            factor.axes,
            tuple(
                tables.weight_indices[_observed(tables.weight_shape, cell)]
                for cell in factor.cells
            ),
        )
        for factor in scalar_factors
    ]
    answer = _IndexedFactor(
        answer_factor.axes,
        tuple(
            tables.answer_indices[_observed(tables.answer_shape, cell)]
            for cell in answer_factor.cells
        ),
    )
    active.append(answer)
    zero = tables.answer_indices[_observed(tables.answer_shape, answer_module.zero)]
    scalar_additions = scalar_products = answer_terms = 0
    for step in steps:
        selected = tuple(active[index] for index in step.positions)
        kept = tuple(axis for axis in step.bag if axis != step.variable)
        if any(factor is answer for factor in selected):
            weights = tuple(factor for factor in selected if factor is not answer)
            answer, assignments = _contract_answer(
                scalar, tables, zero, weights, answer, kept, (step.variable,), extents
            )
            result = answer
            scalar_products += len(weights) * assignments
            answer_terms += assignments
        else:
            result, work = _contract(scalar, selected, kept, (step.variable,), extents)
            scalar_additions += work.additions
            scalar_products += work.multiplications
        _replace_factors(active, step.positions, result)
    weights = tuple(factor for factor in active if factor is not answer)
    result, assignments = _contract_answer(
        scalar, tables, zero, weights, answer, output, (), extents
    )
    scalar_products += len(weights) * assignments
    answer_terms += assignments
    return FiniteAnswerEliminationResult(
        FiniteFactor(
            output, tuple(tables.answer_values[index] for index in result.cells)
        ),
        proof,
        steps,
        largest,
        FiniteEliminationWork(scalar_additions, scalar_products),
        answer_terms,
        answer_terms,
    )


__all__ = [
    "FiniteAnswerEliminationResult",
    "FiniteAnswerModule",
    "FiniteAnswerModuleProof",
    "FiniteWeightedAnswerResult",
    "eliminate_finite_answer_module",
    "tabulate_ranked_weighted_answers",
]
