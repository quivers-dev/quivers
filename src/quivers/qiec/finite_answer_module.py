"""Exact answer tables for one checked ranked weighted handler."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product

from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.finite_elimination import (
    FiniteAlgebra,
    FiniteAlgebraLawError,
    FiniteAlgebraProof,
    FiniteFactor,
    FiniteSourceFactor,
    _algebra_check_count,
    _check_weighted_factor_handlers,
    _evaluate_finite,
    _factor_geometry,
    _OperationTable,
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
) -> tuple[FiniteAnswerModuleProof, _WeightedTables]:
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
    tuple[FiniteAnswerModuleProof, _WeightedTables]
        Exact law evidence and the typed tables for suffix evaluation.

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
    return proof, _WeightedTables(
        weight_shape,
        answer_shape,
        {value: i for i, value in enumerate(scalar.values)},
        answer_indices,
        answers,
        add,
        act,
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
    proof, tables = _answer_tables(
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


__all__ = [
    "FiniteAnswerModule",
    "FiniteAnswerModuleProof",
    "FiniteWeightedAnswerResult",
    "tabulate_ranked_weighted_answers",
]
