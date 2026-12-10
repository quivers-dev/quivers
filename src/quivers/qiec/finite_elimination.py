"""Exact elimination of finite factor tables with checked QIEC operators."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
from itertools import product
from math import prod

from quivers.core.elimination import elimination_order
from quivers.qiec.builtins import BUILTIN_EFFECTS
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.discharge import DischargeObstacle, discharge_computation
from quivers.qiec.effect_law_schema import _module_digest
from quivers.qiec.effects import (
    EMPTY_ROW,
    EffectRequest,
    HandlerDef,
    ResumptionGrade,
)
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.execution import ExecutionFailure, run_named
from quivers.qiec.handler_carriers import classify_handler_carrier
from quivers.qiec.identifiers import (
    ComputationId,
    EffectInstanceId,
    HandlerId,
    OperationId,
    SiteId,
)
from quivers.qiec.laws import (
    FiniteLawCounterexample,
    FiniteLawLimit,
    FiniteLawUnsupported,
    FiniteValue,
    _Shape,
    _check_body,
    _check_reachable,
    _observed,
    _shape,
    _size,
    _validate_limit,
    _values,
)
from quivers.qiec.module import (
    NamedComputation,
    QiecModule,
    _children,
    called_computations,
    validate_module,
)
from quivers.qiec.numbers import host_value
from quivers.qiec.primitives import primitive
from quivers.qiec.serialization import dumps
from quivers.qiec.terms import (
    Bind,
    Call,
    Computation,
    Handle,
    If,
    LiteralValue,
    Local,
    NewInstance,
    Perform,
    PrimitiveApplication,
    Resume,
    Return,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, INT, TypeExpr

type _OperationTable = tuple[tuple[int, ...], ...]
type _WeightedLayer = tuple[tuple[ComputationId, ...], ComputationId]


@dataclass(frozen=True, slots=True)
class _WeightedOperations:
    """The two closed carriers and nominal clause operators.

    Parameters
    ----------
    weight_type, answer_type : TypeExpr
        The checked scalar and handler answer types.
    addition, action : ComputationId
        The exact answer sum and left scalar action.
    """

    weight_type: TypeExpr
    answer_type: TypeExpr
    addition: ComputationId
    action: ComputationId


@dataclass(frozen=True, slots=True)
class _WeightedTables:
    """The typed evaluator lookups for weighted suffixes.

    Parameters
    ----------
    weight_shape, answer_shape : _Shape
        The shapes of the evaluated weight and answer values.
    weight_indices, answer_indices : Mapping[FiniteValue, int]
        Index assignments in the two finite domains.
    answer_values : tuple[FiniteValue, ...]
        The inverse index assignment for completed answers.
    add, act : _OperationTable
        Answer addition and the ordered scalar action.
    """

    weight_shape: _Shape
    answer_shape: _Shape
    weight_indices: Mapping[FiniteValue, int]
    answer_indices: Mapping[FiniteValue, int]
    answer_values: tuple[FiniteValue, ...]
    add: _OperationTable
    act: _OperationTable


@dataclass(frozen=True, slots=True)
class _WeightedClause:
    """The checked operation and its ordered, closed response occurrences.

    Parameters
    ----------
    operation : OperationId
        The exact nominal operation the handler owns.
    response_type : TypeExpr
        The operation's closed finite result type.
    responses : tuple[tuple[Value, FiniteValue], ...]
        Each source literal and its host value, in written order.
    answer_binders : tuple of Local
        The distinct binders that receive the ordered resumed answers.
    postlude : Computation
        The actual checked actions and left-associated additions.
    resume_sites : tuple[SiteId, ...]
        The source sites in shot order when address evidence is requested.
    """

    operation: OperationId
    response_type: TypeExpr
    responses: tuple[tuple[Value, FiniteValue], ...]
    answer_binders: tuple[Local, ...]
    postlude: Computation
    resume_sites: tuple[SiteId, ...] = ()


@dataclass(frozen=True, slots=True)
class FiniteAlgebra:
    """The declared binary operations and identities of a finite algebra.

    Parameters
    ----------
    addition : ComputationId
        The closed named binary sum.
    multiplication : ComputationId
        The closed named binary product.
    zero : FiniteValue
        The declared additive identity and product annihilator.
    one : FiniteValue
        The declared multiplicative identity.
    """

    addition: ComputationId
    multiplication: ComputationId
    zero: FiniteValue
    one: FiniteValue


class FiniteAlgebraLawError(ValueError):
    """A required law fails on a concrete tuple of carrier values.

    Parameters
    ----------
    law : str
        The name of the failed law.
    counterexample : FiniteLawCounterexample
        The arguments and the two exact unequal results.
    """

    def __init__(self, law: str, counterexample: FiniteLawCounterexample) -> None:
        super().__init__(f"{law} fails at {counterexample.arguments!r}")
        self.law = law
        self.counterexample = counterexample


@dataclass(frozen=True, slots=True)
class FiniteAlgebraProof:
    """Evidence from exhaustive tables for the actual checked operators.

    Parameters
    ----------
    algebra : FiniteAlgebra
        The nominal subject and its checked identities.
    carrier : TypeExpr
        The common finite QIEC type at every argument and result.
    fingerprint : str
        A binding to the checked source and exact named algebra.
    values : int
        The size of the complete finite carrier.
    checks : int
        The number of operator table entries and equality checks.
    noncommutative : FiniteLawCounterexample or None
        An exact witness if the product cannot be permuted.
    """

    algebra: FiniteAlgebra
    carrier: TypeExpr
    fingerprint: str
    values: int
    checks: int
    noncommutative: FiniteLawCounterexample | None


@dataclass(frozen=True, slots=True)
class FiniteBaseChange:
    """A named QIEC map from the input algebra to another finite algebra.

    Parameters
    ----------
    target : FiniteAlgebra
        The algebra in which to contract the mapped factors.
    mapping : ComputationId
        A closed unary computation from the source to the target carrier.
    """

    target: FiniteAlgebra
    mapping: ComputationId


@dataclass(frozen=True, slots=True)
class FiniteBaseChangeProof:
    """Evidence that a checked map preserves both operations and units.

    Parameters
    ----------
    source : FiniteAlgebraProof
        The input algebra and its binding to the checked module.
    target : FiniteAlgebraProof
        The algebra used for elimination in that same module.
    mapping : ComputationId
        The checked nominal unary computation in the module.
    checks : int
        The combined number of table entries and equality checks.
    """

    source: FiniteAlgebraProof
    target: FiniteAlgebraProof
    mapping: ComputationId
    checks: int


@dataclass(frozen=True, slots=True)
class FiniteFactor:
    """A finite table in its written axis order.

    Parameters
    ----------
    axes : tuple[str, ...]
        The table's distinct axes, with the last axis varying fastest.
    cells : tuple[FiniteValue, ...]
        The table entries in that order.
    """

    axes: tuple[str, ...]
    cells: tuple[FiniteValue, ...]


@dataclass(frozen=True, slots=True)
class FiniteSourceFactor:
    """One finite factor supplied by a checked named computation.

    Parameters
    ----------
    axes : tuple[str, ...]
        One distinct axis per parameter, in the computation's parameter order.
    computation : ComputationId
        The source computation evaluated for each assignment.
    """

    axes: tuple[str, ...]
    computation: ComputationId


@dataclass(frozen=True, slots=True)
class FiniteEliminationStep:
    """One exact sum of an ordered product of factor tables.

    Parameters
    ----------
    variable : str
        The variable summed out at the step.
    positions : tuple[int, ...]
        Zero-based positions in the current ordered list of factors.
    bag : tuple[str, ...]
        The full axis set of the joined factors, in table order.
    cells : int
        The number of assignments in that bag.
    """

    variable: str
    positions: tuple[int, ...]
    bag: tuple[str, ...]
    cells: int


@dataclass(frozen=True, slots=True)
class FiniteEliminationWork:
    """The executed operations on cells of the checked answer algebra.

    Parameters
    ----------
    additions : int
        Sum-table lookups during contraction.
    multiplications : int
        Product-table lookups during contraction.
    """

    additions: int
    multiplications: int


@dataclass(frozen=True, slots=True)
class FiniteEliminationResult:
    """The contracted factor, its exact algebra, and the chosen elimination.

    Parameters
    ----------
    factor : FiniteFactor
        The value indexed in the requested output order.
    proof : FiniteAlgebraProof
        The fresh proof used to permit elimination for the actual operators.
    steps : tuple[FiniteEliminationStep, ...]
        The finite sums and the product positions they cover.
    largest : int
        The largest number of assignments in an input, intermediate bag or factor,
        or output.
    base_change : FiniteBaseChangeProof or None
        The proved map when the input was contracted in a different algebra.
    work : FiniteEliminationWork
        The counted table lookups performed by the contractions.
    """

    factor: FiniteFactor
    proof: FiniteAlgebraProof
    steps: tuple[FiniteEliminationStep, ...]
    largest: int
    base_change: FiniteBaseChangeProof | None = None
    work: FiniteEliminationWork = FiniteEliminationWork(0, 0)


@dataclass(frozen=True, slots=True)
class FiniteSourceEliminationResult:
    """A contraction with its independently counted source evaluation work.

    Parameters
    ----------
    result : FiniteEliminationResult
        The finite contraction and the counts of its operator table lookups.
    source_evaluations : int
        The number of top-level factor evaluations, one per factor cell.
        Operator proof evaluations and calls within each factor are separate.
    discharged_computations : tuple[ComputationId, ...]
        Reachable computation bodies discharged before tabulation, in module
        order, with their original nominal identities. The contraction observes
        their returned values, including any coefficients in the carrier.
    weighted_chain_computations : tuple[ComputationId, ...]
        The nominal factors tabulated by finite-state suffix evaluation, in
        module order.
    weighted_chain_state_cells : int
        The evaluated pairs of layer and state across weighted factor cells,
        including terminal states.
    weighted_chain_helper_calls : int
        The initial, weight, transition, and terminal calls in those cells.
    weighted_chain_work : FiniteEliminationWork
        The sum and product lookups in the weighted chains, before contraction.
    """

    result: FiniteEliminationResult
    source_evaluations: int
    discharged_computations: tuple[ComputationId, ...] = ()
    weighted_chain_computations: tuple[ComputationId, ...] = ()
    weighted_chain_state_cells: int = 0
    weighted_chain_helper_calls: int = 0
    weighted_chain_work: FiniteEliminationWork = FiniteEliminationWork(0, 0)


@dataclass(frozen=True, slots=True)
class RankedWeightedAddressEvidence:
    """The static request and ordered shots of a checked ranked source factor.

    For one ordinary native invocation, the projected requests have this
    static site and every word of shot ordinals shorter than the rank. Each
    request takes every shot in clause order, giving a depth-first traversal.
    A shot at the final layer has no child request. This is a source check
    for the static site and shot path. Dynamic frames and derivatives have
    separate execution contracts.

    Parameters
    ----------
    source_digest : str
        The digest of the exact canonical checked module.
    computation, callee : ComputationId
        The closed factor entry and the ranked declaration it handles.
    handler : HandlerId
        The authored handler of the weighted operation.
    instance : EffectInstanceId
        The exact lexical installation instance.
    operation : OperationId
        The installed operation at the one written request.
    request_site : SiteId
        The static source identity of that request.
    resume_sites : tuple[SiteId, ...]
        Written Resume sites in order, indexed by zero-based shot ordinal.
    rank : int
        The checked initial nonnegative literal rank.
    """

    source_digest: str
    computation: ComputationId
    callee: ComputationId
    handler: HandlerId
    instance: EffectInstanceId
    operation: OperationId
    request_site: SiteId
    resume_sites: tuple[SiteId, ...]
    rank: int


@dataclass(frozen=True, slots=True)
class _Tables:
    """The finite operation tables and the proof over their entries.

    Parameters
    ----------
    proof : FiniteAlgebraProof
        The exact evidence assembled from these operators.
    values : tuple[FiniteValue, ...]
        The carrier in deterministic lexical order.
    zero : int
        The table index of the additive identity.
    one : int
        The table index of the multiplicative identity.
    add : _OperationTable
        The sum indexed by left and right operands.
    multiply : _OperationTable
        The product indexed by left and right operands.
    """

    proof: FiniteAlgebraProof
    values: tuple[FiniteValue, ...]
    zero: int
    one: int
    add: _OperationTable
    multiply: _OperationTable


@dataclass(frozen=True, slots=True)
class _WeightedChain:
    """The helpers of one checked finite-state factor.

    Parameters
    ----------
    initial : ComputationId
        The pure initializer of the state for one outer input.
    state_shape : _Shape
        The finite shape of the one checked state type threaded through the chain.
    layers : tuple[_WeightedLayer, ...]
        The ordered weight and state update helpers for each written layer.
    terminal : ComputationId
        The pure final value from the outer input and the final state.
    repetitions : int
        One for a straight-line chain, or the proved starting rank for a
        single repeated layer. The counted schedule stays implicit.
    responses : tuple[FiniteValue, ...]
        The ordered response at each edge position, with multiplicity.
    address_evidence : RankedWeightedAddressEvidence or None
        Optional static address projection for a checked ranked entry.
    """

    initial: ComputationId
    state_shape: _Shape
    layers: tuple[_WeightedLayer, ...]
    terminal: ComputationId
    repetitions: int = 1
    responses: tuple[FiniteValue, ...] = (False, True)
    address_evidence: RankedWeightedAddressEvidence | None = None


def _law_witness(
    values: tuple[FiniteValue, ...],
    arguments: tuple[int, ...],
    left: int,
    right: int,
) -> FiniteLawCounterexample:
    """Decode a table inequality in its exact carrier values.

    Parameters
    ----------
    values : tuple[FiniteValue, ...]
        The ordered finite carrier.
    arguments : tuple[int, ...]
        Table indices of the witnesses.
    left : int
        Index of the law's left answer.
    right : int
        Index of the law's right answer.

    Returns
    -------
    FiniteLawCounterexample
        The failing assignment and its two answers.
    """
    return FiniteLawCounterexample(
        tuple(values[index] for index in arguments), values[left], values[right]
    )


def _prove(
    values: tuple[FiniteValue, ...],
    zero: int,
    one: int,
    add: _OperationTable,
    multiply: _OperationTable,
) -> FiniteLawCounterexample | None:
    """Check the two monoids, two distributive laws, and zero exactly.

    Parameters
    ----------
    values : tuple[FiniteValue, ...]
        The full finite domain.
    zero, one : int
        The proposed identity indices.
    add, multiply : _OperationTable
        The two closed operator tables.

    Returns
    -------
    FiniteLawCounterexample or None
        The first failed product swap, if one exists.

    Raises
    ------
    FiniteAlgebraLawError
        If a law required by an ordered elimination fails.
    """
    domain = range(len(values))
    noncommutative = None

    def assert_law(law: str, arguments: tuple[int, ...], left: int, right: int) -> None:
        """Reject a failed equality with its decoded witness.

        Parameters
        ----------
        law : str
            The equality being checked.
        arguments : tuple[int, ...]
            The indices of the law variables.
        left, right : int
            The result indices of its sides.

        Raises
        ------
        FiniteAlgebraLawError
            If the sides are unequal in the finite carrier.
        """
        if left != right:
            raise FiniteAlgebraLawError(
                law, _law_witness(values, arguments, left, right)
            )

    for a in domain:
        assert_law("left additive identity", (a,), add[zero][a], a)
        assert_law("right additive identity", (a,), add[a][zero], a)
        assert_law("left multiplicative identity", (a,), multiply[one][a], a)
        assert_law("right multiplicative identity", (a,), multiply[a][one], a)
        assert_law("left zero annihilation", (a,), multiply[zero][a], zero)
        assert_law("right zero annihilation", (a,), multiply[a][zero], zero)
    for a, b in product(domain, repeat=2):
        assert_law("additive commutativity", (a, b), add[a][b], add[b][a])
        differs = multiply[a][b] != multiply[b][a]
        if differs and noncommutative is None:
            noncommutative = _law_witness(
                values, (a, b), multiply[a][b], multiply[b][a]
            )
    for a, b, c in product(domain, repeat=3):
        assignment = a, b, c
        assert_law(
            "additive associativity",
            assignment,
            add[add[a][b]][c],
            add[a][add[b][c]],
        )
        assert_law(
            "multiplicative associativity",
            assignment,
            multiply[multiply[a][b]][c],
            multiply[a][multiply[b][c]],
        )
        assert_law(
            "left distributivity",
            assignment,
            multiply[a][add[b][c]],
            add[multiply[a][b]][multiply[a][c]],
        )
        assert_law(
            "right distributivity",
            assignment,
            multiply[add[a][b]][c],
            add[multiply[a][c]][multiply[b][c]],
        )
    return noncommutative


def _algebra_check_count(values: int) -> int:
    """Count finite algebra table entries and equality checks.

    Parameters
    ----------
    values : int
        The cardinality of the scalar carrier.

    Returns
    -------
    int
        The complete check count, including the product swap comparison.
    """
    return 4 * values**3 + 4 * values**2 + 6 * values


def _tables(
    module: QiecModule, algebra: FiniteAlgebra, max_checks: int, fuel: int
) -> _Tables:
    """Read every operator entry from the bound checked implementation.

    Parameters
    ----------
    module : QiecModule
        The module declaring the exact operators to call.
    algebra : FiniteAlgebra
        Their identities and the two individual units.
    max_checks : int
        The upper bound on the complete finite proof.
    fuel : int
        The evaluation step limit for each operator table entry.

    Returns
    -------
    _Tables
        The actual finite operations and their exhaustive law evidence.

    Raises
    ------
    FiniteLawUnsupported
        If an operator or unit is outside the closed finite domain.
    FiniteLawLimit
        If the proof or an operator evaluation exceeds its bound.
    """
    _validate_limit("max_checks", max_checks)
    _validate_limit("fuel", fuel)
    validate_module(module)
    owners = {item.id: item for item in module.computations}
    if algebra.addition not in owners or algebra.multiplication not in owners:
        raise FiniteLawUnsupported("unknown finite algebra operator")
    add, multiply = owners[algebra.addition], owners[algebra.multiplication]
    carrier = add.type.result
    for operator in (add, multiply):
        if (
            operator.type.effects != EMPTY_ROW
            or operator.type.result != carrier
            or tuple(parameter.type for parameter in operator.parameters)
            != (carrier, carrier)
        ):
            raise FiniteLawUnsupported(
                "finite algebra operators need the same closed binary type"
            )
    shape = _shape(carrier)
    count = _size(shape)
    checks = _algebra_check_count(count)
    if checks > max_checks:
        raise FiniteLawLimit(
            f"finite algebra needs {checks} checks, exceeding {max_checks}"
        )
    _check_reachable(module, add, multiply)
    values = _values(shape)
    indices = {value: position for position, value in enumerate(values)}
    zero = indices[_observed(shape, algebra.zero)]
    one = indices[_observed(shape, algebra.one)]

    def operation(name: str) -> _OperationTable:
        """Evaluate one closed operator on all ordered input pairs.

        Parameters
        ----------
        name : str
            The checked computation's name.

        Returns
        -------
        _OperationTable
            The two-dimensional table of exact result indices.
        """

        def at(left: FiniteValue, right: FiniteValue) -> int:
            """Read a single operator result in the finite carrier.

            Parameters
            ----------
            left, right : FiniteValue
                The operands in written order.

            Returns
            -------
            int
                The exact result's index.

            Raises
            ------
            FiniteLawLimit
                If the operator does not finish within the fuel bound.
            """
            return indices[_evaluate_finite(module, name, (left, right), shape, fuel)]

        return tuple(tuple(at(left, right) for right in values) for left in values)

    additions = operation(add.name)
    multiplications = operation(multiply.name)
    noncommutative = _prove(values, zero, one, additions, multiplications)
    fingerprint = sha256(
        dumps(
            (
                "finite-elimination-v1",
                module,
                algebra.addition,
                algebra.multiplication,
                algebra.zero,
                algebra.one,
            )
        ).encode("utf-8")
    ).hexdigest()
    proof = FiniteAlgebraProof(
        algebra, carrier, fingerprint, count, checks, noncommutative
    )
    return _Tables(proof, values, zero, one, additions, multiplications)


def _evaluate_finite(
    module: QiecModule,
    name: str,
    arguments: tuple[FiniteValue, ...],
    shape: _Shape,
    fuel: int,
) -> FiniteValue:
    """Call one checked finite operation and check its exact result carrier.

    Parameters
    ----------
    module : QiecModule
        The checked operator module.
    name : str
        Name of the computation to evaluate.
    arguments : tuple[FiniteValue, ...]
        The exact arguments in source order.
    shape : _Shape
        The shape of the expected finite result.
    fuel : int
        Step limit for this call.

    Returns
    -------
    FiniteValue
        The checked host representation of the result.

    Raises
    ------
    FiniteLawLimit
        If the computation exhausts its fuel.
    """
    try:
        answer = run_named(
            module,
            name,
            arguments,
            runtime=computation_runtime(module, name),
            fuel=fuel,
            record_trace=False,
        )
    except ExecutionFailure as error:
        if error.diagnostic.code == "qiec-run-fuel":
            raise FiniteLawLimit(
                f"fuel exhausted for {name!r} at {arguments!r}"
            ) from error
        raise
    return _observed(shape, host_value(answer.value))


def _prove_base_change(
    module: QiecModule,
    source: _Tables,
    target: _Tables,
    mapping_id: ComputationId,
    fuel: int,
) -> tuple[int, ...]:
    """Read a checked map and prove both binary laws and both identities.

    Parameters
    ----------
    module : QiecModule
        The checked module supplying all three sets of operations.
    source, target : _Tables
        The already proved input and output algebras.
    mapping_id : ComputationId
        The nominal unary computation to check.
    fuel : int
        The step limit for evaluating a map entry.

    Returns
    -------
    tuple[int, ...]
        Target indices in the source carrier's order.

    Raises
    ------
    FiniteLawUnsupported
        If the mapping does not have a supported signature or body.
    FiniteAlgebraLawError
        If a homomorphism law fails, with its exact values.
    """
    mapping = next(
        (item for item in module.computations if item.id == mapping_id), None
    )
    if (
        mapping is None
        or mapping.type.effects != EMPTY_ROW
        or mapping.type.result != target.proof.carrier
        or tuple(parameter.type for parameter in mapping.parameters)
        != (source.proof.carrier,)
    ):
        raise FiniteLawUnsupported("finite base change needs a closed unary mapping")
    _check_reachable(module, mapping, mapping)
    shape = _shape(target.proof.carrier)
    indices = {value: position for position, value in enumerate(target.values)}
    image = tuple(
        indices[_evaluate_finite(module, mapping.name, (value,), shape, fuel)]
        for value in source.values
    )

    def require(
        law: str, arguments: tuple[FiniteValue, ...], left: int, right: int
    ) -> None:
        """Compare the target values of a base-change equation.

        Parameters
        ----------
        law : str
            The identity that is being checked.
        arguments : tuple[FiniteValue, ...]
            Its source-carrier arguments, in written order.
        left, right : int
            The target indices of its two sides.

        Raises
        ------
        FiniteAlgebraLawError
            If the two target values differ.
        """
        if left != right:
            raise FiniteAlgebraLawError(
                law,
                FiniteLawCounterexample(
                    arguments, target.values[left], target.values[right]
                ),
            )

    require("base change preserves zero", (), image[source.zero], target.zero)
    require("base change preserves one", (), image[source.one], target.one)
    for i, j in product(range(len(source.values)), repeat=2):
        arguments = source.values[i], source.values[j]
        require(
            "base change preserves addition",
            arguments,
            image[source.add[i][j]],
            target.add[image[i]][image[j]],
        )
        require(
            "base change preserves multiplication",
            arguments,
            image[source.multiply[i][j]],
            target.multiply[image[i]][image[j]],
        )
    return image


def check_finite_algebra(
    module: QiecModule,
    algebra: FiniteAlgebra,
    *,
    max_checks: int = 65_536,
    fuel: int = 65_536,
) -> FiniteAlgebraProof:
    """Prove the complete finite operator tables before choosing a product order.

    Addition must form a commutative monoid and multiplication a monoid
    whose zero annihilates. The product distributes over addition on
    both sides. Product commutativity is checked separately.

    Parameters
    ----------
    module : QiecModule
        The checked source containing both binary computations.
    algebra : FiniteAlgebra
        The nominal operations and two identities.
    max_checks : int
        The bound on the required operator entries and law comparisons.
    fuel : int
        The evaluation step limit for each entry in either operation table.

    Returns
    -------
    FiniteAlgebraProof
        The exact evidence and any witness preventing a product swap.

    Raises
    ------
    FiniteAlgebraLawError
        If any required law fails, with a concrete equation witness.
    FiniteLawUnsupported
        If the signature, operator bodies, or units leave the finite fragment.
    FiniteLawLimit
        If the complete proof or an operator runs past its bound.
    """
    return _tables(module, algebra, max_checks, fuel).proof


@dataclass(frozen=True, slots=True)
class _IndexedFactor:
    """A factor whose values are encoded as indices into the checked carrier.

    Parameters
    ----------
    axes : tuple[str, ...]
        The factor's ordered axes.
    cells : tuple[int, ...]
        The carrier-value indices in row-major order.
    """

    axes: tuple[str, ...]
    cells: tuple[int, ...]

    def at(self, coordinates: Mapping[str, int], extents: Mapping[str, int]) -> int:
        """Read one ordered factor entry.

        Parameters
        ----------
        coordinates : Mapping[str, int]
            An assignment to every axis used by the factor.
        extents : Mapping[str, int]
            The lengths of those axes.

        Returns
        -------
        int
            The indexed carrier value at the assignment.
        """
        offset = 0
        for axis in self.axes:
            offset = offset * extents[axis] + coordinates[axis]
        return self.cells[offset]


@dataclass(frozen=True, slots=True)
class _ScheduledStep:
    """One public live-ordinal observation and its executable factor slots.

    Parameters
    ----------
    step : FiniteEliminationStep
        The original public observation in the current live order.
    slots : tuple of int
        The selected original slot IDs in that same order. The result
        occupies the first selected slot.
    """

    step: FiniteEliminationStep
    slots: tuple[int, ...]


class _LiveFactorRanks:
    """Fenwick ranks in an initially full array of original factor slots.

    Parameters
    ----------
    size : int
        Number of original slots.
    """

    def __init__(self, size: int) -> None:
        # Each one-based Fenwick cell initially counts its whole interval.
        self._tree = [index & -index for index in range(size + 1)]

    def before(self, slot: int) -> int:
        """Count the live slots strictly before one original slot.

        Parameters
        ----------
        slot : int
            The zero-based original slot.

        Returns
        -------
        int
            Its zero-based position among the live slots.
        """
        count = 0
        index = slot
        while index:
            count += self._tree[index]
            index -= index & -index
        return count

    def remove(self, slot: int) -> None:
        """Remove a live slot from subsequent prefix counts.

        Parameters
        ----------
        slot : int
            The known live original slot to remove.
        """
        index = slot + 1
        while index < len(self._tree):
            self._tree[index] -= 1
            index += index & -index


def _commutative_elimination_schedule(
    scopes: tuple[tuple[str, ...], ...],
    axes: tuple[str, ...],
    extents: Mapping[str, int],
    order: tuple[str, ...],
) -> tuple[_ScheduledStep, ...]:
    """Materialize the chosen order using active incidence and prefix ranks.

    Parameters
    ----------
    scopes : tuple of tuple of str
        The input scopes in written factor order.
    axes : tuple of str
        All axes in order of first mention.
    extents : Mapping[str, int]
        The number of indices on each axis.
    order : tuple of str
        The existing planner's order of eliminated axes.

    Returns
    -------
    tuple of _ScheduledStep
        The public plan paired with its original executable slots.
    """
    positions = {axis: index for index, axis in enumerate(axes)}
    active = dict(enumerate(scopes))
    incident: dict[str, set[int]] = {axis: set() for axis in axes}
    for slot, scope in active.items():
        for axis in scope:
            incident[axis].add(slot)
    ranks = _LiveFactorRanks(len(scopes))
    planned: list[_ScheduledStep] = []
    for variable in order:
        slots = tuple(sorted(incident[variable]))
        bag = tuple(
            sorted(
                {axis for slot in slots for axis in active[slot]},
                key=positions.__getitem__,
            )
        )
        planned.append(
            _ScheduledStep(
                FiniteEliminationStep(
                    variable,
                    tuple(ranks.before(slot) for slot in slots),
                    bag,
                    prod(extents[axis] for axis in bag),
                ),
                slots,
            )
        )
        first = slots[0]
        for slot in slots:
            for axis in active.pop(slot):
                incident[axis].remove(slot)
        del incident[variable]
        for slot in slots[1:]:
            ranks.remove(slot)
        kept = tuple(axis for axis in bag if axis != variable)
        active[first] = kept
        for axis in kept:
            incident[axis].add(first)
    return tuple(planned)


def _elimination_schedule(
    scopes: tuple[tuple[str, ...], ...],
    output: tuple[str, ...],
    axes: tuple[str, ...],
    extents: Mapping[str, int],
    permute: bool,
) -> tuple[_ScheduledStep, ...]:
    """Use the chosen commutative order or the existing ordered interval rule.

    Parameters
    ----------
    scopes : tuple of tuple of str
        The input scopes in written factor order.
    output : tuple of str
        The axes retained in the result.
    axes : tuple of str
        All axes in order of first mention.
    extents : Mapping[str, int]
        The number of indices on each axis.
    permute : bool
        Whether exact multiplication commutativity was established.

    Returns
    -------
    tuple of _ScheduledStep
        Each existing live-ordinal observation and its stable slots.
    """
    if permute:
        order = elimination_order(
            axes, scopes, output, cost=lambda bag: prod(extents[axis] for axis in bag)
        )
        return _commutative_elimination_schedule(scopes, axes, extents, order)

    pending = tuple(axis for axis in axes if axis not in output)
    active = list(enumerate(scopes))
    planned: list[_ScheduledStep] = []

    def step(variable: str) -> FiniteEliminationStep:
        """Read the smallest written interval for one eliminated variable.

        Parameters
        ----------
        variable : str
            Candidate sum in this round.

        Returns
        -------
        FiniteEliminationStep
            Its containing factors, including the interval gaps.
        """
        containing = tuple(
            index for index, (_, scope) in enumerate(active) if variable in scope
        )
        positions = tuple(range(containing[0], containing[-1] + 1))
        bag = tuple(
            axis
            for axis in axes
            if any(axis in active[index][1] for index in positions)
        )
        return FiniteEliminationStep(
            variable, positions, bag, prod(extents[axis] for axis in bag)
        )

    while pending:
        chosen = min(map(step, pending), key=lambda item: item.cells)
        slots = tuple(active[index][0] for index in chosen.positions)
        remaining = tuple(axis for axis in chosen.bag if axis != chosen.variable)
        _replace_factors(active, chosen.positions, (slots[0], remaining))
        planned.append(_ScheduledStep(chosen, slots))
        pending = tuple(axis for axis in pending if axis != chosen.variable)
    return tuple(planned)


def _elimination_steps(
    scopes: tuple[tuple[str, ...], ...],
    output: tuple[str, ...],
    axes: tuple[str, ...],
    extents: Mapping[str, int],
    permute: bool,
) -> tuple[FiniteEliminationStep, ...]:
    """Choose finite sums without moving an unproved product.

    Parameters
    ----------
    scopes : tuple[tuple[str, ...], ...]
        The input scopes in written factor order.
    output : tuple[str, ...]
        The axes retained in the result.
    axes : tuple[str, ...]
        All axes in order of first mention.
    extents : Mapping[str, int]
        The number of indices on each axis.
    permute : bool
        Whether exact multiplication commutativity was established.

    Returns
    -------
    tuple[FiniteEliminationStep, ...]
        An ordered plan, using noncontiguous buckets only when permitted.
    """
    return tuple(
        item.step
        for item in _elimination_schedule(scopes, output, axes, extents, permute)
    )


def _replace_factors[Factor](
    active: list[Factor], positions: tuple[int, ...], replacement: Factor
) -> None:
    """Replace selected factors in their original positions.

    Parameters
    ----------
    active : list[Factor]
        The current factors or their scopes in written order.
    positions : tuple[int, ...]
        The positions selected, in increasing order.
    replacement : Factor
        Their aggregate, written where the first selected factor appeared.
    """
    for index in reversed(positions[1:]):
        del active[index]
    active[positions[0]] = replacement


def _contract(
    tables: _Tables,
    factors: tuple[_IndexedFactor, ...],
    output: tuple[str, ...],
    summed: tuple[str, ...],
    extents: Mapping[str, int],
) -> tuple[_IndexedFactor, FiniteEliminationWork]:
    """Evaluate one ordered factor product under a finite sum.

    Parameters
    ----------
    tables : _Tables
        The actual checked operator tables.
    factors : tuple[_IndexedFactor, ...]
        The product factors in their required order.
    output : tuple[str, ...]
        The indices kept by the step.
    summed : tuple[str, ...]
        The indices removed by the step.
    extents : Mapping[str, int]
        The sizes of all factor axes.

    Returns
    -------
    tuple of _IndexedFactor and FiniteEliminationWork
        The exact output table in output order and the table lookups performed.
    """
    if any(extents[axis] == 0 for axis in output):
        return _IndexedFactor(output, ()), FiniteEliminationWork(0, 0)
    cells = []
    additions = multiplications = 0
    for selected in product(*(range(extents[axis]) for axis in output)):
        coordinates = dict(zip(output, selected, strict=True))
        total = tables.zero
        for assignment in product(*(range(extents[axis]) for axis in summed)):
            coordinates.update(zip(summed, assignment, strict=True))
            term = tables.one
            for factor in factors:
                term = tables.multiply[term][factor.at(coordinates, extents)]
                multiplications += 1
            total = tables.add[total][term]
            additions += 1
        cells.append(total)
    return _IndexedFactor(output, tuple(cells)), FiniteEliminationWork(
        additions, multiplications
    )


def _factor_geometry(
    scopes: tuple[tuple[str, ...], ...],
    output: tuple[str, ...],
    extents: Mapping[str, int],
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Check the geometry of factor tables without observing their entries.

    Parameters
    ----------
    scopes : tuple[tuple[str, ...], ...]
        The axes of all factors in written order.
    output : tuple[str, ...]
        The axes retained after elimination.
    extents : Mapping[str, int]
        The cardinality of every input axis.

    Returns
    -------
    tuple[tuple[str, ...], tuple[int, ...]]
        The axes in first occurrence order and the area of every factor.

    Raises
    ------
    ValueError
        If the factor or output axes and cardinalities are invalid.
    """
    if not scopes:
        raise ValueError("finite elimination needs at least one factor")
    if any(len(set(scope)) != len(scope) for scope in scopes):
        raise ValueError("a finite factor cannot repeat an axis")
    axes = tuple(dict.fromkeys(axis for scope in scopes for axis in scope))
    if any(not isinstance(axis, str) or not axis for axis in axes):
        raise ValueError("finite axes need nonempty names")
    if set(axes) != set(extents) or any(
        type(size) is not int or size < 0 for size in extents.values()
    ):
        raise ValueError("each finite axis needs one nonnegative integer extent")
    if len(set(output)) != len(output) or not set(output) <= set(axes):
        raise ValueError("output axes must be distinct input axes")
    sizes = tuple(prod(extents[axis] for axis in scope) for scope in scopes)
    return axes, sizes


def _checked_bag_area(
    initial: int,
    steps: tuple[FiniteEliminationStep, ...],
    extents: Mapping[str, int],
    max_cells: int,
) -> int:
    """Check largest logical area across inputs, bags and outputs.

    Parameters
    ----------
    initial : int
        The largest area of the initial factors and final output.
    steps : tuple[FiniteEliminationStep, ...]
        The chosen checked factor scopes and eliminated axes.
    extents : Mapping[str, int]
        The cardinality of each input axis.
    max_cells : int
        The maximum allowed area of any one table.

    Returns
    -------
    int
        The largest logical area, including tables kept after summation.

    Raises
    ------
    FiniteLawLimit
        If the largest logical area is greater than the cap.
    """
    largest = max(
        (
            initial,
            *(
                max(
                    step.cells,
                    prod(extents[axis] for axis in step.bag if axis != step.variable),
                )
                for step in steps
            ),
        )
    )
    if largest > max_cells:
        raise FiniteLawLimit(f"finite bag needs {largest} cells, exceeding {max_cells}")
    return largest


def _eliminate_factors(
    module: QiecModule,
    algebra: FiniteAlgebra,
    scopes: tuple[tuple[str, ...], ...],
    axes: tuple[str, ...],
    sizes: tuple[int, ...],
    output: tuple[str, ...],
    extents: Mapping[str, int],
    load_factors: Callable[[_Tables], tuple[FiniteFactor, ...]],
    *,
    base_change: FiniteBaseChange | None,
    max_checks: int,
    max_cells: int,
    fuel: int,
) -> FiniteEliminationResult:
    """Plan and bound the exact contraction before obtaining its cells.

    Parameters
    ----------
    module : QiecModule
        The checked source supplying the algebra.
    algebra : FiniteAlgebra
        The named algebra of the input factors.
    scopes : tuple[tuple[str, ...], ...]
        The validated axes of the factors in written order.
    axes : tuple[str, ...]
        The distinct axes in order of first occurrence.
    sizes : tuple[int, ...]
        The validated input factor areas.
    output : tuple[str, ...]
        The output axes in requested order.
    extents : Mapping[str, int]
        The exact cardinalities.
    load_factors : Callable[[_Tables], tuple[FiniteFactor, ...]]
        The cells, materialized with the proved source tables after the area
        check.
    base_change : FiniteBaseChange or None
        The optional proved change of answer algebra.
    max_checks, max_cells, fuel : int
        The proof, area and individual evaluation limits.

    Returns
    -------
    FiniteEliminationResult
        The exact result and its contraction plan and work counts.

    Raises
    ------
    FiniteAlgebraLawError
        If a required equation fails.
    FiniteLawLimit
        If a proof, evaluation or table exceeds its checked limit.
    FiniteLawUnsupported
        If the checked algebra or factor cells fall outside the finite fragment.
    """
    initial = max((*sizes, prod(extents[axis] for axis in output)))
    if initial > max_cells:
        raise FiniteLawLimit(
            f"finite table needs {initial} cells, exceeding {max_cells}"
        )

    source = _tables(module, algebra, max_checks, fuel)
    tables = source
    image = tuple(range(len(source.values)))
    proof = None
    if base_change is not None:
        count = len(source.values)
        mapping_checks = count + 2 * count**2 + 2
        remaining = max_checks - source.proof.checks - mapping_checks
        if remaining < 1:
            raise FiniteLawLimit(
                f"finite base-change proof exceeds {max_checks} checks"
            )
        tables = _tables(module, base_change.target, remaining, fuel)
        image = _prove_base_change(module, source, tables, base_change.mapping, fuel)
        proof = FiniteBaseChangeProof(
            source.proof,
            tables.proof,
            base_change.mapping,
            source.proof.checks + tables.proof.checks + mapping_checks,
        )
    shape = _shape(source.proof.carrier)
    schedule = _elimination_schedule(
        scopes, output, axes, extents, tables.proof.noncommutative is None
    )
    steps = tuple(item.step for item in schedule)
    largest = _checked_bag_area(initial, steps, extents, max_cells)
    indices = {value: index for value, index in zip(source.values, image, strict=True)}
    active = {
        slot: _IndexedFactor(
            factor.axes,
            tuple(indices[_observed(shape, value)] for value in factor.cells),
        )
        for slot, factor in enumerate(load_factors(source))
    }
    additions = multiplications = 0
    for item in schedule:
        step = item.step
        selected = tuple(active[slot] for slot in item.slots)
        kept = tuple(axis for axis in step.bag if axis != step.variable)
        value, work = _contract(tables, selected, kept, (step.variable,), extents)
        additions += work.additions
        multiplications += work.multiplications
        # Replacing an existing dictionary key keeps its written position.
        active[item.slots[0]] = value
        for slot in item.slots[1:]:
            del active[slot]
    result, work = _contract(tables, tuple(active.values()), output, (), extents)
    factor = FiniteFactor(output, tuple(tables.values[index] for index in result.cells))
    total = FiniteEliminationWork(
        additions + work.additions, multiplications + work.multiplications
    )
    return FiniteEliminationResult(factor, tables.proof, steps, largest, proof, total)


def eliminate_finite(
    module: QiecModule,
    algebra: FiniteAlgebra,
    factors: tuple[FiniteFactor, ...],
    output: tuple[str, ...],
    extents: Mapping[str, int],
    *,
    base_change: FiniteBaseChange | None = None,
    max_checks: int = 65_536,
    max_cells: int = 65_536,
    fuel: int = 65_536,
) -> FiniteEliminationResult:
    """Eliminate named axes of explicit finite factors using checked operators.

    Every run proves the required laws against the actual closed named
    operations. With a noncommutative product, a step contracts the interval
    from the first to the last participating factor, preserving their order
    and including any factors in between. With commutativity, a step may
    select a smaller bucket. Empty sums yield the checked zero.

    If a map preserves both binary operations and both units, mapping
    every input factor before elimination has the same result as mapping
    the contracted value. The target's proved multiplication determines
    the target plan's order.

    Parameters
    ----------
    module : QiecModule
        The checked source supplying the actual operations.
    algebra : FiniteAlgebra
        The two nominal binary operations and their identities.
    factors : tuple[FiniteFactor, ...]
        At least one factor, in written product order.
    output : tuple[str, ...]
        The retained axes in output order. An empty tuple returns a scalar.
    extents : Mapping[str, int]
        Exactly one nonnegative cardinality for each input axis.
    base_change : FiniteBaseChange or None
        An optional named homomorphism to a different finite answer algebra.
    max_checks : int
        Maximum operator entries and comparisons in all required law proofs.
    max_cells : int
        Maximum cardinality of an input, intermediate bag or factor, or output.
    fuel : int
        The evaluation step limit for an individual operator call.

    Returns
    -------
    FiniteEliminationResult
        Exact factor entries and the proved, bounded elimination plan.

    Raises
    ------
    ValueError
        If factor axes, cardinalities, shapes, output, or limits are invalid.
    FiniteLawUnsupported
        If the factor entries or operators are outside the finite carrier.
    FiniteAlgebraLawError
        If a required law fails, with its exact counterexample.
    FiniteLawLimit
        If the law proof, operator evaluation, or a table exceeds a bound.
    """
    _validate_limit("max_cells", max_cells)
    scopes = tuple(factor.axes for factor in factors)
    axes, sizes = _factor_geometry(scopes, output, extents)
    if any(
        len(factor.cells) != size for factor, size in zip(factors, sizes, strict=True)
    ):
        raise ValueError("finite factor cells do not match their axis extents")
    return _eliminate_factors(
        module,
        algebra,
        scopes,
        axes,
        sizes,
        output,
        extents,
        lambda _: factors,
        base_change=base_change,
        max_checks=max_checks,
        max_cells=max_cells,
        fuel=fuel,
    )


def _require_pure_factor_body(body: Computation, name: str) -> None:
    """Check one computation region for effect and handler terms.

    Parameters
    ----------
    body : Computation
        A checked factor body or a delimited subcomputation.
    name : str
        The containing definition, for diagnostics.

    Raises
    ------
    FiniteLawUnsupported
        If the region contains an effect or handler.
    """
    nodes: list[object] = [body]
    seen: set[int] = set()
    while nodes:
        node = nodes.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, (Perform, Handle, NewInstance)):
            raise FiniteLawUnsupported(
                f"source factor reaches `{name}` with an effect or handler"
            )
        nodes.extend(_children(node))


def _require_pure_factors(
    roots: tuple[NamedComputation, ...],
    owners: Mapping[ComputationId, NamedComputation],
    *,
    require_acyclic: bool = False,
) -> frozenset[ComputationId]:
    """Reject effects in any factor body or transitive callee before evaluation.

    Parameters
    ----------
    roots : tuple[NamedComputation, ...]
        The named factor computations.
    owners : Mapping[ComputationId, NamedComputation]
        The checked definitions supplying their callees.
    require_acyclic : bool
        Whether to rule out recursive calls throughout the checked graph.

    Returns
    -------
    frozenset of ComputationId
        The checked transitive dependency closure, including the roots.

    Raises
    ------
    FiniteLawUnsupported
        If a reachable body has effects, static parameters or nonfinite terms,
        or if acyclicity is required and the call graph has a cycle.
    """
    pending = list(roots)
    checked: set[ComputationId] = set()
    dependencies: dict[ComputationId, frozenset[ComputationId]] = {}
    while pending:
        owner = pending.pop()
        if owner.id in checked:
            continue
        checked.add(owner.id)
        if owner.telescope or owner.type.effects != EMPTY_ROW:
            raise FiniteLawUnsupported(
                f"source factor reaches `{owner.name}` with effects or static parameters"
            )
        _require_pure_factor_body(owner.body, owner.name)
        for parameter in owner.parameters:
            _shape(parameter.type)
        _shape(owner.type.result)
        _check_body(owner.body)
        calls = called_computations(owner.body)
        if require_acyclic:
            dependencies[owner.id] = calls
        pending.extend(owners[callee] for callee in calls)
    if require_acyclic:
        try:
            TopologicalSorter(dependencies).prepare()
        except CycleError as error:
            raise FiniteLawUnsupported(
                "weighted source factor reaches a recursive pure computation"
            ) from error
    return frozenset(checked)


def _weighted_response_value(value: Value, message: str) -> FiniteValue:
    """Read one already typed literal without running a source term.

    Parameters
    ----------
    value : Value
        The checked response expression at an authored resumption.
    message : str
        The clause diagnostic for a computed or unsupported response.

    Returns
    -------
    FiniteValue
        The literal value over Boolean, unit, or their finite products.

    Raises
    ------
    FiniteLawUnsupported
        If the expression is not a closed finite literal.
    """
    if isinstance(value, LiteralValue):
        return _observed(_shape(value.type), value.value)
    if isinstance(value, TupleValue):
        return tuple(_weighted_response_value(item, message) for item in value.items)
    raise FiniteLawUnsupported(message)


def _weighted_clause(
    owner: NamedComputation,
    scope: Handle,
    handler: HandlerDef,
    operators: _WeightedOperations,
    registry: KernelRegistry,
    *,
    collect_resume_sites: bool = False,
) -> _WeightedClause:
    """Check a weighted installation and its explicit ordered clause.

    Parameters
    ----------
    owner : NamedComputation
        The selected factor with the handler as its complete body.
    scope : Handle
        The installation delimiting the weighted requests and their resumptions.
    handler : HandlerDef
        The definition installed at that scope.
    operators : _WeightedOperations
        The nominal operators and carrier types for the ordered clause.
    registry : KernelRegistry
        The validated operation and handler signatures.
    collect_resume_sites : bool
        Resolve the actual written resume sites for an address projection.

    Returns
    -------
    _WeightedClause
        The operation and each admitted response occurrence.

    Raises
    ------
    FiniteLawUnsupported
        If the installation or clause differs from the ordered weighted form.
    """
    if (
        owner.type.effects != EMPTY_ROW
        or owner.telescope
        or scope.static_arguments
        or scope.arguments
    ):
        raise FiniteLawUnsupported(
            f"weighted source factor `{owner.name}` needs a closed static installation"
        )
    returned = handler.return_clause
    if (
        handler.implementation != "authored"
        or not handler.total
        or handler.forwards_unknown
        or handler.effect.arguments
        or handler.telescope
        or handler.parameters
        or handler.introduced != EMPTY_ROW
        or handler.input_type != operators.answer_type
        or handler.output_type != operators.answer_type
        or len(handler.clauses) != 1
        or (
            returned is not None
            and returned.body != Return(value=Var(local=returned.binder))
        )
    ):
        raise FiniteLawUnsupported(
            f"weighted source factor handler `{handler.name}` needs one stateless "
            "authored clause and an identity return"
        )
    clause = handler.clauses[0]
    _, operation = registry.operation(clause.operation)
    arity = len(clause.parameters)
    if (
        arity < 2
        or any(
            parameter.type != operators.weight_type for parameter in clause.parameters
        )
        or clause.grade is not ResumptionGrade.UNRESTRICTED
        or operation.telescope
    ):
        raise FiniteLawUnsupported(
            f"weighted source factor `{owner.name}` needs at least two carrier weights "
            "at a monomorphic request on the installed instance"
        )
    response_shape = _shape(operation.result_type)
    # Only this sequence owns the continuation. Compare locals as well as
    # callees so shadowing, repeated results and interchanged weights fail.
    kind = "false/true resumptions" if arity == 2 else "finite literal resumptions"
    message = (
        f"weighted source factor handler `{handler.name}` needs ordered {kind} "
        "and their weighted sum using the nominal algebra operations"
    )
    statement = clause.body
    if statement is None:
        raise FiniteLawUnsupported(message)
    bindings: list[Bind] = []
    # One binding per resumption and product. The first arity-2 sums bind
    # a running total and the last sum is the final call.
    for _ in range(3 * arity - 2):
        if not isinstance(statement, Bind):
            raise FiniteLawUnsupported(message)
        bindings.append(statement)
        statement = statement.then
    if len(
        {local.name for local in clause.parameters} | {b.binder.name for b in bindings}
    ) != arity + len(bindings):
        raise FiniteLawUnsupported(message)
    resumes = bindings[:arity]
    products = bindings[arity : 2 * arity]
    sums = bindings[2 * arity :]
    responses: list[tuple[Value, FiniteValue]] = []
    for binding in resumes:
        resume = binding.first
        if not isinstance(resume, Resume) or resume.arguments:
            raise FiniteLawUnsupported(message)
        literal = _weighted_response_value(resume.value, message)
        responses.append((resume.value, _observed(response_shape, literal)))
    if arity == 2 and tuple(term for term, _ in responses) != (
        LiteralValue(type=BOOL, value=False),
        LiteralValue(type=BOOL, value=True),
    ):
        raise FiniteLawUnsupported(message)

    operations = [
        (weighted.first, operators.action, weight, resumed.binder)
        for weighted, weight, resumed in zip(
            products, clause.parameters, resumes, strict=True
        )
    ]
    subtotal = products[0].binder
    for addition, weighted in zip(sums, products[1:-1], strict=True):
        operations.append(
            (addition.first, operators.addition, subtotal, weighted.binder)
        )
        subtotal = addition.binder
    operations.append((statement, operators.addition, subtotal, products[-1].binder))
    for call, operator, a, b in operations:
        if (
            not isinstance(call, Call)
            or call.callee != operator
            or call.static_arguments
            or call.effects != EMPTY_ROW
            or call.result_type != operators.answer_type
            or call.arguments != (Var(local=a), Var(local=b))
        ):
            raise FiniteLawUnsupported(message)
    resume_sites = (
        tuple(
            binding.first.origin.site_id()
            for binding in resumes
            if isinstance(binding.first, Resume)
        )
        if collect_resume_sites
        else ()
    )
    return _WeightedClause(
        clause.operation,
        operation.result_type,
        tuple(responses),
        tuple(binding.binder for binding in resumes),
        bindings[arity],
        resume_sites,
    )


def _check_weighted_request(
    owner: NamedComputation,
    scope: Handle,
    clause: _WeightedClause,
    request: EffectRequest,
) -> None:
    """Require a direct request on the exact installed instance and operation.

    Parameters
    ----------
    owner : NamedComputation
        The containing factor.
    scope : Handle
        The weighted installation in this factor.
    clause : _WeightedClause
        Its verified ordered weighted clause.
    request : EffectRequest
        The request at one ordered layer of the computation.

    Raises
    ------
    FiniteLawUnsupported
        If the request has a different nominal subject or response shape.
    """
    if (
        request.instance != scope.instance
        or request.operation != clause.operation
        or request.static_arguments
        or request.result_type != clause.response_type
    ):
        raise FiniteLawUnsupported(
            f"weighted source factor `{owner.name}` needs a direct typed request "
            "on the installed instance and operation"
        )


def _weighted_rank_operand(value: Value, name: str, rank: Local, constant: int) -> bool:
    """Recognize an exact registered rank comparison or decrement.

    Parameters
    ----------
    value : Value
        The checked guard condition or the next call's rank operand.
    name : str
        The registered operation required at this position.
    rank : Local
        The callee's exact rank parameter.
    constant : int
        The required integer right operand.

    Returns
    -------
    bool
        Whether the checked primitive and both its operands match.
    """
    return (
        isinstance(value, PrimitiveApplication)
        and value.primitive == primitive(name).id
        and value.arguments == (Var(local=rank), LiteralValue(type=INT, value=constant))
    )


def _check_weighted_chain(
    owner: NamedComputation,
    scope: Handle,
    clause: _WeightedClause,
    operators: _WeightedOperations,
    owners: Mapping[ComputationId, NamedComputation],
    *,
    address_source_digest: str | None = None,
    ranked_only: bool = False,
) -> _WeightedChain:
    """Check the exact operands establishing finite state sufficiency.

    Parameters
    ----------
    owner : NamedComputation
        The selected weighted factor with its fixed outer inputs.
    scope : Handle
        The single installation surrounding the whole chain.
    clause : _WeightedClause
        Its already verified weighted operation.
    operators : _WeightedOperations
        The exact types of weights and completed answers.
    owners : Mapping[ComputationId, NamedComputation]
        The checked nominal computations, including a possible recursive callee.
    address_source_digest : str or None
        The verified module digest when collecting ranked address evidence.
    ranked_only : bool
        Restrict the accepted schedule to checked literal-rank recursion.

    Returns
    -------
    _WeightedChain
        Nominal helpers and their checked layer schedule.

    Raises
    ------
    FiniteLawUnsupported
        If a layer can observe earlier history or has an unsupported shape.
    """
    message = (
        f"weighted source factor `{owner.name}` needs a fixed finite-state chain "
        "using only its original inputs, current state, and current response"
    )

    def call(
        node: Computation, arguments: tuple[Value, ...], result: TypeExpr
    ) -> ComputationId:
        """Read the nominal subject of one exact ordinary call in the chain.

        Parameters
        ----------
        node : Computation
            The source operation at the current structural position.
        arguments : tuple[Value, ...]
            The required lexical operands in source order.
        result : TypeExpr
            The required ordinary result type.

        Returns
        -------
        ComputationId
            The checked source call's nominal subject.

        Raises
        ------
        FiniteLawUnsupported
            If the operation differs in shape, effects, or operands.
        """
        if (
            not isinstance(node, Call)
            or node.static_arguments
            or node.effects != EMPTY_ROW
            or node.result_type != result
            or node.arguments != arguments
        ):
            raise FiniteLawUnsupported(message)
        return node.callee

    initial = scope.computation
    if not isinstance(initial, Bind):
        raise FiniteLawUnsupported(message)
    fixed = tuple(Var(local=local) for local in owner.parameters)
    used = {local.name for local in owner.parameters}
    if initial.binder.name in used:
        raise FiniteLawUnsupported(message)
    used.add(initial.binder.name)
    state_type = initial.binder.type
    state_shape = _shape(state_type)
    initial_call = call(initial.first, fixed, state_type)
    response_terms = tuple(term for term, _ in clause.responses)
    responses = tuple(value for _, value in clause.responses)
    arity = len(responses)
    request_site: SiteId | None = None

    def layer(
        following: Computation,
        fixed: tuple[Value, ...],
        state: Local,
        used: set[str],
    ) -> tuple[_WeightedLayer, Local, Computation]:
        """Check one ordered weighted layer in the current lexical scope.

        Parameters
        ----------
        following : Computation
            The remaining source region starting at its left weight.
        fixed : tuple[Value, ...]
            The unchanged outer arguments in order.
        state : Local
            The current state binder of the checked state type.
        used : set[str]
            The names already in scope. Layer binders extend this set.

        Returns
        -------
        tuple[_WeightedLayer, Local, Computation]
            The ordered helpers, the new state binder, and the remaining body.

        Raises
        ------
        FiniteLawUnsupported
            If the layer uses different operands or observes earlier history.
        """
        nonlocal request_site
        bindings: list[Bind] = []
        for _ in range(arity + 2):
            if not isinstance(following, Bind) or following.binder.name in used:
                raise FiniteLawUnsupported(message)
            used.add(following.binder.name)
            bindings.append(following)
            following = following.then
        weights = bindings[:arity]
        response, update = bindings[arity:]
        if not isinstance(response.first, Perform) or update.binder.type != state_type:
            raise FiniteLawUnsupported(message)
        request = response.first.request
        _check_weighted_request(owner, scope, clause, request)
        if address_source_digest is not None:
            origin = request.origin
            if (
                origin.relation != "preserve"
                or origin.parents
                or origin.dynamic_path
                or origin.resumption_path
            ):
                raise FiniteLawUnsupported(
                    "ranked weighted address evidence requires an unmodified source request origin"
                )
            request_site = origin.static_site
        if request.arguments != tuple(Var(local=weight.binder) for weight in weights):
            raise FiniteLawUnsupported(message)
        args = (*fixed, Var(local=state))
        return (
            (
                tuple(
                    call(weight.first, (*args, term), operators.weight_type)
                    for weight, term in zip(weights, response_terms, strict=True)
                ),
                call(update.first, (*args, Var(local=response.binder)), state_type),
            ),
            update.binder,
            following,
        )

    state = initial.binder
    following = initial.then
    if isinstance(following, Call) and following.effects != EMPTY_ROW:
        message = (
            f"weighted source factor `{owner.name}` needs a guarded weighted tail "
            "recursion with a nonnegative Int literal, the exact n <= 0 and n - 1 "
            "operands, and the same typed state and outer arguments"
        )
        loop = owners[following.callee]
        effects = loop.type.effects
        if (
            loop.telescope
            or following.static_arguments
            or effects.tail is not None
            or len(effects.entries) != 1
            or effects.lookup(scope.instance) is None
            or following.effects != effects
            or following.result_type != operators.answer_type
            or loop.type.result != operators.answer_type
            or tuple(parameter.type for parameter in loop.parameters)
            != (INT, *(parameter.type for parameter in owner.parameters), state_type)
            or len(following.arguments) != len(fixed) + 2
            or following.arguments[1:] != (*fixed, Var(local=state))
            or not isinstance(loop.body, If)
        ):
            raise FiniteLawUnsupported(message)
        count = following.arguments[0]
        rank, *forwarded, state = loop.parameters
        if (
            not isinstance(count, LiteralValue)
            or count.type != INT
            or type(count.value) is not int
            or not 0 <= count.value <= (1 << 63) - 1
            or not _weighted_rank_operand(loop.body.condition, "le_int", rank, 0)
        ):
            raise FiniteLawUnsupported(message)
        fixed = tuple(Var(local=parameter) for parameter in forwarded)
        terminal = call(
            loop.body.then, (*fixed, Var(local=state)), operators.answer_type
        )
        helpers, next_state, tail = layer(
            loop.body.otherwise,
            fixed,
            state,
            {parameter.name for parameter in loop.parameters},
        )
        # Under n > 0 the one exact decrement stays in the nonnegative
        # int64 range. This is the only rank-dependent operation in the layer.
        if (
            not isinstance(tail, Call)
            or tail.callee != loop.id
            or tail.static_arguments
            or tail.effects != effects
            or tail.result_type != operators.answer_type
            or len(tail.arguments) != len(fixed) + 2
            or tail.arguments[1:] != (*fixed, Var(local=next_state))
            or not _weighted_rank_operand(tail.arguments[0], "sub_int", rank, 1)
        ):
            raise FiniteLawUnsupported(message)
        address_evidence = (
            RankedWeightedAddressEvidence(
                address_source_digest,
                owner.id,
                loop.id,
                scope.handler,
                scope.instance,
                clause.operation,
                request_site,
                clause.resume_sites,
                count.value,
            )
            if address_source_digest is not None and request_site is not None
            else None
        )
        return _WeightedChain(
            initial_call,
            state_shape,
            (helpers,),
            terminal,
            count.value,
            responses,
            address_evidence,
        )

    if address_source_digest is not None:
        raise FiniteLawUnsupported(
            "ranked weighted address evidence requires a literal-rank source tail call"
        )
    if ranked_only:
        raise FiniteLawUnsupported(
            "weighted answer tabulation requires a literal-rank source tail call"
        )
    layers: list[_WeightedLayer] = []
    while isinstance(following, Bind):
        helpers, state, following = layer(following, fixed, state, used)
        layers.append(helpers)
    if not layers:
        raise FiniteLawUnsupported(message)
    _check_body(scope.computation)
    return _WeightedChain(
        initial_call,
        state_shape,
        tuple(layers),
        call(following, (*fixed, Var(local=state)), operators.answer_type),
        responses=responses,
    )


def _check_weighted_factor_handlers(
    roots: tuple[NamedComputation, ...],
    owners: Mapping[ComputationId, NamedComputation],
    registry: KernelRegistry,
    operators: _WeightedOperations,
    *,
    address_source_digest: str | None = None,
    ranked_only: bool = False,
) -> tuple[set[ComputationId], dict[ComputationId, _WeightedChain]]:
    """Check the directly installed weighted factors before projecting them.

    Parameters
    ----------
    roots : tuple[NamedComputation, ...]
        The named factors selected for tabulation.
    owners : Mapping[ComputationId, NamedComputation]
        Source computations indexed by their nominal identities.
    registry : KernelRegistry
        The source handlers and operations indexed by their nominal identities.
    operators : _WeightedOperations
        The nominal operators and exact carrier types for the owned clause.
    address_source_digest : str or None
        The verified module digest when collecting ranked address evidence.
    ranked_only : bool
        Admit only weighted factors with a literal-rank tail call.

    Returns
    -------
    tuple[set[ComputationId], dict[ComputationId, _WeightedChain]]
        The identities to discharge and the chains to tabulate separately.

    Raises
    ------
    FiniteLawUnsupported
        If a weighted factor has an unsupported scope.
    """
    builtin_effects = {effect.ref.id for effect in BUILTIN_EFFECTS}
    installations: set[ComputationId] = set()
    chains: dict[ComputationId, _WeightedChain] = {}
    pure_dependencies = {operators.addition, operators.action}
    for owner in roots:
        scope = owner.body
        if (
            not isinstance(scope, Handle)
            or owner.id in installations
            or owner.id in chains
        ):
            continue
        handler = registry.handlers[scope.handler]
        if not any(
            clause.grade is ResumptionGrade.UNRESTRICTED for clause in handler.clauses
        ):
            continue
        if handler.effect.id in builtin_effects:
            raise FiniteLawUnsupported(
                f"weighted source factor handler `{handler.name}` needs a custom effect"
            )
        clause = _weighted_clause(
            owner,
            scope,
            handler,
            operators,
            registry,
            collect_resume_sites=address_source_digest is not None,
        )
        body = scope.computation
        if isinstance(body, Bind) and isinstance(body.first, Perform):
            if ranked_only:
                raise FiniteLawUnsupported(
                    "weighted answer tabulation requires a literal-rank source tail call"
                )
            if len(clause.responses) > 2:
                raise FiniteLawUnsupported(
                    f"multiway weighted source factor `{owner.name}` needs a checked finite-state chain"
                )
            _check_weighted_request(owner, scope, clause, body.first.request)
            _require_pure_factor_body(body.then, owner.name)
            installations.add(owner.id)
            _check_body(body)
            pure_dependencies.update(called_computations(body))
        else:
            chain = _check_weighted_chain(
                owner,
                scope,
                clause,
                operators,
                owners,
                address_source_digest=address_source_digest,
                ranked_only=ranked_only,
            )
            chains[owner.id] = chain
            # Only the extracted ordinary helpers are pure. A checked ranked
            # callee owns the weighted request and its one decreasing edge.
            pure_dependencies.update((chain.initial, chain.terminal))
            for weights, advance in chain.layers:
                pure_dependencies.update(weights)
                pure_dependencies.add(advance)
    if installations or chains:
        _require_pure_factors(
            tuple(owner for owner in owners.values() if owner.id in pure_dependencies),
            owners,
            require_acyclic=True,
        )
    return installations, chains


def _ranked_weighted_address_evidence(
    module: QiecModule, computation: ComputationId, algebra: FiniteAlgebra
) -> RankedWeightedAddressEvidence:
    """Recheck the address projection of one closed, nullary ranked factor.

    Parameters
    ----------
    module : QiecModule
        The original checked graph containing the factor and handler.
    computation : ComputationId
        The selected source factor.
    algebra : FiniteAlgebra
        The nominal addition and multiplication required in the clause.

    Returns
    -------
    RankedWeightedAddressEvidence
        The owner-bound description of the projected request and shot order.

    Raises
    ------
    FiniteLawUnsupported
        If the factor is outside the checked ranked source fragment.
    """
    registry = validate_module(module)
    owners = {owner.id: owner for owner in module.computations}
    owner = owners.get(computation)
    if owner is None or owner.parameters or owner.type.effects != EMPTY_ROW:
        raise FiniteLawUnsupported(
            "ranked weighted address evidence requires one closed source factor without arguments"
        )
    if algebra.addition not in owners or algebra.multiplication not in owners:
        raise FiniteLawUnsupported("unknown named finite algebra operator")
    _, chains = _check_weighted_factor_handlers(
        (owner,),
        owners,
        registry,
        _WeightedOperations(
            owner.type.result,
            owner.type.result,
            algebra.addition,
            algebra.multiplication,
        ),
        address_source_digest=_module_digest(module),
    )
    chain = chains.get(computation)
    if chain is None or chain.address_evidence is None:
        raise FiniteLawUnsupported(
            "ranked weighted address evidence requires a literal-rank source tail call"
        )
    return chain.address_evidence


def _weighted_chain_bound(chain: _WeightedChain, limit: int) -> tuple[int, bool]:
    """Bound reached layer-state pairs without materializing the state domain.

    Parameters
    ----------
    chain : _WeightedChain
        The checked chain over Boolean, unit, or finite product states.
    limit : int
        The total state-cell budget across all factor occurrences and points.

    Returns
    -------
    tuple[int, bool]
        The sum of the per-layer upper bounds, including the terminal layer,
        and whether the sum is exact. A clipped sum still exceeds the limit.
    """
    depth = len(chain.layers) * chain.repetitions
    fanout = len(set(chain.responses))
    if fanout == 1 or depth == 0:
        return depth + 1, True
    limit_bits = limit.bit_length()
    max_bits = min(depth, limit_bits + 1) if fanout == 2 else limit_bits + 1
    boolean_shape = _shape(BOOL)
    bits = 0
    pending = [iter((chain.state_shape,))]
    while pending and bits < max_bits:
        shape = next(pending[-1], None)
        if shape is None:
            pending.pop()
        elif isinstance(shape, tuple):
            pending.append(iter(shape))
        elif shape is boolean_shape:
            bits += 1
    if fanout == 2:
        if bits > limit_bits:
            return limit + 1, False
        # The frontier doubles through layer `bits` and then stays at 2**bits.
        return ((depth - bits + 2) << bits) - 1, True
    state_limit = 1 << bits
    remaining = depth + 1
    width = 1
    total = 0
    while remaining and width < state_limit:
        total += width
        if bits > limit_bits and total > limit:
            return limit + 1, False
        remaining -= 1
        width = min(state_limit, width * fanout)
    if remaining and bits > limit_bits:
        return limit + 1, False
    return total + remaining * width, True


def _weighted_chain_cell(
    module: QiecModule,
    owners: Mapping[ComputationId, NamedComputation],
    chain: _WeightedChain,
    point: tuple[FiniteValue, ...],
    tables: _WeightedTables,
    fuel: int,
) -> tuple[FiniteValue, int, int, FiniteEliminationWork]:
    """Compute one cell by sharing identical reached suffix values.

    Parameters
    ----------
    module : QiecModule
        The original checked source containing the pure helpers.
    owners : Mapping[ComputationId, NamedComputation]
        The original helpers indexed by their nominal identities.
    chain : _WeightedChain
        The checked fixed sequence of helpers.
    point : tuple[FiniteValue, ...]
        The fixed outer arguments of this factor cell.
    tables : _WeightedTables
        The proved typed lookups for the weights and completed answers.
    fuel : int
        The limit for each individual helper call.

    Returns
    -------
    tuple[FiniteValue, int, int, FiniteEliminationWork]
        The factor value, evaluated state cells, helper calls and arithmetic.

    Raises
    ------
    FiniteLawLimit
        If a helper exhausts its fuel.
    """
    state_shape = chain.state_shape

    def evaluate(
        identity: ComputationId, arguments: tuple[FiniteValue, ...], result: _Shape
    ) -> FiniteValue:
        """Run the exact named helper on the fixed arguments and local inputs.

        Parameters
        ----------
        identity : ComputationId
            The checked source computation to execute.
        arguments : tuple[FiniteValue, ...]
            The local inputs following this factor's fixed outer point.
        result : _Shape
            The finite shape to validate on completion.

        Returns
        -------
        FiniteValue
            The exact observed value of the helper.
        """
        return _evaluate_finite(
            module, owners[identity].name, (*point, *arguments), result, fuel
        )

    initial = evaluate(chain.initial, (), state_shape)
    reached = (initial,)
    rows: list[dict[FiniteValue, tuple[tuple[int, FiniteValue], ...]]] = []
    schedule = (layer for _ in range(chain.repetitions) for layer in chain.layers)
    for weights, advance in schedule:
        row = {}
        for state in reached:
            weight_indices = tuple(
                tables.weight_indices[
                    evaluate(weight, (state, response), tables.weight_shape)
                ]
                for weight, response in zip(weights, chain.responses, strict=True)
            )
            row[state] = tuple(
                (weight, evaluate(advance, (state, response), state_shape))
                for weight, response in zip(
                    weight_indices, chain.responses, strict=True
                )
            )
        rows.append(row)
        reached = tuple(dict.fromkeys(to for edges in row.values() for _, to in edges))

    values = {
        state: tables.answer_indices[
            evaluate(chain.terminal, (state,), tables.answer_shape)
        ]
        for state in reached
    }
    nonterminal = sum(len(row) for row in rows)
    terminal = len(values)
    for row in reversed(rows):
        totals = {}
        for state, edges in row.items():
            terms = (tables.act[weight][values[to]] for weight, to in edges)
            total = next(terms)
            for term in terms:
                total = tables.add[total][term]
            totals[state] = total
        values = totals
    arity = len(chain.responses)
    return (
        tables.answer_values[values[initial]],
        nonterminal + terminal,
        1 + 2 * arity * nonterminal + terminal,
        FiniteEliminationWork((arity - 1) * nonterminal, arity * nonterminal),
    )


def _discharge_factor_handlers(
    module: QiecModule,
    roots: tuple[NamedComputation, ...],
    owners: Mapping[ComputationId, NamedComputation],
    handlers: Mapping[HandlerId, HandlerDef],
) -> tuple[QiecModule, tuple[ComputationId, ...]]:
    """Check reachable authored handlers and discharge only their installations.

    Parameters
    ----------
    module : QiecModule
        The original checked algebra and factor source.
    roots : tuple[NamedComputation, ...]
        The factors selected from that source.
    owners : Mapping[ComputationId, NamedComputation]
        The checked source computations by nominal identity.
    handlers : Mapping[HandlerId, HandlerDef]
        The checked source handlers by nominal identity.

    Returns
    -------
    tuple[QiecModule, tuple[ComputationId, ...]]
        The factor evaluation module and its rewritten identities in source order.

    Raises
    ------
    FiniteLawUnsupported
        If the source has a forbidden request or an unsupported handler, or
        if discharge cannot remove the reachable operations.
    """
    effects = {effect.ref.id for effect in module.effects} - {
        effect.ref.id for effect in BUILTIN_EFFECTS
    }
    for root in roots:
        if root.type.effects != EMPTY_ROW:
            raise FiniteLawUnsupported(
                f"source factor `{root.name}` must have an empty effect row"
            )
    pending = list(roots)
    visited: set[ComputationId] = set()
    checked_handlers: set[HandlerId] = set()
    installations: set[ComputationId] = set()
    while pending:
        owner = pending.pop()
        if owner.id in visited:
            continue
        visited.add(owner.id)
        if owner.telescope or owner.type.effects.tail is not None:
            raise FiniteLawUnsupported(
                f"source factor reaches `{owner.name}` with static parameters or a row variable"
            )
        nodes: list[object] = [owner.body]
        seen: set[int] = set()
        while nodes:
            node = nodes.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, NewInstance):
                raise FiniteLawUnsupported(
                    f"source factor reaches `{owner.name}` with dynamic instance allocation"
                )
            if isinstance(node, Perform) and (
                node.request.effect.id not in effects or node.request.static_arguments
            ):
                raise FiniteLawUnsupported(
                    f"source factor reaches `{owner.name}` with an unsupported request "
                    f"on `{node.request.effect.name}` before discharge"
                )
            nodes.extend(_children(node))
            if not isinstance(node, Handle):
                continue
            installations.add(owner.id)
            if node.handler in checked_handlers:
                continue
            handler = handlers[node.handler]
            if handler.effect.id not in effects or handler.effect.arguments:
                raise FiniteLawUnsupported(
                    f"source factor handler `{handler.name}` requires a monomorphic "
                    f"authored effect, found `{handler.effect.name}`"
                )
            carrier = classify_handler_carrier(module, handler.id)
            if (
                carrier.kind != "tail-state"
                or carrier.return_action != "identity"
                or any(
                    clause.grade is not ResumptionGrade.LINEAR
                    for clause in carrier.clauses
                )
            ):
                reason = f": {carrier.obstacle}" if carrier.obstacle else ""
                raise FiniteLawUnsupported(
                    f"source factor handler `{handler.name}` requires linear tail "
                    f"resumptions and an identity return{reason}"
                )
            for parameter in handler.parameters:
                _shape(parameter.type)
            _shape(handler.input_type)
            _shape(handler.output_type)
            for clause in handler.clauses:
                assert clause.body is not None  # The checked carrier is authored.
                _check_body(clause.body)
                pending.extend(
                    owners[callee] for callee in called_computations(clause.body)
                )
            checked_handlers.add(handler.id)
        for parameter in owner.parameters:
            _shape(parameter.type)
        _shape(owner.type.result)
        _check_body(owner.body)
        pending.extend(owners[callee] for callee in called_computations(owner.body))

    return _discharge_factor_installations(module, installations)


def _discharge_factor_installations(
    module: QiecModule, installations: set[ComputationId]
) -> tuple[QiecModule, tuple[ComputationId, ...]]:
    """Discharge the selected ordinary computations in source order.

    Parameters
    ----------
    module : QiecModule
        The checked module supplying the selected computations.
    installations : set[ComputationId]
        The previously admitted nominal identities.

    Returns
    -------
    tuple[QiecModule, tuple[ComputationId, ...]]
        The validated evaluation module and its rewritten identities.

    Raises
    ------
    FiniteLawUnsupported
        If the ordinary discharger cannot remove the selected handlers.
    """
    if not installations:
        return module, ()
    rewritten: dict[ComputationId, NamedComputation] = {}
    for owner in module.computations:
        if owner.id not in installations:
            continue
        reduced = discharge_computation(owner, module)
        if isinstance(reduced, DischargeObstacle):
            raise FiniteLawUnsupported(
                f"source factor cannot discharge `{owner.name}`: {reduced.kind}: {reduced.reason}"
            )
        rewritten[owner.id] = reduced
    residual = module.with_(
        computations=tuple(
            rewritten.get(owner.id, owner) for owner in module.computations
        )
    )
    validate_module(residual)
    return residual, tuple(rewritten)


def eliminate_finite_source(
    module: QiecModule,
    algebra: FiniteAlgebra,
    factors: tuple[FiniteSourceFactor, ...],
    output: tuple[str, ...],
    *,
    base_change: FiniteBaseChange | None = None,
    max_checks: int = 65_536,
    max_cells: int = 65_536,
    max_source_cells: int = 65_536,
    max_weighted_state_cells: int = 65_536,
    discharge_linear_handlers: bool = False,
    discharge_weighted_handlers: bool = False,
    fuel: int = 65_536,
) -> FiniteSourceEliminationResult:
    """Eliminate finite factors defined by checked named QIEC computations.

    The axis at each position has that parameter's exact finite type. A
    repeated axis name denotes the same type and value order in every
    factor. The compiler bounds the total source cells and every bag of
    the proved elimination plan before asking the reference evaluator for
    a factor cell. The last parameter varies fastest. Reachable requests,
    including locally handled draws in computations with an empty row,
    are refused before tabulation by default. The optional projection
    checks authored linear tail handlers on monomorphic custom effects.
    A separate opt-in checks a direct local binary weighted handler
    whose two ordered resumptions have a finite continuation and whose
    clause calls the input algebra's exact sum and product. One direct
    request is discharged. A fixed sequence of requests with a checked
    Boolean state uses shared suffix values to tabulate the factor.
    Contraction starts after the factor returns and exposes its finite
    value. Handled request events remain available in the original run.

    Parameters
    ----------
    module : QiecModule
        The checked source defining the factors and algebra operations.
    algebra : FiniteAlgebra
        The nominal binary operations and identities of the input algebra.
    factors : tuple[FiniteSourceFactor, ...]
        The computations and their positional axis names, in product order.
    output : tuple[str, ...]
        The retained axes in output order. An empty tuple returns a scalar.
    base_change : FiniteBaseChange or None
        An optional checked map to a different finite answer algebra.
    max_checks : int
        Maximum operator entries and comparisons in the algebra proofs.
    max_cells : int
        Maximum area of any input, intermediate bag or factor, or output.
    max_source_cells : int
        Maximum total number of top-level source factor evaluations.
    max_weighted_state_cells : int
        Maximum total upper bound of layer and finite state pairs across
        weighted chain factor cells, including their terminal states.
    discharge_linear_handlers : bool
        Allow checked grade-one handlers with closed ordinary prefixes
        and identity returns inside factors. Algebra operations and the
        base map still run on the original checked module.
    discharge_weighted_handlers : bool
        Allow a stateless authored weighted handler directly in a factor
        body. Each answer is multiplied by its corresponding weight on
        the left before summing in written order. Binary clauses resume
        with false and then true. A checked finite-state chain also admits
        multiway literal responses or a guarded tail call with a fixed,
        decreasing integer rank. Ordinary helpers and algebra operators
        must have acyclic pure finite call graphs.
    fuel : int
        The reference step limit for each source or operator evaluation.

    Returns
    -------
    FiniteSourceEliminationResult
        The exact contraction and its distinctly counted source work.

    Raises
    ------
    ValueError
        If an axis, extent, output, bound, or parameter count is invalid.
    FiniteLawUnsupported
        If a computation has an unknown identity, an inconsistent axis
        type, an inadmissible value, or reaches an effect.
    FiniteLawLimit
        If a proof, table, or evaluation exceeds a checked bound.
    FiniteAlgebraLawError
        If a required algebra law fails.
    """
    _validate_limit("max_cells", max_cells)
    _validate_limit("max_source_cells", max_source_cells)
    _validate_limit("max_weighted_state_cells", max_weighted_state_cells)
    registry = validate_module(module)
    source_owners = {owner.id: owner for owner in module.computations}
    owners = source_owners
    if algebra.addition not in owners or any(
        factor.computation not in owners for factor in factors
    ):
        raise FiniteLawUnsupported("unknown named factor or finite algebra operator")
    roots = tuple(owners[factor.computation] for factor in factors)
    carrier = owners[algebra.addition].type.result
    shape = _shape(carrier)
    axis_types: dict[str, TypeExpr] = {}
    scopes = tuple(factor.axes for factor in factors)
    for scope, owner in zip(scopes, roots, strict=True):
        if owner.type.result != carrier:
            raise FiniteLawUnsupported(
                f"source factor `{owner.name}` has a different carrier"
            )
        if len(scope) != len(owner.parameters):
            raise ValueError(
                f"source factor `{owner.name}` needs one axis per parameter"
            )
        for axis, parameter in zip(scope, owner.parameters, strict=True):
            if not isinstance(axis, str) or not axis:
                raise ValueError("finite axes need nonempty names")
            if axis_types.setdefault(axis, parameter.type) != parameter.type:
                raise FiniteLawUnsupported(
                    f"source factor axis {axis!r} has inconsistent types"
                )
    shapes = {axis: _shape(type_) for axis, type_ in axis_types.items()}
    extents = {axis: _size(domain) for axis, domain in shapes.items()}
    axes, sizes = _factor_geometry(scopes, output, extents)
    needed = sum(sizes)
    if needed > max_source_cells:
        raise FiniteLawLimit(
            f"source factors need {needed} cells, exceeding {max_source_cells}"
        )
    weighted_installations: set[ComputationId] = set()
    chains: dict[ComputationId, _WeightedChain] = {}
    if discharge_weighted_handlers:
        weighted_installations, chains = _check_weighted_factor_handlers(
            roots,
            owners,
            registry,
            _WeightedOperations(
                carrier, carrier, algebra.addition, algebra.multiplication
            ),
        )
    chain_bounds = {
        identity: _weighted_chain_bound(chain, max_weighted_state_cells)
        for identity, chain in chains.items()
    }
    weighted_bound = 0
    exact_bound = True
    for owner, size in zip(roots, sizes, strict=True):
        if owner.id in chain_bounds:
            per_point, exact = chain_bounds[owner.id]
            weighted_bound += size * per_point
            exact_bound = exact_bound and exact
    if weighted_bound > max_weighted_state_cells:
        qualifier = "" if exact_bound else "at least "
        raise FiniteLawLimit(
            f"weighted chains need a bound of {qualifier}{weighted_bound} state cells, "
            f"exceeding {max_weighted_state_cells}"
        )
    evaluation_module, discharged = _discharge_factor_installations(
        module, weighted_installations
    )
    if discharged:
        owners = {owner.id: owner for owner in evaluation_module.computations}
        roots = tuple(owners[factor.computation] for factor in factors)
    if discharge_linear_handlers:
        evaluation_module, linear = _discharge_factor_handlers(
            evaluation_module,
            tuple(owner for owner in roots if owner.id not in chains),
            owners,
            registry.handlers,
        )
        if linear:
            owners = {owner.id: owner for owner in evaluation_module.computations}
            roots = tuple(owners[factor.computation] for factor in factors)
            rewritten = set(discharged).union(linear)
            discharged = tuple(
                owner.id for owner in module.computations if owner.id in rewritten
            )
    _require_pure_factors(
        tuple(owner for owner in roots if owner.id not in chains), owners
    )
    weighted_cells, weighted_calls = 0, 0
    weighted_adds, weighted_products = 0, 0

    def load_factors(source: _Tables) -> tuple[FiniteFactor, ...]:
        """Evaluate each checked factor once per cell in positional order.

        Parameters
        ----------
        source : _Tables
            The checked algebra for the source carrier.

        Returns
        -------
        tuple[FiniteFactor, ...]
            The actual observed factor values in written product order.

        Raises
        ------
        FiniteLawLimit
            If a source computation exhausts its evaluation fuel.
        """
        nonlocal weighted_cells, weighted_calls, weighted_adds, weighted_products
        domains = {axis: _values(domain) for axis, domain in shapes.items()}
        weighted_tables = None
        if chains:
            indices = {value: index for index, value in enumerate(source.values)}
            weighted_tables = _WeightedTables(
                shape,
                shape,
                indices,
                indices,
                source.values,
                source.add,
                source.multiply,
            )
        loaded = []
        for scope, owner in zip(scopes, roots, strict=True):
            values: list[FiniteValue] = []
            chain = chains.get(owner.id)
            for point in product(*(domains[axis] for axis in scope)):
                if chain is None:
                    value = _evaluate_finite(
                        evaluation_module, owner.name, point, shape, fuel
                    )
                else:
                    assert weighted_tables is not None
                    value, cells, calls, arithmetic = _weighted_chain_cell(
                        module,
                        source_owners,
                        chain,
                        point,
                        weighted_tables,
                        fuel,
                    )
                    weighted_cells += cells
                    weighted_calls += calls
                    weighted_adds += arithmetic.additions
                    weighted_products += arithmetic.multiplications
                values.append(value)
            loaded.append(FiniteFactor(scope, tuple(values)))
        return tuple(loaded)

    result = _eliminate_factors(
        module,
        algebra,
        scopes,
        axes,
        sizes,
        output,
        extents,
        load_factors,
        base_change=base_change,
        max_checks=max_checks,
        max_cells=max_cells,
        fuel=fuel,
    )
    return FiniteSourceEliminationResult(
        result,
        needed,
        discharged,
        tuple(owner.id for owner in module.computations if owner.id in chains),
        weighted_cells,
        weighted_calls,
        FiniteEliminationWork(weighted_adds, weighted_products),
    )


__all__ = [
    "FiniteAlgebra",
    "FiniteAlgebraLawError",
    "FiniteAlgebraProof",
    "FiniteBaseChange",
    "FiniteBaseChangeProof",
    "FiniteEliminationResult",
    "FiniteEliminationStep",
    "FiniteEliminationWork",
    "FiniteFactor",
    "FiniteSourceEliminationResult",
    "FiniteSourceFactor",
    "RankedWeightedAddressEvidence",
    "check_finite_algebra",
    "eliminate_finite",
    "eliminate_finite_source",
]
